"""Shared application contracts; authorization is enforced by server adapters.

Snapshot-bound evidence is explicitly enabled by supplying a response snapshot.
Existing requests and responses keep their wire representation until adoption.
"""

from typing import Annotated, Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, model_validator

Identifier = Annotated[str, Field(min_length=1, pattern=r"\S")]
Nonnegative = Annotated[float, Field(ge=0)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Document(Contract):
    doc_id: Identifier
    source_type: Identifier
    title: str
    content: str
    timestamp: AwareDatetime | None = None
    # These are enrichment fields, not claims about the upstream dataset.
    metadata_origin: Literal["upstream", "extracted", "synthetic"] = "upstream"


class Chunk(Contract):
    chunk_id: Identifier
    doc_id: Identifier
    source_type: Identifier
    title: str = ""
    metadata_origin: Literal["upstream", "extracted", "synthetic"] = "upstream"
    text: Annotated[str, Field(min_length=1)]
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    timestamp: AwareDatetime | None = None

    @model_validator(mode="after")
    def offsets(self):
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("Offsets must describe the exact unmodified text slice")
        return self


class UserContext(Contract):
    """Server-resolved scope; empty/unknown identity denies everything."""

    user_id: Identifier | None = None
    role: str | None = None
    department: str | None = None
    project_ids: tuple[str, ...] = ()
    allowed_doc_ids: frozenset[str] = frozenset()

    def permits(self, doc_id: str) -> bool:
        return self.user_id is not None and doc_id in self.allowed_doc_ids


class QueryRequest(Contract):
    """Public API input: clients cannot supply identity or permission claims."""

    question: Annotated[str, Field(min_length=1, max_length=8000, pattern=r"\S")]
    mode: Literal["baseline", "agentic"] = "baseline"
    source_types: tuple[Annotated[str, Field(min_length=1, max_length=64)], ...] = Field(default=(), max_length=9)
    after: AwareDatetime | None = None
    before: AwareDatetime | None = None

    @model_validator(mode="after")
    def valid_dates(self):
        if self.after and self.before and self.after > self.before:
            raise ValueError("after must not exceed before")
        return self


class SearchRequest(Contract):
    query: Identifier
    user: UserContext
    top_k: int = Field(default=10, ge=1, le=100)
    source_types: tuple[str, ...] = ()
    after: AwareDatetime | None = None
    before: AwareDatetime | None = None

    @model_validator(mode="after")
    def dates(self):
        if self.after and self.before and self.after > self.before:
            raise ValueError("after must not exceed before")
        return self


class Evidence(Contract):
    citation_id: Identifier
    chunk: Chunk
    score: float
    retrieval_method: Literal["bm25", "dense", "hybrid", "structured"]


def validate_evidence(user: UserContext, evidence: tuple["GroundedEvidence | Evidence", ...]) -> None:
    """Validate legacy passages or require active authority for native evidence.

    Native scope/provenance metadata is not an authorization credential. Its
    compatibility path is available only to a sealed server user inside a live
    dispatch context with the relevant authoritative validators.
    """
    if any(isinstance(item, (AggregateEvidence, StructuredRecord)) for item in evidence):
        # The import is deliberately lazy: access contracts depend on the DTOs.
        from src.access.contracts import validate_dispatch_evidence
        validate_dispatch_evidence(user, evidence)
        return
    if any(not isinstance(item, Evidence) for item in evidence):
        raise ValueError("Unsupported evidence type")
    if any(not user.permits(item.chunk.doc_id) for item in evidence):
        raise ValueError("Evidence outside authorized document scope")
    ids = [item.citation_id for item in evidence]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate citation IDs")


class EvidenceClaim(Contract):
    citation_id: Identifier
    statement: Identifier
    scope_reason: Identifier
    answers_requested_fact: bool


class FactAssessment(Contract):
    fact: Identifier
    # Native structured output is generated in this order: inspect claims and
    # scope before assigning the verdict, rather than justifying it afterward.
    claims: tuple[EvidenceClaim, ...] = Field(default=(), max_length=2)
    status: Literal['supported', 'missing', 'conflicting', 'ambiguous']
    citation_ids: tuple[Identifier, ...] = Field(default=(), max_length=6)

    @model_validator(mode='before')
    @classmethod
    def citations_from_claims(cls, data):
        # Live models often quote the evidence in claims but leave this redundant
        # list empty. The critic derives citations and status from answering
        # claims anyway, so do that here instead of rejecting the whole decision.
        if not isinstance(data, dict) or data.get('citation_ids') or not data.get('claims'):
            return data
        answering = [claim for claim in data['claims']
                     if isinstance(claim, dict) and claim.get('answers_requested_fact') is True]
        if answering:
            return {**data, 'citation_ids': list(dict.fromkeys(claim.get('citation_id') for claim in answering))}
        return {**data, 'status': 'missing'} if data.get('status') in ('supported', 'conflicting') else data

    @model_validator(mode='after')
    def supported_has_citations(self):
        if self.status in ('supported', 'conflicting') and not self.citation_ids:
            raise ValueError('Supported or conflicting facts require evidence citations')
        return self


class EvidenceAssessment(Contract):
    """Native model output; overall search decisions are derived in code."""
    facts: tuple[FactAssessment, ...] = Field(min_length=1, max_length=10)
    suggested_queries: tuple[str, ...] = ()
    suggested_sources: tuple[str, ...] = ()
    read_more_doc_ids: tuple[Identifier, ...] = Field(default=(), max_length=2)
    clarification_question: Annotated[str, Field(min_length=1, max_length=500)] | None = None


class CriticDecision(EvidenceAssessment):
    sufficient: bool
    confidence: float = Field(ge=0, le=1)
    reason: Identifier
    missing_facts: tuple[str, ...] = ()
    facts: tuple[FactAssessment, ...] = Field(default=(), max_length=10)


class Usage(Contract):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    api_calls: int = Field(default=0, ge=0)
    estimated_cost_usd: Nonnegative | None = None  # None means unknown, not free.


class ContextSelectionStats(Contract):
    """Counts for one final context selection; no document identities or text.

    Excluded passages contribute no selected text; cropping counts selected
    subranges, so these counts are not a partition when one passage is split.
    Aggregates are atomic native items, not their underlying document count.
    """
    round_number: Annotated[int, Field(strict=True, ge=1)]
    document_limit: Annotated[int, Field(strict=True, ge=1, le=20)] | None = None
    pool_documents: Annotated[int, Field(strict=True, ge=0)]
    pool_passages: Annotated[int, Field(strict=True, ge=0)]
    selected_documents: Annotated[int, Field(strict=True, ge=0)]
    selected_passages: Annotated[int, Field(strict=True, ge=0)]
    selected_native_items: Annotated[int, Field(strict=True, ge=0)]
    selected_chars: Annotated[int, Field(strict=True, ge=0)]
    char_budget: Annotated[int, Field(strict=True, ge=1)]
    excluded_documents: Annotated[int, Field(strict=True, ge=0)]
    excluded_passages: Annotated[int, Field(strict=True, ge=0)]
    cropped_passages: Annotated[int, Field(strict=True, ge=0)]
    exclusion_reasons: dict[Literal["document_limit", "char_budget", "cropped", "retained_document_limit", "retained_char_budget"],
        Annotated[int, Field(strict=True, ge=0)]] = Field(default_factory=dict)
    evidence_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def bounded_selection(self):
        if (self.document_limit is not None and self.selected_documents > self.document_limit
                or self.selected_chars > self.char_budget or self.selected_documents > self.pool_documents):
            raise ValueError("Context selection exceeds its actual pool or limits")
        return self


class TraceStep(Contract):
    round_number: int = Field(ge=1)
    query: Identifier
    tool: Identifier
    source_types: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    critic: CriticDecision | None = None
    elapsed_ms: Nonnegative
    usage: Usage = Field(default_factory=Usage)


class Trace(Contract):
    run_id: Identifier
    steps: tuple[TraceStep, ...] = ()
    total_latency_ms: Nonnegative = 0
    usage: Usage = Field(default_factory=Usage)
    context_selection: tuple[ContextSelectionStats, ...] = Field(default=(), exclude_if=lambda value: not value)
    stop_reason: Literal[
        "sufficient", "round_limit", "no_new_evidence", "budget", "error", "single_pass", "clarification"
    ]


class Answer(Contract):
    status: Literal["answered", "insufficient_evidence", "error"]
    text: Identifier
    citation_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def citations(self):
        if self.status == "answered" and not self.citation_ids:
            raise ValueError("Answered outputs need supporting citations")
        if len(set(self.citation_ids)) != len(self.citation_ids):
            raise ValueError("Duplicate answer citation IDs")
        return self


CONTRACT_VERSION = "2"
RECORD_CONTRACT_VERSION = "3"
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Revision = Annotated[int, Field(strict=True, ge=0)]


class SnapshotRef(Contract):
    snapshot_id: Identifier
    corpus_sha256: Sha256
    catalog_sha256: Sha256
    document_count: Annotated[int, Field(strict=True, ge=0)]


class ScopeBinding(Contract):
    """Internal binding, never accepted as authority from the browser/model."""

    scope_id: Identifier
    user_id: Identifier
    snapshot: SnapshotRef
    policy_revision: Revision
    session_version: Revision


class BoundFilter(Contract):
    field: Identifier
    value: StrictStr | StrictInt | StrictBool


class PassageEvidence(Evidence):
    kind: Literal["passage"] = "passage"
    snapshot_id: Identifier
    revision_id: Identifier


class AggregateEvidence(Contract):
    """A computed result, not a fabricated document or sampled-text quotation.

    Metadata alone does not prove authorization: the access contract requires an
    exact match with a trusted, owner/scope-bound stored artifact. The producing
    adapter must count the full authorized relation and record its lineage.
    """

    kind: Literal["aggregate"] = "aggregate"
    citation_id: Identifier
    artifact_id: Identifier
    scope: ScopeBinding
    template_id: Identifier
    template_version: Identifier
    filters: tuple[BoundFilter, ...] = Field(default=(), max_length=32)
    operation: Literal["count"] = "count"
    count: Annotated[int, Field(strict=True, ge=0)]
    lineage_sha256: Sha256
    coverage: Literal["verified_records", "synthetic_fixture"]
    created_at: AwareDatetime

    @model_validator(mode="after")
    def unique_filters(self):
        names = [item.field for item in self.filters]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate aggregate filter fields")
        return self


class RecordSource(Contract):
    feed_id: Sha256
    repository: Identifier
    git_commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    git_blob: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    path: Identifier
    raw_sha256: Sha256
    parser_version: Identifier

    @model_validator(mode="after")
    def relative_jira_source(self):
        if (not self.path.startswith("generated_data/sources/jira/") or not self.path.endswith(".json")
                or any(part in {"", ".", ".."} for part in self.path.split("/")) or "\0" in self.path):
            raise ValueError("Native record provenance requires its relative Jira Git path")
        return self


class RecordField(Contract):
    field: Literal["native_key", "status", "priority", "project_id"]
    json_pointer: Identifier
    state: Literal["verified", "missing", "invalid"]


class StructuredRecord(Contract):
    """Authorized native fields, not an invented canonical-text passage.

    Jira native keys are not unique in the pinned benchmark. record_id is the
    canonical document UUID. Native fields require authoritative validation;
    their provenance metadata alone confers no access or factual authenticity.
    """
    # Unchecked model_copy updates must be parsed before native identity
    # validators access nested DTO attributes inside a parent union.
    model_config = ConfigDict(revalidate_instances="always")

    kind: Literal["record"] = "record"
    scope: ScopeBinding
    citation_id: Identifier
    record_id: Identifier
    doc_id: Identifier
    revision_id: Sha256
    native_key: Identifier | None = None
    status: Identifier | None = None
    priority: Identifier | None = None
    project_id: Identifier | None = None
    source: RecordSource
    field_provenance: tuple[RecordField, ...]

    @model_validator(mode="after")
    def canonical_record(self):
        if self.record_id != self.doc_id or self.citation_id != "jira-record:" + self.source.feed_id + ":" + self.doc_id:
            raise ValueError("Native record identity differs from its canonical document")
        pointers = {"native_key": "/key", "status": "/status", "priority": "/priority", "project_id": "/project"}
        if len(self.field_provenance) != 4 or {item.field for item in self.field_provenance} != pointers.keys():
            raise ValueError("Native record requires unique complete field provenance")
        for item in self.field_provenance:
            if item.json_pointer != pointers[item.field] or ((getattr(self, item.field) is not None) != (item.state == "verified")):
                raise ValueError("Native field value differs from its declared provenance")
        return self


GroundedEvidence = Annotated[
    PassageEvidence | AggregateEvidence | StructuredRecord, Field(discriminator="kind")
]


class QueryResponse(Contract):
    """Shared response; snapshot-bound evidence requires explicit provenance.

    Model validation checks structure, not session authorization. Adapters must
    run the access boundary before releasing snapshot-bound responses.
    Snapshot-bound passage/count responses default to version 2; native records
    require version 3. Explicit version 3 is preserved even without records.
    """

    contract_version: Literal["2", "3"] | None = Field(default=None, exclude_if=lambda value: value is None)
    snapshot: SnapshotRef | None = Field(default=None, exclude_if=lambda value: value is None)
    answer: Answer
    sources: tuple[GroundedEvidence | Evidence, ...] = ()
    trace: Trace

    @model_validator(mode="after")
    def cited_sources_exist(self):
        # Existing model instances may contain unchecked model_copy updates.
        sources = tuple(type(source).model_validate(source.model_dump(warnings=False))
            if isinstance(source, (PassageEvidence, AggregateEvidence, StructuredRecord)) else source
            for source in self.sources)
        object.__setattr__(self, "sources", sources)
        ids = [item.citation_id for item in self.sources]
        if len(ids) != len(set(ids)) or not set(self.answer.citation_ids) <= set(ids):
            raise ValueError("Citations must resolve to unique supplied sources")
        if self.snapshot is None:
            if self.contract_version is not None or any(
                isinstance(source, (PassageEvidence, AggregateEvidence, StructuredRecord)) for source in self.sources
            ):
                raise ValueError("Snapshot-bound evidence requires a response snapshot")
            return self
        has_records = any(isinstance(source, StructuredRecord) for source in self.sources)
        if has_records and self.contract_version == CONTRACT_VERSION:
            raise ValueError("Native record responses require contract version 3")
        if self.contract_version is None:
            object.__setattr__(self, "contract_version",
                               RECORD_CONTRACT_VERSION if has_records else CONTRACT_VERSION)
        native_scope = None
        for source in self.sources:
            if isinstance(source, PassageEvidence):
                if source.snapshot_id != self.snapshot.snapshot_id:
                    raise ValueError("Passage belongs to another snapshot")
            elif isinstance(source, (AggregateEvidence, StructuredRecord)):
                if source.scope.snapshot != self.snapshot:
                    raise ValueError("Native evidence belongs to another snapshot")
                if native_scope is not None and source.scope != native_scope:
                    raise ValueError("Native evidence belongs to different permission scopes")
                native_scope = source.scope
            else:
                raise ValueError("Snapshot-bound responses require tagged evidence")
        return self


class GenerationRequest(Contract):
    search_limitation: str | None = None
    assessment: CriticDecision | None = None
    question: Identifier
    user: UserContext
    evidence: tuple[GroundedEvidence | Evidence, ...] = ()
    frozen_evidence_sha256: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    # Subject phrases the first-round rewrite extracted from the question (codenames,
    # customers, the system a question is about). Used only by the critic's subject
    # gate; not part of any model payload.
    subject_anchors: tuple[Identifier, ...] = Field(default=(), max_length=8)

    @model_validator(mode="after")
    def authorized(self):
        validate_evidence(self.user, self.evidence)
        return self


class ToolRequest(Contract):
    # Kept for the existing router/reference adapters. Store-backed tools require
    # an explicit RequestContext and never treat this compatibility field as authority.
    user: UserContext = UserContext()
    source_type: Identifier
    operation: Literal["lookup", "filter", "count"]
    filters: dict[str, StrictStr | StrictInt | StrictBool] = Field(default_factory=dict)
    limit: int = Field(default=10, strict=True, ge=1, le=100)


class ToolResult(Contract):
    evidence: tuple[PassageEvidence | AggregateEvidence | Evidence, ...] = ()
    count: int | None = Field(default=None, ge=0)
    records: tuple[StructuredRecord, ...] = ()
    coverage: Literal["verified_records", "synthetic_fixture", "unknown"] = "unknown"
    limitation: str | None = None
    truncated: bool = False
    ambiguous: bool = False

    @model_validator(mode="after")
    def native_result(self):
        aggregates = [item for item in self.evidence if isinstance(item, AggregateEvidence)]
        scopes = [item.scope for item in aggregates] + [item.scope for item in self.records]
        if scopes and (self.coverage == "unknown" or any(scope != scopes[0] for scope in scopes)):
            raise ValueError("Native tool results require one declared scope and coverage")
        if aggregates and (len(aggregates) != 1 or self.count != aggregates[0].count or self.coverage != aggregates[0].coverage):
            raise ValueError("Native count must match its authoritative aggregate evidence")
        return self


class Retriever(Protocol):
    def search(self, request: SearchRequest) -> tuple[Evidence, ...]: ...


class StructuredTool(Protocol):
    def execute(self, request: ToolRequest) -> ToolResult: ...


class Generator(Protocol):
    def generate(self, request: GenerationRequest) -> tuple[Answer, Usage]: ...


class SearchCritic(Protocol):
    def assess(self, request: GenerationRequest) -> tuple[CriticDecision, Usage]: ...
