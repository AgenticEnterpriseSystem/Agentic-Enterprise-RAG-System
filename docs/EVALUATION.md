<a id="evaluation-and-results"></a>
# Evaluation

How we measure Redwood, how to run each check, and what the results do and do not show. For open tasks see [Current status](STATUS.md). To run the app first, see [Setup](WEB_APP.md). Terms are in the [glossary](README.md).

**Implemented workflows pass specific functional checks. Better answer quality has not been demonstrated.** A found document, an HTTP 200, a valid citation ID or a high judge score does not prove an answer is correct.

## Rules that protect the results

- **Do not touch the final split.** Never use its labels to tune anything.
- **Keep credentials and private review files out of Git.**
- **Ask before any paid model call.** Help commands and config values do not authorize spending. An old approval does not cover a new batch.
- **Unknown cost is not zero.** Report it as unknown.

## Choose a check

| Question | Use | Calls a model? |
| --- | --- | --- |
| Does the code work? | Python tests | No |
| Can search find the reference documents? | [Retrieval checks](#match-the-web-retriever) | No (dense search runs a local embedding model) |
| What did each search method answer? | [Fixed runs](#matched-fixed-bm25-dense-and-hybrid-runs) | Only if live generation is enabled |
| Are the answers correct and supported? | [Rubric](#answer-rubric), then the [external evaluator](#offline-bridge-to-the-rc2-evaluator) | A model judge is a separate paid step |
| Does the critic stop at the right time? | [Critic calibration](#critic-calibration-capture) | Capturing decisions can; reviewing saved ones does not |

Run commands from the repository root. Paths such as `/private/run` are placeholders. Use a new output directory for each experiment.

<a id="splits-and-scoring"></a>
## Splits and scoring

[The frozen split file](../evaluation/splits.json) uses seed 5980.

| Split | Questions | Purpose |
| --- | ---: | --- |
| Development | 300 | Find problems and improve the system |
| Calibration | 100 | Choose settings before the final test |
| Final | 100 | Test the frozen system only |

- Identical normalized questions, and questions that share reference documents, stay in the same split.
- All splits search the same document collection.
- The 60-question golden development subset is separate from any small pilot sample.
- **Recall@10**: the fraction of reference documents in the top 10 results. Two reference documents with one found is 0.5.
- **nDCG@10**: like Recall@10, but finding a document higher in the list scores better.

For a fair comparison, keep the questions, user access, indexes, generator, prompts and budgets the same. Record every deliberate difference. Report failures, missing labels, question counts, latency, rounds, requests, tokens and cost. Operating-system caches are not cleared, so reverse the run order or repeat runs before making timing claims.

<a id="application-verification"></a>
<a id="current-agent-evidence-flow"></a>
## What is verified

The app checks the user's live permissions before retrieval and again before evidence is used or released. The critic can ask for more search, adjacent text, or clarification. The critic and generator see the same frozen evidence. A clarification keeps no conversation; the user submits a new full question.

The context holds up to **8 unique documents** by default (configurable to 5 or 10). Several passages from one document count once. Budgets can select fewer.

Verified:

- Real authenticated browser flows.
- Generated answers and citations on an earlier build.
- On the final build, a missing-evidence clarification after two critic rounds and `read_more`. It made no answer-generator call.
- One source-supported date disagreed with the dataset reference (April 7 vs April 6).

Not verified:

- A controlled 5-versus-8 document quality comparison.
- A passing remote CI run. CI is configured to run Python tests, build the frontend and run a tiny Docker fixture with real accounts. The fixture does not show full-corpus performance or a fresh install on another computer.

See [Current status](STATUS.md) for limits and remaining work.

<a id="run-checks-and-experiments"></a>
<a id="local-correctness-checks-no-paid-calls"></a>
## Checks with no paid model

1. Install dependencies using [Setup](WEB_APP.md).
2. Run the tests. Database integration tests need the separate test PostgreSQL setup.
3. Read saved results before deciding you need a new run.

```sh
python -m pytest -q
python -m src.evaluation.run_retrieval --help
python -m src.evaluation.run_hybrid --help
python -m src.evaluation.run_fixed --help
python -m src.evaluation.run_evaluator --help
```

On a memory-limited machine, do not load a second copy of the indexes next to the running app. Coordinate expensive local runs with whoever runs the stack.

<a id="match-the-web-retriever"></a>
<a id="full-development-retrieval-scoring"></a>
## Retrieval checks with the app's permission rules

These commands use the same PostgreSQL-backed retrieval as the app. They do not read `.env`. The default Docker database is not exposed to the host, so ask the stack operator to prepare the environment.

You need:

1. The BM25 and dense index bundle, and the offline embedding-model cache.
2. A ready snapshot and canonical document import in PostgreSQL.
3. Runtime-only database settings, never the migration or bootstrap login.
4. The question file, the split file and an existing private evaluator credential.

Credentials:

- A benchmark credential uses the `rag-benchmark-v1` format. Browser login refuses it.
- An existing human session uses `--principal-kind session` and a mode-0600 file containing exactly `{"format":"rag-session-v1","token":"..."}`. Get it from the operator's approved workflow.
- These tools create no account or grant.
- Never put a password, token or database URL in command arguments.

Start with a small development selection:

```sh
python -m src.evaluation.run_retrieval --method bm25 \
  --bm25-index .cache/hybrid-artifacts/indexes/bm25 \
  --snapshot-file /path/ready-snapshot.json \
  --credentials-file /path/private/evaluator-session.json --principal-kind session \
  --questions .cache/corpus/questions.jsonl --splits evaluation/splits.json \
  --split development --limit 3 --output .cache/evaluation/bm25-check-new

python -m src.evaluation.run_hybrid \
  --bm25-index .cache/hybrid-artifacts/indexes/bm25 \
  --dense-index .cache/hybrid-artifacts/indexes/dense-bge-base \
  --snapshot-file /path/ready-snapshot.json \
  --credentials-file /path/private/evaluator-session.json --principal-kind session \
  --questions .cache/corpus/questions.jsonl --splits evaluation/splits.json \
  --split development --limit 3 --output-dir .cache/evaluation/hybrid-check-new
```

Drop `--limit 3` only to run the whole split. Use `--method dense` (with both the BM25 and dense index paths) to score dense rankings only.

Default hybrid settings: BM25 weight 0.7, dense weight 0.3, 50 candidates per retriever, rerank pool 50, RRF k=60, **no reranker**. RRF (reciprocal rank fusion) merges the two rankings. See [the factory](../src/retrieval/factory.py) and [settings](../src/config.py).

| Option | Meaning |
| --- | --- |
| `--candidate-k`, `--rerank-k`, `--rrf-k` | Match the web retrieval settings |
| `--fp16` / `--no-fp16` | Query precision; a mismatch with the index fails |
| `--allowed-doc-ids-file`, `--source-types` | Narrow existing access; cannot grant access |
| `--after`, `--before` | Timezone-aware date filter; unknown dates fail |
| `--read-more-chars 3000` | Also check adjacent text in up to two returned documents |
| `--bm25-weights` | Hybrid only: comma-separated weight sweep |
| `--rerankers bge-reranker-base@EXACT_40_HEX_REVISION` | Enable one pinned offline reranker |

Calibration or final reranking needs a fixed numeric `--rerank-bm25-weight`. Do not pick a new best weight from those labels.

### Reading the output

Each finished run has predictions, metrics and `manifest.json`. The manifest records the backend, snapshot, permissions, filters, model and index settings, file hashes and versions. It never stores the session secret. An interrupted run may have no manifest.

- Scoring uses only reference documents the user can access. No accessible reference means N/A, not a success.
- An unknown reference excludes the question from quality scoring. Errors and counts stay visible.
- Denied reference IDs are not exported.
- A permission change stops the run.
- Latency includes permission resolution. p95 is the nearest-rank percentile.

<a id="retrieval-results"></a>
## Historical full-corpus retrieval results

These searched **511,958 documents** for 300 development questions. Eighteen had no reference labels, so **282 were scored**. They used the earlier unrestricted protocol, not a permission-scoped test.

| Method | Recall@5 | Recall@10 | Recall@20 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25+ | 0.625 | 0.692 | 0.747 | 0.604 |
| BGE-small + FAISS | 0.382 | 0.468 | 0.525 | 0.367 |
| BGE-base, title on every passage | 0.448 | 0.487 | 0.562 | 0.416 |
| Arctic-embed-l-v2.0, title on every passage | 0.493 | 0.554 | 0.627 | 0.468 |
| Hybrid BM25+ / BGE-base | 0.641 | 0.722 | 0.760 | 0.604 |
| Hybrid BM25+ / Arctic | 0.638 | 0.723 | 0.768 | 0.628 |

- BGE-base hybrid beat BM25+ by 0.029 Recall@10 (95% bootstrap interval +0.005 to +0.055; 19 questions better, 7 worse). Equal hybrid weights scored 0.700.
- One calibration check scored 94 labeled questions: BM25+ 0.712, BGE-base hybrid 0.767, Arctic hybrid 0.788 Recall@10. BGE-base's gain was 0.056 (interval +0.013 to +0.106). Do not tune further on this split. The final split stayed untouched.
- Arctic beat BGE-base alone by 0.067 Recall@10. Their hybrids differed by 0.001 Recall@10 (nDCG@10 0.023 higher for Arctic). The app keeps BGE-base; the Arctic index is still available.
- Rerankers lowered hybrid Recall@10 to 0.637 (`bge-reranker-base`) and 0.669 (`bge-reranker-v2-m3`). They saw one 3,000-character section cut to 512 tokens, often without the title. This does not show every reranking approach is worse.

[Saved result directories](../evaluation/README.md) hold predictions, scores, slices, settings and timings. [Full-corpus results](FULL_CORPUS.md) covers screening, intervals and title experiments.

<a id="reproduction-settings"></a>
### Settings behind these numbers

- Dataset revision `d36685e273713975ee20299bbf1ab64165575b3c`. See [Data Card](DATA_CARD.md).
- BM25+: k1=1.5, b=0.75, delta=1, lowercase word tokens, top 20 documents.
- Dense: 500-token passages, 50-token overlap, exact cosine search, document score is its best passage.
- BGE-small: `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; title on first passage, GPU fp16, code `e924855`.
- BGE-base: `BAAI/bge-base-en-v1.5` at `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`; title on every passage, GPU fp16, code `d11eb1b`.
- Arctic: `Snowflake/snowflake-arctic-embed-l-v2.0` at `ac6544c8a46e00af67e330e85a9028c66b8cfd9a`; `query: ` prefix, title on every passage, L4 bf16, code `38489e0`.
- Hybrid used real `HybridRetriever` searches with the defaults above. BM25 ran on CPU. Query encoding ran on Colab GPUs (the web app uses CPU), so timings are not a controlled hardware comparison.
- An earlier estimate fused saved top-20 rankings and scored 0.705 at weights 0.6 to 0.8. The live-search numbers above replace it.

<a id="answer-rubric"></a>
<a id="answer-review-fields-and-scores"></a>
<a id="answer-review-rubric-not-yet-completed"></a>
<a id="answer-review-rubric--not-yet-completed"></a>
## Answer rubric

Score each dimension on its own. A usable answer scores 2 on every applicable dimension.

| Dimension | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Correctness | Central claim wrong | Main answer right, important details wrong or unverifiable | All substantive claims correct |
| Completeness | Main information missing | Some requested details missing | Required facts, constraints and conflicts covered |
| Citation support | Central claims unsupported | Some support missing or ambiguous | Every factual claim supported |
| Abstention/limits | Unsupported answer or unjustified refusal | Important limitation missed | Answers when justified and explains unavailable or conflicting evidence |

- N/A is not zero.
- Citation support is N/A for a bare refusal with no factual claims.
- Completeness is N/A only if it truly cannot be assessed. An unanswerable question is still assessable.
- Correctness and abstention always need a number.
- Track appropriate and unnecessary refusals separately.

The steps for comparing a human with the judge are in [Compare human ratings with the LLM evaluator](ANSWER_REVIEW.md). In short:

1. Two reviewers score the same saved answer and evidence, without seeing machine grades.
2. Compare exact agreement and mean absolute error. Use weighted kappa only if the sample supports it.
3. Record adjudicated decisions separately and keep the original ratings.
4. Compare the judge with the human ratings. The critic is never its own sole evaluator.

The 80% agreement per dimension is a development gate, not proof the judge is reliable. A hand-picked 20-case review is not an unbiased estimate. For error analysis, inspect 20 to 30 failed development cases (or all if fewer). Sort them into retrieval misses, missing passages, generation mistakes and bad refusals.

<a id="answer-evaluation-first-baseline"></a>
## Historical answer baseline: BM25+ and GPT-OSS

On October 17, 20 curated development answers were generated from the top five BM25 documents with GPT-OSS 20B through Ollama. The same model graded them.

| Dimension | Mean score, 0 to 2 | Cases scored 2 |
| --- | ---: | ---: |
| Correctness | 1.30 | 11/20 |
| Completeness | 1.20 | 9/20 |
| Citation support | 1.55 | 15/20 |
| Abstention/limits | 1.70 | 16/20 |

Fifteen answers were given and five marked insufficient evidence. The judge was the generating model, so it may favor its own answers. These scores do not describe the current hybrid/Claude app. See [the reproduction guide](ANSWER_EVALUATION.md) and [saved files](../outputs/alex_evaluation/).

<a id="agent-development-evidence"></a>
## Historical agent experiments

[The October 21 record](../evaluation/agent_development/20261021.json) lists question IDs, models, settings, hashes, usage and outcomes. It used **BM25 and Haiku 4.5**, not the current hybrid setup.

- Ten fixed/adaptive pairs: adaptive found extra reference documents in two cases, but useful passages were lost before generation. Mean latency was 5.13 s fixed vs 14.54 s adaptive. Estimated cost was $0.061950 vs $0.159843. Fixed ran first, so caching affects timing.
- Two-case context regression: both target documents kept. `qst_0384` recovered the two priority compaction settings but missed adjustment amounts. `qst_0342` used an unsupplied citation and was rejected.
- A revised critic matched 8/8 AI-proposed synthetic labels (5/8 before the revision). These are not human labels. The fixtures later grew to 14; the score applies only to the original eight.
- A scope/verbosity prompt experiment was reverted with no gain. [The frozen prompt](../evaluation/agent_development/critic_before_scope.txt) is historical, not the current prompt.

These older runs do not measure the deployed system. Do not merge different snapshots into one before/after result.

<a id="matched-fixed-bm25-dense-and-hybrid-runs"></a>
## Fixed runs: BM25, dense and hybrid answers

`src.evaluation.run_fixed` prepares BM25, dense and hybrid runs through the authenticated app. The 30 saved baseline outcomes (10 per method) are accepted as **baseline-file readiness**. They are not one fully matched experiment or a proven quality win. Of the 30, 25 are eligible for the passage judge, four contain unsupported native evidence and one is a runtime error. See [Current status](STATUS.md).

### Configuration

Save a new private config, for example `.cache/evaluation/fixed/config.json`. Paths resolve relative to it. Replace every path. Start with generation disabled.

```json
{
  "format": "rag-fixed-cli-v1",
  "sources": {
    "questions": "/data/questions.jsonl",
    "splits": "/path/to/checkout/evaluation/splits.json",
    "corpus": "/data/documents.parquet",
    "catalog": "/data/catalog.jsonl",
    "source_repo": "/path/to/checkout"
  },
  "authentication": {
    "snapshot_file": "/data/snapshot.json",
    "credentials_file": "/private/session.json",
    "principal_kind": "session"
  },
  "retrieval": {
    "bm25_index": "/indexes/bm25",
    "dense_index": "/indexes/dense-bge-base",
    "device": "cpu",
    "fp16": null,
    "dense_block_rows": 8192,
    "dense_file_cache_policy": "retain"
  },
  "web": {
    "top_k": 5,
    "max_context_chars": 24000,
    "max_tokens": 16000,
    "max_seconds": 120,
    "max_rounds": 2,
    "question_budget_usd": 0.1,
    "allowed_sources": []
  },
  "generation": {"provider": "disabled"},
  "selection": {"split": "development", "count": 20, "repetition": 1},
  "request_filters": {"source_types": []},
  "comparison": {"experiment_id": "fixed-development-check"},
  "output_root": "new-fixed-run"
}
```

- Only the `web` keys shown are allowed. Identity, model and payment overrides are rejected.
- `retrieval` also accepts `bm25_weight`, `candidate_k`, `rerank_k`, `rrf_k`. `fp16: null` follows the index (the current BGE-base bundle records `true`).
- `authentication` can add `allowed_doc_ids_file`. `request_filters` can add `after`/`before`. `selection` accepts exact `question_ids` instead of `count`.

### Run

```sh
python -m src.evaluation.run_fixed draft \
  --config .cache/evaluation/fixed/config.json --output .cache/evaluation/fixed/draft.json
python -m src.evaluation.run_fixed preflight \
  --config .cache/evaluation/fixed/config.json --output-root .cache/evaluation/fixed/preflight-new
python -m src.evaluation.run_fixed run --config .cache/evaluation/fixed/config.json
```

- `draft` selects question IDs and text. It does not verify permissions.
- `preflight` authenticates, loads one bounded index pair and builds manifests. It makes no provider calls.
- `run` with generation disabled only validates. It is not a quality experiment.
- Coordinate with the stack owner before loading full indexes. The CLI does not stop services.

For an approved live run, `generation` must declare `provider: "anthropic"`, the model, a positive `budget_usd`, `input_price_per_million` and `output_price_per_million`. Optional: `max_output_tokens`, `timeout_seconds`. The API key stays in the environment. Execution also needs `--allow-paid` and a `--max-total-cost-usd` that matches the plan.

Outputs are `plan.json`, manifests and input mappings, per-method run directories, private attempt journals and command receipts. References stay out of generation inputs. `resume` keeps the original manifests, session and settings. It rejects changed inputs and uncertain attempts, and does not replay recorded failures. Final-split selection also needs `allow_final: true` and an accepted freeze.

<a id="reproducible-offline-experiment-records"></a>
## Keep a run reproducible

The [input checker](../src/evaluation/experiment_inputs.py) and [record writer](../src/evaluation/experiment_io.py) verify files from a trusted producer. They do not generate answers or grant access.

A run needs an `ExperimentManifest` and an `InputFiles` mapping for the questions, splits, corpus, catalogue, index manifest, retrieval and comparison settings, permissions, runtime config, generator prompt and source checkout. Add critic/router prompts and the final freeze when required. Paths in the mapping are relative to its file. [The input tests](../tests/test_experiment_inputs.py) have a tiny full example.

```sh
python -m src.evaluation.experiment_io preflight --manifest /private/run/manifest.json --inputs /private/run/inputs.json
python -m src.evaluation.experiment_io validate --run /private/run/fixed --require-complete
python -m src.evaluation.experiment_io pair --fixed /private/run/fixed --adaptive /private/run/adaptive
python -m src.evaluation.experiment_io export-scoring --run /private/run/fixed --references /private/run/references.jsonl --output /private/run/scoring-new
```

Rules:

- Runtime questions hold only IDs and text. References join **after generation**.
- Hashes use exact bytes for the corpus, splits, index manifest and prompts. A changed file on resume is detected.
- Source identity covers Git HEAD, staged and unstaged changes and untracked files. Ignored data needs its own hashes. A checkout check is not a filesystem snapshot.
- New files are written exclusively and never replace earlier outcomes. Uncertain paid attempts are not replayed. Inspect a stale writer lock before removing it.
- Scoring keeps failures and joins references on the full case key `(manifest_id, run_id, question_id, question_sha256, runtime_case_sha256)`.
- Checksums detect corruption, not a malicious file owner, and do not prove current access.
- A final freeze must say `accepted: true`, bind settings per workflow, and name its calibration file and hash. It does not prove human calibration happened. No accepted CAL freeze exists yet.

<a id="offline-bridge-to-the-rc2-evaluator"></a>
## Grade saved answers with the external evaluator

The bridge sends saved answers to Alex's RC2 rubric and citation audit. RC2 is the name of the saved grading-prompt version, not a model. Grading compares the answer with its reference. The citation audit checks support in the cited evidence. The three evaluator modules and two prompt files are pinned at commit `38fb5088cb479eeb89b74175168b60872e047b25` and checked by Git blob hash. **Do not edit the prompt or library copies.** See [the bridge](../src/evaluation/evaluator_bridge.py) and [frozen prompts](evaluation_prompts/).

### 1. Build a judge bundle (no model calls)

```sh
python -m src.evaluation.evaluator_bridge project \
  --run /private/run/fixed \
  --scoring-inputs /private/run/scoring-new/scoring_inputs.jsonl \
  --output /private/run/rc2-new
```

Make one bundle per method, manifest and repetition. `--allow-partial` marks an incomplete run. The bundle holds answers, separate reference questions, a case ledger and fingerprints.

- Passage-only answers (full or partial) with an exact generation input and a reference can be projected.
- Native records or counts, runtime errors, clarifications and missing inputs, references or cases stay unscored. Native returned sources also exclude a case.

### 2. Plan, review and approve a live judge run

```sh
python -m src.evaluation.run_evaluator prepare --help
python -m src.evaluation.run_evaluator run --help
```

`prepare` needs the bundles, an optional exact selection, the judge model and prices, score/audit/case/total cost caps, a new plan path and a new run-output path. It only writes files. Check the selected answers and where the data goes before approving. `run` also needs the plan and approval hashes, a separate approval file, `--allow-paid` and the matching total cap. See [the CLI](../src/evaluation/run_evaluator.py) and [plan examples](../tests/test_run_evaluator_cli.py).

The runner:

- Reserves a whole case, journals each stage before sending it and disables SDK retries.
- Saves bounded raw responses before parsing.
- Stops on the first invalid or missing response, uncertain usage, or provider or budget failure. A valid grade is kept if its usage is incomplete, but no audit or later case is sent.
- Gives grading the references and the citation audit only the cited evidence.

Neither output is a human rating.

### 3. Attach finished results (no new judge call)

```sh
python -m src.evaluation.evaluator_bridge bind-results \
  --bundle /private/run/rc2-new --results /private/run/judge-results.json \
  --evaluator-manifest /private/run/judge-manifest.json --output /private/run/bound-results.json
```

Binding rechecks case identity, hashes, selected IDs, score dimensions and audit schema. Missing results and errors stay visible. A valid schema or matching quote does not prove factual support.

### What has been judged

A separately approved three-case pilot graded the saved BM25, dense and hybrid answers to **one question, `qst_0001`**.

- It completed three grades and three citation audits, kept six raw responses and made 12 SDK requests.
- Reported cost was **$0.048613** (cap $0.30). Invoices were not checked.
- All four machine dimensions scored 2/2 on all three cases. This is not validated perfect quality.
- Flags kept: BM25 has a refusal/uncited-evidence concern. Hybrid has uncertain audit coverage and an ambiguous-target concern. Dense has no human validation.
- Blank human review files exist. Their identities reveal the method, so blinding is not established.
- The other 22 eligible baseline cases are ungraded.

Two earlier attempts failed. One pilot had invalid grades, no audits, $0.032377 reported cost and no raw output kept. Another had provider errors, no grades, $0 reported generation cost and incomplete token counts. The runner then gained native schemas, raw capture and a fix for an empty SDK bearer-token setting.

<a id="critic-calibration-capture"></a>
## Calibrate the critic's stopping decisions

**CAL-01 asks whether the critic's decisions agree with human review.** It is not about matching documents to a reference answer.

[The collector](../src/evaluation/calibration_runs.py) records real authenticated adaptive runs and the exact evidence each critic call saw. [The calibration module](../src/evaluation/critic_calibration.py) picks calibration questions, validates captures, exports blank review packets and analyzes human judgments. These are Python APIs. There is no `python -m` collection command, so do not invent one.

1. Use calibration-only questions. Record question, source and settings identities.
2. Capture real critic inputs and decisions under current permissions.
3. Export the review packet. A ranking, fixed-run answer or synthetic fixture is not a critic judgment.
4. A human reviews the requested facts, their support and the next action.
5. Analyze only completed, attested human rows. A missing label is unavailable, not zero mistakes.
6. Review the freeze proposal. The module leaves it unaccepted; acceptance is a separate decision.

Saved collection:

- Nine outcomes from an original ten-question selection, with four critic episodes.
- `qst_0002` has a separate unresolved $0.05 intent. The other nine used a reviewed continuation of up to $0.45 within the original $0.50 total.
- No final answer was produced. Five cases stopped on budget, two on critic errors and two before critique after truncated Jira results. All stayed in round 1.
- Four decisions predicted eight supported facts. These are **not human labels**.
- Eight known whole-case costs total $0.087626. Known stages total $0.089757 (includes a router stage in an unknown-cost case). The totals overlap, so do not add them. One critic stage and the original interrupted question have unknown cost. Invoices are unverified.
- Four blank human judgments are available. Mistake metrics and an accepted freeze are not.

The private packets are shared separately, not in a fresh checkout. The code has changed since, so those captures keep their original source identity. Newer successful two-round browser flows do not supply these labels. See [Current status](STATUS.md).

### Separate planning errors from critic judgment errors

The deployed critic writes its own fact checklist in each call, and sufficiency means "nothing on that list is unresolved". A requested fact it leaves off the list therefore cannot block approval. `EvidenceCritic.assess(..., requested_facts=...)` accepts a fixed checklist instead: the model must return exactly those labels, and an omitted or renamed label counts as unresolved. Without `requested_facts`, the request and decision are unchanged.

`python -m src.evaluation.critic_coverage` runs the critic on [20 synthetic cases](../tests/fixtures/critic_coverage_cases.json) under two conditions on identical evidence: `own` (deployed behavior) and `given` (annotated checklist). It reports both error directions, **premature approvals** (stopping while a requested fact is missing) and **unnecessary continuations** (searching again or asking for clarification when every fact is present), and attributes each error to a cause: `planning_omission`, `critic_judgment`, `over_asking` or `checklist_noncompliance`. Evidence is fixed and nothing is generated, so retrieval gaps and generator omissions are excluded by construction rather than measured. Labels are AI-proposed, not human, and none of the cases are calibration or final-split questions. Without `--live` it validates the fixtures and prints the planned call count; `--live` needs an explicit model, budget and token prices, refuses to overwrite an earlier output, stops at the first provider failure and saves aggregate counts only.

`--distractors K` adds K passages from other cases to each case's evidence (the same K for both conditions, chosen with `--seed`), so the critic judges a context the size of a real eight-document run instead of one clean passage. The other cases describe the same synthetic company, so the added passages are near misses: other services' retention or payer terms, another document's signer. A premature approval whose citation points at one of them is attributed to `distractor_accepted`. The case passage always comes first, so passage order is not measured. The dry run reports the distractor count; a live run records it in the manifest.

**Result, November 25, 2026, 7 distractors** (same prompt, cases, model and prices as November 20; 38 calls, $0.155; [aggregate file](../evaluation/agent_development/20261125-critic-coverage-distractors7.json)). The run stopped at case 19 of 20, so counts cover 19 cases. The stop was the provider's own spending cap, not an API failure: it reserves the worst-case cost of every call and never settles it to the real cost, so 38 calls reserved the whole $0.50 while real spend was $0.155 (the same defect as red-team finding F1; replaying the "failed" call succeeded).

| | `own` checklist | `given` checklist |
| --- | --- | --- |
| Premature approvals | **3 of 9** (all `distractor_accepted`) | 1 of 8 (`distractor_accepted`) |
| Unnecessary continuations | 0 of 10 | 1 of 9 (critic judgment) |
| Rejected critic output | 0 of 19 | 1 of 19 (`missing_claims`) |

On one clean passage the critic never approved early; with seven near-miss passages it approved 3 of 9 missing-fact cases, each time citing another subject's passage as the requested fact. A fixed checklist cut that to 1 of 8. This is the first fixture evidence for the live observation that wrong answers come from similar documents, and it points at the critic's subject matching rather than at planning alone. Nine missing-fact cases is a small sample; the cause labels are code-derived from citations, not human review.

**Result, November 25, 2026, 7 distractors plus the matching-source rule** (`--matching-source`, the `hira/testing` prompt rule ported verbatim; 38 calls, $0.159; [aggregate file](../evaluation/agent_development/20261125-critic-coverage-distractors7-matching-source.json)). Same reservation-cap stop at case 19.

| | `own` checklist | `given` checklist |
| --- | --- | --- |
| Premature approvals | 4 of 8 (3 `distractor_accepted`, 1 critic judgment) | 2 of 8 (`distractor_accepted`) |
| Unnecessary continuations | 0 of 10 | 1 of 9 |
| Rejected critic output | 1 of 19 (`invalid_schema`) | 1 of 19 (`invalid_schema`) |

The rule did not reduce distractor approvals on these cases and added two schema rejections, so it is not adopted here. The rule stays available behind the flag for Hira's live comparison, where it was written for longer real excerpts.

**Result, November 25, 2026, 7 distractors plus the subject gate** (`--subject-gate`, `RAG_SUBJECT_GATE`: a code check that a supported fact's cited passage names an identifier from the question, otherwise the fact is marked missing and the agent is told to search for that subject; 40 calls, $0.165, all 20 cases completed; [aggregate file](../evaluation/agent_development/20261125-critic-coverage-distractors7-subject-gate.json)): own checklist 2 of 8 premature approvals, given checklist 3 of 9, both `distractor_accepted`; 0 and 1 unnecessary continuations. No better than without the gate (3 of 9 and 1 of 8), and the swing in the `given` arm between two runs of identical settings shows the run-to-run noise on nine cases is about two approvals. The gate's reach is the limit, not its logic: only 4 of the 20 fixture questions and 11 of the 25 live questions name their subject with an identifier the regex can see, and in `wrong_role_signer` the distractor names the same company. The live look-alike cases describe their subject in prose ("the new predictive headroom autoscaler"). The next version of the gate should use the subject phrases the rewrite model already extracts in round one, which costs no extra call.

### Where live answers go wrong, by stage

**November 25, 2026, 25 development questions, adaptive mode, app settings as released** (`hira/testing`'s `time_agent.py --config A`, run on this branch's runtime; Haiku 4.5; agent $0.324, judge $0.020; [aggregate file](../evaluation/agent_development/20261125-live-configA-attribution.json)). Outcomes: 17 answered, 7 clarifications, 1 budget stop; median 15.5 s per question on a laptop CPU. Machine grades: 5 correct, 4 partly, 8 wrong. Each wrong answer was traced to the stage where the reference document was lost:

| Stage | Wrong answers |
| --- | ---: |
| Reference never retrieved by any search | 4 |
| Retrieved, but dropped before the critic saw it | 1 |
| Shown to the critic, which approved another document instead | 3 |

Every answer that cited a reference document was correct or partly correct (7 of 7). A separate no-model check of the same 25 questions found a reference document in the top 5 for only 15, and in the top 10 for 17; search itself took 0.6 s median outside Docker. Of the 7 clarifications, 3 followed searches that never found the reference (a reasonable stop) and 4 had the reference in the critic's context (candidate unnecessary continuations, not yet reviewed). So the first-order problem is retrieval, and the second is the critic approving a look-alike when the right document is missing or beside it. Grades are a model judge's, not human review.

### Pre-retrieval query rewriting

`python -m src.evaluation.rewrite_retrieval` measures, with no critic or answer step, whether rewriting the question before the first search puts more reference documents in reach. Each question is searched with the app's five results per query under three arms and the lists are fused by reciprocal rank fusion: `original` (the question alone, as the app does), `regex` (plus one model-free anchors query), and `rewrite` (plus the model's two or three variants in document wording and its anchors, one Haiku call per question, cached). The agent-side option is `RAG_QUERY_REWRITE=true`, which installs the same rewrite as the first-round router ([the router](../src/agents/routing.py), [the rewriter](../src/retrieval/query_rewrite.py)); later rounds still follow critic feedback. Off by default.

**Result, November 25, 2026, 282 scored development questions** (`claude-haiku-4-5-20251001`, 282 rewrite calls, $0.249; [aggregate file](../evaluation/agent_development/20261125-rewrite-retrieval.json)):

| Arm | Any reference in top 5 | in top 8 | in top 10 | Reference anywhere in the pool | Pool size | Seconds per question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 199 | 199 | 199 | 199 | 5.0 | 0.55 |
| regex anchors | 182 | 192 | 200 | 200 | 8.2 | 0.89 |
| **rewrite** | 196 | 203 | **206** | **216** | 14.3 | 2.02 |

Rewriting puts the reference document in the candidate pool for 17 more questions (76.6% versus 70.6%) and raises Recall@10 from 0.641 to 0.682, but the gain thins out as the fused list is cut: +7 at ten documents, +4 at the agent's eight-document cap, none at five (17 questions improved, 19 worsened on Recall@5). This matches published production experience that fusion recall is "largely neutralized after re-ranking and truncation". It did not help semantic (reworded) questions at the top-5 cut (24 to 22 of 75). Model-free regex anchors hurt everywhere: noisy anchors dilute the fusion. Whether the agent benefits therefore depends on its own evidence selector keeping the extra documents, which is what the live comparison below measures. Rewrite cost is about $0.0009 and 1.5 s per question.

**Live comparison, November 25, 2026, same 25 development questions and settings as the stage attribution above, with `RAG_QUERY_REWRITE=true`** (agent $0.326, judge $0.014; [aggregate file](../evaluation/agent_development/20261125-live-configA-rewrite-attribution.json)). Every question ran four searches in round 1 instead of one.

| | Released (1 search) | With rewrite (4 searches) |
| --- | ---: | ---: |
| Correct / partly / wrong | 5 / 4 / 8 | 5 / 3 / 5 |
| Clarification / insufficient / budget | 7 / 0 / 1 | 9 / 2 / 1 |
| Reference found by some search | 17 | 19 |
| Reference in the critic's context | 15 | 15 |
| Wrong answers that cited a look-alike while the reference was shown | 3 | 0 |
| Wrong answers whose reference was retrieved but dropped before the critic | 1 | 2 |
| Median seconds / cost per question | 15.5 s / $0.013 | 20.7 s / $0.013 |

Wrong answers fell from 8 to 5 and the look-alike approvals disappeared, at the same cost and about five seconds more latency. Correct answers did not rise: the two extra reference documents the fan-out found were dropped by the eight-document selection before the critic saw them, and the agent asked for clarification more often (one previously correct answer, `qst_0328`, became a clarification with the reference in view). On this sample the rewrite trades wrong answers for abstentions rather than for correct ones; the next bottleneck is selection, not search. Single run, 25 questions, judge grades; run-to-run variation is about one or two answers.

**Rewrite plus a ten-document cap** (`RAG_EVIDENCE_DOC_LIMIT=10`, same 25 questions, agent $0.330, judge $0.015; [aggregate file](../evaluation/agent_development/20261125-live-configA-rewrite-10docs-attribution.json)): 5 correct, 4 partly, 5 wrong, 8 clarifications; median 17.3 s. The reference reached the critic in 15 of 25 runs, exactly as with the eight-document cap, and the same two retrieved references (`qst_0064`, `qst_0087`) were still dropped. The document cap is therefore not what cuts them: the 24,000-character context holds about eight 3,000-character passages whatever the cap says. Raising the cap alone is ruled out; the character budget (and the 16,000-token run budget that would have to grow with it) is the next thing to test. In both rewrite runs, every clarification followed a critic decision that offered follow-up queries the agent never ran: with two rounds, the second round goes to reading more of a named document, and the run then stops at the round limit. A third round, or searching and reading in the same round, is the untested fix.

**Bundle: rewrite + 48,000-character context + 32,000-token budget + 3 rounds** (same 25 questions; agent $0.664, judge $0.023; [aggregate file](../evaluation/agent_development/20261125-live-bundle-attribution.json)). The API key ran out of credits after question 18; the last 7 ran separately after a top-up with identical settings, and all 25 were graded together.

| | Released | Rewrite only | Bundle |
| --- | ---: | ---: | ---: |
| Correct / partly / wrong | 5 / 4 / 8 | 5 / 3 / 5 | **8** / 2 / **9** |
| Clarification / insufficient or budget | 7 / 1 | 9 / 3 | 3 / 3 |
| Reference in the critic's context | 15 | 15 | 17 |
| Wrong answers with the reference in view | 3 | 0 | 5 |
| Median seconds / cost per question | 15.5 s / $0.013 | 20.7 s / $0.013 | 20 s / $0.027 |

The larger context did what it was meant to: both previously dropped references reached the critic, two partly-correct answers became fully correct, and clarifications fell to three (two of them questions no search ever found). Correct answers rose from 5 to 8, the first movement on that number today. But the same larger context put more look-alike passages in view, and the critic approved five answers that used a similar document instead of the reference it could see; wrong answers rose from 5 to 9. The third round added nothing: none of the four questions that reached it ended with a newly found reference. Cost per question doubled. So the two levers pull against each other: more evidence in view raises both correct answers and look-alike approvals. The next step is the combination this run points at, the larger context with a subject-match gate on critic approval, tested in the distractor harness before any live run, and rounds back to two.

**Phase 1: rewrite + subject gate (rewrite anchors) + 48,000-character context + 40,000-token budget + 2 rounds** (same 25 questions; agent $0.648, judge $0.020; [aggregate file](../evaluation/agent_development/20261125-live-phase1-attribution.json)): 7 correct, 3 partly, 7 wrong; 3 clarifications, 3 round-limit partial answers, 1 critic error. The gate fired on 16 critic decisions and did not fix the look-alike problem: the four wrong answers with the reference in view (`qst_0211`, `qst_0280`, `qst_0188`, `qst_0087`) all survived, because for prose-subject questions the rewrite extracted no anchors at all, and where it did, the look-alike passage names the same subject (the wrongness is a default versus an enterprise option, a new design versus an older one, which no subject check can see). It also caused one regression: `qst_0003`, correct in every other run, was downgraded because the anchor "Kappa-style elevation scale" did not appear token-for-token in the right passage, which sent the agent on a fruitless second search and ended in a partial answer. **Not adopted.** The remaining look-alike errors are value-level conflicts between two passages that both discuss the requested fact; the critic's own `conflicting` status is the mechanism meant for that, and whether it fires on real passages is the next thing to test in the harness (`real_conflict` is already a case). Across all runs today the configuration with the most correct answers is rewrite + 48k context (8 of 25) and the one with the fewest wrong is rewrite alone (5 of 25); none yet meets both.

**Configuration 12 with and without rewrite, December 2, 2026, 50 unseen development questions** (`time_agent.py --config 12` and `--config 13`, `--count 215 --start 165`, the sample of `hira/testing`'s Phase 2; Haiku 4.5; agent $1.26 and $1.31, judge $0.05 and $0.04; [aggregate file](../evaluation/agent_development/20261202-live-config12-vs-13-50-unseen.json)). Configuration 12 is the merged default: 6,000-character excerpts shown whole to the critic, 5 documents, a 43,000-token allowance and 48,000-character context, 2,048 / 4,096 output tokens, critic-reply repair on. Run 13 adds `RAG_QUERY_REWRITE=true` and nothing else.

| | 12: configuration 12 | 13: 12 + rewrite |
| --- | ---: | ---: |
| Answered | 40 | 37 |
| Correct / partly / wrong | 21 / 13 / 6 | 24 / 8 / 5 |
| Clarification / insufficient / error | 9 / 1 / 0 | 9 / 4 / 0 |
| Reference found by some search (of 45 questions that have one) | 35 | 37 |
| Reference in the critic's context | 35 | 35 |
| Answers citing a reference | 33 | 30 |
| Wrong answers whose reference no search found | 6 of 6 | 5 of 5 |
| Searches per question | 1.1 | 4.2 |
| Median / longest seconds | 18.6 / 47 | 22.7 / 49 |
| Cost per question | 2.5 cents | 2.6 cents |

Run 12 reproduced `hira/testing`'s Phase 2 numbers exactly (40 answered, 21 / 13 / 6, 9 clarifications, 1 insufficient). With rewrite, 4 questions improved (two partly-correct answers became correct, one clarification became a correct answer, one wrong answer became "insufficient evidence") and 3 got worse (one partly-correct answer became a clarification; two ended on the token allowance after the critic, shown a different five documents, judged the first round insufficient). Five questions are wrong in both runs, and in both runs every wrong answer is one whose reference document no search found, so the critic accepted a look-alike. Rewrite found a reference for two more questions, but neither reached the critic: the five-document selection dropped them, the "fusion neutralized by truncation" pattern again. The critic-reply repair fired once and twice, each time to shorten a clarification question. The improvements and losses are within the run-to-run noise of 2 to 3 answers per 25 questions.

**Not adopted as a default.** Rewrite stays behind `RAG_QUERY_REWRITE`. Two settings work against it on configuration 12: the 43,000-token allowance is sized for one search round and runs out when rewrite's fuller first round leads to a second, and the five-document cap discards what the extra searches find. A fairer test would raise the allowance for the rewrite arm and compare at 8 documents; the retrieval harness above suggests the gain would still be a few questions in 50.

**Result, November 19, 2026** (`claude-haiku-4-5-20251001`, 40 calls, $0.119; [aggregate file](../evaluation/agent_development/20261119-critic-coverage.json)):

| | `own` checklist | `given` checklist |
| --- | --- | --- |
| Premature approvals | 0 of 9 | 0 of 8 |
| Unnecessary continuations | 1 of 8 (critic judgment) | 1 of 9 (critic judgment) |
| Rejected critic output (`invalid_schema`) | 3 of 20 | 3 of 20 |

On fixed evidence the critic did not approve too early, and supplying the requested facts changed nothing, so these cases do not support "the critic skips requested details". The larger problem was rejected output: a follow-up diagnostic ($0.054, rule names only) traced the failures to facts marked supported with quoting claims but an empty `citation_ids` list. In the agent, a rejected critic reply ends the question with an error. `FactAssessment` now derives `citation_ids` (or `missing`) from answering claims before validation, the same rule the critic already applied afterwards. A rerun with the fix ([aggregate file](../evaluation/agent_development/20261120-critic-coverage-after-fix.json), $0.119) completed all 40 decisions: 0 rejected, 0 of 18 premature approvals, 2 of 22 unnecessary continuations. The critic runs at temperature 0 and token counts matched the first run, so this confirms the fix on the same replies, not on new ones. Small synthetic sample, AI-proposed labels; it says nothing about retrieval, passage selection or generation.

<a id="paid-answer-comparison"></a>
<a id="artifact-readiness-no-generated-answers"></a>
<a id="evidencecontext-inspection-on-a-deterministic-20-question-sample"></a>
<a id="save-real-first-search-evidence-and-references-without-model-calls"></a>
## Older pilot tools (optional)

`src.agents.pilot` is a development profile, not the authenticated evaluator. It defaults to hybrid and does not load `.env`. `--prepare` saves first-search evidence and separate references without answer-model calls:

```sh
python -m src.agents.pilot --prepare \
  --corpus .cache/hybrid-artifacts/documents.parquet \
  --index .cache/hybrid-artifacts/indexes/bm25 \
  --dense-index .cache/hybrid-artifacts/indexes/dense-bge-base \
  --question-ids qst_0001 qst_0316 qst_0412 qst_0342 qst_0384 qst_0482 \
  --output .cache/agent-pilot/review-new
python -m src.evaluation.compare_fixes --label new-offline-check
```

The six questions cover defaults, escrow, conflicting reports, scope, completeness and missing production facts. The synthetic critic cases are in [the fixture file](../tests/fixtures/critic_development_cases.json). They are not human evaluation.

`pilot --live --workflow compare` runs fixed then adaptive on the `--question-ids` sample under a shared pilot cap, independent of the web cap. It stops on errors or budget limits. `--critic-prompt` tests a saved prompt. `--interactive` is retrieval-only unless `--live` is set. Use `--help` for the required model, price, path and budget arguments.
