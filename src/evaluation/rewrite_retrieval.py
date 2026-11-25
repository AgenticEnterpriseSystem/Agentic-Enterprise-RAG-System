"""Does pre-retrieval query rewriting put more reference documents in front of the agent?

Retrieval only: no critic, no answer. Each question is searched with the app's
per-query result count under three arms, and the arms' result lists are fused by
reciprocal rank fusion into one ranking:

  original   the question alone (what the app does today in round 1)
  regex      the question plus one model-free anchors query (codenames, keys, versions)
  rewrite    the question, the model's 2-3 variants and its anchors (one paid call per question)

Rewrites are generated once with --live and cached to a private JSON file so the
retrieval arms can be rerun for free. Reported aggregates contain counts only.
"""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

from src.config import ROOT
from src.contracts import SearchRequest, UserContext
from src.evaluation.run_retrieval import load_questions
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.query_rewrite import QueryRewrite, QueryRewriter, expand_queries, regex_anchors

ARMS = ("original", "regex", "rewrite")
KS = (5, 8, 10)


def arm_queries(arm: str, question: str, rewrite: QueryRewrite | None) -> tuple[str, ...]:
    if arm == "original":
        return (question,)
    if arm == "regex":
        return expand_queries(question, anchors=regex_anchors(question))
    if arm == "rewrite":
        return expand_queries(question, rewrite) if rewrite is not None else (question,)
    raise ValueError(f"Unknown arm {arm}")


def fused_ranking(retriever, user, queries, *, top_k: int, source_types=()):
    rankings = [retriever.search(SearchRequest(query=q, user=user, top_k=top_k, source_types=tuple(source_types)))
                for q in queries]
    pool = {e.chunk.doc_id for ranking in rankings for e in ranking}
    fused = reciprocal_rank_fusion(rankings) if len(rankings) > 1 else tuple(rankings[0])
    docs = list(dict.fromkeys(e.chunk.doc_id for e in fused))
    return docs, pool


def score(expected: set, docs: list, pool: set) -> dict:
    row = {"references": len(expected), "pool_docs": len(pool), "pool_any": bool(expected & pool)}
    for k in KS:
        hit = expected & set(docs[:k])
        row[f"any@{k}"] = bool(hit)
        row[f"all@{k}"] = len(hit) == len(expected)
        row[f"recall@{k}"] = len(hit) / len(expected)
    return row


def summarize(rows: dict) -> dict:
    """Per-arm counts, by question type, plus paired wins/losses against the original arm."""
    out = {}
    by_type = defaultdict(list)
    for qid, arms in rows.items():
        by_type[arms["question_type"]].append(qid)
    for arm in ARMS:
        scored = [arms[arm] for arms in rows.values() if arm in arms]
        n = len(scored)
        summary = {"questions": n}
        for k in KS:
            summary[f"any@{k}"] = sum(r[f"any@{k}"] for r in scored)
            summary[f"all@{k}"] = sum(r[f"all@{k}"] for r in scored)
            summary[f"recall@{k}"] = round(sum(r[f"recall@{k}"] for r in scored) / n, 4) if n else None
        summary["pool_any"] = sum(r["pool_any"] for r in scored)
        summary["mean_pool_docs"] = round(sum(r["pool_docs"] for r in scored) / n, 1) if n else None
        if arm != "original":
            wins = losses = 0
            for arms in rows.values():
                if arm not in arms:
                    continue
                delta = arms[arm]["recall@5"] - arms["original"]["recall@5"]
                wins += delta > 0
                losses += delta < 0
            summary["paired_recall@5"] = {"improved": wins, "worsened": losses, "unchanged": n - wins - losses}
        summary["by_type_any@5"] = {t: sum(rows[q][arm]["any@5"] for q in qids if arm in rows[q])
                                    for t, qids in sorted(by_type.items())}
        out[arm] = summary
    out["by_type_counts"] = {t: len(q) for t, q in sorted(by_type.items())}
    return out


def generate_rewrites(rewriter: QueryRewriter, questions, cache_path: Path, *, budget_usd: float) -> dict:
    """Rewrite each question once; stop at the cap; keep usage per question."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    spent = sum(v.get("cost_usd") or 0 for v in cache.values())
    for q in questions:
        qid = q["question_id"]
        if qid in cache:
            continue
        if spent >= budget_usd:
            print(f"rewrite budget reached after {len(cache)} questions", flush=True)
            break
        rewrite, usage = rewriter.rewrite(q["question"])
        cache[qid] = {"anchors": list(rewrite.anchors), "variants": list(rewrite.variants),
                      "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                      "cost_usd": usage.estimated_cost_usd}
        spent += usage.estimated_cost_usd or 0
        cache_path.write_text(json.dumps(cache, indent=1))
    return cache


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--questions", type=Path, default=ROOT / ".cache/corpus/questions.jsonl")
    p.add_argument("--splits", type=Path, default=ROOT / "evaluation/splits.json")
    p.add_argument("--split", choices=["development"], default="development",
                   help="Development only; calibration and final splits are not for tuning")
    p.add_argument("--rewrites", type=Path, required=True,
                   help="Private JSON cache of model rewrites (created with --live, reused without)")
    p.add_argument("--live", action="store_true", help="Allow paid rewrite calls for uncached questions")
    p.add_argument("--model")
    p.add_argument("--budget-usd", type=float, default=0)
    p.add_argument("--input-price", type=float, default=0)
    p.add_argument("--output-price", type=float, default=0)
    p.add_argument("--top-k", type=int, default=5, help="Results per query, as the app uses")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--limit", type=int, help="First N development questions only")
    p.add_argument("--output", type=Path, required=True, help="Aggregate JSON; must not exist")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output already exists; choose a new path")
    questions = load_questions(args.questions, args.splits, args.split)
    questions = [q for q in questions if q["expected_doc_ids"]]
    if args.limit:
        questions = questions[:args.limit]
    rewrites = json.loads(args.rewrites.read_text()) if args.rewrites.exists() else {}
    rewrite_cost = None
    if args.live:
        if not args.model or min(args.budget_usd, args.input_price, args.output_price) <= 0:
            p.error("--live requires --model, a positive budget and both token prices")
        from src.generation.generator import AnthropicConfig, AnthropicProvider
        config = AnthropicConfig(model=args.model, allow_paid=True, budget_usd=args.budget_usd,
                                 input_usd_per_million=args.input_price, output_usd_per_million=args.output_price,
                                 max_output_tokens=400, timeout_seconds=60)
        rewrites = generate_rewrites(QueryRewriter(AnthropicProvider(config)), questions, args.rewrites,
                                     budget_usd=args.budget_usd)
        rewrite_cost = round(sum(v.get("cost_usd") or 0 for v in rewrites.values()), 4)
    missing = [q["question_id"] for q in questions if q["question_id"] not in rewrites]
    if "rewrite" in args.arms and missing:
        p.error(f"{len(missing)} questions have no cached rewrite; run with --live or drop the rewrite arm")

    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # Same artifact layout as scripts/run_web.py: ARTIFACTS_DIR or the quick-start folder.
    artifacts = Path(os.environ.get("ARTIFACTS_DIR") or ROOT / ".cache/hybrid-artifacts")
    for key, relative in (("RAG_CORPUS", "documents.parquet"), ("RAG_BM25_INDEX", "indexes/bm25"),
                          ("RAG_DENSE_INDEX", "indexes/dense-bge-base")):
        if not os.environ.get(key) and (artifacts / relative).exists():
            os.environ[key] = str(artifacts / relative)
    os.environ.setdefault("RAG_RETRIEVAL", "hybrid")
    from src.api.runtime import WebSettings, load_retriever
    settings = WebSettings.from_env()
    started = time.perf_counter()
    retriever = load_retriever(settings)
    user = UserContext(user_id="rewrite-eval", allowed_doc_ids=frozenset(retriever.doc_ids))
    print(f"indexes loaded in {time.perf_counter() - started:.0f}s; {len(questions)} questions; arms {args.arms}", flush=True)
    rows, seconds = {}, Counter()
    for i, q in enumerate(questions, 1):
        expected = set(q["expected_doc_ids"])
        cached = rewrites.get(q["question_id"])
        rewrite = QueryRewrite(anchors=tuple(cached["anchors"]), variants=tuple(cached["variants"])) if cached else None
        rows[q["question_id"]] = {"question_type": q["question_type"]}
        for arm in args.arms:
            began = time.perf_counter()
            docs, pool = fused_ranking(retriever, user, arm_queries(arm, q["question"], rewrite), top_k=args.top_k)
            seconds[arm] += time.perf_counter() - began
            rows[q["question_id"]][arm] = score(expected, docs, pool)
        if i % 25 == 0:
            print(f"  {i}/{len(questions)}", flush=True)
    result = {"split": args.split, "questions": len(questions), "top_k_per_query": args.top_k,
              "rewrite_cost_usd": rewrite_cost, "rewrite_cached": len(rewrites),
              "seconds_per_question": {arm: round(seconds[arm] / len(questions), 2) for arm in args.arms},
              "retrieval": settings.retrieval, "arms": summarize(rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["arms"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
