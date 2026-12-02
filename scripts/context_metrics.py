"""Retrieval and evidence metrics: main's critic context vs the final settings (preset 12).

Search is the same in both (hybrid BM25+ 0.7 / BGE-base 0.3, RRF k=60). What differs is the
evidence the critic receives in round 1:

    baseline (main)  the first 8 results, trimmed to 3,000 characters each and cut to main's
                     8,952-character critic budget: in practice the first 3 documents
    final (12)       the first 5 results, each cut to 6,000 characters around the match

For every scored development question this reports retrieval metrics (Recall@k, nDCG@10, MRR,
hit rate) and evidence metrics: context recall (share of reference documents shown to the
critic), whether any reference document is shown, and how many of the gold answer's specific
facts (numbers, dates, IDs, names; see excerpt_coverage.py) are visible in the shown text.

No model calls: it needs only the indexes, the corpus and the question files. One hybrid search
per question takes about 10-15 s on a laptop CPU, so all 282 questions take about an hour;
--count limits the run. On macOS, set DYLD_LIBRARY_PATH first, as for the other scripts.

    python scripts/context_metrics.py                  # all development questions
    python scripts/context_metrics.py --count 50       # a quick sample
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from excerpt_coverage import key_facts, load_documents, present  # noqa: E402
from run_web import build_environment  # noqa: E402

# (name, results requested, critic character budget, characters kept per excerpt)
SETTINGS = (("baseline: main (3 docs x 3,000)", 8, 8952, None),
            ("final: 12 (5 docs x 6,000)", 5, 30000, 6000))
RANKS = (1, 3, 5, 8, 10)


def unique_docs(items):
    return list(dict.fromkeys(item.chunk.doc_id for item in items))


def retrieval_metrics(ranked_docs, expected):
    row = {f"recall@{k}": len(set(ranked_docs[:k]) & expected) / len(expected) for k in RANKS}
    row["hit@5"] = float(bool(set(ranked_docs[:5]) & expected))
    dcg = sum(1 / math.log2(rank + 2) for rank, doc in enumerate(ranked_docs[:10]) if doc in expected)
    idcg = sum(1 / math.log2(rank + 2) for rank in range(min(len(expected), 10)))
    row["ndcg@10"] = dcg / idcg
    first = next((rank for rank, doc in enumerate(ranked_docs, 1) if doc in expected), None)
    row["mrr@10"] = 1 / first if first and first <= 10 else 0.0
    return row


def critic_context(retriever, question, user, results, count, budget, chars):
    """The round-1 evidence the critic receives under one setting."""
    from src.contracts import GenerationRequest
    from src.generation.generator import select_context
    from src.retrieval.passages import context_passage_size

    items = list(results[:count])
    if chars:
        retriever.config = retriever.config.model_copy(update={"passage_chars": chars})
        items = [retriever.widen(item, question) for item in items]
    request = GenerationRequest(question=question, user=user, evidence=tuple(items))
    with context_passage_size(chars):
        return select_context(request, budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, help="Only the first N scored questions")
    parser.add_argument("--split", default="development", choices=["development", "calibration", "final"])
    parser.add_argument("--output", type=Path, help="Default .cache/context-metrics/<split>.json")
    args = parser.parse_args()
    args.output = args.output or ROOT / f".cache/context-metrics/{args.split}.json"

    os.environ.update(build_environment(ROOT, os.environ, "hybrid"))
    # The plain hybrid retriever (main's excerpts); each setting is applied below.
    os.environ.update({"RAG_PASSAGE_CHARS": "off", "RAG_CONTEXT_PASSAGE_CHARS": "off"})
    os.environ.pop("RAG_RERANKER", None)
    from src.api.runtime import WebSettings, load_retriever
    from src.contracts import SearchRequest, UserContext
    from src.evaluation.run_retrieval import load_questions

    settings = WebSettings.from_env()
    questions = [q for q in load_questions(ROOT / ".cache/corpus/questions.jsonl", ROOT / "evaluation/splits.json",
                                           args.split) if q["expected_doc_ids"]]
    questions = questions[:args.count] if args.count else questions
    print(f"Loading the indexes (a few minutes); {len(questions)} scored {args.split} questions...", flush=True)
    retriever = load_retriever(settings)
    user = UserContext(user_id="metrics", allowed_doc_ids=frozenset(retriever.doc_ids))
    documents = load_documents(Path(settings.corpus), {d for q in questions for d in q["expected_doc_ids"]})

    rows, began = [], time.perf_counter()
    for index, q in enumerate(questions, 1):
        expected = set(q["expected_doc_ids"])
        results = tuple(retriever.search(SearchRequest(query=q["question"], user=user, top_k=10)))
        row = {"question_id": q["question_id"], "question_type": q["question_type"], "references": len(expected),
               **retrieval_metrics(unique_docs(results), expected)}
        facts = key_facts(q.get("gold_answer") or "")
        in_docs = present(facts, "\n".join(documents[d]["text"] for d in expected if d in documents))
        row["facts_in_documents"] = len(in_docs)
        for name, count, budget, chars in SETTINGS:
            shown = critic_context(retriever, q["question"], user, results, count, budget, chars)
            docs = set(unique_docs(shown))
            text = "\n".join(item.chunk.text for item in shown)
            row[name] = {"documents": len(docs), "characters": len(text),
                         "context_recall": len(docs & expected) / len(expected),
                         "reference_shown": bool(docs & expected),
                         "facts_visible": len(present(in_docs, text))}
        rows.append(row)
        elapsed = time.perf_counter() - began
        print(f"{index:>3}/{len(questions)} {q['question_id']} recall@5 {row['recall@5']:.2f}  "
              + "  ".join(f"{name.split(':')[0]} shown {row[name]['context_recall']:.2f}" for name, *_ in SETTINGS)
              + f"  ({elapsed / index:.0f}s per question)", flush=True)

    mean = lambda key: statistics.mean(r[key] for r in rows)
    print(f"\nRetrieval (the same search in both settings), {len(rows)} scored {args.split} questions:")
    print("  " + "  ".join(f"Recall@{k} {mean(f'recall@{k}'):.3f}" for k in RANKS)
          + f"  nDCG@10 {mean('ndcg@10'):.3f}  MRR@10 {mean('mrr@10'):.3f}  hit@5 {mean('hit@5'):.3f}")

    with_facts = [r for r in rows if r["facts_in_documents"]]
    print(f"\nEvidence the critic receives in round 1 ({len(with_facts)} questions have answer facts "
          "in their reference documents):")
    print(f"  {'setting':34} {'documents':>9} {'characters':>10} {'context recall':>14} "
          f"{'reference shown':>15} {'answer facts visible':>20} {'all facts visible':>17}")
    for name, *_ in SETTINGS:
        part = lambda key: statistics.mean(r[name][key] for r in rows)
        facts = statistics.mean(r[name]["facts_visible"] / r["facts_in_documents"] for r in with_facts)
        complete = sum(r[name]["facts_visible"] == r["facts_in_documents"] for r in with_facts) / len(with_facts)
        print(f"  {name:34} {part('documents'):>9.1f} {part('characters'):>10,.0f} {part('context_recall'):>14.3f} "
              f"{part('reference_shown'):>15.1%} {facts:>20.1%} {complete:>17.1%}")
    print("  context recall: share of reference documents in the critic's evidence; reference shown: questions "
          "with at least one; answer facts visible: share of the gold answer's facts (found in the reference "
          "documents) present in the critic's text.")

    by_type = {}
    for r in rows:
        by_type.setdefault(r["question_type"], []).append(r)
    print(f"\n  Context recall by question type:  {'n':>3}  " + "  ".join(n.split(':')[0] for n, *_ in SETTINGS))
    for qtype, group in sorted(by_type.items()):
        print(f"  {qtype:30} {len(group):>3}  " + "  ".join(
            f"{statistics.mean(r[n]['context_recall'] for r in group):>8.3f}" for n, *_ in SETTINGS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"\nPer-question rows: {args.output}")


if __name__ == "__main__":
    main()
