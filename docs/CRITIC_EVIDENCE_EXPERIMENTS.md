# Critic and evidence experiments (`hira/testing`)

`main` (Jane's release candidate) and `hira/dev` differ mainly in the **critic** and the
**evidence** it reads. This branch is `main` plus switches for each difference, so that every
combination can be run on the same questions with the same code. **Every default keeps
`main`'s behaviour**; nothing here changes the released system until a result is adopted.

## What this branch adds to `main`

| Switch (environment variable) | Default (= `main`) | What it changes |
|---|---|---|
| `RAG_PASSAGE_CHARS` | unset (3,000-character BM25+ slice or BGE passage) | Each returned search result is re-cut from the whole document to this many characters around the match (`hira/dev`'s 6,000-character excerpts) |
| `RAG_READ_MORE_CHARS` | 3000 | Characters per read-more expansion (at most 6,000); `0` turns read-more off |
| `RAG_CLARIFICATION` | true | `false`: an ambiguous question keeps searching / ends as insufficient instead of asking the user |
| `RAG_MATCHING_SOURCE` | false | `true`: adds a rule to the checklist critic: a passage about a similar but *different* customer, incident, project or design never supports a fact |
| Spending reservation | — | Bug fix from `hira/dev`: each call's worst-case reservation is settled to its actual cost, so long runs no longer hit the spending cap early |
| `RAG_CONTEXT_PASSAGE_CHARS` | unset (3,000; follows `RAG_PASSAGE_CHARS` when that is set) | How much of each excerpt context selection keeps for the critic and the answer step. Added on 2026-12-01: before it, `main` trimmed every excerpt back to 3,000 characters, so `RAG_PASSAGE_CHARS` alone never showed the critic a longer excerpt |
| `RAG_REPAIR_CRITIC_OUTPUT` | **true** (a fix, on in every run) | Bug fix: a critic reply over its format limits (more than 2 claims or 6 citations per fact, an empty field, a "supported" fact without a citation or without claims) is repaired instead of rejected; the repaired rule is logged (`Model decision repaired: ...`). Without it `main` ends those questions as errors |

Settings that `main` already had are used as they are: `RAG_EVIDENCE_DOC_LIMIT` (5/8/10),
`RAG_MODEL_MAX_OUTPUT_TOKENS`, `RAG_MAX_TOKENS`, `RAG_MAX_CONTEXT_CHARS`.

Tools: `scripts/time_agent.py --config <run>` sets every experiment setting for one planned run
(so `.env` or shell values cannot leak in), runs the questions, and grades the answers;
`scripts/grade_answers.py` grades and compares any number of runs.

## Grading

A model judge compares each **answered** question with its gold answer:
**correct** (all central facts, nothing contradicted), **partly** (main point right, a
substantive detail missing or wrong) or **wrong** (contradicts the gold answer, or is about a
different customer/incident/design). Unanswered questions are counted by how they ended:
clarification, insufficient evidence or error. Grades are saved next to each `results.json`.
The judge costs about $0.002–0.005 per answered question.

**Decision rule:** prefer the configuration with the most correct answers whose wrong-answer
rate is no worse than `hira/dev`'s (2 of 25). A confident wrong answer counts as worse than
"insufficient evidence". Runs vary by 2–3 answers per 25 questions, so Phase 1 only screens.

## The runs

All runs use the **25 fresh development questions** (`--count 95 --start 70`) and the same
200-second agent limit (`--max-seconds 200`), so no configuration is cut off by time.

**Phase 1: one change at a time on top of `main`.**

| Run | Configuration | Question it answers |
|---|---|---|
| A | `main` as is | Baseline (re-run under the same limit and grading) |
| B | `hira/dev` as is | Reference: already run; grade its existing `results.json` |
| 1 | A + answer output 2,048 tokens | Were answers cut off? |
| 2 | A + 5 documents | Does 8 vs 5 documents matter for quality or cost? |
| 3 | A + read-more up to 6,000 characters | Does reading more on demand match longer excerpts? |
| 4 | A + 6,000-character excerpts (48,000-character context, 32,000 tokens) | Do longer excerpts help the checklist critic? |
| 5 | Run 4 with read-more off | Can longer excerpts replace read-more? |
| 6 | A + matching-source rule | Fewer wrong answers without losing correct ones? |

Runs 4, 5, 7, 8 and 9 raise the context to 48,000 characters and the token allowance to 32,000:
with 8 documents of 6,000 characters, `main`'s 24,000-character context would crop most of each
excerpt.

**Phase 2: combinations** (adjust after Phase 1).

| Run | Configuration |
|---|---|
| 7 | 6,000-character excerpts + matching-source rule + 2,048 output tokens |
| 8 | Run 7 with 5 documents |
| 9 | Run 7 without clarification |

**Phase 3:** the best 2–3 configurations on 75–100 development questions not used so far
(`--count 195 --start 95`). The final split stays untouched for one last check.

## Commands

From the repository root on `hira/testing`, with live-mode settings in `.env` (on macOS, set
`DYLD_LIBRARY_PATH` first, as for the tests):

```bash
git fetch origin && git checkout hira/testing && git pull
python scripts/time_agent.py --config A --count 95 --start 70 --max-seconds 200 --budget-usd 2
python scripts/time_agent.py --config 1 --count 95 --start 70 --max-seconds 200 --budget-usd 2
# ... configs 2 to 6 the same way

# Grade hira/dev's earlier 25-question run (B) and compare everything:
python scripts/grade_answers.py <hira/dev run>/results.json .cache/agent-timing/*-config-*/results.json --by-question
```

Each run writes `.cache/agent-timing/<time>-config-<run>/results.json` and `grades.json`.

## Results

All runs: Claude Haiku 4.5, a 200-second agent limit (no question took more than 72 s), graded by
the model judge. "Useful" = correct + partly correct.

### Finding: how much evidence the critic actually receives

An offline check (2026-12-01; `SearchAgent` with full-size results, no model calls) showed that
`main` sizes the critic's evidence from the token allowance minus reserved output room, and that
context selection trimmed every excerpt to 3,000 characters whatever `RAG_PASSAGE_CHARS` said:

| Preset | Configured | What the critic receives |
|---|---|---|
| A: `main` | 8 documents, 16,000 tokens | **3 documents, 8,952 characters** |
| 4 | 6,000-character excerpts, 8 documents, 32,000 tokens | 8 documents × 3,000 = 24,000 characters |
| 10 | 6,000-character excerpts, 5 documents, 32,000 tokens | 5 documents × 3,000 = 15,000 characters |
| 12 (new) | real 6,000-character excerpts, 5 documents, 43,000 tokens, fixes | 5 documents × 6,000 = 30,000 characters |

So runs 4, 7, 10 and 11 below did **not** test longer excerpts: they tested **a larger token
allowance, which lets the critic see 5–8 documents instead of 3**. Their results stand for that
change. Run 3 (read-more up to 6,000) matched A exactly because the extra text was trimmed away.
`main`'s setting of 8 documents is never reached under its own 16,000-token allowance; this is
worth raising for the release.

Raising the output limits (critic 4,096, answer 2,048) without raising the allowance would cut A's
evidence to 2 documents (3,832 characters); the fixed presets (A2, 10b, 12) add 5,120 tokens to
keep the evidence unchanged.

### Phase 1: 25 fresh questions (`--count 95 --start 70`), 2026-11-30

Runs before the critic-repair fix. Read "6,000-char excerpts" as "more documents" (see above).

| Run | Answered | Correct | Partly | Useful | Wrong | Clarification | Insufficient | Error | Median time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| A: `main` | 17 | 5 | 4 | 9 | 8 | 7 | 1 | 0 | 31.0 s | $0.32 |
| 6: + matching-source rule | 16 | 6 | 4 | 10 | 6 | 7 | 2 | 0 | 26.1 s | $0.33 |
| 4: 32,000 tokens, 8 documents | 18 | 8 | 5 | 13 | 5 | 5 | 1 | 1 | 29.9 s | $0.57 |
| 7: 4 + rule + 2,048 answer output | 18 | 9 | 3 | 12 | 6 | 4 | 1 | 2 | 28.0 s | $0.54 |

### Phase 1b: 70 untouched questions (`--count 165 --start 95`), 2026-12-01

With the critic-repair fix (it fired 6 times in A, rescuing `qst_0386` and `qst_0408`).

| Run | Answered | Correct | Partly | Useful | Wrong | Clarification | Insufficient | Error | Median time | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| A: `main` | 49 | 23 | 13 | 36 | 13 | 14 | 6 | 1 | 28.8 s | $0.94 |
| 4: 32,000 tokens, 8 documents | 56 | 31 | 12 | 43 | 13 | 11 | 0 | 3 | 29.5 s | $1.73 |

Question by question, 18 improved and 8 got worse; with the 25-question run, 26 improved and 11
got worse (a split this lopsided arises by chance about 2% of the time). Insufficient answers in A
were all token-allowance stops, which the larger allowance removes.

### Phase 1c: the first 50 of those 70 (`--count 145 --start 95`), 2026-12-01

A and 4 are their 70-question runs restricted to these 50 (`grade_answers.py --common`).

| Run | Answered | Correct | Partly | Useful | Wrong | Clarification | Insufficient | Error | Cited a reference | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| A: `main` | 35 | 17 | 9 | 26 | 9 | 10 | 4 | 1 | 24 | $0.68 |
| 4: 32,000 tokens, 8 documents | 37 | 22 | 5 | 27 | 10 | 10 | 0 | 3 | 29 | $1.21 |
| **10: 32,000 tokens, 5 documents** | **40** | 20 | 12 | **32** | **8** | 8 | 0 | 2 | 28 | **$0.97** |
| 3: read-more up to 6,000 | 35 | 17 | 9 | 26 | 9 | 10 | 4 | 1 | 24 | $0.68 |
| 11: 4 + matching-source rule | 37 | 19 | 9 | 28 | 9 | 12 | 0 | 1 | 29 | $1.22 |
| **12: real 6,000-character excerpts, 5 documents + fixes** | **44** | **27** | 8 | **35** | 9 | 6 | 0 | **0** | **32** | $1.28 |

- 5 documents lost nothing measurable against 8 and cost 20% less.
- Read-more ran on about a quarter of questions in every run (no run ever made a second search);
  a larger read-more changed nothing (identical answers to A).
- The matching-source rule showed no gain in three separate tests (runs 6/7, 11); dropped.
- Run 12 (the first run in which the critic really saw 6,000-character excerpts) gave the most
  correct (27 vs 20 for run 10 and 17 for A) and useful answers, with wrong answers equal to A's,
  no errors, and the most answers citing a reference document. It costs 2.6 cents per question
  (run 10: 1.9, A: 1.35). With the larger allowance two questions made follow-up searches for the
  first time; `qst_0305` took 146 s, over the app's 120-second limit.

Remaining errors: the critic's reply cut off at 2,048 tokens (`qst_0445` in every configuration,
`qst_0212`), an answer cut off at 1,024 tokens (`qst_0445` in run 10), a critic fact without
claims (`qst_0305`). These are what the reliability fixes address.

### Phase 2: confirmation on 50 unseen questions (`--count 215 --start 165`), 2026-12-01

Both runs with the reliability fixes, so they differ only in the evidence the critic sees:
A2 3 documents × 3,000 characters (about 9,000), run 12 5 documents × 6,000 (30,000).

| Run | Answered | Correct | Partly | Useful | Wrong | Clarification | Insufficient | Error | Median / longest | Cost per question |
|---|---|---|---|---|---|---|---|---|---|---|
| A2: `main` + fixes | 34 | 14 | 12 | 26 | 8 | 13 | 3 | 0 | 30.5 s / 45 s | 1.4 cents |
| **12: 6,000-character excerpts, 5 documents + fixes** | **40** | **21** | 13 | **34** | **6** | 9 | 1 | 0 | 30.8 s / 77 s | 2.5 cents |

- Question by question, 14 improved and 3 got worse (a split this lopsided arises by chance about
  1% of the time). Improvements include answers A2 left unanswered or got wrong (`qst_0022`,
  `qst_0387`, `qst_0395`, `qst_0410`, `qst_0452`); worse: `qst_0208`, `qst_0115`, `qst_0251`.
- Five questions are wrong in both runs (`qst_0150`, `qst_0179`, `qst_0182`, `qst_0204`,
  `qst_0250`): mostly a lookalike document or a wrong value, which more evidence does not fix.
- Both declined all 4 info-not-found questions. Neither run had an error; the format repair fired
  5 times in A2 (`supported_without_citation`), each of which would have been an error in `main`.
- Run 12 made follow-up searches on 4 questions (2–3 searches, up to 77 s); none exceeded 120 s.

**Conclusion:** the improvement held on unseen questions. Recommended for the final system:
the reliability fixes, plus 6,000-character excerpts shown in full to the critic, 5 documents,
a 43,000-token allowance and a 48,000-character context (preset 12). The final split (100
questions) stays untouched for one last measurement of the chosen system.

### Evidence metrics: 282 development questions (`scripts/context_metrics.py`), 2026-12-02

Offline, no model calls. Search is the same in both settings and reproduced the recorded scores:
Recall@1 0.426, Recall@3 0.579, Recall@5 0.641, Recall@8 0.715, Recall@10 0.722, nDCG@10 0.604,
MRR@10 0.597, hit@5 0.706. What differs is the round-1 evidence the critic receives:

| Setting | Documents | Characters | Context recall | Reference shown | Answer facts visible | All facts visible |
|---|---|---|---|---|---|---|
| `main` (3 documents × 3,000) | 3.3 | 8,954 | 0.587 | 65.6% | 70.3% | 46.1% |
| **Final (5 documents × 6,000)** | 5.0 | 25,281 | **0.641** | **70.6%** | **82.0%** | **63.6%** |

269 questions have answer facts in their reference documents. The final settings reach the full
Recall@5 of search (context recall 0.641), and the questions where the critic can see every fact
of the gold answer rise from 46% to 64%. By type, context recall rises most for basic (0.648 →
0.733), project-related (0.472 → 0.553) and semantic questions (0.267 → 0.320); the other types are
unchanged. The remaining limit is search: in about 29% of questions no reference document is in
the top 5, mostly reworded (semantic) questions.

## Adopted as the default (2026-12-02)

Configuration 12 is now the default on this branch, for the web app, Docker (`compose.yaml`) and
`.env.example`: `RAG_PASSAGE_CHARS=6000`, `RAG_EVIDENCE_DOC_LIMIT=5`, `RAG_MAX_TOKENS=43000`,
`RAG_MAX_CONTEXT_CHARS=48000`, `RAG_MODEL_MAX_OUTPUT_TOKENS=2048`, `RAG_CRITIC_MAX_OUTPUT_TOKENS=4096`,
with the critic-reply repair on. The database-backed search path used by Docker (`store.py`) now
applies the same excerpt size. `RAG_PASSAGE_CHARS=off` restores main's excerpts; the `A` preset of
`scripts/time_agent.py` sets it, so it still reproduces main. An existing `.env` copied from the
old example keeps the old values until they are removed or updated.

### Calibration check: configuration 12 on 100 calibration questions, 2026-12-02

One run of the chosen settings (now the defaults); calibration had been used only for two search
checks before. No `main` run on these questions.

| Answered | Correct | Partly | Useful | Wrong | Clarification | Insufficient | Error | Median / longest | Cost per question |
|---|---|---|---|---|---|---|---|---|---|
| 82 | 51 | 17 | 68 | 14 | 16 | 2 | 0 | 31 s / 108 s | 2.4 cents |

Recall over the 94 questions with reference documents (share of each question's references):
first search recall@5 0.656 (the recorded calibration Recall@5 is 0.658), found in any search 0.666,
shown to the critic 0.666, cited in the answer 0.611; at least one reference shown on 74.5%.

- Useful answers (68%) match run 12 on the 50 unseen development questions (68%).
- Every reference document found reached the critic (shown = found). Follow-up searches rescued
  `qst_0007`: no reference in the first search, found by the third, answered correctly.
- Nine of the 14 wrong answers were given with no reference document shown: the critic accepted a
  similar document. Two more cited another document although the reference was shown. Wrong
  answers come mainly from search misses that the critic does not recognise as misses.
- Three of the four info-not-found questions were declined; `qst_0485` was answered (wrong).
- No errors, no question over 120 s; the critic repair fired 3 times.

### Final comparison: standard RAG, hybrid single pass and the final system, 2026-12-03

The same 100 calibration questions, graded against the reference answers by the same judge. This is
the results table in the main README.

| System | Correct | Partly | Useful | Correctly declined | Missed | Wrong | Errors | Median time | Cost per question |
|---|---|---|---|---|---|---|---|---|---|
| Standard RAG (BM25+, one pass) | 40 | 14 | 54 | 4 | 30 | 12 | 1 | 5.9 s | 0.7 cents |
| Hybrid search, one pass | 46 | 14 | 60 | 4 | 23 | 13 | 0 | 21.9 s | 1.0 cents |
| **Final system (configuration 12)** | **51** | **17** | **68** | 3 | **15** | 14 | **0** | 31.2 s | 2.4 cents |

Missed: an answerable question left without an answer (declined, clarification or budget stop);
standard RAG's one error is counted there. Correctly declined: four questions have no answer in any
document. Better search and evidence add 6 correct answers; the critic and second round add 5 more.
Of the agent's 9 correct answers that the hybrid single pass missed, 8 already had the reference
document in the first search's evidence.

### Reproduce the final results table

Run from the repository root with live-mode settings in `.env` (`RAG_ALLOW_PAID=true`, `RAG_MODEL`,
`ANTHROPIC_API_KEY`) and the indexes from the [Quickstart](QUICKSTART.md). Each run grades its own
answers afterwards (about $0.10 per 100 answers) and writes `results.json` and `grades.json` to a new
folder under `.cache/agent-timing/`.

```sh
python scripts/time_agent.py --config BM25 --split calibration --count 100 --budget-usd 2
python scripts/time_agent.py --config 12 --modes baseline --split calibration --count 100 --budget-usd 2
python scripts/time_agent.py --config 12 --split calibration --count 100 --max-seconds 200 --budget-usd 5
python scripts/grade_answers.py .cache/agent-timing/*calibration/results.json --by-question
```

The rows above, in order: standard RAG, hybrid single pass, final system. The last command compares
the saved runs question by question; it reuses saved grades, so it costs nothing. Expect small
differences between reruns, because model replies can vary.

