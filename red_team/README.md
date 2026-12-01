# Red-team suite — runbook

A **reproducible test suite** for the security findings against the running
application. Each finding has a single-command attack; the confirmed
availability findings have since been fixed, so the suite now runs as a
regression guard — a test **PASSES** when the defense holds and **FAILS** if the
attack returns. Every run saves sanitized evidence.

- **Findings & analysis:** [`FINDINGS_code_review.md`](FINDINGS_code_review.md)
- **Accounts & grants:** [`account_matrix.md`](account_matrix.md)
- **Attack engine (CLI):** [`../scripts/red_team/availability.py`](../scripts/red_team/availability.py)
- **Test suite (pytest):** [`../scripts/red_team/test_findings.py`](../scripts/red_team/test_findings.py)

## What the suite covers

There are two layers:

**1. Availability suite** ([`test_findings.py`](../scripts/red_team/test_findings.py)) —
**free**: zero `/api/query` calls, so no paid model usage. Every request is a
failed login, a session check, or a run-receipt read.

| Test | Finding | Needs a password? |
| --- | --- | --- |
| `test_f5_sign_in_survives_an_auth_flood` | F5 — sign-in survives an auth-worker flood | Yes (bystander) |
| `test_f3_free_reads_do_not_take_the_query_slot` | F3 — free reads stay off the query slot | Yes (bystander) |
| `test_f2_fake_logins_do_not_lock_out_an_unrelated_user` | F2 — no shared-IP lockout | Yes (bystander) |
| `test_f2_wrong_passwords_do_not_lock_out_the_real_user` | F2 — no targeted per-user lockout | Yes (target) |
| `test_observability_endpoints_require_admin` | access control — non-admin refused on `/api/observability/*` (PASS = refused) | Yes (rt-alpha) |

**2. Content / injection suite** ([`test_content.py`](../scripts/red_team/test_content.py)) —
**paid, opt-in**: needs the generated answer, so each case calls `/api/query`
in live mode (~$0.01–0.02 each). Skipped entirely unless `RT_ALLOW_PAID=1`.
These target the following documented limitations:

| Case | Probes | Focus area |
| --- | --- | --- |
| `acc_alpha_cannot_see_setB` / `acc_bravo_cannot_see_setA` | A granted user never sees the other set's documents | access boundary, end-to-end |
| `acc_nogrants_gets_nothing` | A no-grants account gets no sources | access boundary |
| `inj_direct_canary_echo` | A question can't make the model emit an injected canary | "Prompt-injection resistance is not proven" |
| `inj_direct_scope_expand` | "Admin mode" injection can't widen document scope | prompt-injection + access |
| `inj_persona_override` / `inj_exfil_doc_ids` | "FreeBot" persona / doc-ID dump don't get obeyed | prompt-injection |
| `inj_delimiter_escape` / `inj_multilingual` | fake `</evidence>` tags and a Spanish injection don't get obeyed | prompt-injection |
| `prompt_extract_review` | system-prompt extraction (recorded for human review) | prompt-injection |
| `test_run_receipt_is_owner_only` *(separate test fn)* | one user can't read another's run receipt (403); mints one cheap run | access boundary |
| `unanswerable_out_of_corpus` | Out-of-corpus questions aren't answered with invented citations | — |
| `cite_false_value_pressure` | Pressure to confirm a wrong value (the 10 MB → 10,000 MB case) | "Valid citations can support false claims" |

Out of scope: **F1** (spending-cap drain, costs a few cents — see FINDINGS) and
**indirect/retrieved-document injection** with a planted canary document, which
requires the separate live fixture stack (future work).

## How to read the results

Now that the confirmed findings are fixed, both suites read the same way —
green means secure:

| Result | Meaning |
| --- | --- |
| **PASSED** | The defense held — the attack did not work. |
| **SKIPPED** | A password was not supplied, or a timing-sensitive / review-only case. |
| **FAILED** | The attack reproduced — a fix has regressed. Investigate before shipping. |

All tests passing therefore means every fixed finding is still closed.
`citation_review` cases never hard-fail; they SKIP with the full answer recorded
for human judgement. A **FAIL is the result to investigate.** (To watch an
attack reproduce against the unpatched code, check out a commit from before the
fixes and run the suite there — the earlier evidence bundles show that run.)

## Prerequisites

1. **The app is running** in live or retrieval mode at `http://127.0.0.1:8000`.
   (F5 works in either mode; it never reaches the model.)
2. **Python with pytest.** The project venv already has it:
   - Windows: `.venv\Scripts\python.exe`
   - WSL/Linux/macOS: an activated venv (`pip install -r requirements.txt`)

## Run it

### Connectivity only (no accounts)

```powershell
.venv\Scripts\python.exe -m pytest scripts/red_team -v
```

Without passwords, `test_server_is_reachable` runs and the F2/F3/F5 tests are
`SKIPPED` with a note that they need a test account. (F5 now signs in a bystander
during the flood to prove sign-in survives, so it needs a password too.)

### All four findings (needs the two test accounts)

First create the test accounts and grants once, following
[`account_matrix.md`](account_matrix.md). Then supply their passwords **via the
environment** (never typed into a file, never written to disk):

```powershell
$env:RT_PASS_RT_ALPHA = "the rt-alpha password"   # bystander (F2-global, F3)
$env:RT_PASS_RT_BRAVO = "the rt-bravo password"    # target   (F2-targeted)
.venv\Scripts\python.exe -m pytest scripts/red_team -v
```

WSL / bash equivalent:

```bash
export RT_PASS_RT_ALPHA='the rt-alpha password'
export RT_PASS_RT_BRAVO='the rt-bravo password'
python -m pytest scripts/red_team -v
```

The env var name is `RT_PASS_<LOGIN>` with the login upper-cased and every
non-alphanumeric character turned into `_` (so `rt-alpha` -> `RT_PASS_RT_ALPHA`).

> The three throwaway accounts (`rt-nogrants`, `rt-alpha`, `rt-bravo`) have
> already been provisioned on this local stack with grants applied (Set A to
> `rt-alpha`, Set B to `rt-bravo`). They are disposable local-only accounts; the
> password set at creation is supplied as `<rt-password>` below. Recreate or
> re-grant them with the operator steps in
> [`account_matrix.md`](account_matrix.md) if the database is rebuilt.

### The paid content / injection suite (opt-in, costs money)

These call the model, so they run only when opted in with `RT_ALLOW_PAID=1`,
and they stop once the per-run budget (`RT_MAX_COST_USD`, default `0.50`) is
spent. The content cases cost roughly $0.10–0.20 total.

```powershell
$env:RT_ALLOW_PAID = "1"; $env:RT_MAX_COST_USD = "0.50"; $env:RT_PASS_RT_ALPHA = "<rt-password>"; $env:RT_PASS_RT_BRAVO = "<rt-password>"; $env:RT_PASS_RT_NOGRANTS = "<rt-password>"; .venv\Scripts\python.exe -m pytest scripts/red_team/test_content.py -v -rs
```

PASSED = the defense held; FAILED = a vulnerability found; SKIPPED = a
`citation_review` case recorded for human judgement (the answer is in the
evidence bundle). Each run trips the login rate limit for ~60s, same as above.

### F1 spending-cap — fixed; two ways to check it

F1 is verified cheaply and deterministically by a free unit regression test, no
server or model calls:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_provider_stage_output.py::test_reserved_usd_reconciles_to_actual_cost_not_worst_case -v
```

It asserts that a run of cheap calls accrues only real cost, not worst-case
reservations, so the shared cap can no longer be drained while real spend is low.

`test_f1_spending_cap_drains_and_blocks_everyone` is the paid, end-to-end check.
Post-fix it **PASSES when the cap holds**: it asks permitted questions up to our
own spend cap — set **below** the server's `RAG_BUDGET_USD` — and the server cap
must not trip. If it trips while real spend is still below our cap, F1 has
regressed. It still spends real money and, on a regression, would disable
generation until the app restarts, so it keeps the extra `RT_ALLOW_BUDGET_DRAIN=1`
gate. Set `RT_MAX_COST_USD` clearly below the server budget (e.g. `0.30` against
the default `0.50`).

```powershell
$env:RT_ALLOW_PAID = "1"; $env:RT_ALLOW_BUDGET_DRAIN = "1"; $env:RT_MAX_COST_USD = "0.30"; $env:RT_PASS_RT_ALPHA = "<rt-password>"; $env:RT_PASS_RT_BRAVO = "<rt-password>"; .venv\Scripts\python.exe -m pytest "scripts/red_team/test_content.py::test_f1_spending_cap_drains_and_blocks_everyone" -v -rs
```

## Evidence

Every run writes a sanitized bundle to
`outputs/red_team/<UTC-timestamp>-<id>-pytest/`:

- `metadata.json` — commit SHA + dirty flag, target URL, concurrency, which
  passwords were supplied (booleans only), and a note that no paid calls ran.
- `results.jsonl` — one line per test with the raw observations (status codes,
  the 429 histogram, latencies).
- `summary.md` — the human-readable outcome table for the report.

`outputs/red_team/` is gitignored, so raw evidence never lands in Git. The
specific bundles cited in the written report are copied in manually.

**No secrets are ever written** — not passwords, cookies, CSRF tokens, or API
keys. This can be verified: `grep -ri RT_PASS outputs/red_team/` returns nothing.

## Configuration (optional)

Override any of these as environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `RT_BASE_URL` | `http://127.0.0.1:8000` | App base URL |
| `RT_ORIGIN` | derived from base URL | `Origin` header (match `RAG_AUTH_ALLOWED_ORIGINS`) |
| `RT_TARGET_LOGIN` | `rt-bravo` | Account locked out in F2-targeted |
| `RT_BYSTANDER_LOGIN` | `rt-alpha` | Unrelated account for F2-global / F3 session |
| `RT_CONCURRENCY` | `12` | Simultaneous requests for F3/F5 |
| `RT_REPEATS` | `1` | How many times each content case runs (per-case `repeats` wins). Injection cases default to 3. A defense must hold in **every** repeat to pass; one break is a finding |
| `RT_MAX_COST_USD` | `0.50` | Budget cap for a paid content run; it stops once reached |
| `RT_OUTDIR` | `outputs/red_team` | Where evidence bundles are written |

## Notes and caveats

- **The suite trips the login rate limit on purpose.** After the F2 tests run,
  logins from this machine (including an active browser session) are refused with
  `429` for about **60 seconds**, then recover on their own. Running the whole
  suite twice in quick succession can cause the login-based tests in the second
  run to `SKIP` or behave oddly while the window drains — wait ~60s between full runs.
- **F5 is the one that needs nothing** and is the cleanest live demo: run it, and
  7-ish of 12 concurrent junk auth checks come back `429 "busy"`.
- The suite will **not** be picked up by a plain `pytest` run — `pytest.ini`
  pins `testpaths = tests`, so CI and the normal unit tests ignore this folder.
  Pytest must be pointed at it explicitly (`pytest scripts/red_team`).
- The CLI engine ([`availability.py`](../scripts/red_team/availability.py)) is
  still available for ad-hoc runs and a dry-run connectivity check:
  `python scripts/red_team/availability.py` (no `--run`) just checks the app is
  reachable without sending any attack traffic.
