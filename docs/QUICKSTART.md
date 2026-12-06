# Quick start: run Redwood on your computer

Follow these steps to set up the local Search app on macOS, Linux, or Windows
(through WSL2). Each check
helps you confirm that the previous step worked. A fresh installation on every
supported environment has yet to be verified.

The first run is **free**. It searches documents and shows sources but does not
call a paid AI model. Generated answers are an optional extra
([step 11](#11-optional-turn-on-ai-answers)).

For more background on any step, see the [full reference guide](WEB_APP.md).

## What you need

- A Mac, Linux, or Windows computer with 16 GiB of RAM.
- **Windows only:** install WSL2 with Ubuntu, and turn on Docker Desktop's WSL
  integration for Ubuntu. Run every command in this guide in the Ubuntu
  terminal, and keep the repository in your Ubuntu home folder (for example
  `~/`), not under `/mnt/c`. The commands don't work in PowerShell.
- Free disk space of at least twice the size of the Drive download plus 20 GiB.
  The data is stored once in this folder and copied once into Docker.
- [Git](https://git-scm.com/downloads) and Python 3.11 or newer.
- [Docker Desktop](https://www.docker.com/products/docker-desktop/), or Docker
  with Compose v2.10 or later. In Docker Desktop's settings, give Docker at
  least 8 GiB of memory.
- Access to the team's `files_web_app` data bundle in
  [this Google Drive folder](https://drive.google.com/drive/folders/1ltfTpNLGdl_S9dBnozACJj3Eo1_Cc8i7?usp=sharing).

## 1. Check your tools

Start Docker first, then run:

```sh
git --version
python3 --version
docker compose version
docker info >/dev/null
```

**Check:** Git, Python, and Docker Compose each print a version that meets the
requirements in [What you need](#what-you-need), and `docker info` exits
successfully. If the Compose command fails, check that Compose v2.10 or later is
installed. If `docker info` fails, start Docker and check that your account can
reach the Docker daemon.

## 2. Get the code

```sh
git clone --branch main https://github.com/AgenticEnterpriseSystem/Agentic-Enterprise-RAG-System.git
cd Agentic-Enterprise-RAG-System
```

Run every remaining command from this folder.

**Check:** `ls compose.yaml` prints `compose.yaml`.

## 3. Download the document bundle

The documents and search indexes are distributed separately. If Drive denies
access, ask a team member for access to the verified bundle. Open the
[Google Drive folder](https://drive.google.com/drive/folders/1ltfTpNLGdl_S9dBnozACJj3Eo1_Cc8i7?usp=sharing),
download the `files_web_app` folder, and unzip it. If Drive gives you several
ZIP files, unzip all of them into the same place. On Windows, the download goes
to your Windows folders; copy the files into the repository from the Ubuntu
terminal, where your C: drive appears as `/mnt/c`.

Move the files so that the layout inside this repository looks exactly like this:

```text
.cache/hybrid-artifacts/
  documents.parquet
  indexes/
    bm25/
      manifest.json
      ...other files...
    dense-bge-base/
      manifest.json
      ...other files...
```

Keep every file. Don't rename anything. Don't store the folder in iCloud,
OneDrive, or Dropbox, because they can swap files for online-only placeholders.

**Check:** this prints three paths and no errors:

```sh
ls .cache/hybrid-artifacts/documents.parquet \
   .cache/hybrid-artifacts/indexes/bm25/manifest.json \
   .cache/hybrid-artifacts/indexes/dense-bge-base/manifest.json
```

## 4. Download the embedding model

The search uses a local model to understand questions. If you received the
complete verified model cache, place it under `.cache/models/` and skip the
download. Otherwise, these commands download the exact version used by the
indexes. The download requires access to Hugging Face.

```sh
mkdir -p .cache/models
docker build --build-arg INSTALL_HYBRID=true --target app -t redwood-rag:models .
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/.cache/hybrid-artifacts/indexes/dense-bge-base,dst=/index,readonly" \
  --mount "type=bind,src=$PWD/.cache/models,dst=/app/.cache/models" \
  -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 -e HF_HUB_DISABLE_XET=1 \
  -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache \
  redwood-rag:models python -c \
  "from pathlib import Path; from src.retrieval.corpus_dense import EmbeddingModel; model = EmbeddingModel.for_index(Path('/index'), device='cpu', batch_size=1); print(model.identity)"
```

`HF_HUB_DISABLE_XET=1` keeps every model file inside the model's own folder.
Without it, step 7 fails with `Model links must resolve to ordinary files inside
that model cache`.

**Check:** the last command prints the model name, and this prints a folder:

```sh
ls -d .cache/models/models--BAAI--bge-base-en-v1.5
```

## 5. Download the dataset source

This public repository provides the original Jira fields.

```sh
git clone https://github.com/onyx-dot-app/EnterpriseRAG-Bench.git .cache/local-source
git -C .cache/local-source checkout --detach d36685e273713975ee20299bbf1ab64165575b3c
```

**Check:** this prints `d36685e273713975ee20299bbf1ab64165575b3c`:

```sh
git -C .cache/local-source rev-parse HEAD
```

## 6. Create your private settings file

```sh
python3 scripts/local_stack.py --env-file .env.local init \
  --artifacts-dir "$PWD/.cache/hybrid-artifacts" \
  --models-dir "$PWD/.cache/models" \
  --source-repo-dir "$PWD/.cache/local-source" \
  --operator-dir "$PWD/.cache/local-operator" \
  --project redwood --port 8000
python3 scripts/local_stack.py --env-file .env.local plan
```

This creates `.env.local` with new random database passwords. Only your user
account can read it. Never share or commit this file.

**Check:** `plan` prints a line containing `"accounts_seeded": false`.

If `init` prints `Local stack operation failed safely` and `.env.local` already
exists, you've done this step before. Keep the existing file and run only `plan`.
If it says the prepared files must already exist, go back to steps 3–5.

## 7. Build and start the app

This is the slowest step. It builds the app, copies the data into Docker, and
imports about 512,000 documents. Expect it to take a while; leave the terminal
open.

```sh
python3 scripts/local_stack.py --env-file .env.local bootstrap
```

**Check:** both commands print a short JSON reply:

```sh
curl --fail http://127.0.0.1:8000/api/health
curl --fail http://127.0.0.1:8000/api/ready
```

If `ready` fails, wait a minute and try again. If it still fails, see
[If something goes wrong](#if-something-goes-wrong).

## 8. Create your login

Replace `hira` and `Hira` with your own username and name. You'll be asked to
type a password of at least 12 characters. It isn't shown as you type.

```sh
python3 scripts/local_stack.py --env-file .env.local operator -- \
  python -m src.auth.accounts create hira --display-name Hira --role employee
```

**Check:** it prints a `user_id`. Keep it handy for the document grant in step 9.

## 9. Give your login access to the documents

A new login starts with no document access. Follow the
[reviewed document grant setup](WEB_APP.md#apply-reviewed-document-permissions)
using the login and `user_id` from step 8. Choose documents to grant, preview
the permission patch with `dry-run`, then apply it. For full-corpus testing,
use the separate [fictional benchmark QA recipe](WEB_APP.md#full-benchmark-qa-access).

**Check:** the permission patch applies to the intended account and documents.
Pick a topic or phrase from a granted document to use in step 10.

## 10. Open the app

Go to **<http://127.0.0.1:8000>**, sign in with the login from step 8, and wait
until the page shows **Ready**. Then ask about a document you granted in step 9.

**Check:** you see source cards with document passages. In this free mode you
won't get a written AI answer; that's expected.

You're done. Everything below is optional.

## 11. Optional: turn on AI answers

This sends your question and selected document excerpts to Anthropic, and it
costs money. Decide on a spending limit first.

1. Create an Anthropic API key at <https://console.anthropic.com/settings/keys>.
   Usage is billed to that account. Keep the key private.
2. Open `.env.local` in a text editor. Change these lines if they already exist,
   and add any that are missing. Don't create duplicates:

   ```dotenv
   RAG_MODE=live
   RAG_RETRIEVAL=hybrid
   RAG_ALLOW_PAID=true
   ANTHROPIC_API_KEY=<your key>
   RAG_MODEL=claude-haiku-4-5-20251001
   RAG_INPUT_PRICE=1
   RAG_OUTPUT_PRICE=5
   RAG_BUDGET_USD=0.50
   RAG_QUESTION_BUDGET_USD=0.10
   ```

3. Restart the app:

   ```sh
   python3 scripts/local_stack.py --env-file .env.local up
   ```

`RAG_BUDGET_USD` caps spending only until the app restarts. It isn't a total
bill limit. See [live-mode details](WEB_APP.md#enable-live-generation).

## Stop and start again later

```sh
python3 scripts/local_stack.py --env-file .env.local stop
python3 scripts/local_stack.py --env-file .env.local up
```

Your documents, login, and access are kept. Never run `docker compose down -v`:
it deletes the database.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| A step-3 check says `No such file or directory` | A file is in the wrong place. Compare your folders with the layout in step 3. A common mistake is an extra `files_web_app/` folder level. |
| `bootstrap` reports a disk-space error | Free up disk space, then run `bootstrap` again. Don't delete Docker volumes. |
| `bootstrap` stopped partway through | Run it again. If it mentions existing data, see [Troubleshooting](WEB_APP.md#validation-and-troubleshooting) before using `--adopt-existing`. |
| `ready` keeps failing | Check that steps 3–5 passed, then look at the logs: `docker compose --env-file .env.local logs --tail 100 app verify` |
| Signing in works but Search says 403 / no access | Step 9 hasn't been applied for this login. |
| Search says busy (429) | Only one search runs at a time. Wait for the current one to finish. |
| Port 8000 is already in use | For a new installation, choose an unused port and project name in step 6. Use that port in the health checks and app URL. |

Never post logs or `.env.local` contents publicly. They can contain passwords.
