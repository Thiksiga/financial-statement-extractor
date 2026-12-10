# financial-statement-extractor

Turns the profit-and-loss statement of an Australian annual report, with its notes, into **one balanced PL table in
which every value is assigned to a Template ID (PL_1 to PL_8) and shown with the calculation behind it**. An AI
classifier decides *which template* a line belongs to; plain, exact arithmetic does everything else (moves between
templates, subtotals, balancing, checks). Everything runs locally and offline once the model is downloaded: no hosted
AI service is used.

> Built from the AI Engineer case study (`tests/data/AI Engineer _ Case Study.pdf`) and the accompanying solution
> document. Repository: <https://github.com/Thiksiga/financial-statement-extractor>

**Contents**
[Quick start](#1-quick-start-5-minutes-no-model-needed) ·
[How it works](#2-how-it-works) ·
[Tech stack](#3-tech-stack-at-a-glance) ·
[Model and inference engine](#4-model-and-inference-engine) ·
[Running each part](#5-running-each-part) ·
[The web app and how to read it](#6-the-web-app-and-how-to-read-it) ·
[Data](#7-data) ·
[Tests](#8-tests) ·
[URLs and ports](#9-urls-and-ports) ·
[Repository layout](#10-repository-layout) ·
[Status and limits](#11-status-and-limits) ·
[Documentation](#12-documentation) ·
[Troubleshooting](#13-troubleshooting)

---

## 1. Quick start (5 minutes, no model needed)

Developed and tested on **Windows 11, PowerShell, Python 3.14**. The Python code is portable in principle, but the
launch scripts are PowerShell (`.ps1`) and the web app's "start the model server" button uses Windows `taskkill`;
nothing has been tried on Linux or macOS.

```powershell
git clone https://github.com/Thiksiga/financial-statement-extractor
cd financial-statement-extractor

# 1. Install (also installs this repository as the editable package `fsx`; run it from the repository root).
#    Core: the calculation, the classifier client and service, the web app and the tests
pip install -r requirements-core.txt
#    Or everything (adds the PDF reader Docling, PyTorch + Transformers for the in-process model, MLflow):
pip install -r requirements.txt

# 2. Build the two databases (the db/ folder is generated, not committed)
python scripts/build_templates_db.py     # the 16 Template IDs (PL_1..8, BS_1..8)
python scripts/build_ausnet_db.py        # the AusNet sample: 22 statement lines, 59 note lines, 34 cross-foot checks

# 3. Run the calculation on the case study's worked example, then on the real report
python scripts/run_pl.py figure1         # the assignment's Figure 1: PL table with the calculation behind every value
python scripts/run_pl.py ausnet          # AusNet Pty Ltd, read from db/ausnet.db's export

# 4. Open the web app
fsx-app      # http://127.0.0.1:8501

# 5. Run the tests (the optional ones that need a live model are skipped)
python -m pytest tests -q --ignore=tests/test_convert.py            # full install: 324 passed, 14 skipped
                                                                    # core install: 323 passed, 15 skipped
```

Steps 1-5 were checked from a clean copy of the repository (no `db/`, `out/` or `mlruns/`) in a new virtual
environment holding only `requirements-core.txt` (323 passed, 15 skipped there: the test against a real MLflow
store needs MLflow, which the core file leaves out).
`--ignore=tests/test_convert.py` skips the slow PDF-conversion tests (they need Docling and read the PDFs in `tests/data/`; two of them also need PaddleOCR, which is optional and not in the requirements, and fail without it).
Every command above works **without any AI model**; the model only matters for the live AI classifier
([section 4](#4-model-and-inference-engine)).

---

## 2. How it works

### End to end

```mermaid
flowchart LR
    PDF["Annual report PDF"] --> EXT["Extraction<br/>Docling (text layer) + PaddleOCR (images)<br/>scripts/convert.py"]
    EXT --> LINES[("Statement lines + note lines<br/>SQLite db/ or JSON<br/>(built by hand for the samples)")]
    LINES --> ENG["Calculation engine<br/>engine/ (pure Python, Decimal)"]
    ENG <-->|"which template is this line?"| AI["AI classifier (D3)<br/>src/fsx/classifier/"]
    AI --> LLM["llama.cpp server<br/>Qwen2.5-1.5B-Instruct (bf16)"]
    ENG --> OUT["Final PL table<br/>expressions · ledger · checks · status"]
    OUT --> UI["Streamlit web app<br/>app/"]
    API["FastAPI service<br/>src/fsx/service/api.py"] --> AI
    API --> MLF["MLflow tracking"]
```

| Stage | What it does | Where | State |
|---|---|---|---|
| Extraction | PDF to tables: Docling reads the text layer, PaddleOCR only image regions | `scripts/convert.py`, `src/fsx/pdf/` | works on text-layer PDFs; **line building (D0) from those tables is not implemented** |
| Sample data | The AusNet report was read by hand from page images (its text layer is unusable) into a database | `scripts/build_ausnet_db.py` | done, 34 cross-foot checks pass |
| AI classifier | Assigns a Template ID to a line using the line, its note, its parent line and sign | `src/fsx/classifier/` | done, served by the API |
| Calculation engine | Subtotals, note linking, moves, sign guard, ledger, checks, final table | `src/fsx/engine/` | done |
| Service | The classifier over HTTP: cache, load shedding, metrics | `src/fsx/service/` | done |
| Tracking | Every request and its result into MLflow | `src/fsx/service/tracking.py` | done |
| Web app | Browse, run, replay the movements | `src/fsx/app/` | done |
| `scripts/pipeline.py` | intended end-to-end driver | | **empty stub** |

### The calculation, in one paragraph

Every amount inside the engine is a **profit effect** (income positive, expense negative). Each statement line is
**anchored** in the template its classification gives it. Then each statement line that points to a note is **linked**
to the part of the note that makes it up, and each part of that note is either **confirmed** (same template as its
statement line, nothing moves) or **moved** (a different template: the amount leaves the statement line's template
and joins its own, which is zero-sum, so the table keeps adding up to the reported profit). A **sign guard** refuses
a move whose sign contradicts the template. Note lines that belong to no matched block are **leftovers** and are
resolved separately. Every change is an entry in an append-only **ledger**, and each template's value is the sum of
its terms; those terms are the calculation shown in the output. Checks then compare the result with the reported
profit.

```mermaid
flowchart TD
    A["0 Open run<br/>empty buffer per template and year"] --> B["1 Prepare<br/>apply scale · missing year = 0 + flag"]
    B --> C["2 Subtotals (D1)<br/>never mapped; later lines are OCI"]
    C --> D["3 Classify statement lines<br/>(AI)"]
    D --> E["4 Anchor<br/>one ledger entry per line and year"]
    E --> F["5 Link notes (D2 + D4)<br/>matching block · orientation +-1"]
    F --> G["6 Classify note lines<br/>(AI, with parent line as context)"]
    G --> H["7 Redistribute (D5)<br/>CONFIRM or MOVE · sign guard"]
    H --> I["8 Leftovers (D6)<br/>memo · pool · catch-all"]
    I --> J["9 Close the pool into PL_6"]
    J --> K["10 Checks C1-C7 and status<br/>ok · needs_review · failed_checks"]
```

Details and rules: [`docs/CALCULATION_ENGINE.md`](docs/CALCULATION_ENGINE.md).

### Serving (the classifier over HTTP)

```mermaid
flowchart LR
    C["Client"] -->|"POST /v1/classify"| F["FastAPI<br/>src/fsx/service/api.py"]
    F --> Q{"in flight<br/>> 32?"}
    Q -->|yes| R["503 + Retry-After (0.15 s)"]
    Q -->|no| K["answer cache (LRU)<br/>+ single-flight"]
    K -->|miss| L["llama-server<br/>8 parallel slots<br/>Qwen2.5-1.5B bf16"]
    F -.-> M["/metrics · /v1/stats"]
    F -.->|"background thread"| T["MLflow"]
```

---

## 3. Tech stack at a glance

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.14 | `Decimal` for every amount, no floating point |
| PDF reading | **Docling** (text layer, OCR off) + **PaddleOCR** PP-StructureV3 (image regions only, separate process) | `scripts/convert.py`; PaddleOCR is optional and not installed here |
| AI model | **Qwen2.5-1.5B-Instruct**, original **bf16** precision, zero-shot | the design's target is Qwen3.5-4B 4-bit with a LoRA adapter (not built) |
| Inference engine | **llama.cpp** `llama-server` (GGUF, CPU, 8 parallel slots) | alternatives built in: Hugging Face Transformers in process; any OpenAI-compatible server (vLLM, Ollama) |
| Answer format | JSON constrained to the allowed Template IDs | llama.cpp JSON schema; `lm-format-enforcer` for the Transformers backend |
| Shortlist | word-overlap (TF-IDF) stand-in with quick accept | the design's embedding model (Qwen3-Embedding) is not installed |
| Schemas | **Pydantic v2** | line context, model answer, filing input, service settings |
| Service | **FastAPI** + **uvicorn** | probes, bounded queue (503), LRU cache, single-flight, Prometheus text |
| Tracking | **MLflow** | per-request rows, metrics, model-slot use; background thread, never blocks a request |
| Calculation | plain Python (`src/fsx/engine/`) | ledger, checks, replay; no dependency beyond Pydantic |
| Storage | **SQLite** | `db/*.db`, generated by scripts |
| Web app | **Streamlit** + **Plotly** + pandas | `src/fsx/app/` |
| Tests | **pytest**, Streamlit's headless `AppTest` | 324 passed, 14 skipped |
| Load testing | `httpx` async generator | `scripts/loadtest.py` |

---

## 4. Model and inference engine

| | |
|---|---|
| Model | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), 1.5B parameters, instruction tuned (see its model card for the licence) |
| Precision used | **bf16**, the format the weights are published in (3.1 GB). A 4-bit `Q4_K_M` file (0.94 GB) is also supported |
| How it is used | zero-shot: the prompt holds the eight template descriptions and the line's context; temperature 0; thinking off; the answer is `{template_id, confidence, reason}` |
| Decision rule | shortlist first (quick accept if one template clearly leads: score >= 0.50 and 0.20 ahead); otherwise the model; confidence below 0.80 goes to the catch-all PL_6 and is flagged |
| Engine | llama.cpp release **b13101**, CPU build, 8 slots x 1024 tokens, 8 threads |
| Prompt size (measured) | about 336 prompt tokens and 60 answer tokens per line |

**Why llama.cpp:** the same model is about 3x faster per line and uses half the memory compared with running it in
process with Hugging Face on this CPU, and one server shares a single copy of the weights between many parallel
requests. Measured on an i7-13620H, CPU only (single runs, ±25 % run to run):

| | Hugging Face (fp32) | llama.cpp bf16 | llama.cpp Q4_K_M |
|---|---|---|---|
| Memory | 6.9 GB | 3.4 GB | 1.9 GB |
| One line through the model | 23 s | 8 s | 3 s |
| Throughput with 4 requests at once | 2.7 lines/min (one at a time) | 24 lines/min | 53 lines/min |
| Sample report accuracy (14 lines) | 12 / 14 | 11 / 14 | 10 / 14 |

Full measurements, the precision comparison and the concurrency tests: [`docs/AI_COMPONENT_REPORT.md`](docs/AI_COMPONENT_REPORT.md).

### Get the model running (one-time, needs the internet; offline afterwards)

```powershell
# 1. llama.cpp binaries (CPU build) -> F:\llama.cpp\bin   (or set LLAMA_CPP_DIR)
curl.exe -L -o llama.zip https://github.com/ggml-org/llama.cpp/releases/download/b13101/llama-b13101-bin-win-cpu-x64.zip
Expand-Archive llama.zip F:\llama.cpp\bin

# 2. the model from Hugging Face -> F:\hf_cache
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', cache_dir='F:/hf_cache'))"

# 3. convert to GGUF with llama.cpp's own script (the same tag), unquantised bf16
git clone --depth 1 --branch b13101 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp.git F:\llama.cpp\src
git -C F:\llama.cpp\src sparse-checkout set conversion gguf-py
pip install sentencepiece
python F:\llama.cpp\src\convert_hf_to_gguf.py <the folder printed in step 2, ...\snapshots\<hash>> `
       --outfile F:\models\qwen2.5-1.5b-instruct-bf16.gguf --outtype bf16

# 4. (optional) 4-bit file
F:\llama.cpp\bin\llama-quantize.exe F:\models\qwen2.5-1.5b-instruct-bf16.gguf F:\models\qwen2.5-1.5b-instruct-q4_k_m.gguf Q4_K_M
```

The folders are conventions: `scripts/run_llama_server.ps1` and the web app look for
`F:\llama.cpp\bin\llama-server.exe` and `F:\models\qwen2.5-1.5b-instruct-bf16.gguf`; change them with `-LlamaDir` /
`-Model` or the `LLAMA_CPP_DIR` and `LLAMA_MODEL` environment variables.

---

## 5. Running each part

### 5.1 The model server (llama.cpp)

```powershell
.\scripts\run_llama_server.ps1                                  # bf16, 8 slots, 8 threads, http://127.0.0.1:8080
.\scripts\run_llama_server.ps1 -Parallel 4 -Threads 8           # fewer slots
.\scripts\run_llama_server.ps1 -Model F:\models\qwen2.5-1.5b-instruct-q4_k_m.gguf   # the 4-bit file
```

*Slots* are requests decoded at the same time; the weights are shared, so extra slots cost little memory. On this CPU
throughput levels off near 20 (4 slots) to 33 (8 slots) lines per minute.

### 5.2 The classifier service (FastAPI)

```powershell
$env:CLASSIFIER_BACKEND="server"; $env:CLASSIFIER_LLM_URL="http://127.0.0.1:8080/v1"
uvicorn fsx.service.api:app --port 8000          # interactive docs: http://127.0.0.1:8000/docs
```

```powershell
$body = @{ table="PL"; label="Bank charges"; company="Acme Pty Ltd" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/v1/classify -Method Post -ContentType "application/json" -Body $body
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/classify` | one line to a Template ID (`method` says how: `quick_accept`, `llm`, `cache`, `shared_in_flight`, `approved`, `catch_all`) |
| `POST /v1/classify/batch` | up to 200 lines of one table |
| `POST /v1/approve` | a reviewer confirms a label for a company; later requests map straight to it |
| `GET /healthz`, `GET /readyz` | liveness; readiness (503 until the model server is reachable) |
| `GET /v1/info`, `GET /v1/stats` | model, queue limit, cache and tracking status; counters and latency percentiles as JSON |
| `GET /metrics` | the same counters as Prometheus text |

Behaviour worth knowing: more than **32 requests in flight** get an immediate `503` with `Retry-After`; answers are
**cached** per company, industry, model and catalogue (a repeated report is about 160x faster); identical requests
that arrive together share **one** model call; a failed model call is never cached. Settings are environment
variables (`CLASSIFIER_*`, template in `.env.example`). Counters and the cache are per process. Add
`$env:CLASSIFIER_BACKEND="hf"` to run the model in process with Hugging Face instead (slower, no model server).

### 5.3 MLflow tracking (optional)

```powershell
$env:CLASSIFIER_MLFLOW_TRACKING_URI="sqlite:///mlflow.db"        # before starting the service
uvicorn fsx.service.api:app --port 8000                  # stop with Ctrl+C so the run is closed cleanly
.\scripts\run_mlflow_ui.ps1                                      # then open http://127.0.0.1:5000
```

Logged per request: the requested text, the result, latency, time inside the model, tokens; per interval: totals,
rejections, cache hits, model-slot use. Off unless the URI is set; `CLASSIFIER_MLFLOW_LOG_TEXT=false` logs hashes
instead of text. Details: [`docs/AI_COMPONENT_REPORT.md`](docs/AI_COMPONENT_REPORT.md) section 4.4.

### 5.4 The calculation engine from the command line

```powershell
python scripts/run_pl.py figure1                              # the assignment's example, signed expressions
python scripts/run_pl.py figure1 --mode printed               # as the assignment prints its table
python scripts/run_pl.py yhi_full                             # the design document's section 14 report
python scripts/run_pl.py ausnet --bundle runs/ausnet          # also writes ledger, checks, final values
python scripts/run_pl.py my_filing.json                       # your own filing (format: examples/figure1.json)
python scripts/run_pl.py ausnet --assigner server --llm-url http://127.0.0.1:8080/v1   # templates from the AI classifier
```

### 5.5 Evaluate the AI on a filing, and load-test the service

```powershell
python scripts/evaluate_filing.py examples/ausnet.json --llm-url http://127.0.0.1:8080/v1 --model qwen-bf16 --out results/ausnet_eval.json
python scripts/loadtest.py --requests 40 --concurrency 16 --mix mixed:0.7      # needs the service on :8000
```

### 5.6 PDF to tables (Docling)

```powershell
python src/fsx/pdf/load_pdf.py report.pdf          # validates the PDF; reports pages with and without a text layer
python scripts/convert.py report.pdf -o out/   # writes out/<name>.stage2.json (needs Docling)
```

Some PDFs, like the AusNet one, have fonts with no character map, so every extractor returns glyph codes; those need OCR.

---

## 6. The web app and how to read it

```powershell
fsx-app      # open http://127.0.0.1:8501
```

`--server.address 127.0.0.1` keeps it on your machine (Streamlit otherwise listens on every network interface,
and the app can start a local model server). It opens on the AusNet filing already run with the reference labels.

### The sidebar (always visible)

1. **Filing**: a database in `db/`, an example JSON, or upload your own filing JSON.
2. **Template assignment**: *Reference labels (gold)* tests the arithmetic alone and is instant; *AI classifier (live)*
   sends every line to the model. The dot shows whether the model server is reachable; the button starts it from
   the standard file locations.
3. **Options**: *signed* expressions keep every term's sign (the design's presentation); *printed* shows terms as
   printed in the report. *Leftover whose owner line is not in the statement*: **add** puts it in its own template
   with a warning (what the assignment's Figure 1 shows); **flag** leaves it and raises an error.
4. **Run**.

### Reading each tab

**1 Database.** Pick a database and a table. *Income statement (as printed)* and *Notes (as printed)* show every row
with the printed text of both years: `(136.0)` is negative, `-` is nil, an empty cell is *missing*. `gold_template`
is my label for the row (empty = no PL template applies), `bold` is the report's bold, `pdf_page` where it was read.
Filter notes by number or text. The metrics show the 34 cross-foot checks (the statement foots, the notes foot, the
notes tie to the statement), all passing.

**2 Run.** In AI mode this table fills **live**, one row per classified line: `where` (the statement or the note),
`line`, `parent` (the statement line a note line belongs to; blank for a leftover), `template` (the answer),
`method`, `confidence`, `seconds`, `reason`.

| `method` | Meaning |
|---|---|
| `quick_accept` | decided by the word-overlap shortlist, no model call; `confidence` is a similarity score, not a probability |
| `llm` | the model decided; `confidence` is what the model reported |
| `cache`, `shared_in_flight`, `approved` | reused from an identical earlier request, a request in progress, or a reviewer-approved label |
| `catch_all` | the answer was unusable or below 0.80, so the line went to PL_6 and is flagged |

The four metrics: **Status**, checks passed, number of flags, ledger entries.

**3 Final table.** One row per template, one column per year. A cell reads `terms  =  total`:
`450.9 - 6.1 - 1.5 - 2.8  =  440.5` means the statement line contributed 450.9 and three note lines moved out
6.1, 1.5 and 2.8. Costs are shown positive; a minus term *increases* profit. **not presented** = the report never
mentions this template; **nil** = it is printed as a dash. *Mapped from* names the lines behind the value.

| Status (colour) | Meaning |
|---|---|
| `ok` (green) | all error-level checks pass and nothing is flagged |
| `needs_review` (orange) | no error, but a warning flag or an unconfirmed assignment exists |
| `failed_checks` (red) | an error-level check failed or an error flag was raised: do not trust the table |

| Check | Question |
|---|---|
| C1 | do the templates add up to the reported *profit for the year*? |
| C2 | without PL_8, do they add up to the *profit before tax*? |
| C3 | do the buffers equal the anchors? |
| C4 | does replaying the ledger give the same totals? |
| C5 | is any template negative? (PL_6 and PL_8 only warn: a recovery or a tax *benefit* is legitimate) |
| C6 | does each linked note block add up to its statement line? |
| C7 | are any assignments flagged for review? |

`n/a` means the report has nothing to compare with (for example no profit total in an excerpt). Flags are yellow
(warning) or red (error); common ones: `SIGN_GUARD` (an answer contradicted a line's sign, so it stayed in its
statement line's template), `NOTE_LINK_FAILED` (no part of the note adds up to the line), `MISSING_YEAR`,
`LOW_CONFIDENCE`, `UNMAPPED_LINE`, `MEMO_EXCEEDS_OWNER` (a figure too large to sit inside any line of its template).

**4 Template movements.** The ledger of one year, replayed. Choose the **year**, then step with **Start / Prev / Next /
End**, jump with **Next MOVE** (the next amount that changes template), drag the slider, or press **Play from this
step** (speed slow / normal / fast; the "kinds of step" filter chooses which steps Play shows).

- **Bars**: every template's balance after the current step. **Green** grew on this step, **red** shrank, otherwise
  the template's own colour; the label says *not presented* until a template gets its first term. Hover for the calculation so far.
- **Step caption**: `ANCHOR` a statement line puts its value in its template; `CONFIRM` a note line agrees, nothing
  moves; `MOVE x from PL_a to PL_b` an amount changes template (the two bars move by the same amount in opposite
  directions); `POOL CLOSE` and `ADD` are rarer and explained in the caption.
- **Right-hand table**: each template's calculation so far. **Ledger table**: every entry up to this step, coloured
  by kind (blue anchor, orange move, grey confirm).
- **Where each template's amount ended up**: left = the template a statement line put the amount in, right = where it
  finally sits. **Orange bands moved, grey stayed.** Widths use gross amounts (a recovery counts as its size).
- **The terms behind one template**: a waterfall with one bar per term (blue adds, red subtracts) ending in the total.

**5 Lines and notes.** What the engine decided for every row. *Statement lines*: `role` (`line`; `subtotal` is never
mapped; `heading`; `oci`), `rule` (which arithmetic found a subtotal: cumulative, running, block or trailing),
`model answer` beside `template used`. *Links*: which parts of which note make up each statement line and the
orientation sign (`-1` means the note prints a cost as a positive number). *Note lines*, filterable:

| Row colour / `what happened` | Meaning |
|---|---|
| `confirm` (green) | same template as its statement line |
| `move` (orange) | belongs to a different template, so the amount moved |
| `memo` (blue) | sits inside a statement line of its template; nothing moves |
| `sign_guard` (purple) | the answer contradicted its sign; kept in the parent's template |
| `add`, `memo_exceeds`, `unresolved` (red) | could not be placed; look at the flags |
| `pool` (orange), `catch_all` (yellow) | carved out of the by-function expenses line; or taken out of the single "Other ..." expense line with a warning |
| `total`, `reconciliation` (shaded) | a note total, or a tax reconciliation row: never mapped |

**6 AI vs gold.** Compares the AI's answers with the reference labels: *raw* = what the model said, *after the sign
guard* = what the engine finally used (the guard corrects some answers and can overrule a correct one). Read the
confusion matrix with **rows = the gold label and columns = the model's answer**; a dark cell off the diagonal is a
repeated mistake. Below: the wrong answers, the table cells that differ from the gold table, and both tables. With no
live AI run it shows the saved AusNet evaluation.

### Using the AI classifier live

Start the model server ([5.1](#51-the-model-server-llamacpp)) or press the sidebar button, choose **AI classifier
(live)**, press **Run**, and watch tab 2 fill in. The AusNet report takes about five minutes on CPU (under two with **Parallel model requests** set to 8, same result) because by default lines are
classified one after another. A balanced table with a green status is not proof that the templates are right: most
misclassifications between templates are zero-sum, so only a few (a move into or out of tax, a figure too large for any
line) show up in the checks. Judge the AI by tab 6.

More: [`docs/WEB_APP.md`](docs/WEB_APP.md).

---

## 7. Data

| Path | What | Built by |
|---|---|---|
| `db/templates.db` | the 16 Template IDs and their descriptions | `scripts/build_templates_db.py` |
| `db/ausnet.db` | AusNet Pty Ltd, year ended 31 December 2024: income statement and notes B.1, B.2, B.4, C.1, C.2, C.4, D.4 read by hand, with printed text, source pages, gold labels, extraction log and 34 cross-foot checks | `scripts/build_ausnet_db.py` |
| `db/samples.db` | the case study's worked example (older schema) | `scripts/build_sample_db.py` (needs Docling output) |
| `examples/ausnet.json` | the AusNet filing in the engine's input format (read back from the database) | `build_ausnet_db.py` |
| `examples/figure1.json`, `examples/yhi_full.json` | the assignment's Figure 1; the design document's section 14 report (reconstructed to match its totals) | committed |
| `results/ausnet_eval.json` | the saved AI-vs-gold evaluation shown in tab 6 | `scripts/evaluate_filing.py` |

The gold labels and the hand transcription are mine and have not been reviewed by anyone else.

---

## 8. Tests

```powershell
python -m pytest tests -q --ignore=tests/test_convert.py          # 324 passed, 14 skipped (323 / 15 with core requirements only)
python -m pytest tests/test_engine.py tests/test_engine_ausnet.py -q   # the calculation (142)
python -m pytest tests/test_app.py -q                              # the web app and its data layer (37)
```

| File | Covers |
|---|---|
| `test_classifier.py` | the AI classifier: schema, caching, thresholds, fallbacks, PL/BS switch, single-flight, cache |
| `test_classifier_api.py` | the HTTP service: load once, probes, concurrency, back-pressure, metrics |
| `test_tracking.py` | MLflow tracking (fake client, plus one against a real store) |
| `test_engine.py` | the calculation, mirroring the design's MP-xx and CK-xx test cases, the assignment's Figure 1 and the design's section 14 report |
| `test_engine_ausnet.py` | the real report, the rules it added, a property test of the subset search, edge cases |
| `test_app.py` | the database loader, scoring, replay, flows and headless clicks through the real page |
| `test_templates_db.py` | the catalogue script |
| `test_convert.py` | PDF conversion (slow, needs Docling; run it separately) |

The 14 skipped tests need a live model and are switched on by environment variables: `CLASSIFIER_HF=1` (Hugging Face,
in process, 8 tests plus 1 service test) and `CLASSIFIER_LLM_URL=http://127.0.0.1:8080/v1` (a running model server,
5 tests).

---

## 9. URLs and ports

| What | Address | Started by |
|---|---|---|
| Web app (Streamlit) | <http://127.0.0.1:8501> | `fsx-app` |
| Classifier API (FastAPI) and its docs | <http://127.0.0.1:8000> and <http://127.0.0.1:8000/docs> | `uvicorn fsx.service.api:app --port 8000` |
| Model server (llama.cpp) | <http://127.0.0.1:8080> (`/health`, OpenAI-style `/v1`) | `.\scripts\run_llama_server.ps1` |
| MLflow UI | <http://127.0.0.1:5000> | `.\scripts\run_mlflow_ui.ps1` |

---

## 10. Repository layout

```
pyproject.toml            package metadata, optional extras, console commands (fsx-app, fsx-service), pytest settings
requirements-core.txt     pinned versions: calculation, service, web app, tests (also installs the package, `-e .`)
requirements.txt          everything (adds Docling, PyTorch + Transformers, MLflow)
src/fsx/                  the installable package, imported as `fsx`
  core/                   shared types (LineContext, Assignment, Template, ...), no model code
  classifier/             the AI classifier: agent.py (six steps) · catalogue.py · embedder.py · clients.py (llama.cpp,
                          Transformers) · prompt.py · cache.py
  engine/                 calculation: pipeline.py (master flow) · subtotals.py · notes.py · redistribute.py · ledger.py ·
                          checks.py · render.py · bundle.py · db.py (load from SQLite, both schemas) · evaluation.py · models.py
  service/                api.py (FastAPI) · metrics.py (request counters) · tracking.py (MLflow)
  app/                    web app: streamlit_app.py (page) · viz.py (tables and figures) · runner.py (running a filing)
  pdf/                    PDF to tables helpers: load_pdf, html_table, structure, paddle_worker
  cli/                    the `fsx-service` and `fsx-app` commands
  paths.py                where db/, examples/ and results/ are (override with FSX_HOME)
scripts/                  command-line tools: run_pl.py · build_*_db.py · evaluate_filing.py · loadtest.py · classify.py ·
                          convert.py · run_llama_server.ps1 · run_mlflow_ui.ps1
examples/                 input filings as JSON (figure1, yhi_full, ausnet)
results/                  saved outputs (the AI-vs-gold evaluation the app shows in tab 6)
docs/         AI_COMPONENT_REPORT · CALCULATION_ENGINE · AUSNET_RESULTS · WEB_APP
tests/        the test suite; tests/data holds the case-study PDFs
db/           generated databases (not committed)
```

---

## 11. Status and limits

**Results so far**
- **Calculation**: reproduces the assignment's Figure 1 and the design document's section 14 table exactly, and balances
  the real AusNet report to its reported profit (143.6 and 820.5) and profit before tax (344.4 and 327.7).
- **AI classifier** on AusNet (54 scored lines): the raw model is right on 37 (69 %); after the engine's sign guard
  corrects some answers, 43 (80 %). With the AI assigning templates, 12 of 16 table cells are wrong and the run is
  reported as `failed_checks`. Quick accept is 83 % correct against the design's 98 % target.
- **Serving**: 16 different lines at once run about 5.6x faster than one at a time with 8 slots (bf16, original
  precision); a repeated report comes from the cache about 160x faster; 32 requests in flight is the shed limit.

**Limits (honest list)**
- **Line building from PDF tables (D0) is not implemented**; the samples were extracted by hand and `scripts/pipeline.py` is a stub.
- **The classifier is the weak point**: a 1.5B zero-shot model with a word-overlap shortlist, not the design's Qwen3.5-4B
  with an embedding model and LoRA training. It cannot decline a line that fits no template.
- **One real report**, labels and transcription by me; treat the accuracy figures as indicative.
- **Balance checks cannot see most misclassifications**: moving an amount between templates is zero-sum.
- Timings are single runs on one CPU laptop. Not built: PostgreSQL / bucket storage, the balance-sheet calculation,
  shared cache across several API workers, edge load shedding (nginx), GPU serving (vLLM).

---

## 12. Documentation

| Document | Read it for |
|---|---|
| [`docs/CALCULATION_ENGINE.md`](docs/CALCULATION_ENGINE.md) | every rule of the calculation, the Figure 1 ledger trace, design decisions |
| [`docs/AUSNET_RESULTS.md`](docs/AUSNET_RESULTS.md) | the real report: extraction, calculation, the 14 gaps it exposed, the AI evaluation |
| [`docs/AI_COMPONENT_REPORT.md`](docs/AI_COMPONENT_REPORT.md) | the classifier, inference engines compared, serving, concurrency, cache, MLflow, all test tables |
| [`docs/WEB_APP.md`](docs/WEB_APP.md) | the web app |
| `tests/data/PnL Extraction Pipeline - Design Document.pdf` | the design the code follows |

---

## 13. Troubleshooting

| Symptom | Fix |
|---|---|
| `no templates for table PL in db/templates.db`, or the app says no database | run `python scripts/build_templates_db.py` and `python scripts/build_ausnet_db.py` |
| *model server not reachable* in the app | start it: `.\scripts\run_llama_server.ps1`; check <http://127.0.0.1:8080/health>; the model file must exist (see [section 4](#get-the-model-running-one-time-needs-the-internet-offline-afterwards)) |
| `/readyz` returns 503 | the API is up but the model server is not (yet) |
| a port is busy | another copy is running; stop it, or pass another port (`--server.port`, `--port`, `-Port`) |
| the AI run is slow | expected on CPU: about 8 s per model call, lines go one after another; quick accepts are instant |
| Streamlit is reachable from other machines | start it with `--server.address 127.0.0.1` |
| text shows as glyph codes (`/0 /1/2`) when reading a PDF | the PDF's fonts have no character map; render the pages and read or OCR them |
| tests that need a model are skipped | normal; enable them with `CLASSIFIER_HF=1` or `CLASSIFIER_LLM_URL=...` (see [section 8](#8-tests)) |

---

## License

See [`LICENSE`](LICENSE).
