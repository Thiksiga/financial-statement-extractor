# AI Component (D3) – Implementation and Results Report

Template classification for the financial-statement extraction pipeline: assigns each statement or note line to a Template ID (`PL_1`–`PL_8` for the Profit & Loss table, `BS_1`–`BS_8` for the Balance Sheet table).

This report describes what was built, how it was tested, what the results show, and what is still open. It covers the AI component only; extraction, the ledger, checks and storage are out of scope here.

## 1. Summary

| Item | Result |
|---|---|
| Component | D3 GenAI gateway (section 8 of the solution document) |
| Model used in this run | `Qwen/Qwen2.5-1.5B-Instruct` (published in bf16; computed in fp32 on CPU), **CPU only**, zero-shot; also run through llama.cpp as f16 and as 4-bit GGUF (section 4.1) |
| Offline unit tests | **135 passed** (61 classifier: CL-01 to CL-09, PL/BS switching, embedder, server client, single-flight, answer cache; 39 service: endpoints, concurrency, back-pressure, metrics; 35 MLflow tracking, one of them against a real MLflow store) |
| Real-model tests | **7 passed, 1 failed** (8 total) |
| Sample-report evaluation | **12 / 14 correct (86 %)**, 7 LLM calls |
| Quick-accept (no LLM) on the sample | 7 / 7 correct |
| LLM-answered lines on the sample | 5 / 7 correct |
| Inference time (CPU, per LLM-classified line) | ~23 s mean (15–39 s); quick accept 0.1 ms; model load 12.7 s once |
| llama.cpp (4-bit GGUF, same base model) | **~3.1 s per LLM-classified line** (7.5x faster than Hugging Face CPU), **1.9 GB** model memory (vs 6.9 GB), model load 1.5 s; sample report **10 / 14** (vs 12 / 14); 4 concurrent requests in 4.4 s (vs 88 s) |
| Original precision (bf16, no quantisation) via llama.cpp | ~8.3 s per line, 3.4 GB, 11 / 14 on the sample (section 4.1) |
| Concurrency (llama.cpp slots, bf16) | 16 different lines at once: **5.6x faster than one at a time with 8 slots** (28.9 s vs 163 s), 3.4x with 4 slots; throughput levels off at about 20 (4 slots) to 33 (8 slots) lines/min on this CPU (section 4.2) |
| Defaults | 8 model slots, queue limit 32 per API process, answer cache of 10,000 entries (section 4.3) |
| Overload (64 model-bound lines at once, limit 32) | 32 served, **32 rejected with 503 in 0.17 s**; in-flight peak exactly 32 (section 4.3) |
| Answer cache and single-flight | Same 40 lines again: **40 of 40 from cache, 0.18 s (about 160x faster)**; 16 identical simultaneous lines: **1 model call instead of 16** |
| MLflow tracking | Every request logged to MLflow with its text, result, latency, model time and tokens, plus service totals, cache and model-slot usage; live run: **168 of 168 requests found in MLflow**, slot use peaked at 8 of 8 (section 4.4) |
| Share of answers needing no model call | 65 % in the mixed live run (quick accept, cache, shared in-flight) |
| Known weakness | Two confident wrong answers (confidence 0.95) that the 0.80 threshold cannot catch |

The sample set is small (14 lines from one report), so the accuracy figure is a rough baseline, not a reliable estimate.

## 2. Design (as implemented)

The classifier is one bounded agent with a fixed sequence of steps, temperature 0, and no retry loop.

| Step | What happens | Code |
|---|---|---|
| 1 | Build a typed context: label, note title, section, parent line and its template, amount sign, company, industry, table | `LineContext` |
| 2 | Fast path: a label already approved for this company, then the answer cache | `approve()`, `cache_key()` |
| 3 | Embedding shortlist: similarity to the table's template descriptions | `LexicalEmbedder` |
| 4 | Quick accept: if one template clears τ = 0.50 and leads the runner-up by 0.20, accept without calling the LLM | `classify()` |
| 5 | LLM call with the template descriptions and the context; reply constrained to a JSON schema | `HFTransformersClient`, `OpenAICompatClient` |
| 6 | Catch-all: confidence below 0.80, or an unusable reply, goes to `PL_6` and the run is flagged `needs_review` | `_catch_all()` |

Key properties:

- **Table switch.** `load_templates("PL" | "BS")` reads the catalogue from `db/templates.db`. The model is only ever offered the IDs of the table the line belongs to.
- **Strict answers.** The reply must contain exactly `template_id` (an enum of allowed IDs), `confidence` (0–1) and `reason`. Unknown IDs, missing fields, extra fields, or leaked thinking text are rejected and routed to the catch-all.
- **Guided decoding.** With the Hugging Face backend, `lm-format-enforcer` masks every token that would break the schema, so an invalid ID cannot be generated.
- **Cache isolation.** The cache key includes the normalised text, full context, company, industry, model, adapter, catalogue version and embedder. Answers are never shared across companies, and a new adapter or catalogue never reuses old answers.
- **Single-flight.** Identical lines arriving while one is already being classified wait for that call instead of repeating it, and share its answer (`Method.SHARED`). 16 simultaneous identical lines make 1 model call instead of 16 (section 4.2 D).
- **Bounded.** The step trace is asserted to stay within the fixed sequence; an unusable reply never triggers a second call.
- **BS catch-all.** The BS catalogue has no catch-all template. A low-confidence BS line is left unmapped (`template_id = None`) and flagged.

### Inference backends

| Backend | Status |
|---|---|
| `HFTransformersClient`: Hugging Face Transformers + PyTorch, in-process, greedy decoding | **Implemented and run** (CPU) |
| `OpenAICompatClient`: HTTP client for llama.cpp `llama-server`, vLLM or Ollama | **Implemented and run against llama.cpp** (section 4.1). vLLM and Ollama not run |

The solution document names vLLM on GPU as the production engine and llama.cpp as the CPU fallback. Neither was exercised. The Transformers backend is a development substitute.

## 3. Test results

### 3.1 Offline scenarios (no model; a scripted stand-in replaces the LLM)

`python -m pytest tests/test_classifier.py -v` → **61 passed, 0 failed (39 in the table below, plus 22 described after it: server client, single-flight, answer cache)**. These test the agent logic itself: schema validation, caching, thresholds, fallbacks and the PL/BS switch. Source IDs (CL-xx) are from section 26.4 of the solution document.

| # | Case ID | Test | Scenario | Expected | Result |
|---|---|---|---|---|---|
| 1 | CL-01 | `id_outside_allowed_list_is_rejected_by_schema` | Answer with `PL_99`, or a `BS_1` ID for a PL table | Rejected by schema; `PL_7` accepted | Pass |
| 2 | CL-01 | `schema_sent_to_the_model_enumerates_only_allowed_ids` | Inspect the schema sent with the request | Enum is exactly `PL_1`–`PL_8` | Pass |
| 3 | CL-01 | `invalid_id_from_model_goes_to_catch_all_and_flags` | Model replies `PL_99` | `PL_6`, method catch-all, flagged, confidence 0 | Pass |
| 4 | CL-01 | `unusable_replies_never_reach_the_ledger` (5 inputs: plain text, empty, `{}`, missing fields, confidence 1.7) | Malformed or out-of-range replies | Each goes to catch-all and is flagged | Pass ×5 |
| 5 | CL-01 | `server_error_is_contained` | LLM server raises a connection error | Catch-all and flagged; no crash | Pass |
| 6 | CL-02 | `same_line_twice_gives_same_answer` | Classify the same line twice | Same ID and confidence | Pass |
| 7 | CL-02 | `fresh_agents_agree_and_use_temperature_zero` | Two separate agents, request captured | Same ID; temperature 0; strict JSON schema | Pass |
| 8 | CL-03 | `answer_follows_context` | "Interest income" in Finance-costs note vs Revenue note | `PL_7` vs `PL_1`; two LLM calls, not one cache entry | Pass |
| 9 | CL-03 | `context_reaches_the_prompt` | Line with note, section, parent, sign, company | All fields and the template list appear in the prompt | Pass |
| 10 | CL-04 | `no_cache_hit_across_companies` | Same line, two companies | Two LLM calls; same company hits cache | Pass |
| 11 | CL-04 | `no_cache_hit_across_industries` | Same line, two industries | Two LLM calls | Pass |
| 12 | CL-04 | `approved_label_is_per_company` | Label approved for Acme only | Acme: approved, no LLM call; other company: not approved | Pass |
| 13 | – | `approve_rejects_id_outside_catalogue` | Approve a PL line with `BS_1` | `ValueError` | Pass |
| 14 | CL-05 | `new_adapter_does_not_reuse_old_cache` | Shared cache, adapter v1 then v2 | v2 asks the model again; no stale answer | Pass |
| 15 | CL-05 | `changed_catalogue_does_not_reuse_cache` | Template description edited | Different cache key | Pass |
| 16 | CL-06 | `clear_winner_is_quick_accepted_without_llm` (4 inputs) | Income tax expense, Raw materials, Selling and distribution, Other income | `PL_8`, `PL_4`, `PL_6`, `PL_1`; method quick accept; zero LLM calls | Pass ×4 |
| 17 | CL-06 | `unclear_line_is_not_quick_accepted` | "Finance costs" | LLM is called | Pass |
| 18 | CL-06 | `quick_accept_can_be_disabled_for_evaluation` | Quick accept off | LLM is called even for a clear line | Pass |
| 19 | CL-07 | `low_confidence_goes_to_catch_all_and_run_needs_review` | Confidence 0.79 | `PL_6`, flagged, run `needs_review`; reason names the model's pick | Pass |
| 20 | CL-07 | `confidence_at_threshold_is_accepted` | Confidence exactly 0.80 | Accepted, not flagged | Pass |
| 21 | CL-07 | `clean_batch_is_ok_and_counts_llm_calls` | Two lines, one quick-accepted | Run `ok`; 1 LLM call | Pass |
| 22 | CL-08 | `thinking_is_off_in_the_request` | Capture the request body | `enable_thinking: False` | Pass |
| 23 | CL-08 | `answer_with_thinking_text_or_extra_fields_is_rejected` | `<think>…` prefix; extra `thinking` field | Both rejected to catch-all | Pass |
| 24 | CL-08 | `answer_schema_has_exactly_the_three_fields` | Inspect schema | `template_id`, `confidence`, `reason`; no extras allowed | Pass |
| 25 | CL-09 | `never_exceeds_fixed_sequence` | Worst case: bad reply, every step reached | ≤ 6 steps; exactly 1 LLM call (no retry) | Pass |
| 26 | CL-09 | `steps_run_in_order` | Trace of an LLM-answered line | context → fast path → shortlist → quick accept → llm → catch-all check | Pass |
| 27 | PL/BS | `table_code_selects_catalogue_and_allowed_ids` | BS classifier | Allowed IDs are `BS_1`–`BS_8` | Pass |
| 28 | PL/BS | `bs_quick_accept_and_llm_paths` | "Share capital"; "Property, plant and equipment" | `BS_7` with no LLM call; `BS_3` via LLM | Pass |
| 29 | PL/BS | `bs_low_confidence_…_left_unmapped_and_flagged` | BS line, confidence 0.4 | `template_id = None`, flagged (BS has no catch-all) | Pass |
| 30 | PL/BS | `pl_line_rejected_by_bs_classifier` | PL line sent to BS classifier | `ValueError` | Pass |
| 31 | PL/BS | `mixed_catalogue_is_refused` | PL and BS templates together | `ValueError` | Pass |
| 32 | Shortlist | `lexical_embedder_ranks_obvious_matches_first` | "Income tax expense"; nonsense words | `PL_8` first; all-zero scores for nonsense | Pass |

Rows 4 and 16 expand to several test runs, which is why 32 rows make 39 passed tests.

Server-client tests added with the llama.cpp backend (`OpenAICompatClient`, no server needed): a real connection failure falls back to the flagged catch-all instead of raising (httpx errors are not `OSError`, which was a bug found and fixed here); one pooled connection set is reused; the health check uses `/health` at the server root and falls back to `/v1/models`; an unreachable server is reported unhealthy; the request carries the JSON schema and the token limit.

Single-flight tests (concurrent identical lines, added after the load tests exposed the problem, section 4.2): eight simultaneous identical lines make one model call and share the answer; the shared answers are complete and stay within the step limit; different lines are not merged; the same text for a different company is not merged; once the call ends later requests hit the cache and nothing stays registered; a failed model call is shared too and does not leave waiters hanging; a low-confidence answer is shared as the flagged catch-all. One service-level test sends eight identical HTTP requests and checks that the model ran once.

Answer-cache tests: the cache is bounded and evicts the least recently used entry; hits and misses are counted but membership checks are not; entries expire after the TTL; it stays consistent under 8 threads hammering it; a size below 1 is refused; the classifier uses it by default; a repeated query makes one model call and counts hits; a small cache evicts old answers so they are asked again; **a model failure is not cached, so the next request retries** (a bug found while building this: a transient server error used to be cached as a flagged fallback); a deterministic low-confidence answer is cached.

Metrics tests (service): requests, admitted answers and cache hits are counted correctly; rejected requests are counted with their reason (`queue_full`, `timeout`, `too_large`, `not_ready`) and admitted plus rejected equals everything sent; the Prometheus text exposes the counters, gauges and the latency histogram; metrics work before the model is ready; PL and BS share one bounded cache; a batch counts as one request but one answer per line.

### 3.2 Online scenarios (real model, no stand-in)

"Online" here means the real Qwen model is actually called. **Hugging Face backend, `Qwen/Qwen2.5-1.5B-Instruct` on CPU, quick accept switched off so the model alone is measured**: `CLASSIFIER_HF=1 python -m pytest tests/test_classifier.py -v -k hf` → **7 passed, 1 failed** in 4 min 22 s.

| # | Test | Scenario | Expected | Actual | Result |
|---|---|---|---|---|---|
| 1 | `hf_reply_is_valid_json_with_allowed_id` | Nonsense line ("gibberish xyzzy") | Valid JSON and an allowed ID, no parse error | Valid reply, allowed ID | Pass |
| 2 | `hf_is_deterministic` | Same line classified by two fresh agents | Identical result | Identical | Pass |
| 3 | `hf_bs_table_only_returns_bs_ids` | BS line "Amounts owing to suppliers" | A `BS_*` ID or unmapped | BS ID or unmapped | Pass |
| 4 | `hf_pl_lines[PL_8]` | "Income tax expense" | `PL_8` | `PL_6` | **Fail** |
| 5 | `hf_pl_lines[PL_4]` | "Raw materials and consumables used" | `PL_4` | `PL_4` | Pass |
| 6 | `hf_pl_lines[PL_7]` | "Interest expense", Finance costs note | `PL_7` | `PL_7` | Pass |
| 7 | `hf_pl_lines[PL_5]` | "Depreciation of plant and equipment" | `PL_5` | `PL_5` | Pass |
| 8 | `hf_pl_lines[PL_1]` | "Sale of Goods", Revenue note | `PL_1` | `PL_1` | Pass |

Test 4 is a model-quality miss, not a code defect: in normal operation this line is quick-accepted to `PL_8` and never reaches the model.

**Local-server backend: llama.cpp `llama-server`, Qwen2.5-1.5B-Instruct Q4_K_M (4-bit GGUF), CPU, quick accept off**: `CLASSIFIER_LLM_URL=http://127.0.0.1:8080/v1 python -m pytest tests/test_classifier.py -v -k live` -> **4 passed, 1 failed** in 18 s.

| Test | Scenario | Expected | Actual | Result |
|---|---|---|---|---|
| `live_model_pl_lines[PL_1]` | Sale of Goods, Revenue note | `PL_1` | `PL_1` | Pass |
| `live_model_pl_lines[PL_3]` | Defined contribution superannuation expense | `PL_3` | `PL_6` | **Fail** |
| `live_model_pl_lines[PL_6]` | Taxation Services, Auditors' remuneration | `PL_6` | `PL_6` | Pass |
| `live_model_pl_lines[PL_7]` | Interest expense, Finance costs note | `PL_7` | `PL_7` | Pass |
| `live_model_pl_lines[PL_5]` | Depreciation of plant and equipment | `PL_5` | `PL_5` | Pass |

The superannuation miss also occurs with the Hugging Face model (section 3.4), so it is a property of the 1.5B model, not of the backend.

### 3.3 Overall test tally

| Group | Tests | Passed | Failed | Not run |
|---|---|---|---|---|
| Offline: classifier (stand-in model; includes server-client, single-flight and cache tests) | 61 | 61 | 0 | - |
| Offline: HTTP service (stand-in model, faked llama-server; includes metrics tests) | 39 | 39 | 0 | - |
| Offline: MLflow tracking (fake client, plus one test on a real MLflow store) | 35 | 35 | 0 | - |
| Online, Hugging Face (real model, CPU) | 8 | 7 | 1 | - |
| Online, llama.cpp server (real 4-bit model, CPU) | 5 | 4 | 1 | - |
| Online, service on the real Hugging Face model (`CLASSIFIER_HF=1`) | 1 | - | - | 1 |
| **Total** | **149** | **146** | **2** | **1** |

### 3.4 Evaluation on the sample report

`python scripts/classify.py --backend hf` on the 14 labelled lines in `db/samples.db` (7 statement lines, 7 note lines). Reference labels come from the solution document's worked example.

| Line | Expected | Predicted | Confidence | Method | |
|---|---|---|---|---|---|
| Revenue | PL_1 | PL_1 | 1.00 | llm | ✓ |
| Other income | PL_1 | PL_1 | 0.54 | quick accept | ✓ |
| Changes in inventories of finished goods and WIP | PL_6 | PL_6 | 0.95 | llm | ✓ |
| Raw materials and consumables used | PL_4 | PL_4 | 0.82 | quick accept | ✓ |
| Selling and distribution expenses | PL_6 | PL_6 | 0.66 | quick accept | ✓ |
| Auditors' Remuneration | PL_6 | **PL_7** | 0.95 | llm | ✗ |
| Bad and doubtful debt expenses | PL_6 | PL_6 | 0.62 | quick accept | ✓ |
| Revenue / Sale of Goods | PL_1 | PL_1 | 1.00 | llm | ✓ |
| Revenue / Service income | PL_1 | PL_1 | 0.59 | quick accept | ✓ |
| Other Income / Gain on sale of non-current assets | PL_1 | PL_1 | 0.53 | quick accept | ✓ |
| Other Income / Miscellaneous income | PL_1 | PL_1 | 0.54 | quick accept | ✓ |
| Expenses / Defined contribution superannuation expense | PL_3 | **PL_6** | 0.95 | llm | ✗ |
| Expenses / Auditing Services | PL_6 | PL_6 | 1.00 | llm | ✓ |
| Expenses / Taxation Services | PL_6 | PL_6 | 0.95 | llm | ✓ |

**Top-1 accuracy 12/14 = 86 %**, 7 LLM calls, run status `ok`.

For comparison, the same run with **no model** (shortlist only) classified 11/14 correctly by quick accept or catch-all fallback, but flagged 7 lines for review. With the model, those lines are decided, at the cost of two wrong answers that are *not* flagged.

**Same evaluation through llama.cpp (Q4_K_M, `--backend server`)**: **10 / 14 = 71 %**, 7 LLM calls, run status `ok`. The 7 quick-accepted lines are identical and correct. Of the 7 lines answered by the model, 3 were right and 4 wrong:

| Line | Expected | Hugging Face (fp32) | llama.cpp (4-bit) |
|---|---|---|---|
| Revenue | PL_1 | PL_1 | PL_1 |
| Changes in inventories of finished goods and WIP | PL_6 | PL_6 | **PL_4** (wrong) |
| Auditors' Remuneration | PL_6 | **PL_7** (wrong) | **PL_7** (wrong) |
| Revenue / Sale of Goods | PL_1 | PL_1 | **PL_2** (wrong) |
| Expenses / Defined contribution superannuation expense | PL_3 | **PL_6** (wrong) | **PL_6** (wrong) |
| Expenses / Auditing Services | PL_6 | PL_6 | PL_6 |
| Expenses / Taxation Services | PL_6 | PL_6 | PL_6 |

Quantising to 4 bits cost two additional correct answers on this tiny sample (12/14 to 10/14). With 14 lines this is indicative only, but it matches the design's warning to evaluate the exact quantised file that will be served (EV-04). The two models share the same weaknesses (Auditors' Remuneration, superannuation); the 4-bit file adds two more errors, again at confidence 0.90-0.95.

### 3.5 Inference time per line (Hugging Face, CPU)

Measured with `Qwen/Qwen2.5-1.5B-Instruct` (bf16 weights on disk, computed in fp32 on CPU), greedy decoding, guided JSON, quick accept switched off so every line goes through the model. Machine: Intel CPU (family 6, model 186), 16 logical cores, PyTorch using 10 threads, no GPU. One process, one line at a time, no batching.

| Stage | Time |
|---|---|
| Model load (once per process, weights already on disk) | 12.7 s |
| First classification (includes one-off build of the JSON-enforcer vocabulary) | 22.2 s |
| **Steady state, LLM path: mean per line** | **23.2 s** |
| Steady state, LLM path: median | 22.0 s |
| Steady state, LLM path: min / max | 15.0 s / 38.7 s |
| Quick-accept path (no LLM) | 0.1 ms |

Per-line timings (n = 7, after the first call):

| Line | Time | Predicted |
|---|---|---|
| Auditors' Remuneration | 19.0 s | PL_7 |
| Finance costs | 38.7 s | PL_6 |
| Defined contribution superannuation expense | 22.2 s | PL_6 |
| Depreciation and amortisation expense | 15.9 s | PL_5 |
| Selling and distribution expenses | 29.4 s | PL_6 |
| Sale of Goods | 22.0 s | PL_1 |
| Income tax expense | 15.0 s | PL_6 |

Notes:

- **Roughly 23 s per LLM-classified line** on CPU. The spread (15–39 s) comes from the length of the generated reason text, since decoding time grows with the number of generated tokens, and from the guided-JSON filter being applied at every token.
- **Quick accept is effectively free** (0.1 ms), so the share of lines it decides directly sets the average cost: on the 14-line sample, half the lines were quick-accepted, so the run costs 7 model calls, about 2.7 minutes of inference plus the 12.7 s load.
- This is a single measurement run on one machine, so treat the figures as indicative. The load time and first-call overhead are paid once per process, not per line.
- Because quick accept is turned off here, the predicted labels in this timing table are not the pipeline's normal outputs; for example "Income tax expense" is answered by the model (`PL_6`) here but is normally quick-accepted to `PL_8`.

## 4. Serving: load the model once, answer requests as they arrive

`services/classifier_api.py` wraps the classifier in a FastAPI service so the model is loaded **once per process at startup**, not per request and not per script run.

```powershell
$env:HF_HOME="F:/hf_cache"; $env:HF_HUB_OFFLINE="1"; $env:CLASSIFIER_CACHE_DIR="F:/hf_cache"
uvicorn services.classifier_api:app --host 0.0.0.0 --port 8000
```

| Aspect | Behaviour |
|---|---|
| Startup | Load weights, build the JSON-enforcer vocabulary, run one warm-up generation, then report ready. Measured (CPU, 1.5B): model load 21.1 s, warm-up 22.1 s, **ready in 43.2 s** |
| Per request | No model load. `model_load_count` stayed at 1 after 7 real requests |
| Probes | `GET /healthz` (liveness, always 200), `GET /readyz` (503 until loaded and warm) |
| Endpoints | `POST /v1/classify`, `POST /v1/classify/batch`, `POST /v1/approve`, `GET /v1/info` |
| Concurrency | Inference runs off the event loop; a lock allows one generation at a time (the model is not thread-safe). Quick-accepted and cached lines are answered without waiting for the model |
| Back-pressure | More than `CLASSIFIER_MAX_QUEUE` (default 32) requests in flight returns 503 with `Retry-After`, not an unbounded backlog |
| Timeout | `CLASSIFIER_REQUEST_TIMEOUT_S` (default 180 s) returns 504 |
| Traceability | `X-Request-ID` echoed or generated on every response; one access-log line per request |
| Configuration | Environment variables `CLASSIFIER_*` or a `.env` file (`MODEL`, `ADAPTER`, `CACHE_DIR`, `BACKEND`, `LLM_URL`, ...) |
| Scaling | One process holds one copy of the weights. Scale by running more replicas behind a load balancer, not more uvicorn workers in one container |
| Backends | `CLASSIFIER_BACKEND=hf` (in-process Transformers, default) or `server` (a vLLM / llama.cpp / Ollama server over HTTP; in that case the model's own server owns loading) |

Measured on the running service (real Qwen2.5-1.5B-Instruct, CPU, same machine as section 3.5):

| Request | Latency |
|---|---|
| Finance costs (LLM) | 40.1 s |
| Auditors remuneration (LLM) | 22.8 s |
| Bank charges (LLM) | 24.6 s |
| Bank charges and fees (LLM) | 25.2 s |
| Staff training costs (LLM) | 30.8 s |
| Interest on bank loans (quick accept) | 0.2 s |
| Income tax expense (quick accept) | 0.2 s |

Per-request latency is unchanged from section 3.5 (about 23-31 s for a line that reaches the model; the 40 s outlier was the first request of a freshly started process). The saving is that the 12.7-21 s load and the warm-up are paid once at startup, not by each client. Most of the per-request time is the model writing its free-text `reason`; shortening or dropping that field is the obvious next optimisation, not yet applied.

Service tests (`tests/test_classifier_api.py`, 39 passed, 1 optional real-model test skipped by default) cover: load once at startup and never per request, one model shared by both tables, thread-safe idempotent `load()`, readiness 503 before and 200 after startup, request IDs, quick accept without a model call, BS routing, caching, batch rules, approve fast path, input validation (422/413), serialised model calls under 6 concurrent requests, quick accept not blocked by a busy model, back-pressure 503 with recovery, and 504 on timeout. Five further tests cover the llama.cpp-style server backend with a faked server: readiness follows the model server's health (up, down, recovered), parallel requests actually overlap in the server, a dead server gives a flagged catch-all instead of an error, and a missing URL is refused.

### 4.1 llama.cpp as the model server

llama.cpp's `llama-server` holds the model and the classifier service calls it over HTTP (`CLASSIFIER_BACKEND=server`). The server loads the model once, shares one copy of the weights between all callers and decodes several requests at once.

**Setup used here** (the model came from the already-downloaded Hugging Face weights, so nothing large had to be downloaded):

1. llama.cpp release b13101, CPU x64 build (26 MB), unpacked to `F:\llama.cpp\bin`.
2. Convert the Hugging Face weights to GGUF with llama.cpp's `convert_hf_to_gguf.py` (sparse checkout of the b13101 tag; needs `pip install sentencepiece`): 3.1 GB f16 file, under a minute.
3. Quantise with `llama-quantize.exe ... Q4_K_M`: **935 MiB**, 17 s.
4. `scripts/run_llama_server.ps1 -Parallel 4 -Threads 8` starts the server with 4 slots of 1024 tokens each.
5. `CLASSIFIER_BACKEND=server CLASSIFIER_LLM_URL=http://127.0.0.1:8080/v1 uvicorn services.classifier_api:app --port 8000`.

**Measured, same machine, same base model (Qwen2.5-1.5B-Instruct), CPU only**

| Metric | Hugging Face in-process (fp32) | llama.cpp server (Q4_K_M) |
|---|---|---|
| Model file | 3.1 GB (bf16 safetensors) | 0.94 GB |
| Model memory (resident) | 6.9 GB | **1.9 GB** |
| Time to load the model | 12.7-21 s | **1.5 s** |
| Service ready | 38-43 s (includes a 21 s warm-up) | **0.4 s** (no weights in the API process; API process memory 0.07 GB) |
| One LLM-classified line (mean, n = 7-8) | 23.2 s | **3.1 s** (2.7-3.3 s) |
| Throughput, one request at a time | 2.6 lines/min | **19.5 lines/min** |
| 4 simultaneous requests | 88 s for the last one; 2.7 lines/min | **4.4 s** for the last one; **53-55 lines/min** |
| 8 simultaneous requests (4 slots) | not measured | 8.3 s; 57 lines/min |
| Quick-accept line during a model call | 368 ms | 465 ms (through the API) |
| Accuracy on the sample report | 12 / 14 | 10 / 14 |

**Precision comparison: the same model at three precisions** (all CPU, all greedy decoding, guided JSON, quick accept off for the timings)

llama.cpp is an inference engine, not a quantisation engine: it runs full-precision GGUF files as well. Quantisation (`llama-quantize`) is an optional extra step. The f16 file is what the converter writes before quantising (`--outtype f16`; `--outtype bf16` keeps the original bf16 exactly but is only fast on CPUs with bf16 instructions). Start it with `.\scripts\run_llama_server.ps1 -Model F:\models\qwen2.5-1.5b-instruct-f16.gguf`.

| | Hugging Face fp32 (in-process) | llama.cpp f16 | llama.cpp Q4_K_M (4-bit) |
|---|---|---|---|
| Model file | 3.1 GB (bf16 safetensors) | 3.1 GB | 0.94 GB |
| Model memory (resident) | 6.9 GB | 3.3-3.4 GB | 1.9 GB |
| One LLM-classified line (mean) | 23.2 s | 7.8 s (5.3-9.9 s) | 3.1 s |
| Throughput, one at a time | 2.6 lines/min | 7.7 lines/min | 19.5 lines/min |
| 4 simultaneous requests | last done at 88 s | last done at 9.9 s; 24 lines/min | last done at 4.4 s; 53 lines/min |
| 8 simultaneous (4 slots) | not measured | 19.6 s; 24.5 lines/min | 8.3 s; 57 lines/min |
| Sample report accuracy | 12 / 14 | 11 / 14 | 10 / 14 |

**Original precision (bf16), no quantisation, no format change.** Qwen2.5 is published in bf16. Converting with `--outtype bf16` copies every weight unchanged (the converter logs `torch.bfloat16 --> BF16` for each tensor), so this is the original model's 16-bit values exactly; f16 is a different 16-bit format and rounds them. Convert once from the downloaded weights, then serve:

```powershell
python F:\llama.cpp\src\convert_hf_to_gguf.py <hf-snapshot-folder> --outfile F:\models\qwen2.5-1.5b-instruct-bf16.gguf --outtype bf16
.\scripts\run_llama_server.ps1 -Model F:\models\qwen2.5-1.5b-instruct-bf16.gguf -Parallel 4 -Threads 8
```

| llama.cpp, CPU (i7-13620H, 8 threads, 4 slots) | f16 | bf16 (original) |
|---|---|---|
| Model memory | 3.3-3.4 GB | 3.35-3.43 GB |
| One LLM-classified line (mean) | 7.8 s | 8.3 s (5.8-9.9 s) |
| Throughput, one at a time | 7.7 lines/min | 7.2 lines/min |
| 4 simultaneous (last one done) | 9.9 s; 24 lines/min | 9.1-10.7 s; 24 lines/min |
| 8 simultaneous (4 slots) | 19.6 s; 24.5 lines/min | 18.2 s; 26.4 lines/min |
| Sample report accuracy | 11 / 14 | 11 / 14 (identical answers, same three misses) |

bf16 and f16 behave the same on this machine, within run-to-run noise. This CPU has no native bf16 instructions, so llama.cpp converts as it computes; a CPU with AVX512-BF16 or AMX, or a GPU, would be expected to run bf16 faster, but that was not tested here.

Reading the table: moving from Hugging Face to llama.cpp at the same f16 quality already gives about 3x per line and 2x less memory; 4-bit adds roughly another 2.5x speed and 1.8x less memory at a cost in accuracy. The accuracy differences (12, 11, 10 of 14) are one line apart each and the sample is tiny, so they show a direction, not a measured loss. Note the f16 run differs from the fp32 run on two lines in opposite directions ("Sale of Goods" correct, "Changes in inventories" wrong), which is numerical noise between two different engines at different precision, not a systematic effect.

Measured through the API: 4 concurrent requests finished after 3.7, 3.7, 4.1 and 4.4 s (total 4.4 s), and 8 simultaneous requests all returned 200 with the queue limit at 16.

How to read it:

- **The speed-up (about 7.5x per line, about 20x throughput under 4 concurrent requests) comes from the engine and the 4-bit file, not from a different model.** It is the same base model. llama.cpp's CPU kernels and 4-bit weights need far less memory traffic, and `llama-server` decodes the 4 slots together, so four requests at once cost only about 1.5x the time of one.
- **Accuracy dropped** from 12/14 to 10/14 on the sample (section 3.4). With 14 lines this is not a reliable estimate, but the 4-bit file must be re-evaluated on a larger labelled set before it is adopted (EV-04).
- Parallelism has a ceiling: 8 requests on 4 slots took about twice as long as 4, so throughput flattens near 55-57 lines/min on this CPU. More slots add little once the cores are busy; more throughput needs more cores, more replicas or a GPU.
- The timings are single runs on one machine; the 2-simultaneous case varied between 3.7 and 5.5 s between its two runs.

### 4.2 Concurrent traffic: many different requests at the same time

Goal: handle many requests with different inputs arriving at once, and use the CPU well. Setup for every number below: llama.cpp `llama-server` with the **bf16 (original precision, unquantised)** Qwen2.5-1.5B-Instruct, 8 threads, i7-13620H CPU (no GPU), one API process unless stated. Load generator: `scripts/loadtest.py` (closed loop; every line is made unique so the cache never hides the work). Times are wall-clock for the whole burst.

**Run-to-run variation is large on this laptop CPU.** The same configuration repeated gave 41.8 to 54.4 s (1 API worker) and 42.2 to 51.5 s (4 workers) for the same 16 requests; an earlier 8-slot run of 16 requests took 46.4 s and a later one 28.9 s. Treat differences smaller than about 25-30 % as noise, and read the trends, not single numbers.

#### A. A burst of N different lines at the same instant (the core scenario)

Baseline: one line at a time takes **about 10.2 s per line** (8 lines in 81.5 s), no matter how many slots exist.

| Burst of N different lines | One at a time (N x 10.2 s) | 4 slots: wall | speedup | 8 slots: wall | speedup |
|---|---|---|---|---|---|
| 1 | 10 s | 9.2 s | 1.1x | 9.4 s | 1.1x |
| 2 | 20 s | 13.5 s | 1.5x | 12.7 s | 1.6x |
| 4 | 41 s | 13.4 s | 3.0x | 14.1 s | 2.9x |
| 8 | 82 s | 24.2 s | 3.4x | 17.4 s | 4.7x |
| 16 | 163 s | 47.4 s | 3.4x | 28.9 s | 5.6x |
| 32 | 326 s | 95.8 s | 3.4x | 60.1 s | 5.4x |

Throughput once saturated: **about 20 lines/min with 4 slots, 32-33 lines/min with 8 slots**, against 5.9 lines/min one at a time. No request failed in any burst (all 200).

What it means:

- **Parallel decoding works.** Four different lines sent together finish in 13.4 s, about the time of one and a half lines, not four. The server decodes all active slots together in one batch.
- **Efficiency per slot:** speedup divided by slots is about **85 % for 4 slots** (3.4x of 4) and about **70 % for 8 slots** (5.6x of 8). Past the slot count nothing improves: 8, 16 and 32 requests on 4 slots all run at the same ~20 lines/min, because the extra requests wait their turn.
- **Slots are limited by the CPU, not by memory.** Going from 4 to 8 slots gave about 1.6x throughput, not 2x, since all slots share the same cores.
- **Latency is the price of a burst.** Each request still takes about 10 s of its own decoding, plus waiting in the queue. In the burst of 32 on 8 slots the median request finished after 40.6 s and the slowest after 60 s, against 10 s if it had been alone. Throughput rises, individual latency under load rises too.
- **Memory efficiency:** the server held **3.35 GB with 4 slots (3.4-3.5 GB under load) and 3.5-3.7 GB with 8 slots**. Giving each concurrent request its own model copy (the multiple-workers-each-load-a-model approach) would need about 3.4 GB x N, so 8 concurrent requests would cost about 27 GB. Sharing one model across slots needs about 7x less memory for the same concurrency.

#### B. Slots, API workers and what scales

| Test (16 different lines at once, model-bound) | Wall | Lines/min |
|---|---|---|
| 1 slot | 167.9 s | 5.7 |
| 2 slots | 84.7 s | 11.3 |
| 4 slots | 55.6 s | 17.3 |
| 8 slots | 46.4 s | 20.7 (a later run measured 28.9 s) |
| 4 slots, 1 API worker (4 runs) | 54.4, 46.6, 41.8 s | 17.6 to 23.0 |
| 4 slots, 2 API workers (1 run) | 45.5 s | 21.1 |
| 4 slots, 4 API workers (3 runs) | 45.7, 51.5, 42.2 s | 18.6 to 22.7 |

- **Slots are the lever.** Throughput roughly doubles from 1 to 2 to 4 slots, then flattens as the CPU saturates.
- **API workers make no measurable difference for model-bound traffic.** The ranges for 1 and 4 workers overlap completely. The API process only forwards requests; the model server does the work. An extra API worker costs about 0.1 GB and buys nothing here. Add API workers only if the API layer itself becomes the bottleneck (next table), or for isolation.

| Test (clear lines, no model call, 600 requests, 64 in flight) | Requests/s |
|---|---|
| 1 API worker, 1 load generator | 100 |
| 2 API workers, 1 load generator | 103 |
| 4 API workers, 1 load generator | 103 |
| 1 API worker, **2** load generators at once | **183** combined |
| 4 API workers, **2** load generators at once | **185** combined |

The first ceiling of about 100 requests/s was the single load generator, not the service: two generators together reached 183-185. Beyond that the shared machine's CPU is the limit (generators, API and model server all run on the same cores), and 4 workers did not beat 1. A request that needs no model call is about 300 times cheaper than one that does (100+ requests/s against 0.3 requests/s).

#### C. Mixed traffic (a realistic report: most lines are clear matches)

60 requests, 16 in flight, 2 API workers, 4 slots, about 77 % clear lines (quick accept) and 23 % lines that need the model:

| | Run 1 | Run 2 |
|---|---|---|
| Wall time | 58.5 s | 51.9 s |
| Throughput | 61.5 lines/min | 69.4 lines/min |
| Median latency | **0.07 s** | **0.07 s** |
| 95th percentile | 43.2 s | 35.0 s |

Throughput is about **3x that of all-model traffic (21 lines/min)**, and clear lines are not stuck behind slow ones: the median request is answered in 70 ms. The 95th percentile is the model-bound lines. Quick accept is the biggest efficiency win in the whole design: every line it decides is a model call saved.

#### D. Identical lines arriving together (found by the load test, then fixed)

16 identical requests sent at the same moment:

| | Model calls | Wall time |
|---|---|---|
| Before the fix, 1 API worker | **16** | 32.4 s |
| Before the fix, 2 API workers | **16** | 26.7 s |
| After single-flight, 1 API worker | **1** (15 shared its answer) | **4.8-6.6 s** |
| After single-flight, 2 API workers | **2** (one per worker) | 7.1-8.5 s |

The cache could not help because no request had finished yet when the others arrived, so the model computed the same answer 16 times. **Single-flight** (`TemplateClassifier._join_flight`) makes the first request the leader and lets identical concurrent ones wait for its result: **16 calls became 1 and the burst became about 5x faster.** With several API workers each keeps its own in-progress list, so each worker still makes one call (2 workers, 2 calls). Sharing it across workers needs the shared PostgreSQL-backed cache from the design, which is not built.

#### E. Overload and back-pressure

48 different requests at once with the queue limit set to 12 (1 API worker, 4 slots):

| | Result |
|---|---|
| Served | 12 requests (200), latencies 31-46 s |
| Rejected | 36 requests (503) |
| Time to reject | **0.15 s** (maximum 0.17 s) |

Rejected clients get an immediate "busy, retry" answer instead of waiting minutes in an unbounded queue, and the accepted requests are not slowed by an ever-growing backlog. The limit is per API worker, so the total allowed in flight is the limit times the number of workers.

#### Efficiency summary

| Question | Answer from these tests |
|---|---|
| How much does parallel decoding speed up different simultaneous inputs? | 3.4x with 4 slots (85 % efficient), 5.6x with 8 slots (70 % efficient), vs one at a time |
| Cost of that concurrency in memory? | About +0.3 GB for 8 slots on a 3.35 GB model; separate model copies would cost 3.4 GB each |
| Does adding API workers help? | Not for model-bound traffic (runs overlap within noise); only matters if the API layer is saturated |
| What limits throughput? | The CPU cores shared by all slots: about 20 lines/min (4 slots), 32 (8 slots) on this machine |
| Biggest saving available? | Not calling the model: quick accept (about 300x cheaper per line) and single-flight (16 calls to 1) |
| What happens when overloaded? | Fast 503 in 0.15 s for the excess; accepted requests keep their normal latency |
| Expected next step for more throughput | More CPU cores or a GPU, then more replicas of the model server behind a load balancer; a shared cache for cross-worker deduplication |

Test method note: an early attempt to run a second load generator with a Windows process pool re-ran the whole benchmark script in each child and launched duplicate servers; those results were discarded and the check was repeated with plain subprocesses (table B).

### 4.3 Defaults, request tracking and the answer cache

**Defaults now set:** 8 model slots (`scripts/run_llama_server.ps1`, `-Parallel 8`, 1024 tokens of context each) and a queue limit of 32 (`CLASSIFIER_MAX_QUEUE`, per API process). One API worker. Edge shedding (nginx) is not configured yet; nginx 1.28.0 is unpacked at `F:\nginx` and unused. A `.env.example` lists every setting.

**Answer cache** (`LRUCache` in `utilities/classifier.py`): holds every answer the model or the shortlist produced, keyed by the normalised text, the full context, company, industry, model, adapter, catalogue and embedder version, so a changed model or catalogue never reuses old answers. Bounded (`CLASSIFIER_CACHE_MAX_ENTRIES`, default 10,000, least recently used evicted), optional expiry (`CLASSIFIER_CACHE_TTL_S`, default 0 = none), thread-safe, shared by the PL and BS classifiers, with hit, miss and eviction counts. It is **per process**: API workers and replicas do not share it, so a shared store (the PostgreSQL cache in the design, or Redis) is still needed for that. Answers from a model failure are never cached.

**Request tracking** (`services/metrics.py`): `GET /v1/stats` (JSON) and `GET /metrics` (Prometheus text) report requests by path and status, requests admitted and rejected with the reason, how every answer was produced, in-flight now and peak, latency percentiles and histogram, and the cache counters. A rejection is also logged at WARNING with its request ID. Counters are per process.

**Live run on the real model** (bf16, original precision; llama.cpp 8 slots; queue limit 32; one API worker; cache on):

| Phase | Result |
|---|---|
| 1. 40 different lines, 16 at once (mostly clear lines) | 34 decided by the shortlist, 6 by the model; 29.7 s; median latency 0.055 s |
| 2. The same 40 lines again | **40 of 40 from the cache; 0.18 s** (about 160x faster than phase 1) |
| 3. 16 identical lines at the same instant | **1 model call, 15 shared its answer**; 6.6 s (16 calls took 32 s before single-flight) |
| 4. Overload: 64 different model-bound lines at once | **32 served, 32 rejected (503)**; the rejected were answered in **0.17 s**; served requests took 41-59 s |
| 5. Back to normal: 8 different lines | all served, 17.2 s, so the service recovered at once |

The service's own accounting after the run (`/v1/stats`) matches the traffic sent exactly:

| Counter | Value | Check |
|---|---|---|
| Requests to `/v1/classify` | 168 | 40 + 40 + 16 + 64 + 8 |
| Admitted / rejected | **136 / 32** (reject rate 19 %) | 136 + 32 = 168 |
| Rejected by reason | `queue_full`: 32 | the 64 - 32 of phase 4 |
| Status codes | 200: 136 classifications, 503: 32 | |
| Answers by method | quick_accept 34, llm 47, cache 40, shared_in_flight 15 | sums to the 136 admitted |
| Model calls | 47 | 6 + 1 + 32 + 8 |
| Answered without the model | **65 %** | quick accept, cache and shared |
| In flight peak | 32 | equals the limit, never exceeded |
| Cache | 81 entries, 40 hits, 96 misses, 0 evictions | |
| Latency | median 0.013 s, p95 54.8 s, p99 62.0 s | the model-bound lines |

How to read it: **65 % of the answers needed no model call**, and the cache alone made a repeated report about 160 times faster. The queue limit did what it should: the in-flight count stopped at exactly 32, the excess was refused in 0.17 s, and the requests that were accepted finished normally.

### 4.4 MLflow tracking

`services/tracking.py` logs the classification component to MLflow. It is off by default and switched on with `CLASSIFIER_MLFLOW_TRACKING_URI` (for example `sqlite:///mlflow.db`, or `http://host:5000` for a tracking server). View it with `.\scripts\run_mlflow_ui.ps1`, then open the experiment `template-classifier`. One MLflow run is created per API process.

**What is logged**

| Kind | Content |
|---|---|
| Parameters (22) | model, backend, model-server URL, **model slots** (read from the server), queue limit, timeouts, cache size and TTL, catalogue versions, confidence threshold, quick-accept settings, configured API workers (`CLASSIFIER_API_WORKERS`), process id, tracking settings |
| Artifacts, once | `system_prompt.txt` and `templates.json`: the fixed part of every prompt, so it is not repeated per request |
| Artifacts, per flush | `requests/requests-NNNNN.json`, one table per flush with one row per request (columns below) |
| Per-request metrics (x axis = request number) | `request_latency_ms`, `model_ms`, `tokens_per_s`, `prompt_tokens`, `completion_tokens`, `confidence` |
| Per-flush metrics (x axis = flush number) | requests total, admitted, rejected, reject rate, in flight and peak, queue limit, latency p50 / p95 / p99 / max, answers by method (`answers_llm`, `answers_cache`, ...), model calls, share answered without the model, needs-review count, HTTP status counts, rejections by reason, cache entries / hits / misses / evictions / hit rate, **model slots busy (mean and max) and utilisation**, and the tracker's own dropped / error counters |

Request table columns: time, request id, endpoint, batch index, HTTP status, rejection reason, table, company, industry, **the requested text** (label, note title, section, parent line, parent template, sign), **the result** (template id and name, confidence, method, needs-review, the model's reason), latency, model time, prompt and completion tokens, tokens per second, requests in flight when it arrived, API process id. Rejected requests get a row too, with the status and reason and no result.

**Time per request.** `latency_ms` is the whole request inside the service. `model_ms` is the time spent inside the model call, which with a shared model server includes waiting for a free slot as well as generating, so `tokens_per_s` (completion tokens divided by that time) is the effective generation speed as the request experienced it. Both are empty for answers that never called the model (quick accept, cache, shared in-flight).

**Workers.** Two figures describe worker use. `slots_busy_mean`, `slots_busy_max` and `slots_utilisation_mean` come from sampling the model server's `/slots` once a second and averaging per flush, so they show how many of the model slots were decoding. `api_workers_configured` and `api_pid` identify the API processes; with several API workers each one logs its own run, named with its process id.

**Design rules**

- **Never slows a request down**: `record()` only puts the event on a bounded queue; a background thread does every MLflow call. A test with an MLflow call that takes 1 s each shows requests are unaffected.
- **Never breaks the service**: MLflow errors are caught and counted, failed uploads are retried at the next flush, and a tracker that cannot even start leaves the service running with tracking off. If the buffer fills, events are dropped and counted (`tracker_dropped`).
- **Rejections are always logged**; accepted requests can be sampled with `CLASSIFIER_MLFLOW_SAMPLE_RATE`.
- **Privacy switch**: `CLASSIFIER_MLFLOW_LOG_TEXT=false` replaces the requested text and the model's reason with short hashes. By default the text is logged, as requested, so it contains whatever line items clients send.
- **MLflow is imported only when tracking is on**, so the service runs without it installed. One request table is written per flush rather than appended to, so the artifact does not grow without bound. At a flush interval of 10 s that is about 8,600 small tables per day on a busy service; use a longer interval or sampling for production volume.

**Live check on the real model** (bf16, 8 slots, queue limit 32; the same traffic as section 4.3), then read back out of MLflow:

| Check | Found in MLflow |
|---|---|
| Request rows | **168**, equal to the 168 requests sent (136 served, 32 rejected) |
| Rows by status | 200: 136, 503: 32 |
| Rows by method | quick_accept 34, llm 47, cache 40, shared_in_flight 15, none (rejected) 32 |
| Rejection reason | `queue_full` on all 32 rejected rows, each with `in_flight` = 32 |
| Per-request latency points | 168 |
| Table parts | 14 (one per flush) |
| Service totals | requests 170, admitted 136, rejected 32, model calls 47, answered without model 65 %, cache hits 40: identical to `/v1/stats` |
| Model slots busy (max, per flush) | 2, 6, 6, 6, 6, 6, 8, 8, ... 8, 5, 8, 8, 8, 0: all **8 of 8** slots in use during the overload, 0 once idle |
| Tracker health | recorded 168, dropped 0, errors 0 |
| MLflow UI | started and served the experiment and run (43 metrics, 22 parameters) |

A sample model-answered row: `Bank charges 6001-13` -> `PL_5`, confidence 0.90, latency 25.9 s, model time 25.9 s, 336 prompt and 62 completion tokens, 2.4 tokens/s while 5 requests were in flight. A sample rejected row: `Staff training costs 6003-32` -> status 503, `queue_full`, 0.2 ms, 32 in flight.

**Measured prompt size.** The logged token counts show a real prompt is about **336 tokens** and an answer about **60 tokens**, so each request needs roughly 400 of the 1024 tokens given to each slot. That replaces the earlier estimate of about 500 + 120 tokens and shows the 1024-token slot context has room to spare.

Notes: the run showed `RUNNING` after the check because the script force-killed the API; a normal shutdown (Ctrl+C or SIGTERM) flushes the buffer and marks the run `FINISHED`, whereas a forced kill can lose up to one flush interval of events and leaves the run open. Installing MLflow 3.18.1 changed some existing packages (python-dateutil 4.0.0 to 2.9.0, certifi, and others); `pip check` reports no conflicts and docling, torch and transformers still import.

## 5. Analysis

**What works**

- The agent logic matches the design: fixed steps, strict schema, safe fallbacks, per-company cache isolation, and PL/BS switching are all covered by passing tests.
- Quick accept did its job on this sample: 7 of 14 lines were decided without the LLM, all correctly. That halves the LLM load on this report.
- Guided decoding held: across the real-model runs the reply was always valid JSON with an allowed ID.
- Determinism held: repeated calls returned identical answers.
- Serving held up under the tests: the model loads once, different requests at the same instant are decoded in parallel (3.4x to 5.6x faster than one at a time), the in-flight count never exceeded the queue limit, excess requests were refused in 0.17 s, and the request and rejection counters matched the traffic sent exactly (section 4.3).
- Not calling the model is the biggest saving: quick accept, the cache and single-flight together answered 65 % of the lines in the mixed live run without a model call.

**What does not work well yet**

- **Confident errors.** Both misses carry confidence 0.95:
  - "Auditors' Remuneration" → `PL_7` (Interest on Borrowings). The small model appears to confuse "remuneration" with a payment on borrowings.
  - "Defined contribution superannuation expense" → `PL_6` instead of `PL_3`. The model did not connect superannuation to the "Wages and Salaries" template, even though its description mentions superannuation.
- Because the model reports high confidence, the 0.80 threshold does not catch them. Model self-reported confidence is a weak signal at this size. The design's other safeguards (reviewer feedback, sign guard in D5, later LoRA training) are the intended mitigations and are not part of this component.
- **Observability.** Requests, rejections, model time, tokens, slot use and cache behaviour are now visible per request and per interval in MLflow (section 4.4).
- **Latency.** About 23 s per LLM-classified line on CPU (mean of 7 timed lines, range 15–39 s), plus a one-off 12.7 s model load; quick-accepted lines cost 0.1 ms (section 3.5). This is a CPU development figure, not a production one.

**Limits of this evidence**

- All timings are from one laptop CPU with no GPU, single runs; repeats of the same configuration varied by 25-30 %, so only trends should be read from them. Server settings (8 slots, 8 threads, 1024 tokens per slot) were chosen by me and only slots 1, 2, 4 and 8 were compared; threads and context size were not tuned and the real prompt length was not measured.
- The answer cache and the in-flight sharing are per process. With several API workers or replicas each keeps its own, so the same line can be classified once per worker.
- Counters are per process too.

- 14 lines from one company is too small to estimate accuracy; one more or fewer miss moves the figure by 7 points.
- The model was used zero-shot with no labelled data, which is the design's Phase 1 (pilot).
- Only the PL table has reference labels. The BS path is tested for plumbing (allowed IDs, fallback), not for accuracy.
- The shortlist uses a word-overlap (TF-IDF) stand-in, not the embedding model named in the design (Qwen3-Embedding-0.6B). The thresholds τ = 0.50 and margin = 0.20 were chosen conservatively by inspecting a handful of labels, not tuned on a labelled set, so the design's ≥ 98 % quick-accept precision target (EV-02) is **not demonstrated**.
- The model is Qwen2.5-1.5B, not the design's Qwen3.5-4B, and runs in fp32 (Hugging Face) or f16 / 4-bit (llama.cpp) rather than the design's 4-bit Qwen3.5.

## 6. Deviations from the solution document

| Design | This implementation | Reason |
|---|---|---|
| Qwen3.5-4B Instruct, 4-bit | Qwen2.5-1.5B-Instruct, fp32 / f16 / 4-bit (compared) | Hardware and disk constraints (8 GB GPU, limited disk) and a slow connection; the 7B model was not downloaded |
| vLLM on GPU, guided JSON | Transformers on CPU with `lm-format-enforcer` | No CUDA build installed; a CUDA PyTorch download was abandoned |
| Qwen3-Embedding-0.6B + PostgreSQL full-text | TF-IDF word overlap | Embedding model not installed |
| vLLM on GPU (production), llama.cpp as CPU fallback | llama.cpp `llama-server` on CPU with a locally converted Q4_K_M GGUF of Qwen2.5-1.5B-Instruct | No GPU build; GGUF converted from the already-downloaded weights because a direct GGUF download was too slow |
| Cache in PostgreSQL | Bounded in-memory LRU cache (per process) with single-flight for concurrent duplicates | Storage is out of scope for this component; a shared store is still needed across workers and replicas |
| Load shedding at the edge | Shedding inside the API (queue limit 32, 503 + Retry-After); nginx 1.28 downloaded but **not configured** | Edge limit depends on the longest acceptable wait, not yet chosen |
| Sign guard, ledger moves | Not included | Belong to D5/D7 |

`lm-format-enforcer`'s own Transformers integration does not import under `transformers` 5.x, so `HFTransformersClient` builds its token filter from the library's core classes instead.

## 7. Recommendations / next steps

1. **Try a larger or newer model** (for example Qwen2.5-3B-Instruct, or the design's Qwen3.5-4B) and re-run the same 14 lines and the 8 real-model tests to measure the effect.
2. **llama.cpp is now implemented and measured** (section 4.1). Next: evaluate the 4-bit file on a larger labelled set, try a higher-precision quantisation (Q5_K_M or Q8_0) to recover the lost accuracy, and tune `--parallel`, `-t` and the per-slot context. vLLM on GPU remains the design's production target and has not been run.
3. **Configure edge load shedding** (nginx or a gateway): total in-flight limit of about 2-3 times the slots, timeouts above the app timeouts, retry and health check on `/readyz`; keep the in-app limit at or above the edge limit as a safety net. Needs the longest acceptable wait to be chosen.
4. **Share the cache across workers and replicas** (Redis or the design's PostgreSQL cache) so repeated and simultaneous identical lines are answered once overall, and scrape every instance's `/metrics`.
5. **Tune the server on the target hardware**: thread count, context per slot (measure the real prompt length), and slots; repeat the burst test several times because single runs vary.
6. **Grow the labelled set** with lines from more companies, including BS lines, so accuracy can be measured beyond 14 lines.
7. **Replace the lexical shortlist** with a real embedding model and tune τ and margin on the labelled set to verify the 98 % quick-accept target.
8. **Address confident errors**: reviewer feedback into `template_examples`, then the LoRA phase from the design. Prompt and description wording changes are also worth measuring.
9. **Add a BS catch-all** template, or decide how unmapped BS lines should be handled downstream.

## 8. Reproducing the results

Run from the repository root. The model must already be downloaded (the cache location below is the one used here).

```powershell
$env:HF_HOME="F:/hf_cache"
$env:HF_HUB_OFFLINE="1"

# offline tests (no model)
python -m pytest tests/test_classifier.py -v

# real-model tests (CPU, several minutes)
$env:CLASSIFIER_HF="1"
python -m pytest tests/test_classifier.py -v -k hf

# sample-report evaluation
python scripts/classify.py --backend hf --cache-dir F:/hf_cache
```

**llama.cpp route** (after the setup in section 4.1). Two terminals, both in the repository root:

```powershell
# terminal 1: model server, original bf16 precision, 8 slots (the script default; its default model file is the 4-bit one)
.\scripts\run_llama_server.ps1 -Model F:\models\qwen2.5-1.5b-instruct-bf16.gguf

# terminal 2: API service (queue limit 32 and the answer cache are the defaults)
$env:CLASSIFIER_BACKEND="server"
$env:CLASSIFIER_LLM_URL="http://127.0.0.1:8080/v1"
$env:CLASSIFIER_MODEL="qwen2.5-1.5b-instruct-bf16"
uvicorn services.classifier_api:app --port 8000
```

Then open http://127.0.0.1:8000/docs, or:

```powershell
$body = @{ table="PL"; label="Bank charges"; company="Acme Pty Ltd" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/v1/classify -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod http://127.0.0.1:8000/v1/stats        # requests, rejections, answer methods, cache
# http://127.0.0.1:8000/metrics  (Prometheus text)

python scripts\loadtest.py --requests 40 --concurrency 16 --mix mixed:0.7   # mostly clear lines
python scripts\loadtest.py --requests 16 --concurrency 16 --mix duplicate   # one model call for 16 identical lines
python scripts\loadtest.py --requests 64 --concurrency 64 --mix llm         # overload: about 32 rejected with 503
```

Real-model tests and the sample evaluation against the model server:

```powershell
$env:CLASSIFIER_LLM_URL="http://127.0.0.1:8080/v1"; $env:CLASSIFIER_LLM_MODEL="qwen2.5-1.5b-instruct-bf16"
python -m pytest tests/test_classifier.py -v -k live
python scripts/classify.py --backend server --llm-url $env:CLASSIFIER_LLM_URL --model $env:CLASSIFIER_LLM_MODEL
```

Track to MLflow (add before starting the API in terminal 2, then watch it in the UI):

```powershell
$env:CLASSIFIER_MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
$env:CLASSIFIER_API_WORKERS="1"                      # informational: logged as a parameter
uvicorn services.classifier_api:app --port 8000       # stop with Ctrl+C so the run is closed cleanly
.\scripts\run_mlflow_ui.ps1                           # in another terminal; open http://127.0.0.1:5000
```

Offline tests for the service and the tracking (no model needed): `python -m pytest tests/test_classifier.py tests/test_classifier_api.py tests/test_tracking.py -q`.

Other options: `--no-quick-accept` sends every line to the model; `--backend none` runs the shortlist only; `--backend server --llm-url <url>` uses a local OpenAI-compatible server.

Output from the LLM is deterministic (greedy decoding), but exact results can vary with the library versions and hardware used.

## 9. Files

| Path | Purpose |
|---|---|
| `utilities/classifier.py` | The D3 classifier, models, embedder and inference clients |
| `tests/test_classifier.py` | Offline, real-model (`CLASSIFIER_HF=1`) and server (`CLASSIFIER_LLM_URL`) tests |
| `services/classifier_api.py` | FastAPI service: model loaded once at startup, probes, classify/batch/approve endpoints |
| `tests/test_classifier_api.py` | Service tests (load once, probes, concurrency, back-pressure) |
| `services/tracking.py` | MLflow tracking: per-request rows, per-request and per-flush metrics, model-slot usage, run parameters; background thread, never blocks requests |
| `tests/test_tracking.py` | Tracking tests (fake MLflow client, service wiring, safety, one real MLflow store) |
| `scripts/run_mlflow_ui.ps1` | Opens the MLflow UI on the tracking store |
| `services/metrics.py` | Request, rejection, answer-method, latency and cache counters; Prometheus text and JSON |
| `.env.example` | Every service setting with the defaults used here (queue limit 32, cache size) |
| `scripts/loadtest.py` | Load generator: burst, mixed, quick-only and duplicate traffic; latency percentiles and throughput |
| `scripts/run_llama_server.ps1` | Starts llama.cpp `llama-server` (parallel slots, threads, context per slot) |
| `scripts/classify.py` | Evaluation on the sample statement against labelled templates |
| `db/templates.db`, `db/samples.db` | Template catalogue and labelled sample (built by `scripts/build_sample_db.py`) |
