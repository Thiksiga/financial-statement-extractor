# AI Component (D3) – Implementation and Results Report

Template classification for the financial-statement extraction pipeline: assigns each statement or note line to a Template ID (`PL_1`–`PL_8` for the Profit & Loss table, `BS_1`–`BS_8` for the Balance Sheet table).

This report describes what was built, how it was tested, what the results show, and what is still open. It covers the AI component only; extraction, the ledger, checks and storage are out of scope here.

## 1. Summary

| Item | Result |
|---|---|
| Component | D3 GenAI gateway (section 8 of the solution document) |
| Model used in this run | `Qwen/Qwen2.5-1.5B-Instruct`, fp16 weights, **CPU only**, zero-shot |
| Offline unit tests | **39 passed** (CL-01 to CL-09, PL/BS switching, embedder) |
| Real-model tests | **7 passed, 1 failed** (8 total) |
| Sample-report evaluation | **12 / 14 correct (86 %)**, 7 LLM calls |
| Quick-accept (no LLM) on the sample | 7 / 7 correct |
| LLM-answered lines on the sample | 5 / 7 correct |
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
- **Bounded.** The step trace is asserted to stay within the fixed sequence; an unusable reply never triggers a second call.
- **BS catch-all.** The BS catalogue has no catch-all template. A low-confidence BS line is left unmapped (`template_id = None`) and flagged.

### Inference backends

| Backend | Status |
|---|---|
| `HFTransformersClient`: Hugging Face Transformers + PyTorch, in-process, greedy decoding | **Implemented and run** (CPU) |
| `OpenAICompatClient`: HTTP client for vLLM, llama.cpp server or Ollama | Implemented, covered by mocked-request tests only; **no server was run** |

The solution document names vLLM on GPU as the production engine and llama.cpp as the CPU fallback. Neither was exercised. The Transformers backend is a development substitute.

## 3. Test results

### 3.1 Offline scenarios (no model; a scripted stand-in replaces the LLM)

`python -m pytest tests/test_classifier.py -v` → **39 passed, 0 failed**. These test the agent logic itself: schema validation, caching, thresholds, fallbacks and the PL/BS switch. Source IDs (CL-xx) are from section 26.4 of the solution document.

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

**Local-server backend** (`OpenAICompatClient` against vLLM, llama.cpp or Ollama): 5 tests exist (`live_model_pl_lines`, enabled by `CLASSIFIER_LLM_URL`) but were **not run**, because no server was installed.

| Test | Scenario | Result |
|---|---|---|
| `live_model_pl_lines[PL_1]` | Sale of Goods, Revenue note | Not run |
| `live_model_pl_lines[PL_3]` | Defined contribution superannuation expense | Not run |
| `live_model_pl_lines[PL_6]` | Taxation Services, Auditors' remuneration | Not run |
| `live_model_pl_lines[PL_7]` | Interest expense, Finance costs note | Not run |
| `live_model_pl_lines[PL_5]` | Depreciation of plant and equipment | Not run |

### 3.3 Overall test tally

| Group | Tests | Passed | Failed | Not run |
|---|---|---|---|---|
| Offline (stand-in model) | 39 | 39 | 0 | – |
| Online, Hugging Face (real model, CPU) | 8 | 7 | 1 | – |
| Online, local server | 5 | – | – | 5 |
| **Total** | **52** | **46** | **1** | **5** |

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

## 4. Analysis

**What works**

- The agent logic matches the design: fixed steps, strict schema, safe fallbacks, per-company cache isolation, and PL/BS switching are all covered by passing tests.
- Quick accept did its job on this sample: 7 of 14 lines were decided without the LLM, all correctly. That halves the LLM load on this report.
- Guided decoding held: across the real-model runs the reply was always valid JSON with an allowed ID.
- Determinism held: repeated calls returned identical answers.

**What does not work well yet**

- **Confident errors.** Both misses carry confidence 0.95:
  - "Auditors' Remuneration" → `PL_7` (Interest on Borrowings). The small model appears to confuse "remuneration" with a payment on borrowings.
  - "Defined contribution superannuation expense" → `PL_6` instead of `PL_3`. The model did not connect superannuation to the "Wages and Salaries" template, even though its description mentions superannuation.
- Because the model reports high confidence, the 0.80 threshold does not catch them. Model self-reported confidence is a weak signal at this size. The design's other safeguards (reviewer feedback, sign guard in D5, later LoRA training) are the intended mitigations and are not part of this component.
- **Latency.** About 20 s per LLM call on CPU with a 1.5B fp16 model (from the pytest timings; the first call in a process also pays model-load time). This is a CPU development figure, not a production one.

**Limits of this evidence**

- 14 lines from one company is too small to estimate accuracy; one more or fewer miss moves the figure by 7 points.
- The model was used zero-shot with no labelled data, which is the design's Phase 1 (pilot).
- Only the PL table has reference labels. The BS path is tested for plumbing (allowed IDs, fallback), not for accuracy.
- The shortlist uses a word-overlap (TF-IDF) stand-in, not the embedding model named in the design (Qwen3-Embedding-0.6B). The thresholds τ = 0.50 and margin = 0.20 were chosen conservatively by inspecting a handful of labels, not tuned on a labelled set, so the design's ≥ 98 % quick-accept precision target (EV-02) is **not demonstrated**.
- The model is Qwen2.5-1.5B, not the design's Qwen3.5-4B, and runs in fp16 rather than 4-bit.

## 5. Deviations from the solution document

| Design | This implementation | Reason |
|---|---|---|
| Qwen3.5-4B Instruct, 4-bit | Qwen2.5-1.5B-Instruct, fp16 | Hardware and disk constraints (8 GB GPU, limited disk) and a slow connection; the 7B model was not downloaded |
| vLLM on GPU, guided JSON | Transformers on CPU with `lm-format-enforcer` | No CUDA build installed; a CUDA PyTorch download was abandoned |
| Qwen3-Embedding-0.6B + PostgreSQL full-text | TF-IDF word overlap | Embedding model not installed |
| Cache in PostgreSQL | In-memory dictionary | Storage is out of scope for this component |
| Sign guard, ledger moves | Not included | Belong to D5/D7 |

`lm-format-enforcer`'s own Transformers integration does not import under `transformers` 5.x, so `HFTransformersClient` builds its token filter from the library's core classes instead.

## 6. Recommendations / next steps

1. **Try a larger or newer model** (for example Qwen2.5-3B-Instruct, or the design's Qwen3.5-4B) and re-run the same 14 lines and the 8 real-model tests to measure the effect.
2. **Move to llama.cpp** with a 4-bit GGUF for faster CPU inference and native JSON-schema decoding. The `OpenAICompatClient` is ready; it needs a running `llama-server`.
3. **Grow the labelled set** with lines from more companies, including BS lines, so accuracy can be measured beyond 14 lines.
4. **Replace the lexical shortlist** with a real embedding model and tune τ and margin on the labelled set to verify the 98 % quick-accept target.
5. **Address confident errors**: reviewer feedback into `template_examples`, then the LoRA phase from the design. Prompt and description wording changes are also worth measuring.
6. **Add a BS catch-all** template, or decide how unmapped BS lines should be handled downstream.

## 7. Reproducing the results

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

Other options: `--no-quick-accept` sends every line to the model; `--backend none` runs the shortlist only; `--backend server --llm-url <url>` uses a local OpenAI-compatible server.

Output from the LLM is deterministic (greedy decoding), but exact results can vary with the library versions and hardware used.

## 8. Files

| Path | Purpose |
|---|---|
| `utilities/classifier.py` | The D3 classifier, models, embedder and inference clients |
| `tests/test_classifier.py` | Offline, real-model (`CLASSIFIER_HF=1`) and server (`CLASSIFIER_LLM_URL`) tests |
| `scripts/classify.py` | Evaluation on the sample statement against labelled templates |
| `db/templates.db`, `db/samples.db` | Template catalogue and labelled sample (built by `scripts/build_sample_db.py`) |
