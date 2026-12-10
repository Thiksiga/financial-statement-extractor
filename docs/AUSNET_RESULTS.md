# AusNet Pty Ltd: running a real annual report through the calculation and the AI classifier

A real report (`AUSNET PTY LTD.pdf`, consolidated, year ended 31 December 2024, 82 pages) was read by hand into
a sample database, then taken through the calculation engine twice: once with known-good template labels
(to test the arithmetic on its own) and once with the AI classifier assigning the templates (to test the two
together). This document records what was done, what the real report exposed, and the results.

## 1. Summary

| | Result |
|---|---|
| Extraction | 22 income-statement lines and 59 note lines read by hand from page images into `db/ausnet.db`; **34 of 34 cross-foot checks pass** (the statement foots, the notes foot, the notes tie to the statement) |
| Calculation with gold labels | Balances to the reported profit for the year (143.6 and 820.5) and to profit before tax (344.4 and 327.7); checks C1 to C6 pass; status `needs_review` (10 warnings, all genuine edge cases of the report) |
| Real report exposed | **14 gaps** in the engine (11 and one extraction rule found by the report itself, 2 while preparing for it), all fixed and tested: alphanumeric note numbers, subtotals over a run of lines, nested and derived note totals, tolerance in $M, ... |
| AI classifier on the same lines | **Raw model: 37 of 54 correct (69%)**; after the engine's sign guard corrects some answers 43 of 54 (80%). Statement lines 12 of 16 (75%); note lines 25 of 38 raw (66%) |
| AI-driven table | **12 of 16 table cells differ** from the gold table; status `failed_checks` (C2 failed, one error flag) |
| Tests | **277 passed, 14 skipped** across the whole suite; 82 + 60 engine tests including the real report and edge cases |

The arithmetic is sound; the weak point is classification. With the small zero-shot model the final table is
wrong in most cells, and only the tax boundary and a non-P&L figure were caught by a check (section 7).

## 2. The extraction

**Method.** The PDF's text layer is unusable: its fonts carry no character map, so every extractor, including
`pypdf` and the renderer's own text extraction, returns glyph codes (`/0 /1/2/3 ...`). As you asked, `convert.py`
and Docling were not used. Pages were rendered to images (`pypdfium2`) and **read directly, with no OCR and no
table-extraction tool**; the landscape movement schedule in note C.1 was rotated upright to read. (An OCR package was already
on this machine, but its runtime, `onnxruntime`, is not installed and its models would need a download.) PDF page = report
page + 4.

| Table | PDF page | Rows kept |
|---|---|---|
| Consolidated income statement | 18 | 22 lines |
| Note B.1 Segment results (Consolidated column, 2024 and 2023 tables merged) | 29 | 18 |
| Note B.2 Revenue from contracts with customers (Total column) | 30 | 6 |
| Note B.4 Taxation | 37 | 14 |
| Note C.1 Property, plant and equipment (P&L rows of the Total column) | 42-43 | 2 |
| Note C.2 Intangible assets (P&L rows of the Total column) | 44 | 2 |
| Note C.4 Impairment of non-current assets | 48 | 2 |
| Note D.4 Net finance costs | 63 | 15 |

Values are $M printed to one decimal place, two year columns. `db/ausnet.db` (built by
`scripts/build_ausnet_db.py`, which holds the data) has the statement, its lines and values (printed text beside
each parsed value), the note lines, the source page of every row, an extraction log and the cross-foot checks;
`examples/ausnet.json` is exported **from the database** so the database is the single source.

**Verification.** Every figure was typed from the rendered page; to catch a mistyped digit the script re-adds
them in 34 independent ways and all pass, for both years: the 11 expense lines make the (1,015.9) and (920.8)
totals, revenue plus expenses makes EBITDA, down to the profit for the year; the seven B.1 revenue rows make
2,290.5; B.2 foots and equals the statement revenue; the five B.4 components make 200.8 and (492.8); the ten D.4
finance-cost parts make 450.9 and 455.2; and C.1 depreciation plus C.2 amortisation equals the statement's
516.8 and 525.2. This proves the figures are internally consistent; it does not prove the *selection* of rows
was right, and no second person has checked the transcription.

**Judgement calls (recorded in `extraction_log`)**
- Only the **Consolidated** column of the six-column segment table is kept; the 2024 and 2023 B.1 tables are
  printed separately and merged by row label.
- B.4 prints the tax-rate reconciliation and the "Consists of:" breakdown under one heading. The five rows under
  "Tax effect of amounts..." carry the section path `(a) Effective tax rate reconciliation > Tax effect...` so
  the reconciliation rule still applies to them (a heading row would otherwise replace the section and let them
  escape it); "Consists of:" is kept as its own table because it is the real breakdown of the tax line.
- C.1 and C.2 are balance-sheet movement schedules; only their P&L rows (depreciation, amortisation,
  impairment) are kept. The 2024 C.2 table has no impairment row, so that cell is **missing**, not zero.
- C.4 has text and one table of carrying values (117.2, 237.3) for licences; there is no table that adds up to
  the statement's impairment line. Those two rows are kept because they are the note's only numbers.
- A printed "-" is nil (stored as 0), an absent cell is missing (stored as NULL).

**Gold labels** (`gold_template`) are **my own reading of the PL template descriptions and have not been
reviewed by anyone else**; NULL means no PL template applies (subtotals, reconciliation rows, balance-sheet
figures). The finance-cost parts that are not interest on borrowings (other finance charges, unwind of
discount, defined benefit interest) are labelled PL_6, interest, lease interest, hedge items and capitalised
interest PL_7. A different reasonable reader could label some of these differently.

**Not extracted:** notes B.3, C.3, C.5, C.6, D.1-D.3, D.5-D.7, E, F (not referenced by the income statement);
the separate statement of comprehensive income (p19). Sixteen of the 22 income-statement lines carry no note
reference (six of them are subtotals), so they have no notes to extract.

## 3. The calculation with gold labels

Final PL table (values in $M, signed expressions; every term traces to a line, see `--bundle`):

| ID | Name | 2024 | 2023 |
|---|---|---|---|
| PL_1 | Total Sales | 2,290.5 + 37.5 | 2,201.1 + 27.8 |
| PL_2 | Cost of Sales | not presented | not presented |
| PL_3 | Wages and Salaries | 141.8 | 146.2 |
| PL_4 | Raw Material | 8.2 | 21.2 |
| PL_5 | Depreciation | 516.8 | 525.2 |
| PL_6 | Other Expenses | 136.0 + 265.3 + 204.8 + 93.8 + 52.3 + 36.2 + 11.3 - 1.8 + 68.0 + 6.1 + 1.5 + 2.8 | 116.6 + 242.9 + 169.4 + 75.7 + 37.0 + 8.0 + 8.5 + 14.4 + 80.9 + 6.1 + 15.1 + 1.1 |
| PL_7 | Interest on Borrowings | 450.9 - 6.1 - 1.5 - 2.8 | 455.2 - 6.1 - 15.1 - 1.1 |
| PL_8 | Income Tax | 200.8 | -492.8 |

Totals: PL_6 876.3 / 775.7 and PL_7 440.5 / 432.9. The templates add up to **143.6 and 820.5** (profit for the
year) and, without PL_8, to **344.4 and 327.7** (profit before tax), the reported figures. The impairment
reversal of 1.8 is a minus term (it increases profit) and the 2023 impairment of 14.4 a plus term. The
10.4 / 22.3 that left PL_7 for PL_6 is the finance-cost components that are not interest (other finance charges
and the unwind of discount): a zero-sum move, visible as the "- 6.1 - 1.5 - 2.8" terms in PL_7.

**Checks:** C1, C2, C3, C4, C5, C6 pass (C5 passes with a warning for the 2023 tax benefit); C7 fails because three
lines have no template. Tolerance used: 0.1 ($M, one decimal place).

**How the report was read**

| Item | Result |
|---|---|
| Subtotals (6) | "Total expenses excluding..." by the **trailing** rule; EBITDA, profit from operating activities, profit before tax and profit for the year by the cumulative rule; net finance costs by the block rule. None reach the ledger |
| Links (5) | Revenue to B.1 + B.2 (7 parts, total row); D&A to C.1 + C.2 (subset-sum: depreciation + amortisation, **not** the impairment rows); finance income (2 parts); finance costs (10 parts, orientation -1); income tax to B.4 (5 parts, orientation -1) |
| Note totals recognised and never mapped | Total segment revenue, EBITDA, EBITDAaL, profit from operating activity (nested totals); Total revenue; Net finance costs (a difference of two totals); the tax total |
| Reconciliation | all 8 rows of the tax-rate reconciliation excluded; the 5-row "Consists of" breakdown linked and confirmed |
| Moves | the three non-interest finance charges move PL_7 to PL_6 (zero-sum); everything else stays |
| Memos (nothing moves) | B.1 aggregate rows (network costs, operating expenses, disposals, lease interest, D&A), the other B.2 revenue rows, C.1 and C.2 impairment rows |

**The ten flags, each a real property of the report:**

| Flag | Cause in the report |
|---|---|
| `MISSING_YEAR` | C.2 has no 2024 impairment row |
| `NOTE_LINK_FAILED` | C.4 has no table that adds up to the statement's impairment line; the line stays anchored as printed |
| `UNMAPPED_LINE` x3, `NOTE_LINE_UNMAPPED` x3 | Capital expenditure and the two licence carrying values are not P&L amounts, so no template applies |
| `SIGN_GUARD` | defined benefit net interest income is income inside an expense note |
| `NEGATIVE_PL6_PL8` | the 2023 income tax is a 492.8 **benefit** |

## 4. What the real report exposed in the engine

Items 1-11 and 14 passed on the synthetic examples and failed or misbehaved on this report; items 12 and 13
were not triggered by it but were tightened while preparing for it (a long note, a failing model server). All
are fixed and have tests in `tests/test_engine_ausnet.py`.

| # | Found | Fix |
|---|---|---|
| 1 | Note numbers like `B.1`, `C.1, C.2` were not parsed (digits only) | Alphanumeric references parsed; case-insensitive lookup |
| 2 | "Total expenses excluding..." adds up the expense lines but not the revenue line above them: none of the design's three subtotal rules matches it, so it became a `LABEL_ONLY` error | A fourth rule, **trailing run** of the last k lines |
| 3 | "Total revenue" = a subtotal plus two lines; EBITDA = a total plus four lines: reported as total mismatches | **Nested totals** (any one or two earlier totals plus the lines after them, not only the latest) |
| 4 | "Net finance costs" = total costs minus total income: left as an unmapped line | **Derived totals** (sum or difference of earlier totals) |
| 5 | A schedule prints depreciation as (443.4), a summary as 443.4: matching failed on sign | Matching compares sizes; orientation restores the sign |
| 6 | The design's "+-1 in the unit of the report" is 1 in $M: it hid errors up to $1M and let 443.4 + 73.4 + 0.3 pass for 516.8 | Tolerance = one step of the last printed decimal place, scaled for $'000 reports |
| 7 | Values printed without their decimals (37 for 37.0) | Decimals kept as printed |
| 8 | Aggregate rows (B.1 "network costs and taxes" = two statement lines) raised `MEMO_EXCEEDS_OWNER` against a single line | A leftover may sit inside the combined lines of its template |
| 9 | My POOL trigger fired on "Administrative expenses", an ordinary line | Only a bare "Expenses" line feeds the pool |
| 10 | A negative PL_8 (a tax benefit) failed check C5 as an error | PL_8, like PL_6, is a warning when negative |
| 11 | An unmapped line was flagged twice | Flagged once |
| 12 | Subset-sum took 5 s per line at the 20-line cap | Meet-in-the-middle search: instant, same answers (verified against brute force on 300 random cases) |
| 13 | A classifier exception aborted the whole run | Flagged `CLASSIFIER_ERROR`, the run completes |
| 14 | A heading row inside a table (B.4) replaces the section and lets reconciliation rows escape the exclusion | Extraction keeps the section path (see section 2) |

## 5. The AI classifier on the report

The same lines, classified by the real model (Qwen2.5-1.5B-Instruct, original bf16 precision, llama.cpp,
zero-shot, embedding shortlist with quick accept on), scored against the gold labels. 54 lines have a gold
template; the other three can only be declined, which the classifier cannot do.

| | Correct | Share |
|---|---|---|
| **Raw model answers** | **37 / 54** | **69 %** |
| After the engine's sign guard | 43 / 54 | 80 % |
| Statement lines (raw) | 12 / 16 | 75 % |
| Note lines (raw) | 25 / 38 | 66 % |
| Decided by quick accept (raw) | 15 / 18 | 83 % |
| Decided by the model (raw) | 22 / 36 | 61 % |

"After the sign guard" is the *pipeline's* result: the engine keeps a note line in its statement line's
template when the model's answer contradicts the line's sign, and that corrected six answers. The first figure
is the model alone. 39 model calls took about 320 s on CPU, one at a time; 57 lines were classified.

*Scoring correction.* An earlier version of the scoring compared the model with what the *gold run* had finally
used, not with the gold label, and the gold run's own sign guard had moved one line ("Defined benefit net
interest income", labelled PL_6, kept in PL_7). The headline counts were unaffected, but that line's pair and the
per-template counts changed; the figures above are the corrected ones. The same fix exposed that the guard can
also overrule a *correct* answer: a perfect model scores 54/54 raw but 53/54 after the guard, because the guard
keeps that line in PL_7. Arguably my label is the debatable one (it is income inside a finance-cost note); the
point is that the guard is a rule, not a second opinion.

**By gold template (raw):** PL_8 6/6, PL_5 4/4, PL_4 1/1, PL_6 14/19, PL_1 9/16, **PL_7 3/7**, PL_3 0/1.

**The 17 wrong raw answers** (gold, model; * = corrected by the sign guard)

| Line | Gold | Model | Decided by |
|---|---|---|---|
| Easement and land tax | PL_6 | **PL_8** | quick accept 0.66 |
| Employee benefits expenses | PL_3 | PL_6 | model 0.95 |
| Disposal of property, plant and equipment | PL_6 | PL_5 | quick accept 0.51 |
| Finance costs | PL_7 | PL_6 | model 0.95 |
| B.1 Excluded prescribed / Excluded negotiated transmission revenue, Unregulated infrastructure revenue, Other revenue (4 lines) | PL_1 | PL_6 * | model 0.95 |
| B.1 Lease interest income | PL_1 | PL_7 | model 0.95 |
| C.1 Reversal of impairment | PL_6 | PL_5 | quick accept 0.51 |
| D.4 Interest income, Lease interest income (2 lines) | PL_1 | PL_7 * | model 0.95 |
| D.4 (Gain)/loss on transactions not in a hedge relationship | PL_7 | PL_5 | model 0.90 |
| D.4 (Gain)/loss on hedge ineffectiveness; Capitalised finance charges (2 lines) | PL_7 | **PL_1** | model 0.95 |
| D.4 Defined benefit net interest income | PL_6 | **PL_1** | model 0.95 |
| D.4 Unwind of discount on provisions | PL_6 | PL_7 | model 0.95 |

**Patterns**
- **A word match decides quick accept, and two of its three errors are plain misreads.** The embedding
  model was not installed, so the shortlist is a word-overlap stand-in. "Easement and land **tax**" matched the
  tax template; "**property, plant and equipment**" and "impairment" matched Depreciation. The wrong quick
  accepts scored 0.51, 0.51 and 0.66, the correct ones 0.50 to 0.75, so no threshold separates them: quick
  accept was **83 % correct against the design's 98 % target**, so that target is not met.
- **Offsets inside an expense note were read as income.** Three finance-cost offsets (a hedge gain, defined
  benefit interest income, capitalised finance charges) went to PL_1 (Total Sales). The model was told their
  amount sign after orientation is "income", and followed that hint; the sign guard cannot refuse them because
  the sign agrees with the wrong template. The offsets leave PL_7 and *increase* Total Sales: a clear prompt
  problem (an income-signed line inside an expense note is usually still part of that expense).
- **Confidence tells you nothing here.** Wrong model answers had confidence 0.90-0.95, right ones 0.95-1.0.
  Nothing below 0.80 was returned, so no answer went to the catch-all and none was flagged by confidence.
- **Aggregate and unusual lines.** The model misses "Employee benefits expenses" (PL_3) and "Finance costs"
  (PL_7) as statement lines.
- **Non-P&L figures cannot be declined.** The classifier must answer one of eight templates, so Capital
  expenditure and the two licence carrying values all became PL_6.

## 6. The calculation driven by the AI classifier

| ID | Gold table (2024) | AI-driven table (2024) |
|---|---|---|
| PL_1 | 2,290.5 + 37.5 = 2,328.0 | 2,290.5 + 37.5 + 8.0 + 3.2 + 39.6 = **2,378.8** |
| PL_3 | 141.8 | **not presented** |
| PL_4 | 8.2 | 8.2 |
| PL_5 | 516.8 | 11.3 + 516.8 + 0.2 = **528.3** |
| PL_6 | 876.3 | **703.0** |
| PL_7 | 440.5 | **529.6** |
| PL_8 | 200.8 | 265.3 + 200.8 = **466.1** |

**12 of the 16 table cells differ** (only PL_2, not presented, and PL_4 are the same in both years). The 2023
column behaves the same way (PL_8 becomes 242.9 - 492.8 = -249.9). The AI-driven run ends `failed_checks`.

**What the checks caught and what they missed**

| Error made by the model | Caught by |
|---|---|
| Easement and land tax put in **tax** (PL_8) | **C2 fails**: templates without tax are 609.7 against a reported profit before tax of 344.4 |
| Capital expenditure (1,323.7) forced into PL_6 | `MEMO_EXCEEDS_OWNER` (error): larger than every PL_6 line together |
| Four revenue lines called PL_6; interest income called PL_7 | the sign guard: refused, kept in the parent's template (6 times) |
| Employee benefits to PL_6, finance costs to PL_6, disposal and hedge items to PL_5, offsets to PL_1, unwind to PL_7 | **nothing**: a move between non-tax templates is zero-sum, so C1, C3 and C6 still pass |

This refines a point in `CALCULATION_ENGINE.md`: a balance check cannot see a misclassification *between most
templates*, but it does see one **across the tax line** (C2) and the memo rule sees a figure that cannot fit
inside any line. The first AI-driven run on the synthetic Figure 1 ended `ok` with a wrong table; on this
report the checks did flag the run, but only because two of the model's mistakes happened to cross a boundary.
Most of the damage (PL_3 missing, PL_7 and PL_6 misstated, PL_1 inflated) was invisible to them.

## 7. Tests

`python -m pytest tests -q --ignore=tests/test_convert.py`: **277 passed, 14 skipped** (the skipped ones are the
optional tests that need a live model: 8 Hugging Face, 5 local server, 1 service). New for this report:
`tests/test_engine_ausnet.py` (60) and one more in `tests/test_engine.py`; the engine now has 142.

| Area | Tests |
|---|---|
| Sample database | counts, 34 cross-foot checks, printed text beside values, nil vs missing, JSON read back from the database, gold labels |
| The report with gold labels | the exact table (both years), totals, profit identities, status, the exact set of flags, tolerance, six subtotals and their rules, five links with orientation, tax reconciliation excluded, nested and derived totals, moves and the sign guard, memos, non-P&L rows left out, the missing cell, the ledger, printed mode |
| Rules added for the report | note references, trailing subtotals, nested totals (including skipping the latest), derived totals (and not swallowing an odd figure), sign-agnostic matching, unit-aware tolerance ($M and $'000), decimals, combined memo (and still an error above all lines), POOL trigger |
| Subset search | agrees with brute force on 300 random cases; instant at 20 lines; refuses more than 20 |
| Edge cases | single year; no notes; all zeros; duplicate labels; out-of-order lines; exact decimals (0.1 + 0.3); values near 1.2e17; negative revenue; a failing classifier; an unknown template ID; headings only; unicode labels; a note of only totals; two lines on different blocks of one note; deterministic reruns |

## 8. Limits of this evidence

- **One report**, one company; the AI result is 54 scored lines, so a single line moves it by two points.
- **Gold labels and the transcription are mine** and unreviewed. A disagreement with a gold label is not
  necessarily a model error, especially for the finance-cost components.
- **Only the notes the income statement references** were taken, with selected rows of C.1, C.2 and the
  Consolidated column of B.1; a different selection would change what the engine has to handle.
- The model is a **1.5B zero-shot model** with a **word-overlap shortlist**, not the design's Qwen3.5-4B with an
  embedding model; the numbers above describe this setup and should not be read as the design's performance.
- Classification ran **sequentially** (314 s) for the accuracy figures. With `--workers 8` against an 8-slot server the same run takes 107 s (2.9x faster) and gives exactly the same answers, table, flags and status (compared line by line). Nothing here measures a throughput-tuned deployment.
- The calculation was *not* checked against an independent implementation; its checks are the report's own
  totals, which is strong evidence for the gold run because they are not derived from the engine.

## 9. Reproduce

```powershell
python scripts/build_ausnet_db.py                    # rebuild db/ausnet.db and examples/ausnet.json (34 cross-foot checks)
python scripts/run_pl.py ausnet                      # the calculation with gold labels
python scripts/run_pl.py ausnet --bundle runs/ausnet # also write the ledger, checks, final values
# with the AI classifier (model server from AI_COMPONENT_REPORT.md running on :8080):
python scripts/evaluate_filing.py examples/ausnet.json --llm-url http://127.0.0.1:8080/v1 --model qwen-bf16 --out results/ausnet_eval.json
python -m pytest tests/test_engine_ausnet.py -v
```
