# Calculation engine: PL template final values

How the statement lines and note lines of one annual report become the final PL table, with the calculation
behind every value, as asked in the AI Engineer case study and designed in the Solution Document
(sections 1 and 4-14). The classifier (D3, see `AI_COMPONENT_REPORT.md`) decides **which template** a line
belongs to; this engine does **all of the arithmetic**.

## 1. What the assignment asks for

> Start from the statement line value. If a note line maps to a different Template ID, subtract it from the
> statement value and add it to its own ID: *statement value - note values moved to another ID*. This keeps
> the system balanced: the final output adds up to the same total as the statement. **Show the calculation,
> not the total.**

The engine therefore produces, for every template (PL_1 to PL_8) and year, an **expression** (the terms that
add up to the value), its total, and a state: *presented*, *nil* (printed as a dash) or *not presented*
(never mentioned). Every term can be traced to the statement or note line it came from.

## 2. Components and where they live

| Design | Does | File |
|---|---|---|
| Master flow, steps 0-10 | Runs one filing in memory | `src/fsx/engine/pipeline.py` |
| D1 Subtotal detection | Marks SUBTOTAL, OCI and heading rows so they are never mapped | `src/fsx/engine/subtotals.py` |
| D2 Note blocks | Finds which note lines a note total covers; drops reconciliations | `src/fsx/engine/notes.py` |
| D4 Note linking | Links a statement line to its part of the note; orientation +-1 | `src/fsx/engine/notes.py` |
| D5 Redistribution | MOVE / CONFIRM; sign guard | `src/fsx/engine/redistribute.py` |
| D6 Leftovers and POOL | Memo, pool carve-out, catch-all, unanchored; closes the POOL | `src/fsx/engine/redistribute.py` |
| D7 Ledger | Append-only entries; buffers; expressions; replay | `src/fsx/engine/ledger.py` |
| D8 Checks | C1-C7, flags, status | `src/fsx/engine/checks.py` |
| Output | Final table, run bundle | `src/fsx/engine/render.py`, `src/fsx/engine/bundle.py` |
| D3 hook (steps 3 and 6) | Any callable `LineContext -> Assignment`: the AI classifier, reference labels, or a plain mapping | `src/fsx/engine/assigners.py` |

Not implemented here (outside "the components of calculation"): D0 line building from the PDF tables,
PostgreSQL/bucket storage and commit, and the BS table. The engine starts from the lines D0 produces
(`FilingInput`).

## 3. The calculation, rule by rule

**Sign convention.** Inside the engine every amount is a *profit effect*: income positive, expense negative.
Statement values are used exactly as printed (the statement already prints by profit effect). Note values are
printed as magnitudes, so D4 turns them into profit effects. Only when a value is shown is it multiplied by
the template's display sign (income +1, every expense -1), so costs appear as positive numbers. A line that
*increases* profit inside an expense template (a bad-debt recovery, a change in inventories) therefore shows
as a minus term, which is what keeps the table balanced.

**Step 1 prepare.** Apply the scale ($ or $'000). A missing year becomes 0 and is flagged `MISSING_YEAR`.
A label with no numbers is a heading and is never mapped.

**Step 2 D1 subtotals.** A line is a subtotal if it equals a sum of the lines above it **in every year**
(within +-1) by one of three rules, tried in this order:
cumulative (all non-subtotal lines so far, at least 2), running (previous subtotal + lines since),
block (only the lines since the previous subtotal, at least 2).

| Arithmetic | Wording or layout | Decision |
|---|---|---|
| yes | yes | SUBTOTAL |
| yes | no | SUBTOTAL, warning `ARITH_ONLY` (possible coincidence) |
| no | yes | SUBTOTAL, error `LABEL_ONLY` (lines missing or misread) |
| no | no | normal line |

Every non-subtotal line after the "profit for the year" subtotal is OCI and is never mapped.

**Step 3 classify, step 4 anchor.** Each statement line gets a Template ID from the classifier, then one
`ANCHOR` ledger entry per year puts its printed value into that template's buffer. A PL_6 line named just
"Expenses" (a by-function statement) is anchored to the working bucket POOL instead.

**Step 5 D2 + D4 link notes.** For a statement line with a note reference the engine looks for the part of
the note that makes it up, in this order:
1. a block whose total row equals the line in every year (`total_row`), or a block whose lines add up to it
   when the note printed no total (`block_sum`);
2. a combination of blocks across the referenced notes (`blocks_sum`);
3. a subset-sum search over the unused note lines, capped at 20 lines, preferring more lines (`subset_sum`).

D2 finds blocks by trying the trailing sections of a note from the shortest up (so a "Total Revenue" can cover
two sub-headings, and a superannuation line above the auditor lines stays outside the auditor total) and
removes reconciliation sections ("prima facie") first. If nothing matches the line stays anchored as printed
and its note lines become leftovers (`NOTE_LINK_FAILED`). The **orientation** turns printed note values into
profit effects: `o[year] = sign(statement line) x sign(note total)`; finance costs print as -316,945 on the
statement and 316,945 in the note, so o = -1, the printed (75,613) becomes +75,613 and 391,898 becomes -391,898.

**Step 6 classify note lines** (with the parent line and its template as context), **step 7 D5:**
each part of a linked block is `CONFIRM` when its template equals the parent's (or it is nil), or
`MOVE parent -> own template` when it differs, with one entry per year. A move is **zero-sum**: the amount is
added to the new template and subtracted from the source. The **sign guard** refuses a move whose sign
contradicts the template (income must not be negative, an expense or tax must not be positive) and keeps the
amount in the parent's template with a warning. A note line can be used only once (`NOTE_LINE_REUSED`).

**Step 8 D6 leftovers** (note lines outside the matched block):
1. a statement line already has the leftover's template and is large enough: **memo**, only a CONFIRM, nothing
   moves (superannuation 489,732 inside Employee benefits 5,160,436); if it is larger than every candidate
   owner: error `MEMO_EXCEEDS_OWNER`;
2. no owner and a POOL exists: `MOVE POOL -> template`;
3. no owner and exactly one PL_6 line named "Other ...": `MOVE PL_6 -> template`, warning `CATCH_ALL_USED`;
4. otherwise the owner line is not in the statement: see section 6 (unanchored additions).

**Step 9** closes what is left in POOL into PL_6 per year (error `POOL_OVERDRAWN` if it went negative).

**Step 10 D8 checks**

| Check | Meaning |
|---|---|
| C1 | the templates add up to the profit for the year, each year (+-1) |
| C2 | the templates without PL_8 add up to the profit before tax (+-1) |
| C3 | the buffers equal the anchors (plus unanchored additions) |
| C4 | the ledger replays into fresh buffers to exactly the same terms |
| C5 | no template shows a negative value (PL_6: warning only) |
| C6 | every linked note block adds up to its statement line (+-1) |
| C7 | no assignment is flagged for review |

Status: `failed_checks` if an error-level check fails or an error flag exists; `needs_review` if a warning
flag exists or C7 fails; otherwise `ok`. Every status still produces a table.

## 4. The assignment's Figure 1, computed

Input: the 7 statement lines and 7 note lines of the worked example (`examples/figure1.json`).

**Ledger (2024), exactly as the engine posts it**

| Seq | Kind | Amount | To | Source |
|---|---|---|---|---|
| 1 | anchor | 38,403,987 | PL_1 | Revenue (note 3) |
| 3 | anchor | 383,018 | PL_1 | Other income (note 4) |
| 5 | anchor | 43,273 | PL_6 | Changes in inventories of finished goods and work in progress |
| 7 | anchor | -26,232,209 | PL_4 | Raw materials and consumables used |
| 9 | anchor | -2,930,489 | PL_6 | Selling and distribution expenses |
| 11 | anchor | -48,470 | PL_6 | Auditors' Remuneration (note 5) |
| 13 | anchor | 13,276 | PL_6 | Bad and doubtful debt expenses |
| 15-21 | confirm | (the four PL_1 note lines) | PL_1 | notes 3 and 4: same template as the statement line, nothing moves |
| 23, 25 | confirm | -43,470, -5,000 | PL_6 | Auditing and Taxation Services: same template, 48,470 stays in PL_6 |
| 27 | add | -489,732 | PL_3 | Defined contribution superannuation expense (note 5) |

(Odd sequence numbers are 2024, even are the same entry for 2023.)

**Links.** Revenue and Other income each equal the whole of their note (`block_sum`); the Auditors'
Remuneration (48,470) equals Auditing Services + Taxation Services (`subset_sum`, 43,470 + 5,000) and **not**
the superannuation line, which is in the same note but not part of the statement line.

**Final output, as the assignment prints it** (`--mode printed`; terms as printed):

| ID | Name | 2024 | 2023 |
|---|---|---|---|
| PL_1 | Total Sales | 38,403,987 + 383,018 | 35,363,211 + 314,453 |
| PL_2 | Cost of Sales | not presented | not presented |
| PL_3 | Wages and Salaries | 489,732 | 439,814 |
| PL_4 | Raw Material not in Cost of Sales | 26,232,209 | 26,019,221 |
| PL_5 | Depreciation | not presented | not presented |
| PL_6 | Other Expenses | 43,273 + 2,930,489 + 48,470 + 13,276 | 2,064,453 + 2,531,224 + 47,812 + 59,493 |
| PL_7 | Interest on Borrowings | not presented | not presented |
| PL_8 | Income Tax | not presented | not presented |

This equals the assignment's expected table cell for cell (verified by test). The same run in the default
**signed** mode (the design's section 14 presentation) shows PL_6 as
`-43,273 + 2,930,489 + 48,470 - 13,276` and `-2,064,453 + 2,531,224 + 47,812 + 59,493`: the changes in
inventories and the 2024 bad-debt recovery are minus terms because they *increase* profit.

## 5. The design's section 14 report, computed

The design's worked example comes from the full YHI statement, of which the assignment shows an excerpt. That
full statement is not in the repository, so `examples/yhi_full.json` **reconstructs** it: every figure the design
prints is used as is; the figures it does not print (the split of other expenses, the note 6 interest lines,
the tax reconciliation, one OCI line) are chosen only so that the design's totals hold (the 11 lines add up to
the loss of 677,801 and 1,040,351, and the table adds up to the same).

| ID | 2024 | 2023 |
|---|---|---|
| PL_1 | 38,403,987 + 383,018 + 75,613 | 35,363,211 + 314,453 + 94,065 |
| PL_2 | not presented | not presented |
| PL_3 | 5,160,436 | 5,188,431 |
| PL_4 | 26,232,209 | 26,019,221 |
| PL_5 | 2,031,652 | 2,073,113 |
| PL_6 | -43,273 + 2,930,489 + 48,470 - 13,276 + 2,801,154 | -2,064,453 + 2,531,224 + 47,812 + 59,493 + 2,330,542 |
| PL_7 | 316,945 + 75,613 | 532,632 + 94,065 |
| PL_8 | nil | nil |

Identical to the design's table. All error-level checks pass (C1 to C6), the templates add up to the loss for
the year (-677,801 and -1,040,351) and without PL_8 to the loss before tax, and **the only flag is the sign
guard on "Interest income 660"**, exactly as the design states. Behaviours exercised by this report:

| Behaviour | Where it shows |
|---|---|
| Subtotals never mapped | "Loss before income tax", "Loss for the year", "Total comprehensive loss" |
| OCI left out | "Revaluation of property, plant and equipment" is OCI |
| Note total covering two sub-headings | note 3 "Total Revenue" (k = 2) |
| Unrelated line before a total | note 5: superannuation stays outside "Total Auditor's Remuneration" |
| Orientation o = -1 | finance costs -316,945 vs note total 316,945 |
| MOVE PL_7 -> PL_1, 75,613 | lease receivable interest; PL_1 and PL_7 both gain 75,613 |
| Sign guard | "Interest income 660" has label PL_1 but effect -660: stays in PL_7 |
| Memo | superannuation 489,732 inside Employee benefits 5,160,436: confirmed, nothing moves |
| Nil and reconciliation | tax is nil; note 7(b) "prima facie" is never mapped |

## 6. Decisions where the documents leave room

| Topic | Decision | Why |
|---|---|---|
| Leftover whose owner line is not in the statement (Figure 1's superannuation) | Added to its own template with warning `LEFTOVER_UNANCHORED` (error if the statement has a profit total to balance against). `--unresolved flag` gives the design's `LEFTOVER_UNRESOLVED` instead | The assignment's Figure 1 shows PL_3 = 489,732 although the line it belongs to is "not shown in Figure 1, so the subtraction is not shown". The design would leave it out |
| Signed or printed expression | Both: `signed` (design section 14) and `printed` (the assignment's table) | The two documents print PL_6 differently; both come from the same ledger |
| POOL trigger | A PL_6 line whose label is just "Expenses" (optionally "Total", "Operating", "Administrative") is anchored to POOL | The design does not say how a by-function line is recognised |
| `NOTE_NOT_FOUND` severity | warning (the run is `needs_review`) | Design test cases EX-14 and E2E-06 say needs_review, although the D4 chart colours it as an error |
| Classifier confidence | Only the classifier's own review decision counts; a quick-accept similarity score below 0.80 is not flagged | A quick-accept score is a similarity that already passed its own precision test; flagging it made C7 fail on correct answers (found in the live run) |
| Tolerance | +-1 in the unit of the report | Design assumption 6. Consequence: tiny values can coincide (1 + 1 is within 1 of 2), so very small test amounts need care |
| Output type | Exact `Decimal` throughout; expressions drop zero terms | Values "as printed", no floating point |

## 7. Tests

`tests/test_engine.py`: **80 tests, all pass**, mapping the design's own cases:

| Design cases | Covered |
|---|---|
| MP-01 to MP-05 | subtotal with wording and arithmetic; arithmetic only (warning); wording only (error); one-year coincidence is a line; OCI after the profit; plus running and block subtotals and headings |
| MP-06 to MP-09, MP-18 | note total over two sub-headings; unrelated line before a total; no total row (subset-sum, prefers more lines, capped at 20); orientation; reconciliation removed; two-note lines; missing note |
| MP-10 to MP-13 | CONFIRM, zero-sum MOVE, sign guard (income label with expense effect, expense that would be positive), note line used twice |
| MP-14 to MP-17, MP-19 | memo, memo exceeds owner, by-function POOL carve-out and close, pool overdrawn, catch-all, unanchored (excerpt and full statement), not presented vs nil |
| CK-01 to CK-07 | C1 to C7 passing and failing (including +-1 rounding, a tampered buffer, a negative template, a note block that does not tie) and the three statuses |
| E2E-01, E2E-02, E2E-05, E2E-06 | the design's report exactly; by-nature statement; OCI; missing note |
| Assignment | Figure 1 in both presentations, the note 5 behaviour described in the assignment, the ledger |
| D3 hook | the real `TemplateClassifier` (scripted model) drives steps 3 and 6; parent context reaches the model; low confidence flags review; quick accepts do not |

Not run as part of these tests: E2E-03 (by-function) exists as unit scenarios rather than a full report; E2E-04
(scanned report) and the storage cases (ST-xx) belong to the extraction and storage components.

## 8. With the AI classifier in the loop (real model)

The same two filings were run with the templates assigned by the actual classifier (Qwen2.5-1.5B-Instruct,
original bf16 precision, on llama.cpp, quick accept on) instead of the reference labels.

**The arithmetic is unaffected; the answer is only as good as the classification.** Both runs completed
with checks C3 to C7 passing (and C1, C2 on the full statement), yet the tables are wrong where the model
chose the wrong template.

*Figure 1* (status `ok`, no flags, 62 s): PL_1 and PL_4 are right. The model called the superannuation line
PL_6, so it was treated as a memo inside an owner line and nothing was added to PL_3, which is therefore
"not presented"; and it called the Auditors' Remuneration line PL_7, so PL_7 shows 48,470 and PL_6 lost its
48,470 term.

| | Reference | Model |
|---|---|---|
| PL_3 (2024) | 489,732 | not presented |
| PL_6 (2024) | -43,273 + 2,930,489 + 48,470 - 13,276 | -43,273 + 2,930,489 - 13,276 |
| PL_7 (2024) | not presented | 48,470 |

*Full statement* (status `needs_review`, 111 s, C1 to C7 all pass): 8 of the 12 statement lines were
assigned correctly. The wrong ones:

| Statement line | Reference | Model |
|---|---|---|
| Employee benefits expense | PL_3 | PL_6 |
| Depreciation and amortisation expense | PL_5 | PL_3 |
| Finance costs | PL_7 | PL_6 |
| Auditors' Remuneration | PL_6 | PL_7 |

In the notes the lease-receivable interest was called PL_7 instead of PL_1 (so it was never moved to Total
Sales; the sign guard caught it and kept it in PL_6 with a warning) and the superannuation line was called
PL_6, so it became a memo.

Two points follow from this:

1. **A balance check cannot detect most misclassifications.** Moving an amount from one template to another is
   zero-sum, so the totals still add up and C1 to C6 pass on a wrong table. The exceptions are a move across the
   tax line (C2) and a figure too large to fit inside any line of its template (`MEMO_EXCEEDS_OWNER`); the real
   report in `AUSNET_RESULTS.md` showed both.
2. **A clean status does not mean a correct table.** Figure 1 finished `ok` with PL_3 missing, because the
   wrong answers were confident (1.00) and nothing contradicted them.

This is why the design sends low-confidence answers to review, keeps reviewer corrections as training data
and plans the LoRA model: with the small zero-shot model used here, the classifier, not the arithmetic, limits
the accuracy of the final table. Reproduce: `python scripts/run_pl.py figure1 --assigner server --llm-url
http://127.0.0.1:8080/v1 --model qwen2.5-1.5b-instruct-bf16` (needs the model server running).

## 9. Run it

```powershell
python scripts/run_pl.py figure1                       # the assignment's worked example, signed expressions
python scripts/run_pl.py figure1 --mode printed        # as the assignment prints its table
python scripts/run_pl.py yhi_full                      # the design's section 14 report
python scripts/run_pl.py yhi_full --bundle runs/yhi    # also write the run bundle (ledger, checks, ...)
python scripts/run_pl.py my_filing.json                # your own FilingInput JSON
# with the AI classifier (model server from section 4.1 of AI_COMPONENT_REPORT.md running on :8080):
python scripts/run_pl.py figure1 --assigner server --llm-url http://127.0.0.1:8080/v1 --model qwen2.5-1.5b-instruct-bf16
python -m pytest tests/test_engine.py -q
```

Input format: see `examples/figure1.json` (statement lines with printed values and note references; note
lines with note number, title, section and printed values; optional `reference_template` labels). The run
bundle holds `final_values.json` (every term with its source), `line_results.json`, `assignments.json`,
`ledger.json`, `checks.json` and `table.md`.

## 10. A real report

`AUSNET_RESULTS.md` records a real 82-page report taken through this engine and the AI classifier: hand
extraction into `db/ausnet.db`, the calculation with known-good labels (balances to the reported profit and
profit before tax), 14 engine gaps the report exposed and fixed (alphanumeric note numbers, subtotals over a run
of lines, nested and derived note totals, a tolerance suited to $M with one decimal, ...), and the AI classifier
scored against my labels (raw 69 %, 80 % after the sign guard). Section 3's tolerance rule (+-1 unit) now means
one step of the last printed decimal place, scaled for $'000 reports.
