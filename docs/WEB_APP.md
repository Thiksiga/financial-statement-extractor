# Web app: the database, the calculation and the template movements

```powershell
fsx-app     # then open http://127.0.0.1:8501
```

`--server.address 127.0.0.1` keeps it on this machine (Streamlit listens on every network interface otherwise,
and the app can start a local model server). Needs streamlit and plotly (both in `requirements-core.txt`).

## What is in it

| Tab | What you can do |
|---|---|
| **1 Database** | Browse every table of any database in `db/`. For a filing database (`db/ausnet.db`) two friendly views show the income statement and the notes as printed, with both years side by side, gold labels and source pages; filter notes by number or text. Shows the cross-foot checks (34 of 34) |
| **2 Run** | Runs the filing. **Reference labels** tests the arithmetic alone. **AI classifier (live)** sends each line to the model server and shows every classification as it arrives (line, parent line, template, method, confidence, seconds). Summary: status, checks passed, flags, ledger entries |
| **3 Final table** | Every template and year with the calculation behind it and its total, the mapped-from lines, the checks (pass / FAIL), the flags, the status; switch between signed and printed expressions; download the run as JSON |
| **4 Template movements** | The ledger of one year replayed **step by step**: bars of every template's balance after each entry (green grew, red shrank), the entry itself (anchor / confirm / move) and its reason, each template's calculation so far, the ledger up to that step. Buttons Start / Prev / Next / End, **Next MOVE** (jump to the next amount that changes template), a slider, and **Play** at three speeds. Below: a flow diagram of where each template's anchored amount ended up (orange = moved) and a waterfall of the terms behind any one template |
| **5 Lines and notes** | What the engine decided for every statement line (role, subtotal rule, the model's answer beside the template used) and every note line (role, what happened: move, memo, sign guard, confirm, ...), with filters, plus the links between statement lines and note parts |
| **6 AI vs gold** | Raw and after-sign-guard accuracy, by method, a confusion matrix, the wrong answers, the table cells that differ and the two tables side by side. Without an AI run it shows the saved AusNet evaluation (`results/ausnet_eval.json`) |

## Using the AI classifier live

Choose **AI classifier (live)** in the sidebar. The model server must be running at the URL shown (the indicator
turns green); the **Start the local model server** button launches llama.cpp with the model files at the paths in
`scripts/run_llama_server.ps1` (`F:\llama.cpp\bin\llama-server.exe` and `F:\models\qwen2.5-1.5b-instruct-bf16.gguf`
by default, overridable with `LLAMA_CPP_DIR` and `LLAMA_MODEL`). On CPU the AusNet report takes about five minutes, or under two with *Parallel model requests* set to 8 (the result is identical).

## Notes

- The filing, both runs and the replay position live in the browser session; reloading the page re-runs the reference pass.
- Flow-diagram bands use gross amounts (a recovery counts as its size); balances in the bar chart are net, costs shown positive.
- Code: `src/fsx/app/streamlit_app.py` (the page), `src/fsx/app/viz.py` (tables and figures, no Streamlit), `src/fsx/app/runner.py` (running a filing,
  the live feed), `src/fsx/engine/db.py` (loads a filing from the database), `src/fsx/engine/evaluation.py` (AI vs gold).
- Tests: `python -m pytest tests/test_app.py` (37): the database loader, scoring, views, replay, flows, and headless clicks through the real page.
