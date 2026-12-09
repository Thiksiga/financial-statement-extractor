"""Tests for the D3 GenAI node (utilities/classifier.py) - section 26.4 of the solution document.

Sections
  1. Test doubles      - scripted LLM that records every call; the template catalogue
  2. CL-01 .. CL-09    - the document's test cases, one or more tests each
  3. PL / BS switch    - the table code selects the catalogue; BS has no catch-all yet
  4. Hugging Face model - runs the real Qwen model in-process; set CLASSIFIER_HF=1 (downloads on first use)
  5. Local server      - optional; runs only when CLASSIFIER_LLM_URL points at a local server

Run:  python -m pytest tests/test_classifier.py -v
HF:   CLASSIFIER_HF=1 HF_HOME=F:/hf_cache [CLASSIFIER_HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct] pytest tests/test_classifier.py -v
Live: CLASSIFIER_LLM_URL=http://localhost:8000/v1 CLASSIFIER_LLM_MODEL=<name> pytest tests/test_classifier.py -v
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utilities.classifier import (CATCH_ALL, MAX_STEPS, HFTransformersClient, LexicalEmbedder,  # noqa: E402
                                  LineContext, Method, OpenAICompatClient, RunStatus, Template,
                                  TemplateClassifier, build_answer_model, build_user_prompt)

# =========================================================================== 1. test doubles
_PL = [("PL_1", "Total Sales", "All income of the company: revenue from sales plus any other income"),
       ("PL_2", "Cost of Sales", "Direct cost of the goods or services sold, when shown as one combined line"),
       ("PL_3", "Wages and Salaries", "Cost of employees: wages, salaries, superannuation and other staff benefits"),
       ("PL_4", "Raw Material not in Cost of Sales", "Raw materials and consumables used, when shown as a separate line"),
       ("PL_5", "Depreciation", "Wear and tear charged on physical assets such as plant and equipment"),
       ("PL_6", "Other Expenses", "Operating expenses that do not fit any other ID, such as selling, admin and audit costs"),
       ("PL_7", "Interest on Borrowings", "Interest paid on loans and other borrowings"),
       ("PL_8", "Income Tax", "Tax charged on the company's profit for the year")]
_BS = [("BS_1", "Cash and Cash Equivalents", "Cash in hand and at bank, plus deposits that can be turned into cash quickly"),
       ("BS_2", "Trade Receivables", "Money owed to the company by customers for goods or services sold"),
       ("BS_3", "Plant and Machinery", "Machinery and equipment the company owns and uses to run the business"),
       ("BS_4", "Goodwill", "Extra amount paid when buying another business, above the value of its net assets"),
       ("BS_5", "Trade Payables", "Money the company owes to its suppliers"),
       ("BS_6", "Bank Liabilities (Current)", "Bank overdrafts and bank loans due within the next 12 months"),
       ("BS_7", "Share Capital", "Money shareholders have put into the company in exchange for shares"),
       ("BS_8", "Retained Earnings", "Profits kept in the company over the years (or losses built up)")]


def catalogue(table: str) -> list[Template]:
    rows = _PL if table == "PL" else _BS
    return [Template(template_id=i, statement_type=table, name=n, description=d) for i, n, d in rows]


class ScriptedLLM:
    """Stands in for Qwen: returns a fixed reply, or whatever `reply(user_prompt)` computes."""

    def __init__(self, reply, model="stub-model", adapter="none"):
        self.reply, self.model, self.adapter = reply, model, adapter
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, schema: dict) -> str:
        self.calls.append({"system": system, "user": user, "schema": schema})
        r = self.reply(user) if callable(self.reply) else self.reply
        return r if isinstance(r, str) else json.dumps(r)


def answer(tid: str, conf: float = 0.95, reason: str = "fits the description") -> dict:
    return {"template_id": tid, "confidence": conf, "reason": reason}


def make(reply, table="PL", **kw) -> tuple[TemplateClassifier, ScriptedLLM]:
    llm = kw.pop("llm", None) or ScriptedLLM(reply)
    return TemplateClassifier(templates=catalogue(table), llm=llm, **kw), llm


# An ambiguous label: no template is clearly ahead, so the LLM must be consulted.
AMBIGUOUS = LineContext(label="Finance costs", company="Acme", industry="Manufacturing")


# =========================================================================== CL-01
def test_cl01_id_outside_allowed_list_is_rejected_by_schema():
    model = build_answer_model([t.template_id for t in catalogue("PL")])
    with pytest.raises(ValidationError):
        model.model_validate_json(json.dumps(answer("PL_99")))
    with pytest.raises(ValidationError):
        model.model_validate_json(json.dumps(answer("BS_1")))     # other table's ID
    assert model.model_validate_json(json.dumps(answer("PL_7"))).template_id == "PL_7"


def test_cl01_schema_sent_to_the_model_enumerates_only_allowed_ids():
    clf, llm = make(answer("PL_7"))
    clf.classify(AMBIGUOUS)
    ids = llm.calls[0]["schema"]["properties"]["template_id"]["enum"]
    assert ids == [f"PL_{i}" for i in range(1, 9)]


def test_cl01_invalid_id_from_model_goes_to_catch_all_and_flags():
    clf, _ = make(answer("PL_99"))
    a = clf.classify(AMBIGUOUS)
    assert (a.template_id, a.method, a.needs_review) == ("PL_6", Method.CATCH_ALL, True)
    assert a.confidence == 0.0


@pytest.mark.parametrize("junk", ["not json at all", "", "{}", json.dumps({"template_id": "PL_7"}),
                                  json.dumps(answer("PL_7", conf=1.7))])
def test_cl01_unusable_replies_never_reach_the_ledger(junk):
    clf, _ = make(junk)
    a = clf.classify(AMBIGUOUS)
    assert a.method == Method.CATCH_ALL and a.needs_review


def test_cl01_server_error_is_contained():
    class Down:
        model, adapter = "m", "none"
        def complete(self, *a):
            raise ConnectionError("server down")
    clf, _ = make(None, llm=Down())
    a = clf.classify(AMBIGUOUS)
    assert a.method == Method.CATCH_ALL and a.needs_review


# =========================================================================== CL-02
def test_cl02_same_line_twice_gives_same_answer():
    clf, llm = make(answer("PL_7"))
    first, second = clf.classify(AMBIGUOUS), clf.classify(AMBIGUOUS)
    assert first.template_id == second.template_id == "PL_7"
    assert first.confidence == second.confidence


def test_cl02_fresh_agents_agree_and_use_temperature_zero(monkeypatch):
    sent = {}

    def fake_post(url, json=None, **kw):
        sent.update(json)
        class R:
            def raise_for_status(self): pass
            def json(self): return {"choices": [{"message": {"content": answer_json}}]}
        return R()

    answer_json = json.dumps(answer("PL_7"))
    import httpx
    monkeypatch.setattr(httpx, "post", fake_post)
    clients = [OpenAICompatClient(base_url="http://x/v1") for _ in range(2)]
    results = [TemplateClassifier(catalogue("PL"), c).classify(AMBIGUOUS) for c in clients]
    assert results[0].template_id == results[1].template_id
    assert sent["temperature"] == 0
    assert sent["response_format"]["json_schema"]["strict"] is True


# =========================================================================== CL-03
def test_cl03_answer_follows_context():
    """'Interest income' in the finance-costs note vs the revenue note: context is what the model sees."""
    in_finance = LineContext(label="Interest income", note_title="Finance costs",
                             parent_label="Finance costs", parent_template_id="PL_7", sign="expense")
    in_revenue = LineContext(label="Interest income", note_title="Revenue",
                             parent_label="Revenue", parent_template_id="PL_1", sign="income")

    def by_context(prompt: str) -> dict:
        return answer("PL_7") if "note title: Finance costs" in prompt else answer("PL_1")

    clf, llm = make(by_context, use_quick_accept=False)
    a, b = clf.classify(in_finance), clf.classify(in_revenue)
    assert (a.template_id, b.template_id) == ("PL_7", "PL_1")
    assert len(llm.calls) == 2                       # not served from one cache entry
    assert "parent template: PL_7" in llm.calls[0]["user"]
    assert "parent template: PL_1" in llm.calls[1]["user"]


def test_cl03_context_reaches_the_prompt():
    ctx = LineContext(label="Auditing Services", note_title="Expenses", section="Remuneration",
                      parent_label="Other expenses", parent_template_id="PL_6", sign="expense",
                      company="Acme", industry="Food")
    p = build_user_prompt(ctx, catalogue("PL"))
    for needle in ("Auditing Services", "note title: Expenses", "section: Remuneration",
                   "parent statement line: Other expenses", "parent template: PL_6",
                   "amount sign after orientation: expense", "company: Acme", "PL_1 | Total Sales"):
        assert needle in p


# =========================================================================== CL-04
def test_cl04_no_cache_hit_across_companies():
    clf, llm = make(answer("PL_7"))
    a = LineContext(label="Finance costs", company="Acme", industry="Manufacturing")
    b = a.model_copy(update={"company": "Beta Pty Ltd"})
    clf.classify(a); clf.classify(b)
    assert len(llm.calls) == 2
    clf.classify(a)                                   # same company: cache hit
    assert len(llm.calls) == 2


def test_cl04_no_cache_hit_across_industries():
    clf, llm = make(answer("PL_7"))
    a = LineContext(label="Finance costs", company="Acme", industry="Manufacturing")
    clf.classify(a); clf.classify(a.model_copy(update={"industry": "Mining"}))
    assert len(llm.calls) == 2


def test_cl04_approved_label_is_per_company():
    clf, llm = make(answer("PL_7"))
    clf.approve("Acme", "Finance costs", "PL_7")
    mine = clf.classify(AMBIGUOUS)
    assert mine.method == Method.APPROVED and not llm.calls
    other = clf.classify(AMBIGUOUS.model_copy(update={"company": "Beta"}))
    assert other.method != Method.APPROVED and len(llm.calls) == 1


def test_approve_rejects_id_outside_catalogue():
    clf, _ = make(answer("PL_7"))
    with pytest.raises(ValueError):
        clf.approve("Acme", "x", "BS_1")


# =========================================================================== CL-05
def test_cl05_new_adapter_does_not_reuse_old_cache():
    shared = {}
    old, llm_old = make(answer("PL_7"), llm=ScriptedLLM(answer("PL_7"), adapter="lora-v1"), cache=shared)
    new, llm_new = make(answer("PL_6"), llm=ScriptedLLM(answer("PL_6"), adapter="lora-v2"), cache=shared)
    assert old.classify(AMBIGUOUS).template_id == "PL_7"
    assert new.classify(AMBIGUOUS).template_id == "PL_6"       # not the old cached PL_7
    assert len(llm_new.calls) == 1


def test_cl05_changed_catalogue_does_not_reuse_cache():
    shared = {}
    a, _ = make(answer("PL_7"), cache=shared)
    cat = catalogue("PL")
    cat[6] = cat[6].model_copy(update={"description": "Interest paid on loans, leases and overdrafts"})
    b = TemplateClassifier(cat, ScriptedLLM(answer("PL_7")), cache=shared)
    assert a.cache_key(AMBIGUOUS) != b.cache_key(AMBIGUOUS)


# =========================================================================== CL-06
@pytest.mark.parametrize("label,expected", [("Income tax expense", "PL_8"),
                                            ("Raw materials and consumables used", "PL_4"),
                                            ("Selling and distribution expenses", "PL_6"),
                                            ("Other income", "PL_1")])
def test_cl06_clear_winner_is_quick_accepted_without_llm(label, expected):
    clf, llm = make(answer("PL_6"))                  # would be wrong if it were ever asked
    a = clf.classify(LineContext(label=label))
    assert (a.template_id, a.method) == (expected, Method.QUICK)
    assert not llm.calls and not a.needs_review


def test_cl06_unclear_line_is_not_quick_accepted():
    clf, llm = make(answer("PL_7"))
    assert clf.classify(AMBIGUOUS).method == Method.LLM and len(llm.calls) == 1


def test_cl06_quick_accept_can_be_disabled_for_evaluation():
    clf, llm = make(answer("PL_8"), use_quick_accept=False)
    clf.classify(LineContext(label="Income tax expense"))
    assert len(llm.calls) == 1


# =========================================================================== CL-07
def test_cl07_low_confidence_goes_to_catch_all_and_run_needs_review():
    clf, _ = make(answer("PL_7", conf=0.79))
    res = clf.classify_batch([AMBIGUOUS])
    a = res.assignments[0]
    assert (a.template_id, a.method, a.needs_review) == ("PL_6", Method.CATCH_ALL, True)
    assert "PL_7" in a.reason                       # reviewer can see what the model wanted
    assert res.status == RunStatus.NEEDS_REVIEW


def test_cl07_confidence_at_threshold_is_accepted():
    clf, _ = make(answer("PL_7", conf=0.80))
    a = clf.classify(AMBIGUOUS)
    assert (a.template_id, a.needs_review) == ("PL_7", False)


def test_cl07_clean_batch_is_ok_and_counts_llm_calls():
    clf, _ = make(answer("PL_7"))
    res = clf.classify_batch([AMBIGUOUS, LineContext(label="Income tax expense")])
    assert res.status == RunStatus.OK and res.llm_calls == 1


# =========================================================================== CL-08
def test_cl08_thinking_is_off_in_the_request(monkeypatch):
    sent = {}
    import httpx

    def fake_post(url, json=None, **kw):
        sent.update(json)
        class R:
            def raise_for_status(self): pass
            def json(self): return {"choices": [{"message": {"content": '{"template_id":"PL_7","confidence":0.9,"reason":"x"}'}}]}
        return R()
    monkeypatch.setattr(httpx, "post", fake_post)
    TemplateClassifier(catalogue("PL"), OpenAICompatClient()).classify(AMBIGUOUS)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_cl08_answer_with_thinking_text_or_extra_fields_is_rejected():
    for bad in ('<think>hmm</think>' + json.dumps(answer("PL_7")),
                json.dumps({**answer("PL_7"), "thinking": "let me see"})):
        clf, _ = make(bad)
        assert clf.classify(AMBIGUOUS).method == Method.CATCH_ALL


def test_cl08_answer_schema_has_exactly_the_three_fields():
    props = build_answer_model(["PL_1", "PL_2"]).model_json_schema()
    assert set(props["properties"]) == {"template_id", "confidence", "reason"}
    assert props["additionalProperties"] is False


# =========================================================================== CL-09
def test_cl09_never_exceeds_fixed_sequence():
    clf, llm = make("garbage")                     # worst case: reaches every step
    a = clf.classify(AMBIGUOUS)
    assert len([s for s in a.steps if s[0].isdigit()]) <= MAX_STEPS
    assert len(llm.calls) == 1                     # no retry loop on a bad answer


def test_cl09_steps_run_in_order():
    clf, _ = make(answer("PL_7"))
    a = clf.classify(AMBIGUOUS)
    assert a.steps == ["1:context", "2:fast_path", "3:shortlist", "4:quick_accept", "5:llm", "6:catch_all"]


# =========================================================================== 3. PL / BS switch
def test_table_code_selects_catalogue_and_allowed_ids():
    clf, llm = make(answer("BS_2"), table="BS")
    a = clf.classify(LineContext(table="BS", label="Trade and other receivables",
                                 sign="asset"), )
    ids = llm.calls[0]["schema"]["properties"]["template_id"]["enum"] if llm.calls else None
    assert a.template_id == "BS_2"
    assert ids is None or all(i.startswith("BS_") for i in ids)
    assert clf.allowed_ids == [f"BS_{i}" for i in range(1, 9)]


def test_bs_quick_accept_and_llm_paths():
    clf, llm = make(answer("BS_3"), table="BS")
    assert clf.classify(LineContext(table="BS", label="Share capital")).template_id == "BS_7"
    assert not llm.calls
    assert clf.classify(LineContext(table="BS", label="Property, plant and equipment")).template_id in {"BS_3"}


def test_bs_low_confidence_has_no_catch_all_so_line_is_left_unmapped_and_flagged():
    assert CATCH_ALL["BS"] is None
    clf, _ = make(answer("BS_2", conf=0.4), table="BS")
    a = clf.classify(LineContext(table="BS", label="Prepayments"))
    assert a.template_id is None and a.needs_review


def test_pl_line_rejected_by_bs_classifier():
    clf, _ = make(answer("BS_2"), table="BS")
    with pytest.raises(ValueError):
        clf.classify(LineContext(table="PL", label="Revenue"))


def test_mixed_catalogue_is_refused():
    with pytest.raises(ValueError):
        TemplateClassifier(catalogue("PL") + catalogue("BS"), ScriptedLLM(answer("PL_1")))


def test_lexical_embedder_ranks_obvious_matches_first():
    cat = catalogue("PL")
    e = LexicalEmbedder()
    e.fit([f"{t.name}. {t.description}" for t in cat])
    sims = e.similarities("Income tax expense")
    assert cat[max(range(8), key=sims.__getitem__)].template_id == "PL_8"
    assert e.similarities("zzz qqq") == [0.0] * 8


# =========================================================================== 4. Hugging Face model
HF_ON = os.environ.get("CLASSIFIER_HF") == "1"
HF_MODEL = os.environ.get("CLASSIFIER_HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")


@pytest.fixture(scope="module")
def hf_llm():
    return HFTransformersClient(HF_MODEL, cache_dir=os.environ.get("HF_HOME"),
                                load_in_4bit=os.environ.get("CLASSIFIER_HF_4BIT") == "1")


@pytest.mark.skipif(not HF_ON, reason="set CLASSIFIER_HF=1 to run the real model")
def test_hf_reply_is_valid_json_with_allowed_id(hf_llm):
    """Guided decoding: whatever the model thinks, the reply parses and the ID is in the catalogue."""
    clf = TemplateClassifier(catalogue("PL"), hf_llm, use_quick_accept=False)
    a = clf.classify(LineContext(label="Completely unrelated gibberish xyzzy"))
    assert clf.last_error == "" and a.method in (Method.LLM, Method.CATCH_ALL)
    assert a.template_id in clf.allowed_ids


@pytest.mark.skipif(not HF_ON, reason="set CLASSIFIER_HF=1 to run the real model")
def test_hf_is_deterministic(hf_llm):
    clf1 = TemplateClassifier(catalogue("PL"), hf_llm, use_quick_accept=False)
    clf2 = TemplateClassifier(catalogue("PL"), hf_llm, use_quick_accept=False)
    assert clf1.classify(AMBIGUOUS).model_dump() == clf2.classify(AMBIGUOUS).model_dump()


@pytest.mark.skipif(not HF_ON, reason="set CLASSIFIER_HF=1 to run the real model")
def test_hf_bs_table_only_returns_bs_ids(hf_llm):
    clf = TemplateClassifier(catalogue("BS"), hf_llm, use_quick_accept=False)
    a = clf.classify(LineContext(table="BS", label="Amounts owing to suppliers", sign="liability"))
    assert a.template_id is None or a.template_id.startswith("BS_")


@pytest.mark.skipif(not HF_ON, reason="set CLASSIFIER_HF=1 to run the real model")
@pytest.mark.parametrize("ctx,expected", [
    (LineContext(label="Income tax expense"), "PL_8"),
    (LineContext(label="Raw materials and consumables used"), "PL_4"),
    (LineContext(label="Interest expense", note_title="Finance costs", parent_template_id="PL_7"), "PL_7"),
    (LineContext(label="Depreciation of plant and equipment", note_title="Expenses"), "PL_5"),
    (LineContext(label="Sale of Goods", note_title="Revenue", parent_template_id="PL_1"), "PL_1"),
])
def test_hf_pl_lines(hf_llm, ctx, expected):
    clf = TemplateClassifier(catalogue("PL"), hf_llm, use_quick_accept=False, threshold=0.0)
    assert clf.classify(ctx).template_id == expected


# =========================================================================== 5. local server
LIVE_URL = os.environ.get("CLASSIFIER_LLM_URL")


@pytest.mark.skipif(not LIVE_URL, reason="set CLASSIFIER_LLM_URL to a local OpenAI-compatible server")
@pytest.mark.parametrize("ctx,expected", [
    (LineContext(label="Sale of Goods", note_title="Revenue", parent_label="Revenue", parent_template_id="PL_1"), "PL_1"),
    (LineContext(label="Defined contribution superannuation expense", note_title="Expenses"), "PL_3"),
    (LineContext(label="Taxation Services", note_title="Expenses", section="Auditors' remuneration"), "PL_6"),
    (LineContext(label="Interest expense", note_title="Finance costs", parent_template_id="PL_7"), "PL_7"),
    (LineContext(label="Depreciation of plant and equipment", note_title="Expenses"), "PL_5"),
])
def test_live_model_pl_lines(ctx, expected):
    llm = OpenAICompatClient(base_url=LIVE_URL, model=os.environ.get("CLASSIFIER_LLM_MODEL", "Qwen/Qwen3.5-4B-Instruct"))
    clf = TemplateClassifier(catalogue("PL"), llm, use_quick_accept=False)
    assert clf.classify(ctx).template_id == expected
