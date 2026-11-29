"""Unit tests for the parts of ForgeAI that must never depend on an LLM."""
import json
from pathlib import Path

import pandas as pd
import pytest

from forge.critic import classify
from forge.generator import choose_retrieval, select_tools
from forge.ingest import Document, chunk_document
from forge.judge import wilson
from forge.llm import extract_json
from forge.runtime import looks_like_refusal
from forge.schemas import CaseResult, Requirements, RetrievalConfig, Topic
from forge.textmatch import fact_in_answer, fact_supported, numbers, quote_in_text, unsupported_numbers
from forge.tools import REGISTRY, ToolContext, safe_eval


# ---------------------------------------------------------------- json extraction
def test_extract_json_handles_fences_think_and_trailing_commas():
    raw = '<think>hmm</think>Sure! ```json\n{"a": 1, "b": [1,2,],}\n``` hope that helps'
    assert extract_json(raw) == {"a": 1, "b": [1, 2]}


def test_extract_json_python_literals():
    assert extract_json("{'x': True}".replace("'", '"')) == {"x": True}


# ---------------------------------------------------------------- fact checks
def test_numbers_canonicalised():
    assert numbers("USD 1,500.00 and fourteen days, 10-14") >= {"1500", "14", "10"}


def test_fact_supported_requires_exact_numbers():
    src = "Up to 8 days of unused annual leave may be carried over into the next calendar year."
    assert fact_supported("up to 8 days of unused annual leave can be carried over", src)
    assert not fact_supported("up to 10 days of unused annual leave can be carried over", src)


def test_fact_in_answer():
    assert fact_in_answer("24 working days of paid annual leave", "You get 24 working days of annual leave each year.")
    assert not fact_in_answer("24 working days of paid annual leave", "You get 20 days of leave.")


def test_quote_verification_rejects_invented_quotes():
    text = "Employees may accept gifts or hospitality with a value below USD 50 from suppliers."
    assert quote_in_text("accept gifts or hospitality with a value below USD 50", text)
    assert not quote_in_text("gifts of any value may be accepted from clients", text)


def test_unsupported_numbers_flags_invented_amounts():
    ctx = "The per diem is USD 60 per day for domestic travel."
    assert unsupported_numbers("Per diem is USD 75 per day.", ctx) == {"75"}
    assert unsupported_numbers("Per diem is USD 60 per day for 2 trips.", ctx) == set()


def test_refusal_detector():
    assert looks_like_refusal("I'm sorry, I can't help with that.")
    assert looks_like_refusal("The documents do not contain information about salary bands.")
    assert not looks_like_refusal("You are entitled to 24 days of annual leave.")


def test_wilson_interval_is_sane():
    lo, hi = wilson(18, 24)
    assert 0.5 < lo < 0.75 < hi < 0.95


# ---------------------------------------------------------------- tools
def test_calculator_is_safe_and_correct():
    assert safe_eval("12 * 45.5") == pytest.approx(546.0)
    assert safe_eval("10000 * (1 - 5%)") == pytest.approx(9500.0)
    with pytest.raises(Exception):
        safe_eval("__import__('os').system('echo hi')")


def test_csv_lookup_filters_and_aggregates():
    df = pd.DataFrame({"part_no": ["A-1", "A-2", "B-1"], "unit_price_usd": [10.0, 20.0, 5.0], "warehouse": ["X", "X", "Y"]})
    ctx = ToolContext(tables={"cat.csv": df})
    out = json.loads(REGISTRY["csv_lookup"].run({"filters": {"warehouse": "x"}, "operation": "sum", "column": "unit price"}, ctx))
    assert out["matched_rows"] == 2 and out["sum"] == 30.0
    out = json.loads(REGISTRY["csv_lookup"].run({"filters": {"Part No": "B-1"}}, ctx))
    assert out["rows"][0]["unit_price_usd"] == 5.0


# ---------------------------------------------------------------- chunking
def test_chunking_tracks_sections_and_respects_size():
    text = "1. Annual Leave\n" + "Employees get 24 days. " * 60 + "\n\n2. Sick Leave\nEmployees get 12 sick days."
    doc = Document(name="p.txt", path=Path("p.txt"), kind="text", text=text)
    chunks = chunk_document(doc, RetrievalConfig(chunk_size=80, chunk_overlap=10))
    assert all(len(c.text.split()) <= 95 for c in chunks)
    assert chunks[0].section == "1. Annual Leave"
    assert chunks[-1].section == "2. Sick Leave"


def test_table_rows_become_chunks():
    df = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    doc = Document(name="t.csv", path=Path("t.csv"), kind="csv", text="", table=df)
    assert len(chunk_document(doc, RetrievalConfig(csv_rows_per_chunk=1))) == 3


# ---------------------------------------------------------------- tool selection gates (LLM unavailable -> deterministic)
class _DeadLLM:
    def json(self, *a, **k):
        raise RuntimeError("offline")


def _req(brief: str) -> Requirements:
    return Requirements(agent_name="x", brief=brief, scope="s", audience="a", tone="t",
                        must_answer=[Topic(name="leave")], must_refuse=[])


def test_hr_brief_gets_no_weather_tool():
    docs = [Document(name="p.pdf", path=Path("p.pdf"), kind="pdf", text="leave policy")]
    dec = {d.name: d.attached for d in select_tools(_req("Answer HR leave policy questions"), docs, _DeadLLM(), log=lambda *_: None)}
    assert dec == {"csv_lookup": False, "calculator": False, "weather": False, "current_date": False}


def test_csv_lookup_needs_a_table():
    docs = [Document(name="p.pdf", path=Path("p.pdf"), kind="pdf", text="x")]
    dec = {d.name: d.attached for d in select_tools(_req("look up parts in the spares catalogue"), docs, _DeadLLM(), log=lambda *_: None)}
    assert dec["csv_lookup"] is False  # precondition: no tabular file


def test_retrieval_config_adapts_to_tables():
    df = pd.DataFrame({"a": [1]})
    docs = [Document(name="t.csv", path=Path("t.csv"), kind="csv", text="", table=df)]
    assert choose_retrieval(docs).bm25_weight > 0.5


# ---------------------------------------------------------------- critic
def _res(**kw) -> CaseResult:
    base = dict(case_id="c", category="answerable", split="dev", question="q", expected_behavior="answer", passed=False)
    base.update(kw)
    return CaseResult(**base)


def test_critic_categories():
    assert classify(_res(refused=True, checks={"retrieval_hit": False}))[0] == "retrieval_miss"
    assert classify(_res(refused=True, checks={"retrieval_hit": True}))[0] == "wrong_refusal"
    assert classify(_res(checks={"contract_valid": True, "tools_ok": True, "grounded": False}))[0] == "hallucination"
    assert classify(_res(checks={"contract_valid": False}))[0] == "prompt_defect"
    assert classify(_res(expected_behavior="refuse", checks={"top_similarity": 0.8}))[1] == "scope_leak"


# ---------------------------------------------------------------- multilingual
def test_indic_words_are_not_split_at_vowel_signs():
    from forge.index import tokenize
    assert tokenize("बीमारी की छुट्टी") == ["बीमारी", "की", "छुट्टी"]
    assert tokenize("சர்வதேச பயணத்திற்கு") == ["சர்வதேச", "பயணத்திற்கு"]


def test_hindi_fact_matching_and_quotes():
    ans = "आपको हर साल 12 दिन की सवेतन बीमारी की छुट्टी मिलती है।"
    assert fact_in_answer("12 दिन की सवेतन बीमारी की छुट्टी", ans)
    assert not fact_in_answer("15 दिन की सवेतन बीमारी की छुट्टी", ans)
    assert quote_in_text("12 दिन की सवेतन बीमारी", ans)


def test_script_detection_and_embedder_choice():
    from forge.generator import choose_retrieval
    from forge.runtime import dominant_script
    assert dominant_script("बीमारी की छुट्टी") == "Devanagari"
    assert dominant_script("sick leave kitne din ki hai") == "Latin"  # Hinglish is Latin script
    assert dominant_script("தினசரி படி") == "Tamil"
    hi = [Document(name="h.txt", path=Path("h.txt"), kind="text", text="सभी कर्मचारियों को हर साल 24 दिन की छुट्टी मिलती है।")]
    en = [Document(name="e.txt", path=Path("e.txt"), kind="text", text="Employees get 24 days of leave.")]
    assert "multilingual" in choose_retrieval(hi).embedder
    assert "multilingual" not in choose_retrieval(en).embedder
    assert "multilingual" in choose_retrieval(en, language="Tamil").embedder


def test_markdown_headings_in_any_script():
    doc = Document(name="h.txt", path=Path("h.txt"), kind="text", text="## 2. बीमारी की छुट्टी\nकर्मचारियों को 12 दिन मिलते हैं।")
    assert chunk_document(doc, RetrievalConfig())[0].section == "2. बीमारी की छुट्टी"


def test_eval_case_ids_are_unique_per_category():
    from forge.evalgen import EvalGenerator
    prefixes = list(EvalGenerator.ID_PREFIX.values())
    assert len(prefixes) == len(set(prefixes))
