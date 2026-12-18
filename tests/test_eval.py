"""Tests for the evaluation code (offline: fake pages, fake system, fake judge)."""
import json
import runpy

import pytest

from eval import dataset, report, run_eval
from eval.judge import judge_answer
from eval.metrics import summarize
from src import config
from src.naive_rag import run_naive
from src.resilience import DailyLimitError
from tests.conftest import FakeLLM, fake_search


def _page(source, page, text):
    return {"source": source, "page": page, "text": text, "norm": dataset.normalize(text)}


PAGES = [
    _page("react_2210.03629.pdf", 1, "ReAct overview. ALFWorld and\nWebShop benchmarks"),
    _page("react_2210.03629.pdf", 2, "Few-shot prompting details."),
    _page("selfrag_2310.11511.pdf", 3, "Reflection tokens such as Retrieve and ISREL"),
]

S1 = {"id": "s1", "type": "single_hop", "question": "q1", "gold_answer": "a1",
      "gold_sources": [{"paper": "2210.03629", "terms": ["ALFWorld", "WebShop"]}]}
M1 = {"id": "m1", "type": "multi_hop", "question": "q2", "gold_answer": "a2",
      "gold_sources": [{"paper": "2210.03629", "terms": ["few-shot"]},
                       {"paper": "2310.11511", "terms": ["reflection tokens"]}]}
U1 = {"id": "u1", "type": "unanswerable", "question": "q3", "gold_answer": "ABSTAIN",
      "check_terms": [["Reflexion", "HumanEval"]]}


# ---------------------------------------------------------------- gold pages and hit rate

def test_terms_match_across_line_breaks_and_case():
    assert dataset.pages_with_terms(["alfworld", "webshop"], "2210.03629", PAGES) == [("react_2210.03629.pdf", 1)]


def test_gold_resolution_does_not_use_the_retriever():
    gold = dataset.resolve_gold(M1, PAGES)
    assert [g["pages"] for g in gold] == [[("react_2210.03629.pdf", 2)], [("selfrag_2310.11511.pdf", 3)]]


def test_hit_rate_gives_partial_credit_for_multi_hop():
    only_react = [{"source": "react_2210.03629.pdf", "page": 2}]
    both = only_react + [{"source": "selfrag_2310.11511.pdf", "page": 3}]
    assert dataset.hit_rate(M1, only_react, PAGES) == 0.5
    assert dataset.hit_rate(M1, both, PAGES) == 1.0
    assert dataset.hit_rate(S1, [{"source": "react_2210.03629.pdf", "page": 7}], PAGES) == 0.0
    assert dataset.hit_rate(U1, both, PAGES) is None


def test_shipped_dataset_is_well_formed():
    items = dataset.load_dataset()
    assert len(items) == 26 and len({i["id"] for i in items}) == 26
    types = [i["type"] for i in items]
    assert types.count("single_hop") == 10 and types.count("multi_hop") == 8 and types.count("unanswerable") == 8
    for i in items:
        if i["type"] == "unanswerable":
            assert i["gold_answer"] == "ABSTAIN" and i["check_terms"]
        else:
            assert i["gold_answer"] != "ABSTAIN" and all(g["paper"] and g["terms"] for g in i["gold_sources"])
    assert all(len(i["gold_sources"]) == 2 for i in items if i["type"] == "multi_hop")


def test_validate_script_runs(monkeypatch, tmp_path, capsys):
    pages_file = tmp_path / "pages.jsonl"
    pages_file.write_text("\n".join(json.dumps({k: v for k, v in p.items() if k != "norm"}) for p in PAGES))
    monkeypatch.setattr(config, "PAGES_FILE", pages_file)
    dataset.load_pages.cache_clear()
    runpy.run_module("eval.validate_dataset", run_name="__main__")
    out = capsys.readouterr().out
    assert "ok   s01: 2210.03629 -> pages [1]" in out and "problem(s)" in out
    dataset.load_pages.cache_clear()


# ---------------------------------------------------------------- judge and baseline

def final_with(abstained=False, citations=1):
    cites = [{"id": f"e{i}", "claim": f"c{i}", "origin": "corpus", "source": "x.pdf", "title": "X", "page": 1}
             for i in range(citations)]
    return {"abstained": abstained, "answer": "An answer.", "citations": cites,
            "evidence": [{"id": c["id"], "text": "evidence text", "source": "x.pdf", "page": 1} for c in cites]}


def test_judge_skips_the_call_when_the_system_abstained():
    assert judge_answer(S1, final_with(abstained=True)) == {"correctness": 0.0, "claim_support": [],
                                                            "reason": "system abstained"}


def test_judge_snaps_score_and_matches_claim_count():
    result = judge_answer(S1, final_with(citations=3))
    assert result["correctness"] == 1.0 and result["claim_support"] == [True, True, True]


def test_naive_rag_uses_the_same_output_format(monkeypatch):
    monkeypatch.setattr("src.naive_rag.hybrid_search", fake_search)
    final = run_naive("What is ReAct?")["final"]
    assert final["verification_status"] == "none" and not final["abstained"]
    assert final["llm_calls"] == 1 and final["evidence"] and final["citations"]


# ---------------------------------------------------------------- metrics

def rec(id, type, abstained=False, correctness=None, support=(), hit=None, tokens=(1000, 100), latency=10.0, partial=False):
    return {"id": id, "type": type, "abstained": abstained, "partial": partial, "hit_rate": hit, "error": None,
            "judge": None if correctness is None else {"correctness": correctness, "claim_support": list(support)},
            "input_tokens": tokens[0], "output_tokens": tokens[1], "latency_s": latency, "llm_calls": 5}


def test_summarize():
    records = [rec("s1", "single_hop", correctness=1.0, support=[True, True], hit=1.0),
               rec("s2", "single_hop", abstained=True, correctness=0.0, hit=0.0),
               rec("m1", "multi_hop", correctness=0.5, support=[True, False], hit=0.5),
               rec("u1", "unanswerable", abstained=True),
               rec("u2", "unanswerable", abstained=False)]
    s = summarize(records)
    assert s["correctness"] == pytest.approx(0.5) and s["correctness_single"] == pytest.approx(0.5)
    assert s["correctness_multi"] == 0.5 and s["retrieval_hit_rate"] == pytest.approx(0.5)
    assert s["faithfulness"] == pytest.approx(0.75)              # mean of 1.0 and 0.5; abstained answer excluded
    assert s["abstention_accuracy"] == 0.5 and s["false_abstention"] == pytest.approx(1 / 3)
    assert s["tokens"] == 1100 and s["n_judged"] == 3


# ---------------------------------------------------------------- the resumable runner

def fake_final(abstained=False):
    return {"final": {"answer": "ans", "abstained": abstained, "partial": False, "verification_status": "passed",
                      "citations": [], "evidence": [{"id": "e", "source": "react_2210.03629.pdf", "page": 1,
                                                     "origin": "corpus", "title": "R", "text": "t"}],
                      "sub_queries": ["q"], "llm_calls": 3, "input_tokens": 100, "output_tokens": 10}}


def fake_judge(item, final):
    return {"correctness": 1.0, "claim_support": [], "reason": "ok"}


def test_runner_caches_and_resumes_after_a_daily_limit(tmp_path):
    items, calls = [S1, M1, U1], []

    def system(question):
        calls.append(question)
        if question == "q3" and len(calls) == 3:                   # quota runs out on the third question
            raise DailyLimitError("daily quota used up")
        return fake_final()

    first = run_eval.run("full", items, tmp_path, system, fake_judge, log=lambda *a: None, pages=PAGES)
    assert first["stopped_by_quota"] and set(first["records"]) == {"s1", "m1"}
    assert all(r["judge"] for r in first["records"].values())      # judged before the stop

    calls.clear()
    second = run_eval.run("full", items, tmp_path, system, fake_judge, log=lambda *a: None, pages=PAGES)
    assert not second["stopped_by_quota"] and calls == ["q3"]       # only the missing question ran
    assert set(second["records"]) == {"s1", "m1", "u1"} and second["records"]["u1"]["judge"] is None


def test_runner_records_a_crash_and_retries_it_next_time(tmp_path):
    state = {"fail": True}

    def system(question):
        if state["fail"]:
            raise RuntimeError("boom")
        return fake_final()

    first = run_eval.run("full", [S1], tmp_path, system, fake_judge, log=lambda *a: None, pages=PAGES)
    assert "boom" in first["records"]["s1"]["error"] and first["records"]["s1"]["abstained"]
    state["fail"] = False
    second = run_eval.run("full", [S1], tmp_path, system, fake_judge, log=lambda *a: None, pages=PAGES)
    assert second["records"]["s1"]["error"] is None and second["records"]["s1"]["hit_rate"] == 1.0


def test_judge_quota_stop_keeps_answers_and_judges_later(tmp_path):
    def broken_judge(item, final):
        raise DailyLimitError("judge quota")

    first = run_eval.run("full", [S1], tmp_path, lambda q: fake_final(), broken_judge, log=lambda *a: None, pages=PAGES)
    assert first["stopped_by_quota"] and first["records"]["s1"]["judge"] is None
    second = run_eval.run("full", [S1], tmp_path, lambda q: (_ for _ in ()).throw(AssertionError("must not rerun")),
                          fake_judge, log=lambda *a: None, pages=PAGES)
    assert second["records"]["s1"]["judge"]["correctness"] == 1.0


def test_limit_and_no_judge(tmp_path):
    out = run_eval.run("full", [S1, M1], tmp_path, lambda q: fake_final(), fake_judge, use_judge=False,
                       limit=1, log=lambda *a: None, pages=PAGES)
    assert list(out["records"]) == ["s1"] and out["records"]["s1"]["judge"] is None


# ---------------------------------------------------------------- report

def test_report_compares_ablations_on_the_same_questions_only():
    full = [rec("s1", "single_hop", correctness=1.0, support=[True], hit=1.0),
            rec("m1", "multi_hop", correctness=1.0, support=[True], hit=1.0),
            rec("u1", "unanswerable", abstained=True)]
    # the ablation run only covered m1 and u1 (a subset); s1 must NOT be counted in the baseline
    no_planner = [rec("m1", "multi_hop", correctness=0.5, support=[True], hit=0.5, latency=5.0),
                  rec("u1", "unanswerable", abstained=False, latency=5.0)]
    naive = [rec("s1", "single_hop", correctness=0.5, support=[True], hit=1.0)]
    text = report.build_report({"naive": naive, "full": full, "no_planner": no_planner})
    assert "Naive RAG" in text and "Agentic RAG (full)" in text
    ablation = text.split("### Ablation")[1]
    assert "(2 questions" in ablation                       # s1 excluded from the base
    assert "+50 pts" in ablation                            # multi-hop correctness: 100% vs 50%
    assert "noise" in text


def test_report_without_ablations_has_no_ablation_section():
    text = report.build_report({"naive": [rec("s1", "single_hop", correctness=1.0, support=[True], hit=1.0)]})
    assert "### Ablation" not in text and "Naive RAG" in text
