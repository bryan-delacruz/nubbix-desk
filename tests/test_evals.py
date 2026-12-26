from evals.runner import load_dataset
from evals.scoring import normalize, percentile, score_case, summarize


def output(**overrides):
    base = {"route": ["HR"], "tools_used": ["HR.search_docs"], "answer": "Son 14 días corridos", "stop_reason": "respuesta",
            "ticket_id": None, "steps": 3, "cost_usd": 0.0003, "latency_s": 3.0}
    return {**base, **overrides}


CASE = {"id": "hr", "type": "un_dominio", "expected_route": ["HR"], "expected_tool": None, "must_include": ["14 dias"]}


def test_success_requires_route_tool_answer_and_stop():
    assert score_case(CASE, output())["success"]
    assert not score_case(CASE, output(route=["IT"]))["success"]
    assert not score_case(CASE, output(answer="no sé"))["success"]
    assert not score_case(CASE, output(stop_reason="max_pasos"))["success"]
    assert not score_case(CASE, output(ticket_id="TICK-000000"))["tool_ok"]


def test_expected_tools_and_terms():
    create = {**CASE, "expected_tool": "create_ticket", "must_include": []}
    assert score_case(create, output(ticket_id="TICK-1"))["tool_ok"] and not score_case(create, output())["tool_ok"]
    status = {**CASE, "expected_tool": "get_ticket_status", "must_include": [], "any_of": ["open"], "must_not_include": ["secreto"]}
    assert score_case(status, output(tools_used=["IT.get_ticket_status"], answer="Está OPEN"))["success"]
    assert not score_case(status, output(tools_used=["IT.get_ticket_status"], answer="OPEN secreto"))["answer_ok"]
    forbid = {**CASE, "forbid_ticket": True, "expected_tool": "get_ticket_status", "must_include": []}
    assert not score_case(forbid, output(tools_used=["get_ticket_status"], ticket_id="TICK-1"))["tool_ok"]


def test_summary_by_type():
    rows = [{"case": CASE, "output": output(), "score": score_case(CASE, output())},
            {"case": {**CASE, "type": "x"}, "output": output(route=[]), "score": score_case(CASE, output(route=[]))}]
    summary = summarize(rows)
    assert summary["overall"]["routing_accuracy"] == 0.5 and summary["by_type"]["x"]["success_rate"] == 0.0
    assert summary["success_by_run"] == {"1": 0.5} and summary["failures"] == {"hr": 1}


def test_helpers():
    assert normalize("Día ÚLTIMO") == "dia ultimo"
    assert percentile([], 95) == 0.0 and percentile([1, 2, 3], 95) == 3


def test_dataset_has_25_labeled_cases():
    cases = load_dataset()
    assert len(cases) >= 25 and len({case["id"] for case in cases}) == len(cases)
    assert all({"query", "type", "expected_route", "expected_tool"} <= case.keys() for case in cases)
    assert {"un_dominio", "accion_ticket", "estado_ticket", "multi_dominio", "fuera_de_alcance", "escalamiento", "memoria"} <= {case["type"] for case in cases}


def test_expected_escalation_is_checked():
    case = {**CASE, "expected_escalation": True, "must_include": []}
    assert not score_case(case, output())["success"]
    assert score_case(case, output(escalation={"team": "HR"}))["success"]
    control = {**CASE, "expected_escalation": False}
    assert not score_case(control, output(escalation={"team": "HR"}))["success"]
