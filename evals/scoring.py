"""Métricas de trayectoria (puras, sin I/O): routing, herramienta, respuesta y éxito end-to-end.

Routing y éxito se miden por separado: si una consulta falla, se sabe si fue el router
(eligió mal el dominio) o el especialista (eligió bien pero respondió mal).
"""

import statistics
import unicodedata
from collections import defaultdict

from src.domain.stopping import SUCCESS_STOPS


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in text if not unicodedata.combining(char))


def score_case(case: dict, output: dict) -> dict:
    route_ok = sorted(output["route"]) == sorted(case["expected_route"])
    tools = output["tools_used"]
    expected_tool = case.get("expected_tool")
    if expected_tool == "create_ticket":
        tool_ok = bool(output.get("ticket_id"))
    elif expected_tool:
        tool_ok = any(tool.endswith(expected_tool) for tool in tools)
    else:
        tool_ok = not output.get("ticket_id")  # una pregunta no debe crear tickets
    if case.get("forbid_ticket") and output.get("ticket_id"):
        tool_ok = False
    answer = normalize(output["answer"])
    answer_ok = (
        all(normalize(term) in answer for term in case.get("must_include", []))
        and (not case.get("any_of") or any(normalize(term) in answer for term in case["any_of"]))
        and not any(normalize(term) in answer for term in case.get("must_not_include", []))
    )
    stop_ok = output["stop_reason"] in {reason.value for reason in SUCCESS_STOPS}
    if "expected_escalation" in case:  # el caso mide al escalador: debe derivar (o no)
        answer_ok = answer_ok and bool(output.get("escalation")) == case["expected_escalation"]
    return {"routing_ok": route_ok, "tool_ok": tool_ok, "answer_ok": answer_ok, "stop_ok": stop_ok,
            "success": route_ok and tool_ok and answer_ok and stop_ok}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def summarize(rows: list[dict]) -> dict:
    def block(items: list[dict]) -> dict:
        n = len(items)
        return {
            "n": n,
            "routing_accuracy": round(sum(r["score"]["routing_ok"] for r in items) / n, 3),
            "success_rate": round(sum(r["score"]["success"] for r in items) / n, 3),
            "avg_steps": round(statistics.mean(r["output"]["steps"] for r in items), 2),
            "avg_cost_usd": round(statistics.mean(r["output"]["cost_usd"] for r in items), 6),
            "p95_latency_s": round(percentile([r["output"]["latency_s"] for r in items], 95), 2),
            "stops": dict(sorted(_count(r["output"]["stop_reason"] for r in items).items())),
        }

    by_type = defaultdict(list)
    for row in rows:
        by_type[row["case"]["type"]].append(row)
    by_run = defaultdict(list)
    for row in rows:
        by_run[row.get("run", 1)].append(row)
    return {
        "overall": block(rows),
        "by_type": {name: block(items) for name, items in sorted(by_type.items())},
        "success_by_run": {str(run): block(items)["success_rate"] for run, items in sorted(by_run.items())},
        "failures": dict(sorted(_count(r["case"].get("id") for r in rows if not r["score"]["success"]).items())),
    }


def _count(values) -> dict:
    counts: dict = defaultdict(int)
    for value in values:
        counts[value] += 1
    return counts
