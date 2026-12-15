"""Evals de trayectoria: routing accuracy y éxito end-to-end, con pasos, costo y latencia.

Uso:
    python -m evals.runner                       # grafo multi-agente (HITL auto-aprobado)
    python -m evals.runner --system handwritten  # agente único escrito a mano (línea base)
    python -m evals.runner --ids st-01 x-01      # solo algunos casos
    python -m evals.runner --ids mem-01 mem-02 mem-03 --no-memory   # efecto de la memoria

Cada corrida usa una base de tickets propia (data/eval_tickets.db), recreada con los tickets de
demostración, y guarda el detalle en evals/results/<system>.json. Con Langfuse configurado,
cada traza recibe los scores routing_ok y success.
"""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from evals.scoring import score_case, summarize
from mcp_server.seed import seed
from src.infrastructure.config import ROOT
from src.interfaces.container import Container

DATASET = Path(__file__).parent / "dataset.jsonl"
RESULTS = Path(__file__).parent / "results"
EVAL_DB = ROOT / "data" / "eval_tickets.db"
DEFAULT_EMAIL = "ana.perez@nubbix.com"


def load_dataset(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def run_case(system: str, container: Container, tickets, desk, case: dict, memory: bool = True) -> dict:
    email = case.get("email", DEFAULT_EMAIL)
    if system == "graph":
        thread_id = f"eval-{case['id']}"
        for previous in case.get("history", []) if memory else []:  # turnos previos del mismo hilo (memoria); no se puntúan
            await desk.ask(previous, email, thread_id=thread_id)
        response = await desk.ask(case["query"], email, thread_id=thread_id)
    else:
        response = await container.handwritten_agent(tickets, email).run(case["query"])
    return response.model_dump()


async def main_async(system: str, ids: list[str] | None, memory: bool = True) -> dict:
    cases = [case for case in load_dataset() if not ids or case["id"] in ids]
    EVAL_DB.unlink(missing_ok=True)
    seed(EVAL_DB)
    container = Container()
    tracer = container.tracer()
    rows = []
    async with container.tickets(EVAL_DB) as tickets:
        desk = container.desk(tickets, hitl=False, tags=["eval"]) if system == "graph" else None
        for case in cases:
            output = await run_case(system, container, tickets, desk, case, memory)
            score = score_case(case, output)
            tracer.score(output.get("trace_id"), "routing_ok", float(score["routing_ok"]))
            tracer.score(output.get("trace_id"), "success", float(score["success"]))
            rows.append({"case": case, "output": output, "score": score})
            mark = "OK " if score["success"] else "FAIL"
            print(f"{mark} {case['id']:7} route={output['route']} stop={output['stop_reason']} "
                  f"steps={output['steps']} ${output['cost_usd']:.6f} {output['latency_s']}s")
    tracer.flush()
    report = {"system": system, "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
              "model": container.settings.chat_model, "summary": summarize(rows), "rows": rows}
    RESULTS.mkdir(exist_ok=True)
    suffix = ("_partial" if ids else "") + ("" if memory else "_nomemory")
    (RESULTS / f"{system}{suffix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def print_summary(report: dict) -> None:
    summary = report["summary"]
    print(f"\n{report['system']} · {report['model']}")
    print(f"{'tipo':18} {'n':>3} {'routing':>8} {'éxito':>7} {'pasos':>6} {'costo USD':>11} {'p95 s':>6}")
    for name, block in [*summary["by_type"].items(), ("TOTAL", summary["overall"])]:
        print(f"{name:18} {block['n']:>3} {block['routing_accuracy']:>8.1%} {block['success_rate']:>7.1%} "
              f"{block['avg_steps']:>6} {block['avg_cost_usd']:>11.6f} {block['p95_latency_s']:>6}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evals de trayectoria de Nubbix Desk")
    parser.add_argument("--system", choices=["graph", "handwritten"], default="graph")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--no-memory", action="store_true", help="no envía los turnos previos (mide el efecto de la memoria)")
    args = parser.parse_args()
    print_summary(asyncio.run(main_async(args.system, args.ids, memory=not args.no_memory)))


if __name__ == "__main__":
    main()
