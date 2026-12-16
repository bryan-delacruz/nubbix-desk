"""Exporta trazas de Langfuse a JSON, para entregarlas sin dar acceso al proyecto.

    python -m evals.export_traces <trace_id> [<trace_id> ...] --out evals/traces/demo.json

Por cada traza guarda sus observaciones (spans, generaciones y herramientas) con entradas, salidas,
tokens, costo y latencia. Los emails ya llegan enmascarados a Langfuse (ver src/infrastructure/tracing.py).
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from langfuse import Langfuse

from src.infrastructure.config import ROOT

FIELDS = "core,basic,time,io,usage,model"


def _parse_io(observation: dict) -> dict:
    """La API devuelve input/output como texto JSON: se decodifican para que el archivo se lea solo."""
    for key in ("input", "output"):
        value = observation.get(key)
        if isinstance(value, str):
            try:
                observation[key] = json.loads(value)
            except json.JSONDecodeError:
                pass
    return observation


def export(client: Langfuse, trace_id: str) -> dict:
    observations, cursor = [], None
    while True:
        page = client.api.observations.get_many(trace_id=trace_id, fields=FIELDS, limit=100, cursor=cursor)
        observations += [_parse_io(item.dict() if hasattr(item, "dict") else dict(item)) for item in page.data]
        cursor = getattr(page.meta, "cursor", None) if getattr(page, "meta", None) else None
        if not cursor:
            break
    observations.sort(key=lambda item: str(item.get("start_time") or item.get("startTime") or ""))
    return {"trace_id": trace_id, "observations": observations}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace_ids", nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "traces" / "demo.json")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    client = Langfuse()
    traces = [export(client, trace_id) for trace_id in args.trace_ids]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(traces, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"{len(traces)} trazas, {sum(len(t['observations']) for t in traces)} observaciones -> {args.out}")


if __name__ == "__main__":
    main()
