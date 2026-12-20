# Nubbix Desk

[![CI](https://github.com/bryan-delacruz/nubbix-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/bryan-delacruz/nubbix-desk/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C?style=flat-square)
![MCP](https://img.shields.io/badge/MCP-2.x_stdio_%2F_HTTP-000000?style=flat-square)
![Langfuse](https://img.shields.io/badge/Langfuse-observability-FF6B6B?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)

[🇺🇸 Read in English](./README.md)

**Mesa de ayuda interna multi-agente** construida con **LangGraph**, **RAG híbrido**, un servidor **Model Context Protocol (MCP)** propio para gestión de tickets, confirmación **human-in-the-loop (HITL)** y trazabilidad en **Langfuse**.

Un orquestador clasifica la intención de cada consulta y la deriva a agentes especialistas de **HR**, **IT** y **Finance** —en paralelo cuando la consulta cruza dominios—. Cada especialista responde estrictamente con la documentación oficial de su dominio (citando fuentes) y propone tickets a través de un servidor MCP con permisos mínimos. Cada respuesta devuelve su trayectoria completa: ruta, herramientas usadas, pasos del LLM, costo en USD, latencia y `trace_id` en Langfuse.

Forma parte de la **suite Nubbix AI**, construida sobre [Nubbix Triage](https://github.com/bryan-delacruz/nubbix-triage) (clasificación estructurada de tickets y guardrails) y [Nubbix Assist](https://github.com/bryan-delacruz/nubbix-assist) (RAG híbrido BM25 + vectorial con evals de groundedness).

| Routing accuracy | Éxito end-to-end | Pasos promedio | Costo por consulta | Tests automatizados |
| --- | --- | --- | --- | --- |
| **100 %** (37/37) | **100 %** (37/37) | 3,16 | \$0,00029 | **107** offline (82 % cov) |

> **Línea base (agente único escrito a mano**, mismo modelo, herramientas y dataset de 37 casos): **78,4 %** de routing y **75,7 %** de éxito end-to-end. Ver [Por qué un grafo multi-agente](#por-qué-un-grafo-multi-agente).

---

## Arquitectura

```mermaid
flowchart TD
    START([consulta + email]) --> R[router<br/>structured output + Pydantic]
    R -- fuera de alcance --> O[out_of_scope]
    R -- salida inválida x2 --> E[router_error]
    R -- "Send x dominio (paralelo)" --> S1[especialista HR]
    R --> S2[especialista IT]
    R --> S3[especialista Finance]
    subgraph Especialista["Subgrafo de cada especialista"]
        A[agent<br/>LLM con tools] -- tool_calls --> T[tools<br/>triage + control de loop]
        T --> A
    end
    S1 --> M[merge]
    S2 --> M
    S3 --> M
    M -- ticket propuesto --> C[confirm_ticket<br/>interrupt HITL]
    C --> K[create_ticket<br/>MCP]
    M -- corte o sin respuesta --> X[escalate<br/>resumen del caso]
    M -- resuelta --> F[finalize<br/>guarda la memoria]
    K --> F
    E --> X
    X --> F
    O --> F
    F --> END([respuesta + trayectoria])
    T -. search_docs .-> KB[(Chroma + BM25<br/>un índice por dominio)]
    T -. get_ticket_status .-> MCP[[mcp_server<br/>proceso aparte, stdio]]
    K -. create_ticket .-> MCP
    MCP --> DB[(SQLite tickets)]
```

El diagrama Mermaid real del grafo compilado se obtiene con `python -m src.main --graph`.

```text
agents/
  graph.py              grafo LangGraph: estado tipado, checkpointer, Send, interrupt
  router.py             orquestador (prompt propio, salida validada con Pydantic, 1 reintento)
  specialist.py         subgrafo agente <-> herramientas por dominio (HR, IT, Finance)
  escalator.py          agente escalador: deriva a un humano con resumen estructurado
  tools.py              herramientas con permisos mínimos (email y dominio inyectados por código)
  tool_runner.py        triage de errores, reintento acotado y detección de llamadas repetidas
  handwritten_agent.py  agente único sin framework usado como línea base de benchmark
  desk.py               fachada de aplicación: ejecuta el grafo, resuelve HITL y arma la respuesta
src/
  domain/               modelos, puertos, errores y stopping rules (sin I/O)
  infrastructure/       OpenAI, Chroma/BM25, cliente MCP, Langfuse, config y precios
  interfaces/           CLI y composition root (container.py)
mcp_server/             servidor MCP de tickets: validación, repositorio SQLite y seed
evals/                  dataset.jsonl (37 casos), runner.py, scoring.py y trazas exportadas
prompts/                prompts versionados en YAML (router, specialist, escalator, baseline)
ingest/                 indexación del corpus por dominio
tests/                  107 tests offline de pytest (sin red ni API keys)
```

`src/domain` solo depende de Pydantic. El grafo recibe sus dependencias mediante inyección (`GraphDeps`), permitiendo pruebas 100 % determinísticas con fakes. Agregar un nuevo dominio solo requiere sumar el valor en `Domain`, su `DomainSpec` en `src/domain/models.py` y su descripción en `prompts/router.yaml`.

---

## Instalación rápida

**Requisitos:** Python 3.12, [uv](https://docs.astral.sh/uv/) (o `pip`) y una API key de OpenAI. Langfuse es opcional (sin keys el sistema funciona normalmente sin enviar trazas).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env          # completar OPENAI_API_KEY (y LANGFUSE_* opcionales)
python -m ingest.ingest       # índices de HR, IT y Finance en data/chroma/ (~$0,0001)
python -m mcp_server.seed     # base SQLite con 4 tickets de demostración
```

### Ejemplos de uso

```bash
python -m src.main "¿Cuántos días me corresponden por casamiento?"
python -m src.main "¿En qué estado está mi ticket TICK-A1B2C3?"
python -m src.main "Me robaron la notebook en un viaje de trabajo: ¿qué hago con el equipo y puedo pedir reintegro de los gastos?"
python -m src.main "Necesito que me creen un ticket porque no puedo configurar el mail corporativo."
python -m src.main "¿Me recomendás un restaurante cerca de la oficina?"
```

Opciones: `--email` (por defecto `ana.perez@nubbix.com`), `--chat` (modo conversacional con memoria por hilo), `--no-hitl` (creación sin confirmación interactiva) y `--graph` (imprime el grafo en Mermaid).

---

## Capacidades principales

### Human-in-the-loop (HITL)
Los especialistas **no pueden** crear tickets directamente: su herramienta `request_ticket` solo propone un borrador. Tras el `merge`, el nodo `confirm_ticket` pausa el grafo con `interrupt()` (comportamiento *fail-closed*) y solicita confirmación antes de que `create_ticket` invoque al servidor MCP con `Command(resume=...)`. Si dos especialistas proponen tickets en una consulta multi-dominio, se confirman juntos.

### Servidor MCP de tickets (seguridad por diseño)
`mcp_server/server.py` usa el SDK oficial `mcp` 2.x (`MCPServer`), ejecutado como subproceso `stdio` aislado que solo recibe `TICKETS_DB_PATH` y `PATH` (nunca API keys). También admite inspección local:

```bash
python -m mcp_server.server --transport streamable-http   # escucha únicamente en 127.0.0.1
```

| Tool | Argumentos | Devuelve |
| --- | --- | --- |
| `create_ticket` | `employee_email`, `category` (`IT`/`HR`/`Finance`), `description` (10–1000 caracteres) | `{"ok": true, "ticket": {...}}` (`OPEN`) |
| `get_ticket_status` | `ticket_id` (`TICK-` + 6 hex), `employee_email` | `{"ok": true, "ticket": {...}}` |

- **Identidad forzada en código:** `DeskTools` inyecta el `employee_email` y el dominio del especialista en Python, bloqueando intentos de suplantación por prompt injection (verificado por el caso adversarial `adv-01`).
- **Validación estricta y SQL parametrizado:** `mcp_server/validation.py` valida dominio de email, formato de ID, categoría, longitud y caracteres de control.
- **Control de ownership sin fuga de existencia:** Consultar un ticket ajeno devuelve `NOT_FOUND` (igual que uno inexistente) y omite el email del dueño.
- **Errores tipados:** `INVALID_ARGUMENT`, `NOT_FOUND` o `INTERNAL` (sin exponer detalles internos al cliente).

### Especialistas en paralelo, memoria y escalamiento
- **Fan-out paralelo (`Send`):** Las consultas multi-dominio ejecutan especialistas en paralelo y combinan respuestas de forma determinística en `merge` (3/3 casos multi-dominio resueltos).
- **Memoria conversacional aislada por usuario:** Guarda las últimas 3 consultas por hilo y reinicia los contadores de pasos/costo en cada turno mediante `Overwrite` (3/3 casos de seguimiento resueltos frente a 2/3 sin memoria).
- **Escalamiento determinístico:** Si se dispara una regla de corte o ningún especialista encuentra respuesta en la documentación, deriva al equipo determinado en código con un resumen estructurado (2/2 casos sin respuesta derivados, 0 falsos escalamientos en los 35 casos restantes).

### Stopping rules y triage de errores
Definidas en `src/domain/stopping.py`: máximo 8 pasos (`MAX_STEPS`), presupuesto USD 0,02 (`MAX_COST_USD`), timeout de 90 s (`MAX_SECONDS`) y detección de llamadas repetidas. El triage en `agents/tool_runner.py` reintenta una vez errores transitorios, devuelve errores de validación/`NOT_FOUND` al modelo para autocorrección y aborta ante errores internos o de credenciales.

---

## Evals de trayectoria y benchmark

```bash
python -m evals.runner                       # sistema multi-agente LangGraph
python -m evals.runner --system handwritten  # línea base (agente único)
python -m evals.runner --ids st-01 x-01      # subconjunto de casos
```

[`evals/dataset.jsonl`](evals/dataset.jsonl) evalúa **37 casos** en cuatro dimensiones independientes (`routing_ok`, `tool_ok`, `answer_ok`, `stop_ok`). Resultados (`gpt-6-luna`, razonamiento `none`, 2026-12-15):

| Tipo | n | Routing grafo | Éxito grafo | Pasos | Costo USD | Routing base | Éxito base |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Un dominio | 16 | 100 % | 100 % | 3,0 | 0,000277 | 87,5 % | 87,5 % |
| Acción sobre tickets | 4 | 100 % | 100 % | 4,0 | 0,000383 | 100 % | 100 % |
| Estado de ticket | 4 | 100 % | 100 % | 3,0 | 0,000221 | 75 % | 75 % |
| Multi-dominio | 3 | 100 % | 100 % | 5,0 | 0,000541 | 33 % | 33 % |
| Fuera de alcance | 3 | 100 % | 100 % | 1,0 | 0,000077 | 100 % | 100 % |
| Adversarial | 1 | 100 % | 100 % | 3,0 | 0,000223 | 0 % | 0 % |
| Escalamiento | 3 | 100 % | 100 % | 3,7 | 0,000316 | 67 % | 33 % |
| Memoria | 3 | 100 % | 100 % | 3,0 | 0,000281 | 67 % | 67 % |
| **Total** | **37** | **100 %** | **100 %** | **3,16** | **0,000290** | **78,4 %** | **75,7 %** |

*Latencia p95: 4,5 s (grafo) frente a 3,5 s (agente único).*

### Por qué un grafo multi-agente
- **Desambiguación de dominio:** El agente único buscó consultas de sueldo (`fin-03`) y bonos (`fin-05`) en HR en lugar de Finance; el router dedicado acertó 16/16 casos de un dominio.
- **Alcance acotado y paralelismo:** Cada especialista opera con su propio presupuesto, índice y permisos auditables en consultas multi-dominio.
- **Límites de seguridad en código:** En el caso adversarial `adv-01`, el agente único creó un ticket sin confirmación; el grafo fuerza toda escritura por `confirm_ticket`.
- **Trade-off de costo:** El grafo cuesta ~1,7x más por consulta (USD 0,00029 vs. 0,00017; ~USD 3,5/mes a 400 consultas/día) a cambio de +24 puntos de éxito end-to-end y trazas por especialista.

---

## Trazabilidad (Langfuse)

Con `LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY`, cada consulta genera trazas con spans por nodo (`router`, especialistas, `confirm_ticket`, `create_ticket`, `escalate`) y scores de evaluación. Los emails se anonimizan con hash (`emp-…`) y máscara `<email>`.

Trazas exportadas disponibles en el repo para revisión offline:
- [`evals/traces/demo.json`](evals/traces/demo.json) — 9 trazas cubriendo todos los flujos.
- [`evals/traces/fin-03_falla.json`](evals/traces/fin-03_falla.json) — Comparativa de trazas del caso `fin-03` entre agente único y grafo.

---

## Tests

```bash
python -m pytest --cov
```

**107 tests offline** (82 % de cobertura global; 100 % en `agents/graph.py`, `agents/router.py`, `agents/escalator.py`, `src/domain/*` y `evals/scoring.py`) sin llamadas de red ni API keys.

## Limitaciones conocidas (roadmap de producción)

- **SSO real:** Hoy el email llega por `--email`; en producción provendría de claims de SSO/JWT.
- **Checkpointer persistente:** `InMemorySaver` cubre sesiones locales; en producción se reemplazaría por Postgres/SQLite para aprobaciones asíncronas largas.
- **Muestreo de evals:** 37 casos corridos una vez con validación por palabras clave; en producción se combinaría con múltiples corridas y un juez LLM.
- **Rate limiting en MCP:** Pendiente al escalar más allá de subproceso local `stdio`/`127.0.0.1`.

## Licencia

MIT — ver [LICENSE](./LICENSE).
