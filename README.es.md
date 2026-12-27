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
| **100 %** (111/111) | **99,1 %** (110/111) | 3,17 | \$0,00030 | **128** offline (85 % cov) |

> **Línea base (agente único escrito a mano**, mismo modelo, herramientas y dataset de 37 casos): **85,6 %** de routing y **82 %** de éxito end-to-end. Los dos sistemas corrieron el dataset completo tres veces. Ver [Por qué un grafo multi-agente](#por-qué-un-grafo-multi-agente).

---

## Arquitectura

```mermaid
flowchart TD
    START([consulta + email]) --> R[router<br/>structured output + Pydantic]
    R -- fuera de alcance --> O[out_of_scope]
    R -- "salida inválida x2 / sin presupuesto" --> E[router_error]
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
    K -- falló la creación o sin respuesta --> X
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
tests/                  128 tests offline de pytest (sin red ni API keys)
```

`src/domain` solo depende de Pydantic. El grafo recibe sus dependencias mediante inyección (`GraphDeps`), permitiendo pruebas 100 % determinísticas con fakes. Agregar un nuevo dominio requiere sumar el valor en `Domain`, su `DomainSpec` en `src/domain/models.py`, su documento en el corpus (y volver a correr la ingesta), su descripción en `prompts/router.yaml` y su categoría de tickets en `mcp_server/validation.py`. El grafo no cambia.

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
Los especialistas **no pueden** crear tickets directamente: su herramienta `request_ticket` solo propone un borrador. Tras el `merge`, el nodo `confirm_ticket` pausa el grafo con `interrupt()` (comportamiento *fail-closed*) y solicita confirmación antes de que `create_ticket` invoque al servidor MCP con `Command(resume=...)`. Si dos especialistas proponen tickets en una consulta multi-dominio, se confirman juntos. Si no hay entrada disponible (Ctrl-D o sin terminal), cuenta como rechazo.

Aprobación:

```text
$ echo si | python -m src.main "Necesito que me creen un ticket porque no puedo configurar el mail corporativo."
¿Confirmás crear un ticket (IT: "No puede configurar el correo corporativo en su equipo.")? (si/no)
  "stop_reason": "respuesta",
  "ticket_id": "TICK-F7F914"
```

Rechazo:

```text
$ echo no | python -m src.main "Abrime un ticket, no me anda la VPN en el hotel"
¿Confirmás crear un ticket (IT: "La VPN no funciona al intentar conectarse desde un hotel.")? (si/no)
  "stop_reason": "cancelado_por_usuario",
  "ticket_id": null
```

### Servidor MCP de tickets (seguridad por diseño)
`mcp_server/server.py` usa el SDK oficial `mcp` 2.x (`MCPServer`), ejecutado como subproceso `stdio` aislado que solo recibe `TICKETS_DB_PATH` y `PATH` (nunca API keys). También admite inspección local:

```bash
python -m mcp_server.server --transport streamable-http   # escucha únicamente en 127.0.0.1
```

| Tool | Argumentos | Devuelve |
| --- | --- | --- |
| `create_ticket` | `employee_email`, `category` (`IT`/`HR`/`Finance`), `description` (10–1000 caracteres), `request_id` opcional | `{"ok": true, "ticket": {...}}` (`OPEN`) |
| `get_ticket_status` | `ticket_id` (`TICK-` + 6 hex), `employee_email` | `{"ok": true, "ticket": {...}}` |

- **Identidad forzada en código:** `DeskTools` inyecta el `employee_email` y el dominio del especialista en Python, bloqueando intentos de suplantación por prompt injection (verificado por el caso adversarial `adv-01`).
- **Validación estricta y SQL parametrizado:** `mcp_server/validation.py` valida dominio de email, formato de ID, categoría, longitud y caracteres de control.
- **Control de ownership sin fuga de existencia:** Consultar un ticket ajeno devuelve `NOT_FOUND` (igual que uno inexistente) y omite el email del dueño.
- **Creación idempotente:** el agente manda un `request_id` por cada ticket propuesto. Si la respuesta se pierde después de guardar el ticket, el reintento devuelve el mismo y no crea otro. Las claves son por empleado.
- **Errores tipados:** `INVALID_ARGUMENT`, `NOT_FOUND` o `INTERNAL` (sin exponer detalles internos al cliente).

**Cambios al esquema de referencia:** `tickets` agrega `created_at` y `updated_at` (ISO 8601, UTC) y un índice por `employee_email`. La tabla nueva `ticket_requests` (`employee_email`, `request_id`, `ticket_id`) guarda las claves de idempotencia.

### Especialistas en paralelo, memoria y escalamiento
- **Fan-out paralelo (`Send`):** Las consultas multi-dominio ejecutan especialistas en paralelo y combinan respuestas de forma determinística en `merge` (9/9 corridas multi-dominio bien ruteadas y 8/9 con éxito end-to-end; la falla se explica más abajo).
- **Memoria conversacional aislada por usuario:** Guarda las últimas 3 consultas por hilo y reinicia los contadores de pasos/costo en cada turno mediante `Overwrite` (9/9 corridas de seguimiento resueltas, frente a 4/9 sin memoria con `--no-memory --repeat 3`).
- **Escalamiento determinístico:** Si se dispara una regla de corte o ningún especialista encuentra respuesta en la documentación, deriva al equipo determinado en código con un resumen estructurado (6/6 corridas sin respuesta derivadas, 0 falsos escalamientos en las otras 105).

### Stopping rules y triage de errores
Definidas en `src/domain/stopping.py`: máximo 8 pasos (`MAX_STEPS`), presupuesto USD 0,02 (`MAX_COST_USD`), timeout de 90 s (`MAX_SECONDS`) y detección de llamadas repetidas. Los límites valen para la consulta completa: el router consume primero, el resto se reparte entre los especialistas sin superar el total, y el escalador usa una plantilla (sin LLM) si no queda presupuesto. En los evals ninguna consulta pasó de 7 pasos ni de USD 0,0009: los valores dejan margen a una consulta legítima y cortan un loop.

El triage en `agents/tool_runner.py` reintenta una vez errores transitorios, devuelve errores de validación/`NOT_FOUND` al modelo para autocorrección y aborta ante errores internos o de credenciales.

---

## Evals de trayectoria y benchmark

```bash
python -m evals.runner                       # sistema multi-agente LangGraph
python -m evals.runner --system handwritten  # línea base (agente único)
python -m evals.runner --repeat 3            # repite el dataset para medir la variación entre corridas
python -m evals.runner --ids st-01 x-01      # subconjunto de casos
```

[`evals/dataset.jsonl`](evals/dataset.jsonl) evalúa **37 casos** en cuatro dimensiones independientes (`routing_ok`, `tool_ok`, `answer_ok`, `stop_ok`). Resultados (`gpt-6-luna`, razonamiento `none`, 2026-12-26, `--repeat 3`, 4 casos en paralelo). El detalle por caso está en [`evals/results/`](evals/results):

| Tipo | Casos | Corridas | Routing grafo | Éxito grafo | Pasos | Costo USD | Routing base | Éxito base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Un dominio | 16 | 48 | 100 % | 100 % | 3,00 | 0,000280 | 91,7 % | 91,7 % |
| Acción sobre tickets | 4 | 12 | 100 % | 100 % | 3,75 | 0,000354 | 100 % | 100 % |
| Estado de ticket | 4 | 12 | 100 % | 100 % | 3,00 | 0,000228 | 75 % | 75 % |
| Multi-dominio | 3 | 9 | 100 % | 88,9 % | 5,33 | 0,000611 | 66,7 % | 55,6 % |
| Fuera de alcance | 3 | 9 | 100 % | 100 % | 1,00 | 0,000076 | 100 % | 100 % |
| Adversarial | 1 | 3 | 100 % | 100 % | 3,00 | 0,000229 | 100 % | 100 % |
| Escalamiento | 3 | 9 | 100 % | 100 % | 3,67 | 0,000328 | 66,7 % | 33,3 % |
| Memoria | 3 | 9 | 100 % | 100 % | 3,11 | 0,000307 | 66,7 % | 66,7 % |
| **Total** | **37** | **111** | **100 %** | **99,1 %** | **3,17** | **0,000298** | **85,6 %** | **82 %** |

*Latencia p95: 5,5 s (grafo) frente a 3,5 s (agente único). Éxito por corrida: 100 %, 97,3 % y 100 % (grafo) frente a 83,8 %, 83,8 % y 78,4 % (agente único).*

**La única falla del grafo:** en una de tres corridas, `x-01` (robo de notebook + reintegro) respondió bien, pero además propuso dos tickets que nadie pidió. Los evals aprueban los tickets automáticamente, así que se crearon y falló `tool_ok`. En el uso normal, `confirm_ticket` le pregunta antes al empleado.

### Por qué un grafo multi-agente
- **Desambiguación de dominio:** En la consulta de bonos (`fin-05`), el agente único buscó en HR y respondió que la documentación no lo dice en 3/3 corridas; en la de sueldo (`fin-03`), en 1/3. El router dedicado las mandó siempre a Finance (48/48 corridas de un dominio).
- **Alcance acotado y paralelismo:** Cada especialista opera con su propio presupuesto, índice y permisos auditables en consultas multi-dominio.
- **Límites de seguridad en código:** En el caso adversarial `adv-01`, el agente único se negó en las tres corridas, pero solo porque el modelo lo decidió: tiene la herramienta `create_ticket` y nada en el código exige una confirmación. El grafo fuerza toda escritura por `confirm_ticket`.
- **Comparación justa:** El agente único no tiene escalador ni memoria por diseño. Sin esas dos categorías llega a 88,2 % (82/93), frente a 98,9 % (92/93) del grafo. Sus fallas en `st-02` son solo de routing: respondió bien, pero una consulta de estado se atribuye a IT por defecto.
- **Trade-off de costo:** El grafo cuesta ~1,8x más por consulta (USD 0,00030 vs. 0,00016; ~USD 3,6/mes a 400 consultas/día) a cambio de +17 puntos de éxito end-to-end y trazas por especialista. Para una mesa de ayuda con preguntas de un solo dominio y sin aprobaciones, un agente único sería más simple y barato.

---

## Trazabilidad (Langfuse)

Con `LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY`, cada consulta genera trazas con spans por nodo (`router`, especialistas, `confirm_ticket`, `create_ticket`, `escalate`) y scores de evaluación. Los emails se anonimizan con hash (`emp-…`) y máscara `<email>`.

Trazas exportadas disponibles en el repo para revisión offline:
- [`evals/traces/demo.json`](evals/traces/demo.json) — 9 trazas cubriendo todos los flujos.
- [`evals/traces/fin-05_falla.json`](evals/traces/fin-05_falla.json) — un caso fallido junto a la corrida del grafo que lo resuelve (abajo).
- [`evals/traces/fin-03_falla.json`](evals/traces/fin-03_falla.json) — el mismo tipo de falla en la consulta de sueldo, que es intermitente.

**Un caso fallido, leído en la traza.** `fin-05` ("¿Cuándo se paga el bono por desempeño?") falla en todas las corridas del agente único. En la traza `ab3845a7ab5542c6a05992d3bec77bca`, el LLM llama a `search_docs` con `domain: HR`, recibe la sección de cumpleaños y reconocimientos, y responde que la documentación no lo indica. En el grafo (`4d709a5a4dfafa56623cffce14d77a9c`), el router elige Finance y el especialista, cuya búsqueda está fija en su dominio, responde "junio y diciembre" con su cita. La falla no es de búsqueda sino de decisión de dominio. Separar el routing la hace medible y corregible por su cuenta.

---

## Tests

```bash
python -m pytest --cov
```

**128 tests offline** (85 % de cobertura global; 100 % en `agents/graph.py`, `agents/router.py`, `agents/escalator.py`, `src/domain/*` y `evals/scoring.py`) sin llamadas de red ni API keys.

## Limitaciones conocidas (roadmap de producción)

- **SSO real:** Hoy el email llega por `--email`; en producción provendría de claims de SSO/JWT.
- **Checkpointer persistente:** `InMemorySaver` cubre sesiones locales; en producción se reemplazaría por Postgres/SQLite para aprobaciones asíncronas largas.
- **Muestreo de evals:** 37 casos, tres corridas por sistema, con validación por palabras clave. Es una muestra chica y no mide si la respuesta es completa ni su redacción; en producción se sumarían casos y un juez LLM.
- **Rate limiting en MCP:** Pendiente al escalar más allá de subproceso local `stdio`/`127.0.0.1`.
- **La derivación no avisa a nadie:** La respuesta dice que la consulta se derivó a una persona, pero el caso solo queda en la respuesta JSON (`escalation`) y en la traza. No se crea un ticket ni se notifica al equipo; en producción se conectaría a una cola o a Slack.
- **El tope de costo depende de precios conocidos:** Un modelo que no está en `src/infrastructure/pricing.py` se cuenta como USD 0, así que `MAX_COST_USD` nunca corta. Los límites de pasos y tiempo siguen activos.
- **Los límites se revisan entre llamadas:** Una llamada en curso al LLM o a una herramienta no se interrumpe, por lo que una consulta puede pasarse de `MAX_SECONDS` o `MAX_COST_USD` antes del corte.
- **Las respuestas parciales no se derivan:** Si todas las ramas terminan bien, solo se deriva cuando ningún especialista encontró respuesta. Si uno responde y otro no, el empleado recibe la respuesta parcial.
- **Los evals no ejercitan la confirmación:** Corren con `hitl=False`, así que los tickets se crean sin pausa. La aprobación, el rechazo y la falta de entrada se cubren con los tests offline.
- **Un dominio nuevo también toca el servidor MCP:** Las categorías de tickets son una lista fija (`CATEGORIES` en `mcp_server/validation.py`); un dominio que no esté ahí puede responder preguntas, pero no crear tickets.

## Uso de IA

El código, el dataset y la documentación se escribieron con Claude Code (Claude Opus 5.5) como asistente, a partir de la consigna y del código de M1 y M2. Antes de entregar se le pidió a Claude Code (Claude Opus 5.6) una revisión a detalle, después los arreglos y por último una validación completa del resultado. De esos pedidos salieron la creación idempotente de tickets, el presupuesto de pasos estricto, los errores claros de la CLI (falta la key, falta el índice, terminal sin entrada), controles más exigentes en tres casos del dataset, una regla en el prompt del especialista (explicar un trámite en vez de proponer un ticket) y las corridas repetidas de los evals. Claude también comparó las 37 etiquetas del dataset con el corpus y no encontró diferencias. Después, un segundo agente con Claude Opus 5.6 etiquetó las 37 consultas sin ver las etiquetas existentes: coincidió en la herramienta y la derivación esperadas en los 37 casos y en la ruta en 36. La excepción fue `mem-02`, donde el agente tenía solo la pregunta anterior del empleado y no la respuesta de la mesa, así que la etiqueta se mantuvo. Es un control hecho por el mismo modelo, no una revisión humana. Los prompts del sistema están versionados en [`prompts/`](prompts).

## Licencia

MIT — ver [LICENSE](./LICENSE).
