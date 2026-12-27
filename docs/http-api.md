# HTTP API

The same LangGraph workflow as the CLI, exposed with FastAPI. Ticket approval happens in a separate request, so a person can decide later.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | The process responds (public) |
| `GET /ready` | The document indices exist (public) |
| `POST /v1/ask` | `200` with the answer, or `202` with an `approval_id` when a ticket needs confirmation |
| `POST /v1/approvals/{approval_id}` | Approve or reject the ticket, once, before it expires |

## Run it

```bash
export API_TOKEN=$(openssl rand -hex 32)
.venv/bin/uvicorn --factory src.interfaces.api:create_app      # needs OPENAI_API_KEY and the indices

docker build -t nubbix-desk .
docker run --rm -p 8080:8080 --read-only --tmpfs /tmp -e OPENAI_API_KEY -e API_TOKEN nubbix-desk
```

## Decisions

- **No token, no startup.** An open endpoint would spend LLM credits for anyone who finds it.
- **The server sets the employee's identity.** A request cannot name another employee. With SSO it would come from the JWT.
- **HTTP always requires approval**, even if `HITL=false` is set for the CLI.
- **An approval works once.** It is removed before the graph resumes, so two simultaneous requests cannot create two tickets.
- **Limits:** requests per minute and a daily LLM budget. When the budget is reached, the API returns `503` until the next UTC day.

## Known limitations

- Limits, pending approvals and conversations live in memory, and tickets in the container's `/tmp`. Run a single instance; a restart loses them. Postgres is the next step.
- The budget is checked before each query, so concurrent queries can slightly exceed it. A query that fails halfway is not counted.
- With `INGEST_ON_START=true`, each new container calls the embeddings API. If that call fails, the container does not start.
