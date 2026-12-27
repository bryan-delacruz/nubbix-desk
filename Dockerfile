# Dos etapas: la imagen final no lleva uv ni las dependencias de test.
FROM python:3.12-slim AS build
RUN pip install --no-cache-dir uv
COPY requirements-runtime.txt .
RUN uv venv /venv && uv pip install --python /venv/bin/python --no-cache -r requirements-runtime.txt

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build /venv /venv
WORKDIR /app
COPY agents agents
COPY ingest ingest
COPY mcp_server mcp_server
COPY prompts prompts
COPY src src
COPY data/corpus data/corpus

# Lo único que se escribe en disco va a /tmp: el resto del contenedor puede ser de solo lectura.
ENV PATH="/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    CHROMA_DIR=/tmp/chroma TICKETS_DB_PATH=/tmp/tickets.db INGEST_ON_START=true PORT=8080
USER 10001
EXPOSE 8080
# exec: uvicorn queda como PID 1 y recibe el SIGTERM de Cloud Run para cerrar ordenado.
CMD ["sh", "-c", "exec uvicorn --factory src.interfaces.api:create_app --host 0.0.0.0 --port ${PORT}"]
