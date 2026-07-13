# Runtime image for the headless CLI / HTTP service. The Textual TUI is
# interactive and not meant for containers. Secrets come from env at run time —
# never baked in (.env is excluded via .dockerignore).
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install the package. Add extras as needed, e.g. `pip install '.[tracing]'`,
# or add fastapi+uvicorn for the HTTP service (interface-guide.md § API).
COPY pyproject.toml ./
COPY src ./src
RUN pip install .

# Drop privileges.
RUN useradd --create-home app && chown -R app /app
USER app

# Default: one-shot headless run. Examples:
#   docker run --rm -e OPENAI_API_KEY=sk-... IMAGE --prompt "hello"
#   docker run --rm -e OPENAI_API_KEY=sk-... IMAGE --prompt "hi" --fake   # no key
# HTTP service (after adding fastapi+uvicorn and a main:app):
#   docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... \
#     --entrypoint uvicorn IMAGE langgraph_supervisor_agent.main:app --host 0.0.0.0 --port 8000
ENTRYPOINT ["langgraph-supervisor-agent"]
CMD ["--help"]
