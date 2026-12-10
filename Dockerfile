# Imagen ligera: CPU, sin torch. Sirve para levantar el backend FastAPI y correr
# los 100+ tests en Codespaces o cualquier runner sin GPU.
#
# El modo Cientifico (INFERENCE_BACKEND=cellgemma) NO cabe aqui a proposito:
# meter torch+CUDA multiplica la imagen por ~20 y no se puede usar sin GPU. Para
# eso, parte de una imagen nvidia/cuda e instala requirements-gpu.txt.
FROM python:3.12-slim AS base

# PYTHONDONTWRITEBYTECODE: el .pyc en una capa de solo lectura no sirve de nada.
# PYTHONUNBUFFERED: sin esto los logs del contenedor salen a trozos y depurar
# un arranque fallido en la nube es a ciegas.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Las dependencias en su propia capa, antes del codigo: un cambio en el codigo
# no invalida la instalacion y el rebuild baja de minutos a segundos.
# uv fijado a la misma version que CI. --frozen instala exactamente uv.lock y
# falla si pyproject.toml no coincide; --no-dev deja fuera pytest y ruff.
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-cache

COPY . .

# Usuario sin privilegios. Los directorios que el proyecto ESCRIBE se crean y se
# ceden antes de bajar de usuario; si no, el primer write falla con EACCES.
RUN useradd --create-home --uid 10001 biolab \
 && mkdir -p /app/.cache /app/data /app/shared_data \
 && chown -R biolab:biolab /app/.cache /app/data /app/shared_data
USER biolab

# Todas las rutas relativas al repo: la imagen no sabe donde esta clonada.
ENV BIOLAB_DATA_DIR=/app/shared_data \
    BIOLAB_DATASET_DIR=/app/data/solutions \
    BIOLAB_PLAYTEST_DATASET_DIR=/app/data/playtest \
    BIOLAB_STATE_DB=/app/data/state/sessions.db \
    BIOLAB_CACHE_DIR=/app/.cache \
    HF_HOME=/app/.cache/huggingface \
    INFERENCE_BACKEND=surrogate \
    SYNTHETIC_SMOKE_TEST=0 \
    PORT=8000

EXPOSE 8000

# /health reporta la configuracion y sus problemas, asi que sirve de sonda.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,os,sys; \
sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",8000)}/health',timeout=4).status==200 else 1)"

# sh -c para que $PORT se expanda; exec para que uvicorn sea PID 1 y reciba
# SIGTERM (sin ello, el contenedor tarda 10 s en morir en cada despliegue).
CMD ["sh", "-c", "exec uvicorn game_backend.server:app --host 0.0.0.0 --port ${PORT}"]
