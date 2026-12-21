FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd -m -u 1000 app && apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv/causalmind
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt
COPY causalmind causalmind
COPY backend backend
COPY frontend frontend
RUN mkdir -p /data/storage && chown -R app /data
USER app
WORKDIR /srv/causalmind/backend
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2"]
