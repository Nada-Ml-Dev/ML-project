FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir uv
COPY pyproject.toml ./
RUN uv sync --no-dev

COPY src/ ./src/
COPY model/ ./model/

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uv", "run", "fastapi", "run", "src/heart_prediction/api.py", "--host", "0.0.0.0", "--port", "8000"]
