FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY packs ./packs

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["upi", "serve", "--host", "0.0.0.0", "--port", "8000", "--db", "/data/upi_registry.db"]
