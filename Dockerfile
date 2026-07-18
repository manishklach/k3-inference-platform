FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md /app/
COPY src /app/src
RUN pip install --no-cache-dir .
COPY configs /app/configs
EXPOSE 8080
USER 65532:65532
ENTRYPOINT ["k3-gateway"]
