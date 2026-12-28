# Quake or Blast service:  docker compose up --build   ->  http://localhost:8000
FROM python:3.11-slim
WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-service.txt
COPY sd_common.py more_models.py spec_model.py train_cnn.py download_asia.py pipeline.py explain.py service.py ./
COPY models ./models
COPY web ./web
COPY phase1_results/phase1_for_compare/stations_channels.csv ./phase1_results/phase1_for_compare/stations_channels.csv
RUN useradd --create-home app && chown app /app
COPY --chown=app demo_events ./runs
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
