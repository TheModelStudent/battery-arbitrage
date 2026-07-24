# Battery Arbitrage — reproducible container.
#   docker build -t battery-arbitrage .
#   docker run --rm -v "$PWD/results:/app/results" -v "$PWD/artifacts:/app/artifacts" battery-arbitrage
#   # dashboard:
#   docker run --rm -p 8501:8501 battery-arbitrage \
#       streamlit run dashboard/app.py --server.address 0.0.0.0
FROM python:3.11-slim

# libgomp1 is required by LightGBM's OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: reproduce the whole backtest on the bundled real-price cache.
CMD ["python", "run_all.py"]
