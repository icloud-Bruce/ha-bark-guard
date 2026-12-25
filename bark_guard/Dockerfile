FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates nodejs && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir ai-edge-litert==2.5.0 numpy==2.2.6 imageio-ffmpeg==0.6.0
WORKDIR /app
COPY app/ /app/
RUN python3 fetch.py
CMD ["python3", "-u", "/app/main.py"]
