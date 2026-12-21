FROM python:3.11-slim

# System deps for whisper, pydub, pymupdf, yt-dlp
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Write logs straight through: without this, a process with no TTY (the
# standalone worker) buffers its output and `docker logs` shows nothing.
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
# CPU-only torch first (same pin as requirements.txt): the default PyPI wheel
# pulls ~4 GB of CUDA libraries that a CPU server never uses. The second
# install then sees torch already satisfied. To use a GPU, drop the first line.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
