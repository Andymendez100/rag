# Production Dockerfile for RAG API
# Lightweight multi-format RAG with document parsing

FROM python:3.11-slim

# Install system dependencies for document parsing
RUN apt-get update && apt-get install -y \
    curl \
    libxml2 \
    libxslt1.1 \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    libgfortran5 \
    && rm -rf /var/lib/apt/lists/*

# Install uv (fast Python package manager)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:/root/.cargo/bin:${PATH}"

# Set working directory
WORKDIR /app

# Copy project files
COPY pyproject.toml uv.lock README.md ./
COPY api_server.py simple_rag.py document_parser.py ocr_service.py ./

# Install Python dependencies
RUN /root/.local/bin/uv sync --frozen

# Create necessary directories
RUN mkdir -p /app/rag_storage /app/uploads

# Expose API port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Run the API server
CMD ["/root/.local/bin/uv", "run", "uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8080"]
