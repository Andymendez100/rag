# RAG API

Lightweight multi-format RAG API with PostgreSQL document store, Qdrant vector database, and vLLM embedding support.

## Features

- **Multi-format document parsing**: PDF, Excel, Word, PowerPoint, CSV, text files
- **GPU-accelerated OCR**: PaddleOCR with CUDA support for image text extraction
- **PostgreSQL document store**: Persistent metadata storage with full ACID compliance
- **Qdrant vector database**: High-performance similarity search
- **vLLM embedding support**: Compatible with any OpenAI-compatible embedding endpoint
- **Auto-detecting dimensions**: Automatically detects embedding model dimensions
- **Production-ready**: Docker deployment with health checks and monitoring

### OCR Features

- **GPU Acceleration**: Automatic CUDA detection for NVIDIA GPUs (falls back to CPU)
- **Timeout Protection**: Configurable timeout (default: 120s) to prevent hangs on large images
- **Retry Logic**: Automatic retry with exponential backoff (3 attempts by default)
- **Parallel Processing**: Batch processing with configurable concurrency (default: 8 images)
- **Persistent Cache**: Disk-based cache to avoid reprocessing identical images
- **Confidence Filtering**: Configurable threshold to filter low-quality OCR results (default: 0.5)

## Architecture

```
┌─────────────┐
│   Client    │ (Any HTTP client)
└──────┬──────┘
       │ HTTP
┌──────▼──────┐
│   RAG API   │ (FastAPI)
└──────┬──────┘
       │
   ┌───┴────┬──────────┬───────────┐
   ▼        ▼          ▼           ▼
┌──────┐ ┌──────┐ ┌────────┐ ┌────────┐
│ vLLM │ │PgSQL │ │Qdrant  │ │Document│
│      │ │      │ │        │ │Parser  │
└──────┘ └──────┘ └────────┘ └────────┘
Embeddings  Metadata  Vectors   Parsing
```

## Quick Start (Local Development)

### Prerequisites

- Python 3.10+
- PostgreSQL 16+ (or use Docker)
- Qdrant (or use Docker)
- vLLM or OpenAI API for embeddings

### 1. Install Dependencies

```bash
# Install uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone https://github.com/Andymendez100/rag.git
cd rag
uv sync
```

### 2. Set Up Environment

Create `.env` file:

```bash
# Embedding Configuration (vLLM or OpenAI)
EMBEDDING_API_KEY=your-api-key
EMBEDDING_API_BASE=http://localhost:8000/v1  # Your vLLM endpoint
EMBEDDING_MODEL=BAAI/bge-m3

# PostgreSQL Document Store
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=rag
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=changeme

# Qdrant Vector Store
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=document_chunks  # Optional, defaults to document_chunks

# Storage
RAG_STORAGE_DIR=./rag_storage
UPLOAD_DIR=./uploads

# OCR Configuration (optional)
OCR_ENABLED=true                    # Enable/disable OCR
OCR_DEVICE=auto                     # auto, cuda, or cpu
OCR_TIMEOUT=120                     # Timeout in seconds (default: 120)
OCR_MAX_RETRIES=3                   # Retry attempts (default: 3)
OCR_BATCH_SIZE=8                    # Parallel image processing (default: 8)
OCR_CONFIDENCE_THRESHOLD=0.5        # Min confidence score (0.0-1.0)

# Performance (optional)
MAX_CONCURRENT_FILES=3
EMBEDDING_MAX_ASYNC=32
MAX_PARALLEL_INSERT=8
```

### 3. Start Services

```bash
# Start PostgreSQL (if using Docker)
docker run -d \
  --name rag-postgres \
  -p 5432:5432 \
  -e POSTGRES_DB=rag \
  -e POSTGRES_USER=rag_user \
  -e POSTGRES_PASSWORD=changeme \
  -v postgres_data:/var/lib/postgresql/data \
  postgres:16-alpine

# Start Qdrant (if using Docker)
docker run -d \
  --name rag-qdrant \
  -p 6333:6333 \
  -v qdrant_storage:/qdrant/storage \
  qdrant/qdrant:latest

# Start RAG API
uv run uvicorn api_server:app --host 0.0.0.0 --port 8001 --reload
```

API will be available at: `http://localhost:8001`

API docs: `http://localhost:8001/docs`

## Production Deployment (Docker)

### Using Docker Compose

1. **Create `.env` file** with production values:

```bash
EMBEDDING_API_KEY=your-api-key
EMBEDDING_API_BASE=http://your-vllm-server:8000/v1
EMBEDDING_MODEL=Alibaba-NLP/gte-Qwen2-7B-instruct
POSTGRES_PASSWORD=your-secure-password
QDRANT_COLLECTION_NAME=rag_production
```

2. **Deploy with Docker Compose**:

```bash
docker compose -f docker-compose.prod.yml up -d
```

This starts:
- PostgreSQL (port 5432)
- Qdrant (port 6333)
- RAG API (port 8001)

### Using Docker Run (Manual Setup)

#### Step 1: Start PostgreSQL

```bash
docker run -d \
  --name rag-postgres \
  -p 5432:5432 \
  -e POSTGRES_DB=rag \
  -e POSTGRES_USER=rag_user \
  -e POSTGRES_PASSWORD=your-secure-password \
  -v postgres_data:/var/lib/postgresql/data \
  --restart unless-stopped \
  postgres:16-alpine
```

**PowerShell (Windows):**
```powershell
docker run -d `
  --name rag-postgres `
  -p 5432:5432 `
  -e POSTGRES_DB=rag `
  -e POSTGRES_USER=rag_user `
  -e POSTGRES_PASSWORD=your-secure-password `
  -v postgres_data:/var/lib/postgresql/data `
  --restart unless-stopped `
  postgres:16-alpine
```

#### Step 2: Start Qdrant

```bash
docker run -d \
  --name rag-qdrant \
  -p 6333:6333 \
  -p 6334:6334 \
  -v qdrant_storage:/qdrant/storage \
  -e QDRANT__SERVICE__GRPC_PORT=6334 \
  --restart unless-stopped \
  qdrant/qdrant:latest
```

**PowerShell (Windows):**
```powershell
docker run -d `
  --name rag-qdrant `
  -p 6333:6333 `
  -p 6334:6334 `
  -v qdrant_storage:/qdrant/storage `
  -e QDRANT__SERVICE__GRPC_PORT=6334 `
  --restart unless-stopped `
  qdrant/qdrant:latest
```

#### Step 3: Start vLLM (for embeddings)

```bash
docker run -d \
  --name vllm-embeddings \
  --gpus all \
  --ipc=host \
  --shm-size=8g \
  -p 8000:8000 \
  -e HUGGING_FACE_HUB_TOKEN=your-hf-token \
  -e HF_HOME=/data/hf \
  -e HF_HUB_ENABLE_HF_TRANSFER=1 \
  -v hf_cache:/data/hf \
  --restart unless-stopped \
  vllm/vllm-openai:latest \
  --model Alibaba-NLP/gte-Qwen2-7B-instruct \
  --tensor-parallel-size 2 \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.75 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 16384
```

**PowerShell (Windows):**
```powershell
docker run -d `
  --name vllm-embeddings `
  --gpus all `
  --ipc=host `
  --shm-size=8g `
  -p 8000:8000 `
  -e HUGGING_FACE_HUB_TOKEN=$env:HF_TOKEN `
  -e HF_HOME=/data/hf `
  -e HF_HUB_ENABLE_HF_TRANSFER=1 `
  -v hf_cache:/data/hf `
  --restart unless-stopped `
  vllm/vllm-openai:latest `
  --model Alibaba-NLP/gte-Qwen2-7B-instruct `
  --tensor-parallel-size 2 `
  --dtype auto `
  --max-model-len 8192 `
  --gpu-memory-utilization 0.75 `
  --max-num-seqs 32 `
  --max-num-batched-tokens 16384
```

**vLLM Configuration Notes:**
- `--tensor-parallel-size 2`: Uses 2 GPUs (adjust based on your setup)
- `--gpu-memory-utilization 0.75`: Conservative 75% GPU memory (prevents OOM crashes)
- `--max-num-seqs 32`: Process 32 sequences concurrently
- `--max-num-batched-tokens 16384`: Batch size for embeddings
- For single GPU, remove `--tensor-parallel-size 2`
- For higher performance (if stable), increase to 0.85 memory utilization

#### Step 4: Start RAG API

```bash
docker pull andymendez/rag:latest

docker run -d \
  --name rag-api \
  -p 8001:8080 \
  -v ./rag_storage:/app/rag_storage \
  -v ./uploads:/app/uploads \
  -e EMBEDDING_API_KEY=token-abc123 \
  -e EMBEDDING_API_BASE=http://host.docker.internal:8000/v1 \
  -e EMBEDDING_MODEL=Alibaba-NLP/gte-Qwen2-7B-instruct \
  -e POSTGRES_HOST=host.docker.internal \
  -e POSTGRES_PORT=5432 \
  -e POSTGRES_DB=rag \
  -e POSTGRES_USER=rag_user \
  -e POSTGRES_PASSWORD=your-secure-password \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  -e QDRANT_COLLECTION_NAME=rag_production \
  --restart unless-stopped \
  andymendez/rag:latest
```

**PowerShell (Windows):**
```powershell
docker pull andymendez/rag:latest

docker run -d `
  --name rag-api `
  -p 8001:8080 `
  -v ${PWD}/rag_storage:/app/rag_storage `
  -v ${PWD}/uploads:/app/uploads `
  -e EMBEDDING_API_KEY=token-abc123 `
  -e EMBEDDING_API_BASE=http://host.docker.internal:8000/v1 `
  -e EMBEDDING_MODEL=Alibaba-NLP/gte-Qwen2-7B-instruct `
  -e POSTGRES_HOST=host.docker.internal `
  -e POSTGRES_PORT=5432 `
  -e POSTGRES_DB=rag `
  -e POSTGRES_USER=rag_user `
  -e POSTGRES_PASSWORD=your-secure-password `
  -e QDRANT_URL=http://host.docker.internal:6333 `
  -e QDRANT_COLLECTION_NAME=rag_production `
  --restart unless-stopped `
  andymendez/rag:latest
```

### Health Check

```bash
curl http://localhost:8001/health
```

## API Endpoints

### Upload Document
```bash
POST /api/v1/files/
Content-Type: multipart/form-data

curl -X POST http://localhost:8001/api/v1/files/ \
  -F "file=@document.pdf"
```

**Response:**
```json
{
  "id": "b4416dc1-187d-4d60-b3fa-4c7a4bbe6b63",
  "filename": "document.pdf",
  "user_id": "system",
  "created_at": 1762910999,
  "updated_at": 1762910999
}
```

### Query All Documents
```bash
POST /api/v1/retrieval/query/collection
Content-Type: application/json

{
  "query_texts": ["What is the main topic?"],
  "collection_names": []
}
```

### Query Specific Document
```bash
POST /api/v1/retrieval/query/doc
Content-Type: application/json

{
  "collection_name": "file-id",
  "query": "What does this document say?",
  "k": 5
}
```

### Delete Document
```bash
DELETE /api/v1/files/{file_id}
```

### Get Document Content
```bash
GET /api/v1/files/{file_id}/data/content
```

## Configuration Options

### Embedding Models

The system automatically detects embedding dimensions. Supported models:

- **BAAI/bge-m3** - 1024 dimensions
- **text-embedding-3-large** - 3072 dimensions
- **Alibaba-NLP/gte-Qwen2-7B-instruct** - 3584 dimensions
- Any OpenAI-compatible embedding endpoint

### PostgreSQL

Database schema is automatically created on startup with:
- Documents table (metadata, file paths, status)
- Automatic timestamps (created_at, updated_at)
- UUID primary keys

### Qdrant Collections

Collections are created automatically with optimal settings:
- Auto-detected vector dimensions
- COSINE distance metric
- On-disk storage for large collections (>20k vectors)
- HNSW index for fast similarity search

### Performance Tuning

Adjust in `.env`:

```bash
MAX_CONCURRENT_FILES=5        # Files processed in parallel
EMBEDDING_MAX_ASYNC=128       # Embedding batch size
MAX_PARALLEL_INSERT=32        # Qdrant insert parallelism
OCR_BATCH_SIZE=16             # OCR parallel processing (increase for GPU)
OCR_TIMEOUT=300               # Increase for very large images
```

### OCR Configuration

The OCR service uses PaddleOCR for text extraction from images:

```bash
# Recommended settings for GPU systems
OCR_DEVICE=cuda                     # Use NVIDIA GPU
OCR_BATCH_SIZE=16                   # Higher parallelism with GPU
OCR_TIMEOUT=120                     # 2 minutes for large images

# Recommended settings for CPU systems
OCR_DEVICE=cpu                      # CPU fallback
OCR_BATCH_SIZE=4                    # Lower parallelism for CPU
OCR_TIMEOUT=180                     # 3 minutes for CPU processing
```

OCR cache is stored in `./rag_storage/ocr_cache/` to avoid reprocessing identical images. Clear cache if needed:

```bash
rm -rf ./rag_storage/ocr_cache/
```

## Development

### Running Tests

```bash
uv run pytest
```

### Adding Dependencies

```bash
uv add package-name
```

### Building Docker Image

```bash
./build-and-push.sh
```

### Database Migrations

PostgreSQL schema is automatically created/updated on startup. To reset:

```bash
# Connect to PostgreSQL
psql -h localhost -U rag_user -d rag

# Drop and recreate
DROP SCHEMA public CASCADE;
CREATE SCHEMA public;
```

## Troubleshooting

### Connection Issues

**PostgreSQL Connection Failed:**
```bash
# Check PostgreSQL is running
docker logs rag-postgres

# Test connection
psql -h localhost -U rag_user -d rag
```

**Qdrant Connection Failed:**
```bash
# Check Qdrant is running
curl http://localhost:6333/healthz

# View logs
docker logs rag-qdrant
```

### Dimension Mismatch

If you see "Vector dimension error", the collection was created with wrong dimensions. Delete and recreate:

```bash
# Delete collection
curl -X DELETE http://localhost:6333/collections/document_chunks

# Restart RAG API to recreate with correct dimensions
docker restart rag
```

### Document Parsing Errors

Check supported formats:
- PDF: ✅ via pdfplumber (with OCR for embedded images)
- Excel (.xlsx, .xls): ✅ via pandas
- Word (.docx): ✅ via python-docx
- PowerPoint (.pptx): ✅ via python-pptx (with OCR for images)
- CSV: ✅ via pandas
- Text (.txt, .md): ✅ native
- Images in documents: ✅ via PaddleOCR

### OCR Issues

**OCR timing out:**
```bash
# Increase timeout for large images
OCR_TIMEOUT=300  # 5 minutes
```

**OCR returning empty text:**
```bash
# Lower confidence threshold
OCR_CONFIDENCE_THRESHOLD=0.3

# Check OCR cache
ls -la ./rag_storage/ocr_cache/

# Clear cache and retry
rm -rf ./rag_storage/ocr_cache/
```

**GPU not detected:**
```bash
# Verify PaddlePaddle installation
python -c "import paddle; print('CUDA available:', paddle.device.is_compiled_with_cuda())"

# Force CPU mode if GPU detection fails
OCR_DEVICE=cpu
```

## Monitoring

### View Logs

```bash
# Docker Compose
docker compose -f docker-compose.prod.yml logs -f rag

# Docker Run
docker logs -f rag
```

### Check Status

```bash
# Health endpoint
curl http://localhost:8001/health

# PostgreSQL status
docker exec rag-postgres pg_isready

# Qdrant collections
curl http://localhost:6333/collections
```

## Security

### Production Checklist

- [ ] Change default PostgreSQL password
- [ ] Use secrets management for API keys
- [ ] Enable Qdrant authentication (optional)
- [ ] Use HTTPS/TLS in production
- [ ] Restrict network access to database ports
- [ ] Regular backups of PostgreSQL and Qdrant volumes

### Backup

```bash
# Backup PostgreSQL
docker exec rag-postgres pg_dump -U rag_user rag > backup.sql

# Backup Qdrant
docker cp rag-qdrant:/qdrant/storage ./qdrant-backup
```

## License

MIT
