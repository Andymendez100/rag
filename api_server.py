"""
FastAPI wrapper for RAG-Anything
Provides REST API endpoints for document ingestion, querying, and management
"""

import asyncio
import os
import uuid
import re
import logging
import shutil
from typing import List, Optional, Dict, Any
from pathlib import Path
from enum import Enum
from urllib.parse import quote_plus

from fastapi import FastAPI, File, UploadFile, HTTPException, Body, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv

# Import simple RAG for text-only mode
from simple_rag import SimpleRAG

load_dotenv()

# Embeddings Configuration
# Local Dev: EMBEDDING_API_BASE empty = use OpenAI API
# Production: EMBEDDING_API_BASE = http://localhost:8000/v1 = use vLLM
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_API_BASE = os.getenv("EMBEDDING_API_BASE", None) or None
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

# Storage Configuration
RAG_STORAGE_DIR = os.getenv("RAG_STORAGE_DIR", "/app/rag_storage")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/app/uploads")

# PostgreSQL Document Store Configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "rag")
POSTGRES_USER = os.getenv("POSTGRES_USER", "rag_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")

# Build PostgreSQL DSN with URL-encoded password (handles special characters like #)
if POSTGRES_PASSWORD:
    encoded_password = quote_plus(POSTGRES_PASSWORD)
    POSTGRES_DSN = f"postgresql://{POSTGRES_USER}:{encoded_password}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
else:
    POSTGRES_DSN = None

# Qdrant Configuration
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "document_chunks")

# Performance Configuration
MAX_CONCURRENT_FILES = int(os.getenv("MAX_CONCURRENT_FILES", "3"))
EMBEDDING_MAX_ASYNC = int(os.getenv("EMBEDDING_MAX_ASYNC", "32"))
MAX_PARALLEL_INSERT = int(os.getenv("MAX_PARALLEL_INSERT", "8"))

# Knowledge Graph (disabled in lightweight version)
ENABLE_KNOWLEDGE_GRAPH = False

Path(RAG_STORAGE_DIR).mkdir(parents=True, exist_ok=True)
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

app = FastAPI(title="RAG API", version="1.0.0", description="Multi-format RAG API with PostgreSQL, Qdrant, and document parsing")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this based on your needs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Add middleware to handle Private Network Access (Chrome security feature)
@app.middleware("http")
async def add_private_network_access_header(request, call_next):
    response = await call_next(request)
    # Allow access from public websites to private IPs
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

# rag_instance removed - using simple_rag_instance only
simple_rag_instance: Optional[SimpleRAG] = None

# In production, consider using Redis or a database
file_status_store: Dict[str, Any] = {}

# Background enhancement queue (for hybrid mode) - disabled
enhancement_queue: Optional[asyncio.Queue] = None

# Supports multiple concurrent files
current_processing_file: Optional[str] = None

# Prevents overwhelming the system with too many parallel operations
processing_semaphore: Optional[asyncio.Semaphore] = None


class ProgressLoggingHandler(logging.Handler):
    """Captures log messages and updates file processing status"""

    def emit(self, record):
        global current_processing_file

        if not current_processing_file or current_processing_file not in file_status_store:
            return

        try:
            import time
            msg = record.getMessage()
            file_id = current_processing_file

            # Debug: Print that we're processing a message (uncomment to debug)
            print(f"[ProgressHandler] Processing: {msg[:80]}...")

            # 1. Parsing complete
            if "Parsing" in msg and "complete! Extracted" in msg and "content blocks" in msg:
                match = re.search(r'Extracted (\d+) content blocks', msg)
                if match:
                    blocks = match.group(1)
                    file_status_store[file_id].progress = 0.15
                    file_status_store[file_id].message = f"Parsed {blocks} content blocks"
                    file_status_store[file_id].updated_at = int(time.time())

            # 2. Text content insertion starting
            elif "Starting text content insertion" in msg:
                file_status_store[file_id].progress = 0.20
                file_status_store[file_id].message = "Building knowledge graph from text"
                file_status_store[file_id].updated_at = int(time.time())

            # 3. Chunk extraction progress (Phase 1)
            elif "Chunk" in msg and "of" in msg and "extracted" in msg and "Ent" in msg:
                match = re.search(r'Chunk (\d+) of (\d+)', msg)
                if match:
                    current = int(match.group(1))
                    total = int(match.group(2))
                    # Map to 20-40% range
                    progress = 0.20 + (current / total) * 0.20
                    file_status_store[file_id].progress = progress
                    file_status_store[file_id].message = f"Extracting entities ({current}/{total} chunks)"
                    file_status_store[file_id].updated_at = int(time.time())

            # 4. Phase 1: Entity processing (only update if not already past this stage)
            elif "Phase 1: Processing" in msg and "entities" in msg:
                match = re.search(r'Processing (\d+) entities', msg)
                if match and file_status_store[file_id].progress < 0.70:
                    entities = match.group(1)
                    file_status_store[file_id].progress = 0.45
                    file_status_store[file_id].message = f"Merging {entities} entities"
                    file_status_store[file_id].updated_at = int(time.time())
                elif match and file_status_store[file_id].progress >= 0.70:
                    # This is the second Phase 1 (multimodal entities)
                    entities = match.group(1)
                    file_status_store[file_id].progress = 0.92
                    file_status_store[file_id].message = f"Merging multimodal entities ({entities})"
                    file_status_store[file_id].updated_at = int(time.time())

            # 5. Phase 2: Relation processing
            elif "Phase 2: Processing" in msg and "relations" in msg:
                match = re.search(r'Processing (\d+) relations', msg)
                if match and file_status_store[file_id].progress < 0.70:
                    relations = match.group(1)
                    file_status_store[file_id].progress = 0.55
                    file_status_store[file_id].message = f"Processing {relations} relationships"
                    file_status_store[file_id].updated_at = int(time.time())
                elif match and file_status_store[file_id].progress >= 0.70:
                    # This is the second Phase 2 (multimodal relations)
                    relations = match.group(1)
                    file_status_store[file_id].progress = 0.95
                    file_status_store[file_id].message = f"Processing multimodal relationships ({relations})"
                    file_status_store[file_id].updated_at = int(time.time())

            # 6. Phase 3: Finalization
            elif "Phase 3: Updating final" in msg:
                if file_status_store[file_id].progress < 0.70:
                    file_status_store[file_id].progress = 0.65
                    file_status_store[file_id].message = "Finalizing knowledge graph"
                    file_status_store[file_id].updated_at = int(time.time())
                else:
                    # This is the second Phase 3 (multimodal)
                    file_status_store[file_id].progress = 0.97
                    file_status_store[file_id].message = "Finalizing multimodal knowledge graph"
                    file_status_store[file_id].updated_at = int(time.time())

            # 7. Text content insertion complete
            elif "Text content insertion complete" in msg:
                file_status_store[file_id].progress = 0.70
                file_status_store[file_id].message = "Text processing complete"
                file_status_store[file_id].updated_at = int(time.time())

            # 8. Multimodal content processing
            elif "Starting to process" in msg and "multimodal content items" in msg:
                match = re.search(r'process (\d+) multimodal', msg)
                if match:
                    items = match.group(1)
                    file_status_store[file_id].progress = 0.72
                    file_status_store[file_id].message = f"Processing {items} tables/images"
                    file_status_store[file_id].updated_at = int(time.time())

            # 9. Multimodal progress with percentage
            elif "Multimodal chunk generation progress:" in msg:
                match = re.search(r'progress: (\d+)/(\d+) \((\d+\.\d+)%\)', msg)
                if match:
                    current = match.group(1)
                    total = match.group(2)
                    percent = float(match.group(3))
                    # Map to 72-90% range
                    progress = 0.72 + (percent / 100) * 0.18
                    file_status_store[file_id].progress = progress
                    file_status_store[file_id].message = f"Processing tables/images ({current}/{total})"
                    file_status_store[file_id].updated_at = int(time.time())

            # 10. Multimodal entity extraction chunks
            elif "Chunk" in msg and "of 68 extracted" in msg and "Ent" in msg:
                match = re.search(r'Chunk (\d+) of (\d+)', msg)
                if match:
                    current = int(match.group(1))
                    total = int(match.group(2))
                    # Map to 90-95% range
                    progress = 0.90 + (current / total) * 0.05
                    file_status_store[file_id].progress = progress
                    file_status_store[file_id].message = f"Extracting multimodal entities ({current}/{total})"
                    file_status_store[file_id].updated_at = int(time.time())

            # 11. Multimodal completion
            elif "Multimodal content processing complete" in msg:
                file_status_store[file_id].progress = 0.98
                file_status_store[file_id].message = "Finalizing document"
                file_status_store[file_id].updated_at = int(time.time())

        except Exception as e:
            # Don't let logging errors break processing
            pass


progress_handler = ProgressLoggingHandler()
progress_handler.setLevel(logging.INFO)

root_logger = logging.getLogger()
root_logger.addHandler(progress_handler)
root_logger.setLevel(logging.INFO)

# Also add to common library loggers
for logger_name in ['raganything', 'lightrag', 'uvicorn', '']:
    logger = logging.getLogger(logger_name)
    logger.addHandler(progress_handler)
    logger.setLevel(logging.INFO)


class QueryRequest(BaseModel):
    query: str
    file_ids: Optional[List[str]] = []
    mode: str = "hybrid"


class QueryResponse(BaseModel):
    result: str
    file_ids: List[str]


class IngestResponse(BaseModel):
    id: str
    filename: str
    user_id: str = "system"
    created_at: Optional[int] = None
    updated_at: Optional[int] = None


class FileInfo(BaseModel):
    id: str
    filename: str
    user_id: str = "system"


class DeleteResponse(BaseModel):
    status: str
    message: str


class ProcessingStatus(str, Enum):
    PENDING = "pending"
    UPLOADING = "uploading"
    PARSING = "parsing"         # MinerU parsing document
    PARSED = "parsed"           # Parse complete, ready for queries (simple mode)
    INDEXING = "indexing"       # Building knowledge graph (hybrid mode)
    INDEXED = "indexed"         # Fully enhanced with knowledge graph
    PROCESSING = "processing"   # Legacy status (same as INDEXING)
    COMPLETED = "completed"     # Legacy status (same as INDEXED)
    FAILED = "failed"


class FileStatus(BaseModel):
    id: str
    filename: str
    status: ProcessingStatus
    progress: float
    message: Optional[str] = None
    created_at: int
    updated_at: int
    error: Optional[str] = None
    # Batch-level progress details
    current_batch: Optional[int] = None
    total_batches: Optional[int] = None
    chunks_processed: Optional[int] = None
    total_chunks: Optional[int] = None


class AsyncIngestResponse(BaseModel):
    id: str
    filename: str
    status: ProcessingStatus
    message: str


class ChunkIngestRequest(BaseModel):
    """Request model for chunked Excel ingestion"""
    parent_id: str  # Document ID (UUID) - same for all chunks
    chunk_index: int  # 0-based chunk index
    total_chunks: int  # Total number of chunks
    filename: str  # Original filename
    headers: List[str]  # Column headers
    rows: List[List[str]]  # Row data as strings


class ChunkIngestResponse(BaseModel):
    """Response model for chunked ingestion"""
    parent_id: str
    chunk_index: int
    total_chunks: int
    chunks_processed: int  # Number of embedding chunks created from this data chunk
    status: str
    message: str


async def init_rag():
    """Stub function - Knowledge graph disabled in lightweight version"""
    # This function is never called since ENABLE_KNOWLEDGE_GRAPH=False
    pass


@app.on_event("startup")
async def startup_event():
    """Initialize RAG on startup"""
    global processing_semaphore, simple_rag_instance, enhancement_queue

    print("=" * 60)
    print("Initializing RAG API...")
    print(f"Embedding Backend: {'OpenAI' if not EMBEDDING_API_BASE else EMBEDDING_API_BASE}")
    print(f"Embedding Model: {EMBEDDING_MODEL}")
    print(f"Qdrant URL: {QDRANT_URL}")
    print(f"Qdrant Collection: {QDRANT_COLLECTION_NAME}")
    print(f"Storage: {RAG_STORAGE_DIR}")
    print(f"Max Concurrent Files: {MAX_CONCURRENT_FILES}")
    print(f"Embedding Max Async: {EMBEDDING_MAX_ASYNC}")
    print(f"Max Parallel Insert: {MAX_PARALLEL_INSERT}")
    print("=" * 60)

    # Initialize simple RAG with Qdrant and PostgreSQL
    simple_rag_instance = SimpleRAG(
        storage_dir=os.path.join(RAG_STORAGE_DIR, "simple_rag"),
        embedding_model=EMBEDDING_MODEL,
        embedding_api_key=EMBEDDING_API_KEY,
        embedding_api_base=EMBEDDING_API_BASE,
        qdrant_url=QDRANT_URL,
        qdrant_api_key=QDRANT_API_KEY,
        postgres_dsn=POSTGRES_DSN,
        collection_name=QDRANT_COLLECTION_NAME,
    )
    await simple_rag_instance.initialize()
    print("✅ Simple RAG initialized with Qdrant (vectors) and PostgreSQL (documents)")

    # Start knowledge graph enhancement worker if enabled
    if ENABLE_KNOWLEDGE_GRAPH:
        enhancement_queue = asyncio.Queue()
        # Start background worker for knowledge graph enhancement
        asyncio.create_task(background_enhancement_worker())
        print("✅ Background enhancement worker started (knowledge graph enabled)")

    processing_semaphore = asyncio.Semaphore(MAX_CONCURRENT_FILES)

    print(f"✅ Parallel processing enabled ({MAX_CONCURRENT_FILES} files concurrently)")
    print("=" * 60)


async def background_enhancement_worker():
    """Stub function - Knowledge graph disabled in lightweight version"""
    # This function is never called since ENABLE_KNOWLEDGE_GRAPH=False
    pass


@app.get("/health")
async def health_check():
    """Health check endpoint with OCR service verification"""
    postgres_connected = simple_rag_instance.db_pool is not None if simple_rag_instance else False

    # Check OCR service health
    ocr_status = "disabled"
    ocr_device = None
    ocr_cache_accessible = False

    try:
        from ocr_service import get_ocr_service
        import os

        ocr_enabled = os.getenv("OCR_ENABLED", "true").lower() == "true"

        if ocr_enabled:
            try:
                ocr_service = get_ocr_service()
                ocr_status = "healthy"
                ocr_device = ocr_service.device
                ocr_cache_accessible = os.path.exists(ocr_service.cache_dir) if ocr_service.cache_dir else False
            except Exception as e:
                ocr_status = f"error: {str(e)}"

    except ImportError:
        ocr_status = "not_installed"

    return {
        "status": "healthy",
        "rag_initialized": simple_rag_instance is not None,
        "embedding_backend": "OpenAI" if not EMBEDDING_API_BASE else "vLLM",
        "embedding_model": EMBEDDING_MODEL,
        "document_store": "PostgreSQL" if postgres_connected else "None",
        "vector_store": "Qdrant",
        "ocr_service": {
            "status": ocr_status,
            "device": ocr_device,
            "cache_accessible": ocr_cache_accessible,
        }
    }


@app.post("/api/v1/files/", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """
    Upload and ingest a document with hybrid mode support

    - Simple mode (ENABLE_KNOWLEDGE_GRAPH=false): Fast vector indexing only (2-10s)
    - Hybrid mode (ENABLE_KNOWLEDGE_GRAPH=true): Quick vector index + background knowledge graph (2-10s + background)

    Returns a file_id that can be used for querying immediately
    Compatible with OpenWebUI API format
    """
    if simple_rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG not initialized")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    try:
        import time
        file_id = str(uuid.uuid4())
        file_extension = Path(file.filename).suffix
        stored_filename = f"{file_id}{file_extension}"
        file_path = os.path.join(UPLOAD_DIR, stored_filename)

        # Save uploaded file
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        print(f"📄 Processing: {file.filename} ({file_id})")

        # Step 1: Parse and ingest document
        from document_parser import DocumentParser

        file_extension = Path(file_path).suffix.lower()

        # Use streaming for Excel files (memory-efficient for large files)
        if file_extension in [".xlsx", ".xls"]:
            print(f"  📊 Using streaming parser for Excel file")
            try:
                content_generator = DocumentParser.parse_streaming(file_path)
                stats = await simple_rag_instance.ingest_document_streaming(
                    doc_id=file_id,
                    content_generator=content_generator,
                    filename=file.filename,
                )
                # For enhancement queue, we skip Excel (already processed)
                content_list = None
            except Exception as e:
                print(f"  ⚠️  Streaming parse failed: {e}, falling back to regular parse")
                content_list = DocumentParser.parse(file_path)
                stats = await simple_rag_instance.ingest_document(
                    doc_id=file_id,
                    content_list=content_list,
                    filename=file.filename,
                )
        else:
            # Regular parsing for other file types
            try:
                content_list = DocumentParser.parse(file_path)

                if not content_list:
                    content_list = [{"type": "text", "text": ""}]
                    print(f"  ⚠️  Empty document: {file.filename}")
                else:
                    text_blocks = sum(1 for c in content_list if c.get("type") == "text")
                    table_blocks = sum(1 for c in content_list if c.get("type") == "table")
                    print(f"✅ Parsed: {file.filename} - {text_blocks} text blocks, {table_blocks} tables")

            except Exception as e:
                print(f"  ⚠️  Error parsing {file.filename}: {e}")
                content_list = [{"type": "text", "text": ""}]

            stats = await simple_rag_instance.ingest_document(
                doc_id=file_id,
                content_list=content_list,
                filename=file.filename,
            )

        print(f"✅ Indexed: {file.filename} - {stats['chunks']} chunks in vector DB")

        timestamp = int(time.time())

        # Step 3: Queue for knowledge graph enhancement (if enabled)
        # Skip for streaming-parsed files (content_list is None)
        if ENABLE_KNOWLEDGE_GRAPH and enhancement_queue is not None and content_list is not None:
            await enhancement_queue.put({
                "file_id": file_id,
                "file_path": file_path,
                "filename": file.filename,
                "content_list": content_list,
            })
            print(f"📋 Queued for knowledge graph enhancement: {file.filename}")

        return IngestResponse(
            id=file_id,
            filename=file.filename,
            user_id="system",
            created_at=timestamp,
            updated_at=timestamp
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to ingest file: {str(e)}")


async def process_document_background(file_id: str, file_path: str, filename: str):
    """Background task to process document with progress tracking"""
    global current_processing_file
    import time

    if processing_semaphore is None:
        raise Exception("Processing semaphore not initialized")

    print(f"[Background Task] File {filename} ({file_id}) waiting for processing slot...")

    async with processing_semaphore:
        try:
            if simple_rag_instance is None:
                raise Exception("RAG instance not initialized")

            current_processing_file = file_id
            print(f"[Background Task] Starting processing for: {filename} ({file_id})")

            file_status_store[file_id].status = ProcessingStatus.PARSING
            file_status_store[file_id].progress = 0.1
            file_status_store[file_id].message = "Parsing document"
            file_status_store[file_id].updated_at = int(time.time())

            # Parse and ingest document
            from document_parser import DocumentParser
            from pathlib import Path

            file_extension = Path(file_path).suffix.lower()

            file_status_store[file_id].status = ProcessingStatus.INDEXING
            file_status_store[file_id].progress = 0.3
            file_status_store[file_id].message = "Parsing and indexing document"
            file_status_store[file_id].updated_at = int(time.time())

            # Progress callback for batch-level updates
            def update_progress(batch_num: int, total_batches: int, chunks_processed: int, total_chunks: int, message: str):
                """Update file status store with batch progress"""

                # Map batch progress to 0.3-0.95 range (indexing phase)
                if total_batches > 0:
                    batch_progress = batch_num / total_batches
                    progress = 0.3 + (batch_progress * 0.65)
                else:
                    # Streaming mode: estimate based on chunks (max out at 0.9)
                    progress = min(0.3 + (chunks_processed * 0.005), 0.9)

                file_status_store[file_id].progress = progress
                file_status_store[file_id].message = message
                file_status_store[file_id].current_batch = batch_num
                file_status_store[file_id].total_batches = total_batches if total_batches > 0 else None
                file_status_store[file_id].chunks_processed = chunks_processed
                file_status_store[file_id].total_chunks = total_chunks if total_chunks > 0 else None
                file_status_store[file_id].updated_at = int(time.time())

            # Use streaming for Excel files (memory-efficient for large files)
            if file_extension in [".xlsx", ".xls"]:
                print(f"  📊 Using streaming parser for Excel file: {filename}")
                try:
                    content_generator = DocumentParser.parse_streaming(file_path)
                    await simple_rag_instance.ingest_document_streaming(
                        doc_id=file_id,
                        content_generator=content_generator,
                        filename=filename,
                        progress_callback=update_progress,
                    )
                    print(f"✅ Streaming indexed: {filename} ({file_id})")
                except Exception as e:
                    print(f"⚠️ Streaming failed: {e}, falling back to regular parse")
                    content_list = DocumentParser.parse(file_path)
                    await simple_rag_instance.ingest_document(
                        doc_id=file_id,
                        content_list=content_list,
                        filename=filename,
                        progress_callback=update_progress,
                    )
            else:
                # Regular parsing for other file types
                try:
                    content_list = DocumentParser.parse(file_path)
                    text_blocks = sum(1 for item in content_list if item.get("type") == "text")
                    table_blocks = sum(1 for item in content_list if item.get("type") == "table")
                    print(f"✅ Parsed: {filename} - {text_blocks} text blocks, {table_blocks} tables")
                except Exception as e:
                    print(f"⚠️ Error parsing {filename}: {e}, using fallback")
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            text = f.read()
                        content_list = [{"type": "text", "text": text}]
                    except Exception as e2:
                        print(f"❌ Fallback also failed: {e2}")
                        content_list = [{"type": "text", "text": ""}]

                file_status_store[file_id].progress = 0.5
                file_status_store[file_id].updated_at = int(time.time())

                await simple_rag_instance.ingest_document(
                    doc_id=file_id,
                    content_list=content_list,
                    filename=filename,
                    progress_callback=update_progress,
                )
                print(f"✅ Indexed in simple RAG: {file_id}")

            file_status_store[file_id].status = ProcessingStatus.COMPLETED
            file_status_store[file_id].progress = 1.0
            file_status_store[file_id].message = "Document processed successfully"
            file_status_store[file_id].updated_at = int(time.time())
            print(f"[Background Task] ✅ Completed processing: {filename} ({file_id})")

        except Exception as e:
            file_status_store[file_id].status = ProcessingStatus.FAILED
            file_status_store[file_id].progress = 0.0
            file_status_store[file_id].message = "Processing failed"
            file_status_store[file_id].error = str(e)
            file_status_store[file_id].updated_at = int(time.time())
            print(f"[Background Task] ❌ Failed processing: {filename} ({file_id}) - {str(e)}")
            import traceback
            traceback.print_exc()
        finally:
            current_processing_file = None


@app.post("/api/v1/files/async", response_model=AsyncIngestResponse)
async def ingest_file_async(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Upload and ingest a document asynchronously
    Returns immediately with a file_id and processing status
    Use /api/v1/files/{file_id}/status to check processing progress
    """
    if simple_rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG not initialized")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    try:
        import time

        filename = file.filename

        file_id = str(uuid.uuid4())
        file_extension = Path(filename).suffix
        stored_filename = f"{file_id}{file_extension}"
        file_path = os.path.join(UPLOAD_DIR, stored_filename)

        timestamp = int(time.time())

        file_status_store[file_id] = FileStatus(
            id=file_id,
            filename=filename,
            status=ProcessingStatus.UPLOADING,
            progress=0.0,
            message="Uploading file",
            created_at=timestamp,
            updated_at=timestamp
        )

        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        file_status_store[file_id].status = ProcessingStatus.PENDING
        file_status_store[file_id].progress = 0.05
        file_status_store[file_id].message = "File uploaded, queued for processing"
        file_status_store[file_id].updated_at = int(time.time())

        background_tasks.add_task(process_document_background, file_id, file_path, filename)

        return AsyncIngestResponse(
            id=file_id,
            filename=filename,
            status=ProcessingStatus.PENDING,
            message="File uploaded successfully, processing in background"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload file: {str(e)}")


@app.post("/api/v1/files/chunk", response_model=ChunkIngestResponse)
async def ingest_chunk(request: ChunkIngestRequest):
    """
    Ingest a chunk of Excel data.

    This endpoint is designed for large Excel files that are split by the client.
    Each chunk contains a subset of rows that will be embedded and stored.

    The client should:
    1. Generate a UUID for parent_id (same for all chunks of one file)
    2. Split Excel rows into chunks (e.g., 2000 rows each)
    3. Send chunks sequentially, waiting for each to complete
    4. Track progress via chunk_index / total_chunks
    """
    if simple_rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG not initialized")

    try:
        import time
        import gc

        parent_id = request.parent_id
        chunk_index = request.chunk_index
        total_chunks = request.total_chunks
        filename = request.filename
        headers = request.headers
        rows = request.rows

        print(f"📦 Chunk {chunk_index + 1}/{total_chunks} for {filename}: {len(rows)} rows")

        # Initialize document on first chunk
        if chunk_index == 0:
            timestamp = int(time.time())
            file_status_store[parent_id] = FileStatus(
                id=parent_id,
                filename=filename,
                status=ProcessingStatus.PROCESSING,
                progress=0.0,
                message=f"Processing chunk 1/{total_chunks}",
                created_at=timestamp,
                updated_at=timestamp
            )

            # Initialize document in PostgreSQL
            if simple_rag_instance.db_pool:
                async with simple_rag_instance.db_pool.acquire() as conn:
                    await conn.execute(
                        """
                        INSERT INTO documents (file_id, filename, file_path, chunk_count, status, indexed_at)
                        VALUES ($1, $2, $3, $4, $5, NOW())
                        ON CONFLICT (file_id)
                        DO UPDATE SET status = $5, chunk_count = 0, indexed_at = NOW()
                        """,
                        parent_id, filename, f"chunked:{parent_id}", 0, "indexing"
                    )
                    # Clear any existing chunks for this document
                    await conn.execute("DELETE FROM chunks WHERE doc_id = $1", parent_id)

        # Convert rows to content items for embedding
        # Group rows into smaller embedding chunks (40 rows per embedding chunk)
        ROWS_PER_EMBEDDING_CHUNK = 40
        content_items = []

        for i in range(0, len(rows), ROWS_PER_EMBEDDING_CHUNK):
            chunk_rows = rows[i:i + ROWS_PER_EMBEDDING_CHUNK]

            # Format as table text
            header_line = "\t".join(headers)
            data_lines = ["\t".join(row) for row in chunk_rows]

            text_parts = [
                f"Excel Data: {filename}",
                f"Data Chunk {chunk_index + 1}.{i // ROWS_PER_EMBEDDING_CHUNK + 1}",
                f"Columns: {', '.join(headers)}",
                "",
                "Data:",
                header_line,
                *data_lines,
            ]

            content_items.append({
                "type": "table",
                "text": "\n".join(text_parts),
                "chunk_index": chunk_index,
                "sub_chunk": i // ROWS_PER_EMBEDDING_CHUNK,
            })

        # Process in small batches to avoid OOM
        BATCH_SIZE = 5
        total_embedded = 0

        for batch_start in range(0, len(content_items), BATCH_SIZE):
            batch = content_items[batch_start:batch_start + BATCH_SIZE]

            # Generate embeddings
            batch_texts = [item["text"] for item in batch]
            embeddings = await simple_rag_instance.get_embeddings(batch_texts)

            # Create Qdrant points
            from qdrant_client.models import PointStruct
            import uuid as uuid_module

            points = []
            pg_records = []

            for i, (item, embedding) in enumerate(zip(batch, embeddings)):
                # Unique ID for each embedding chunk
                chunk_uuid = str(uuid_module.uuid5(
                    uuid_module.NAMESPACE_DNS,
                    f"{parent_id}_chunk_{chunk_index}_{batch_start + i}"
                ))

                payload = {
                    "chunk_id": chunk_uuid,
                    "doc_id": parent_id,
                    "filename": filename,
                    "chunk_index": chunk_index * 1000 + batch_start + i,  # Global ordering
                    "text": item["text"],
                    "type": "table",
                }

                points.append(PointStruct(
                    id=chunk_uuid,
                    vector=embedding,
                    payload=payload,
                ))

                pg_records.append((
                    chunk_uuid,
                    parent_id,
                    chunk_index * 1000 + batch_start + i,
                    item["text"][:500],  # Preview only
                ))

            # Upsert to Qdrant
            await simple_rag_instance.qdrant.upsert(
                collection_name=simple_rag_instance.collection_name,
                points=points,
            )

            # Insert to PostgreSQL
            if simple_rag_instance.db_pool:
                async with simple_rag_instance.db_pool.acquire() as conn:
                    await conn.executemany(
                        """
                        INSERT INTO chunks (chunk_id, doc_id, chunk_index, chunk_text)
                        VALUES ($1, $2, $3, $4)
                        ON CONFLICT (chunk_id) DO NOTHING
                        """,
                        pg_records
                    )

            total_embedded += len(batch)
            gc.collect()

            # Small delay to prevent overwhelming vLLM
            await asyncio.sleep(0.5)

        # Update progress
        progress = (chunk_index + 1) / total_chunks
        if parent_id in file_status_store:
            file_status_store[parent_id].progress = progress
            file_status_store[parent_id].message = f"Processed chunk {chunk_index + 1}/{total_chunks}"
            file_status_store[parent_id].updated_at = int(time.time())

        # Mark complete on last chunk
        if chunk_index == total_chunks - 1:
            if parent_id in file_status_store:
                file_status_store[parent_id].status = ProcessingStatus.COMPLETED
                file_status_store[parent_id].progress = 1.0
                file_status_store[parent_id].message = "All chunks processed"

            # Update document status in PostgreSQL
            if simple_rag_instance.db_pool:
                async with simple_rag_instance.db_pool.acquire() as conn:
                    # Get total chunk count
                    result = await conn.fetchval(
                        "SELECT COUNT(*) FROM chunks WHERE doc_id = $1",
                        parent_id
                    )
                    await conn.execute(
                        """
                        UPDATE documents SET status = 'indexed', chunk_count = $2
                        WHERE file_id = $1
                        """,
                        parent_id, result or 0
                    )

        print(f"✅ Chunk {chunk_index + 1}/{total_chunks} complete: {total_embedded} embeddings")

        return ChunkIngestResponse(
            parent_id=parent_id,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            chunks_processed=total_embedded,
            status="completed" if chunk_index == total_chunks - 1 else "processing",
            message=f"Chunk {chunk_index + 1}/{total_chunks} processed ({total_embedded} embeddings)"
        )

    except Exception as e:
        print(f"❌ Chunk processing error: {e}")
        if request.parent_id in file_status_store:
            file_status_store[request.parent_id].status = ProcessingStatus.FAILED
            file_status_store[request.parent_id].error = str(e)
        raise HTTPException(status_code=500, detail=f"Failed to process chunk: {str(e)}")


@app.get("/api/v1/files/{file_id}/status", response_model=FileStatus)
async def get_file_status(file_id: str):
    """
    Get the processing status of a file
    Returns current status, progress (0.0-1.0), and any error messages
    """
    if file_id not in file_status_store:
        raise HTTPException(status_code=404, detail="File not found or status unavailable")

    return file_status_store[file_id]


@app.post("/api/v1/retrieval/query/collection")
async def query_collection(
    collection_names: List[str] = Body(...),
    query: str = Body(...),
    k: int = Body(20)
):
    """
    Query the RAG system with collection names (file IDs)

    - Simple mode: Fast vector similarity search
    - Hybrid mode: Uses knowledge graph if available, falls back to vector search

    Compatible with OpenWebUI collection query format
    """
    if simple_rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG not initialized")

    try:
        # Simple vector search (knowledge graph disabled)
        result = await simple_rag_instance.query(
            query_text=query,
            doc_ids=collection_names if collection_names else None,
            top_k=k,
        )

        return {
            "context": result["context"],
            "collection_names": collection_names,
            "query_mode": "vector_search"
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/api/v1/retrieval/query/doc")
async def query_doc(
    collection_name: str = Body(...),
    query: str = Body(...),
    k: int = Body(20)
):
    """
    Query a single document (collection)

    - Simple mode: Fast vector similarity search
    - Hybrid mode: Uses knowledge graph if available, falls back to vector search

    Compatible with OpenWebUI doc query format
    """
    if simple_rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG not initialized")

    try:
        # Simple vector search (knowledge graph disabled)
        # First check if the document exists
        doc_status = await simple_rag_instance.get_document_status(collection_name)

        if doc_status:
            # Document exists, query it specifically
            result = await simple_rag_instance.query(
                query_text=query,
                doc_ids=[collection_name],
                top_k=k,
            )
        else:
            # Document doesn't exist with this ID - search all documents as fallback
            # This handles cases where the frontend has stale file IDs
            print(f"⚠️  Document {collection_name} not found, searching all documents")
            result = await simple_rag_instance.query(
                query_text=query,
                doc_ids=None,  # Search all documents
                top_k=k,
            )

        return {
            "context": result["context"],
            "collection_name": collection_name,
            "query_mode": "vector_search"
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.delete("/api/v1/files/{file_id}")
async def delete_file(file_id: str):
    """
    Delete a file from the system

    This comprehensive deletion removes:
    - The uploaded file from storage
    - All document chunks from vector database
    - All entities and relationships from knowledge graph (if enabled)
    - Parsed document outputs
    - In-memory processing status

    Compatible with OpenWebUI API format
    """
    if simple_rag_instance is None:
        raise HTTPException(status_code=503, detail="RAG not initialized")

    try:
        deletion_summary = {
            "file_deleted": False,
            "simple_rag_deleted": False,
            "knowledge_graph_deleted": False,
            "parsed_deleted": False,
            "status_deleted": False
        }

        # 1. Delete from simple RAG (vector database)
        try:
            success = await simple_rag_instance.delete_document(file_id)
            deletion_summary["simple_rag_deleted"] = success
            if success:
                print(f"✅ Deleted from simple RAG: {file_id}")
            else:
                print(f"⚠️  Document not found in simple RAG: {file_id}")
        except Exception as e:
            print(f"❌ Error deleting from simple RAG: {str(e)}")

        # 2. Delete uploaded file
        file_deleted = False
        for file in Path(UPLOAD_DIR).glob(f"{file_id}.*"):
            try:
                file.unlink()
                deletion_summary["file_deleted"] = True
                file_deleted = True
                print(f"✅ Deleted uploaded file: {file.name}")
            except Exception as e:
                print(f"⚠️  Error deleting uploaded file: {str(e)}")

        # 4. Delete parsed output directory
        parsed_dir = Path(RAG_STORAGE_DIR) / "parsed" / file_id
        if parsed_dir.exists():
            try:
                shutil.rmtree(parsed_dir)
                deletion_summary["parsed_deleted"] = True
                print(f"✅ Deleted parsed output directory: {parsed_dir}")
            except Exception as e:
                print(f"⚠️  Error deleting parsed directory: {str(e)}")

        # 5. Remove from status tracking
        if file_id in file_status_store:
            try:
                del file_status_store[file_id]
                deletion_summary["status_deleted"] = True
                print(f"✅ Removed from status tracking")
            except Exception as e:
                print(f"⚠️  Error removing from status store: {str(e)}")

        # Check if anything was deleted
        if not file_deleted and not deletion_summary["simple_rag_deleted"] and not deletion_summary["knowledge_graph_deleted"]:
            raise HTTPException(status_code=404, detail="File not found")

        return {
            "success": True,
            "message": f"File {file_id} deleted successfully",
            "details": deletion_summary
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {str(e)}")


@app.get("/api/v1/files/{file_id}/data/content")
async def get_file_content(file_id: str):
    """
    Get file content by file_id
    Compatible with OpenWebUI API format
    Returns the raw file content
    """
    try:
        file_path = None
        for file in Path(UPLOAD_DIR).glob(f"{file_id}.*"):
            file_path = file
            break

        if file_path is None:
            raise HTTPException(status_code=404, detail="File not found")

        with open(file_path, "rb") as f:
            content = f.read()

        return content

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {str(e)}")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
