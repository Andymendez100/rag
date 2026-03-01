"""
Simple RAG implementation using Qdrant for fast vector search
Uses PostgreSQL for document metadata storage
"""

import os
import json
import asyncio
from typing import List, Dict, Any, Optional, Callable

# Progress callback type: (batch_num, total_batches, chunks_processed, total_chunks, message) -> None
# total_batches may be 0 for streaming ingestion where total is unknown
ProgressCallback = Callable[[int, int, int, int, str], None]
from pathlib import Path
from datetime import datetime
import asyncpg
from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    OptimizersConfigDiff,
    HnswConfigDiff,
)
from openai import OpenAI


class SimpleRAG:
    """Simple vector-based RAG using Qdrant and PostgreSQL for production-grade performance"""

    def __init__(
        self,
        storage_dir: str,
        embedding_model: str,
        embedding_api_key: str,
        embedding_api_base: Optional[str] = None,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
        postgres_dsn: Optional[str] = None,
        collection_name: str = "document_chunks",
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.postgres_dsn = postgres_dsn

        # Initialize OpenAI-compatible client for embeddings (OpenAI or vLLM)
        self.client = OpenAI(
            api_key=embedding_api_key,
            base_url=embedding_api_base,
        )

        # Initialize Qdrant client (async for better performance)
        self.qdrant = AsyncQdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
        )

        # PostgreSQL connection pool (will be initialized in async initialize method)
        self.db_pool: Optional[asyncpg.Pool] = None

        # Embedding dimension (will be auto-detected on first embedding generation)
        self.embedding_dim: Optional[int] = None

    async def _create_schema(self):
        """Create database schema if it doesn't exist"""
        if not self.db_pool:
            return

        async with self.db_pool.acquire() as conn:
            # Create documents table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    file_id VARCHAR(255) UNIQUE NOT NULL,
                    filename VARCHAR(500) NOT NULL,
                    file_path VARCHAR(1000) NOT NULL,
                    file_size BIGINT,
                    mime_type VARCHAR(100),
                    status VARCHAR(50) NOT NULL DEFAULT 'pending',
                    error_message TEXT,
                    chunk_count INTEGER DEFAULT 0,
                    image_count INTEGER DEFAULT 0,
                    table_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                    indexed_at TIMESTAMP WITH TIME ZONE
                )
            """)

            # Create indexes
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_file_id ON documents(file_id)
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_created_at ON documents(created_at DESC)
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_filename ON documents(filename)
            """)

            # Create update trigger function
            await conn.execute("""
                CREATE OR REPLACE FUNCTION update_updated_at_column()
                RETURNS TRIGGER AS $$
                BEGIN
                    NEW.updated_at = NOW();
                    RETURN NEW;
                END;
                $$ language 'plpgsql'
            """)

            # Create trigger
            await conn.execute("""
                DROP TRIGGER IF EXISTS update_documents_updated_at ON documents
            """)
            await conn.execute("""
                CREATE TRIGGER update_documents_updated_at
                    BEFORE UPDATE ON documents
                    FOR EACH ROW
                    EXECUTE FUNCTION update_updated_at_column()
            """)

            # Create chunks table for hybrid search
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id VARCHAR(255) PRIMARY KEY,
                    doc_id VARCHAR(255) NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    metadata JSONB,
                    text_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                )
            """)

            # Create indexes for chunks table
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_text_vector ON chunks USING GIN(text_vector)
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_chunk_index ON chunks(doc_id, chunk_index)
            """)

            print(f"✅ Database schema initialized (documents + chunks tables)")

    async def initialize(self):
        """Initialize PostgreSQL connection pool and Qdrant collection"""
        try:
            # Initialize PostgreSQL connection pool
            if self.postgres_dsn:
                self.db_pool = await asyncpg.create_pool(
                    self.postgres_dsn,
                    min_size=2,
                    max_size=10,
                    command_timeout=60,
                )
                print(f"✅ Connected to PostgreSQL document store")

                # Create schema if it doesn't exist
                await self._create_schema()
            else:
                print(f"⚠️  No PostgreSQL DSN provided, metadata will not persist!")

            # Auto-detect embedding dimension if not set
            if self.embedding_dim is None:
                print(f"🔍 Auto-detecting embedding dimension for model: {self.embedding_model}")
                test_embedding = await self.get_embeddings(["test"])
                self.embedding_dim = len(test_embedding[0])
                print(f"✅ Detected embedding dimension: {self.embedding_dim}")

            # Check if Qdrant collection exists
            collections = await self.qdrant.get_collections()
            collection_names = [c.name for c in collections.collections]

            if self.collection_name not in collection_names:
                # Create collection with optimal settings
                await self.qdrant.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE,
                    ),
                    # Enable on-disk storage for large collections
                    optimizers_config=OptimizersConfigDiff(
                        memmap_threshold=20000,  # Use disk for >20k vectors
                    ),
                    # HNSW index parameters for optimal search
                    hnsw_config=HnswConfigDiff(
                        m=16,  # Number of edges per node (higher = better recall, more memory)
                        ef_construct=100,  # Construction time parameter
                    ),
                )
                print(f"✅ Created Qdrant collection: {self.collection_name}")
            else:
                print(f"✅ Qdrant collection exists: {self.collection_name}")

        except Exception as e:
            print(f"⚠️  Error initializing: {e}")
            raise

    async def close(self):
        """Close database connections"""
        if self.db_pool:
            await self.db_pool.close()
            print("✅ Closed PostgreSQL connection pool")

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API with automatic batching to respect token limits"""
        if not texts:
            return []

        # Conservative estimate: ~4 chars per token, with 8192 token limit
        # Use 6000 tokens as safe limit to account for encoding overhead and prevent vLLM crashes
        # vLLM also has --max-num-batched-tokens limit (typically 16384 for batch total)
        MAX_TOKENS_PER_BATCH = 6000
        MAX_CHARS_PER_BATCH = MAX_TOKENS_PER_BATCH * 4

        def _estimate_tokens(text: str) -> int:
            """Rough token estimate: 1 token ≈ 4 characters"""
            return len(text) // 4 + 1

        def _get_embeddings_sync(batch_texts: List[str]):
            response = self.client.embeddings.create(
                input=batch_texts,
                model=self.embedding_model,
            )
            return [item.embedding for item in response.data]

        # Batch texts to stay within token limits
        all_embeddings = []
        current_batch = []
        current_batch_chars = 0

        for text in texts:
            text_chars = len(text)

            # If a single text is too large, truncate it to fit the limit
            if text_chars > MAX_CHARS_PER_BATCH:
                print(f"⚠️  Warning: Truncating oversized text from {text_chars} to {MAX_CHARS_PER_BATCH} characters")
                text = text[:MAX_CHARS_PER_BATCH]
                text_chars = MAX_CHARS_PER_BATCH

            # If adding this text would exceed the limit, process current batch first
            if current_batch and (current_batch_chars + text_chars > MAX_CHARS_PER_BATCH):
                batch_embeddings = await asyncio.to_thread(_get_embeddings_sync, current_batch)
                all_embeddings.extend(batch_embeddings)
                current_batch = []
                current_batch_chars = 0

            current_batch.append(text)
            current_batch_chars += text_chars

        # Process remaining batch
        if current_batch:
            batch_embeddings = await asyncio.to_thread(_get_embeddings_sync, current_batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def _chunk_text(self, text: str, chunk_size: int = 1500, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks (legacy method)"""
        if not text.strip():
            return []

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]

            # Try to break at sentence boundary
            if end < text_len:
                last_period = chunk.rfind(". ")
                last_newline = chunk.rfind("\n")
                break_point = max(last_period, last_newline)
                if break_point > chunk_size // 2:  # Only break if we're past halfway
                    chunk = chunk[: break_point + 1]
                    end = start + len(chunk)

            if chunk.strip():
                chunks.append(chunk.strip())

            start = end - overlap if end < text_len else text_len

        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using multiple delimiters"""
        import re
        
        # Split on sentence endings, keeping the delimiter
        # Handles: period, exclamation, question mark followed by space or newline
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _split_by_sentences(self, text: str, max_size: int, overlap: int) -> List[str]:
        """Split text by sentences, respecting paragraph boundaries"""
        sentences = self._split_into_sentences(text)
        
        if not sentences:
            return []
        
        # Group sentences into chunks
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_len = len(sentence)
            
            # If adding this sentence exceeds max_size and we have content, save chunk
            if current_size + sentence_len > max_size and current_chunk:
                # Save current chunk
                chunks.append(" ".join(current_chunk))
                
                # Start new chunk with overlap (keep last few sentences)
                overlap_sentences = []
                overlap_size = 0
                for s in reversed(current_chunk):
                    if overlap_size + len(s) <= overlap:
                        overlap_sentences.insert(0, s)
                        overlap_size += len(s)
                    else:
                        break
                
                current_chunk = overlap_sentences
                current_size = overlap_size
            
            current_chunk.append(sentence)
            current_size += sentence_len
        
        # Add final chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks

    def _detect_steps(self, text: str) -> List[Dict[str, Any]]:
        """
        Detect procedural steps in text for precise step isolation

        Recognizes patterns like:
        - "1. Do this"
        - "Step 1:"
        - "First, ..."
        - "a) Do this"

        Returns:
            List of dicts with step_number, step_text, start_pos, end_pos
        """
        import re

        steps = []

        # Pattern 1: Numbered steps (1., 2., 3.)
        for match in re.finditer(r'^\s*(\d+)\.\s+(.+?)(?=^\s*\d+\.|$)', text, re.MULTILINE | re.DOTALL):
            step_num = int(match.group(1))
            step_text = match.group(2).strip()
            steps.append({
                "step_number": step_num,
                "text": step_text,
                "start": match.start(),
                "end": match.end(),
                "pattern": "numbered"
            })

        # Pattern 2: "Step N:" format
        if not steps:  # Only try if numbered pattern didn't match
            for match in re.finditer(r'Step\s+(\d+)[:\.]?\s+(.+?)(?=Step\s+\d+|$)', text, re.IGNORECASE | re.DOTALL):
                step_num = int(match.group(1))
                step_text = match.group(2).strip()
                steps.append({
                    "step_number": step_num,
                    "text": step_text,
                    "start": match.start(),
                    "end": match.end(),
                    "pattern": "step_keyword"
                })

        # Pattern 3: Ordered words (First, Second, Third...)
        if not steps:
            word_to_num = {
                'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
                'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10
            }
            for match in re.finditer(r'\b(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth)[,:\s]+(.+?)(?=\b(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth)\b|$)', text, re.IGNORECASE | re.DOTALL):
                word = match.group(1).lower()
                step_num = word_to_num.get(word)
                step_text = match.group(2).strip()
                if step_num:
                    steps.append({
                        "step_number": step_num,
                        "text": step_text,
                        "start": match.start(),
                        "end": match.end(),
                        "pattern": "ordinal_word"
                    })

        # Pattern 4: Lettered steps (a), b), c))
        if not steps:
            for match in re.finditer(r'^\s*([a-z])\)\s+(.+?)(?=^\s*[a-z]\)|$)', text, re.MULTILINE | re.DOTALL):
                letter = match.group(1)
                step_num = ord(letter) - ord('a') + 1  # a=1, b=2, etc.
                step_text = match.group(2).strip()
                steps.append({
                    "step_number": step_num,
                    "text": step_text,
                    "start": match.start(),
                    "end": match.end(),
                    "pattern": "lettered"
                })

        return steps

    def _chunk_text_structural(
        self,
        content_list: List[Dict[str, Any]],
        max_chunk_size: int = 1500,
        overlap: int = 150
    ) -> List[Dict[str, Any]]:
        """
        Chunk text while preserving document structure (pages, slides, sections, steps)
        Returns chunks with rich metadata for better context

        Args:
            content_list: Parsed content from document parser
            max_chunk_size: Maximum size of each chunk in characters
            overlap: Overlap size between chunks

        Returns:
            List of dicts with 'text' and 'metadata' keys
        """
        chunks = []

        for item in content_list:
            content_type = item.get("type", "text")
            text = item.get("text", "")

            if not text.strip():
                continue

            # Detect procedural steps (but NOT for tables - tables should stay intact)
            detected_steps = []
            if content_type != "table":
                detected_steps = self._detect_steps(text)

            # Extract structural metadata
            metadata = {
                "content_type": content_type,
            }

            # Add location metadata if available
            if item.get("page") is not None:
                metadata["page"] = item.get("page")
            if item.get("slide") is not None:
                metadata["slide"] = item.get("slide")
            if item.get("sheet") is not None:
                metadata["sheet"] = item.get("sheet")
            if item.get("table_index") is not None:
                metadata["table_index"] = item.get("table_index")
            if item.get("section_title") is not None:
                metadata["section_title"] = item.get("section_title")
            
            # For tables, try to keep them as single chunks if possible
            if content_type == "table":
                # Add section title to the beginning of the table text if available
                table_prefix = "[TABLE]\n"
                if metadata.get("section_title"):
                    table_prefix = f"[TABLE SECTION: {metadata['section_title']}]\n"

                if len(text) <= max_chunk_size * 1.5:  # Allow tables to be slightly larger
                    chunks.append({
                        "text": f"{table_prefix}{text}",
                        "metadata": metadata,
                    })
                    continue
                else:
                    # For very large tables, split but mark as table
                    text = f"{table_prefix}{text}"

            # If procedural steps detected, create one chunk per step
            if detected_steps:
                for step in detected_steps:
                    step_metadata = metadata.copy()
                    step_metadata["step_number"] = step["step_number"]
                    step_metadata["step_pattern"] = step["pattern"]
                    step_metadata["is_procedural_step"] = True

                    # Keep step as single chunk if possible
                    if len(step["text"]) <= max_chunk_size:
                        chunks.append({
                            "text": step["text"],
                            "metadata": step_metadata,
                        })
                    else:
                        # If step is too long, split it but keep step number
                        step_chunks = self._split_by_sentences(step["text"], max_chunk_size, overlap)
                        for sub_idx, sub_chunk in enumerate(step_chunks):
                            sub_metadata = step_metadata.copy()
                            sub_metadata["sub_chunk_index"] = sub_idx
                            sub_metadata["sub_chunk_count"] = len(step_chunks)
                            chunks.append({
                                "text": sub_chunk,
                                "metadata": sub_metadata,
                            })
            else:
                # No steps detected - use regular sentence-based chunking
                text_chunks = self._split_by_sentences(text, max_chunk_size, overlap)

                for chunk_idx, chunk_text in enumerate(text_chunks):
                    chunk_metadata = metadata.copy()
                    chunk_metadata["sub_chunk_index"] = chunk_idx
                    chunk_metadata["sub_chunk_count"] = len(text_chunks)

                    chunks.append({
                        "text": chunk_text,
                        "metadata": chunk_metadata,
                    })

        return chunks

    async def ingest_document(
        self,
        doc_id: str,
        content_list: List[Dict[str, Any]],
        filename: str,
        chunking_strategy: str = "structural",
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a document into the simple RAG system

        Args:
            doc_id: Unique document identifier
            content_list: Parsed content from RAG-Anything parser
            filename: Original filename
            chunking_strategy: "structural" (recommended) or "simple" (legacy)
            progress_callback: Optional callback for progress updates

        Returns:
            Dict with ingestion stats
        """
        # Count content types
        image_count = sum(1 for item in content_list if item.get("type") == "image")
        table_count = sum(1 for item in content_list if item.get("type") == "table")

        # Chunk the text using selected strategy
        if chunking_strategy == "structural":
            chunks = self._chunk_text_structural(content_list)
        else:
            # Legacy simple chunking (flattens structure)
            text_parts = []
            for item in content_list:
                content_type = item.get("type", "text")
                if content_type == "text":
                    text = item.get("text", "")
                    if text.strip():
                        text_parts.append(text)
                elif content_type == "table":
                    table_text = item.get("text", "")
                    if table_text.strip():
                        text_parts.append(f"[TABLE]\n{table_text}")

            full_text = "\n\n".join(text_parts)
            chunk_texts = self._chunk_text(full_text)
            chunks = [{"text": t, "metadata": {}} for t in chunk_texts]

        if not chunks:
            return {
                "doc_id": doc_id,
                "chunks": 0,
                "images": image_count,
                "tables": table_count,
                "status": "no_content",
            }

        # Process chunks in smaller batches through entire pipeline to prevent OOM
        # TRUE STREAMING: Chunks are popped from queue as processed - memory shrinks over time
        import uuid
        import gc
        from collections import deque

        CHUNK_BATCH_SIZE = 20  # Process 20 chunks at a time
        total_chunks = len(chunks)
        total_batches = (total_chunks + CHUNK_BATCH_SIZE - 1) // CHUNK_BATCH_SIZE

        # Convert to deque and delete original list - deque allows efficient popleft()
        chunks_queue = deque(chunks)
        del chunks  # Free the original list immediately
        gc.collect()

        print(f"  Processing {total_chunks} chunks in {total_batches} batches of {CHUNK_BATCH_SIZE}")

        # Pre-setup: Store document metadata and clear old chunks BEFORE processing
        if self.db_pool:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO documents (file_id, filename, file_path, chunk_count, image_count, table_count, status, indexed_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, NOW())
                    ON CONFLICT (file_id)
                    DO UPDATE SET
                        chunk_count = $4,
                        image_count = $5,
                        table_count = $6,
                        status = $7,
                        indexed_at = NOW()
                    """,
                    doc_id, filename, f"{doc_id}", total_chunks, image_count, table_count, "indexing"
                )
                # Delete existing chunks ONCE before we start inserting new ones
                await conn.execute("DELETE FROM chunks WHERE doc_id = $1", doc_id)

        batch_num = 0
        global_idx = 0
        while chunks_queue:
            batch_num += 1
            # Pop chunks from front of queue (memory released as we go)
            chunk_batch = []
            batch_start_idx = global_idx
            for _ in range(min(CHUNK_BATCH_SIZE, len(chunks_queue))):
                chunk_batch.append(chunks_queue.popleft())

            print(f"  Batch {batch_num}/{total_batches}: chunks {batch_start_idx+1}-{batch_start_idx+len(chunk_batch)} (queue: {len(chunks_queue)} remaining)")

            # Report progress via callback
            if progress_callback:
                progress_callback(
                    batch_num, total_batches, batch_start_idx, total_chunks,
                    f"Indexing batch {batch_num}/{total_batches}"
                )

            # Generate embeddings for this batch only (with retry on failure)
            batch_texts = [c["text"] for c in chunk_batch]

            max_retries = 3
            for attempt in range(max_retries):
                try:
                    batch_embeddings = await self.get_embeddings(batch_texts)
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        wait_time = (attempt + 1) * 2
                        print(f"  ⚠️ Embedding failed (attempt {attempt+1}/{max_retries}), retrying in {wait_time}s: {e}")
                        await asyncio.sleep(wait_time)
                        gc.collect()
                    else:
                        raise

            # Create points and PostgreSQL records for this batch ONLY
            points = []
            pg_records = []  # Only for THIS batch, not accumulated

            for i, (chunk, embedding) in enumerate(zip(chunk_batch, batch_embeddings)):
                chunk_idx = batch_start_idx + i
                chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_chunk_{chunk_idx}"))

                payload = {
                    "chunk_id": chunk_uuid,
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunk_index": chunk_idx,
                    "chunk_count": total_chunks,
                    "text": chunk["text"],
                }

                if chunk.get("metadata"):
                    for key, value in chunk["metadata"].items():
                        if value is not None:
                            payload[key] = value

                points.append(PointStruct(
                    id=chunk_uuid,
                    vector=embedding,
                    payload=payload,
                ))

                # PostgreSQL record for THIS batch only
                chunk_text = chunk["text"].replace('\x00', '')
                metadata = {k: v for k, v in payload.items() if k not in ["doc_id", "filename", "chunk_index", "chunk_count", "text"]}
                pg_records.append((
                    chunk_uuid, doc_id, chunk_idx, chunk_text,
                    json.dumps(metadata) if metadata else None
                ))

            # Upsert to Qdrant immediately
            await self.qdrant.upsert(
                collection_name=self.collection_name,
                points=points,
            )

            # Insert to PostgreSQL immediately (per batch, not accumulated!)
            if self.db_pool and pg_records:
                async with self.db_pool.acquire() as conn:
                    await conn.executemany(
                        """
                        INSERT INTO chunks (chunk_id, doc_id, chunk_index, chunk_text, metadata)
                        VALUES ($1, $2, $3, $4, $5)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            chunk_text = EXCLUDED.chunk_text,
                            metadata = EXCLUDED.metadata
                        """,
                        pg_records
                    )

            # Update global index for next batch
            global_idx += len(chunk_batch)

            # Clear ALL batch memory - nothing persists to next iteration
            del points
            del pg_records
            del batch_texts
            del batch_embeddings
            del chunk_batch
            gc.collect()

        # Update status to indexed after all batches complete
        if self.db_pool:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    "UPDATE documents SET status = 'indexed' WHERE file_id = $1",
                    doc_id
                )

        print(f"  ✅ All {total_chunks} chunks embedded and stored")

        return {
            "doc_id": doc_id,
            "chunks": total_chunks,
            "images": image_count,
            "tables": table_count,
            "status": "indexed",
            "chunking_strategy": chunking_strategy,
        }

    async def ingest_document_streaming(
        self,
        doc_id: str,
        content_generator,  # Generator that yields content items
        filename: str,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a document from a GENERATOR - true streaming, minimal memory.
        Each content item from the generator is treated as a chunk.

        This is ideal for Excel files where the parser yields pre-chunked content.
        Memory usage: O(batch_size) instead of O(total_chunks).

        Note: For streaming, total_batches is passed as 0 since we don't know
        the total ahead of time.
        """
        import uuid
        import gc

        # Balanced batch settings - faster than original but safe for vLLM
        BATCH_SIZE = 10
        BATCH_DELAY_SECONDS = 0.5  # Half-second delay for vLLM stability
        total_chunks = 0
        table_count = 0
        batch_num = 0

        # Pre-setup: Insert document record with "indexing" status
        if self.db_pool:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO documents (file_id, filename, file_path, chunk_count, image_count, table_count, status, indexed_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, NOW())
                    ON CONFLICT (file_id)
                    DO UPDATE SET status = $7, indexed_at = NOW()
                    """,
                    doc_id, filename, f"{doc_id}", 0, 0, 0, "indexing"
                )
                await conn.execute("DELETE FROM chunks WHERE doc_id = $1", doc_id)

        print(f"  🚀 Streaming ingest started for {filename}")
        print(f"     Batch size: {BATCH_SIZE} chunks, Delay: {BATCH_DELAY_SECONDS}s between batches")

        # Collect items into batches from generator
        current_batch = []

        for content_item in content_generator:
            # Each content item becomes a chunk
            chunk_text = content_item.get("text", "")
            if not chunk_text.strip():
                continue

            if content_item.get("type") == "table":
                table_count += 1

            current_batch.append({
                "text": chunk_text,
                "metadata": {k: v for k, v in content_item.items() if k != "text"}
            })

            # When batch is full, process it
            if len(current_batch) >= BATCH_SIZE:
                batch_num += 1
                await self._process_streaming_batch(
                    doc_id, filename, current_batch, total_chunks, batch_num
                )
                total_chunks += len(current_batch)
                current_batch = []  # Clear batch

                # Report progress (total_batches=0 for streaming since we don't know total)
                if progress_callback:
                    progress_callback(
                        batch_num, 0, total_chunks, 0,
                        f"Indexing batch {batch_num} ({total_chunks} chunks processed)"
                    )

                gc.collect()
                # CRITICAL: Let vLLM recover to prevent OOM
                await asyncio.sleep(BATCH_DELAY_SECONDS)

        # Process remaining items
        if current_batch:
            batch_num += 1
            await self._process_streaming_batch(
                doc_id, filename, current_batch, total_chunks, batch_num
            )
            total_chunks += len(current_batch)

            # Report final batch progress
            if progress_callback:
                progress_callback(
                    batch_num, 0, total_chunks, 0,
                    f"Indexing batch {batch_num} ({total_chunks} chunks processed)"
                )

            gc.collect()

        # Update document status to indexed
        if self.db_pool:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE documents SET chunk_count = $2, table_count = $3, status = 'indexed'
                    WHERE file_id = $1
                    """,
                    doc_id, total_chunks, table_count
                )

        print(f"  ✅ Streaming complete: {total_chunks} chunks in {batch_num} batches")

        return {
            "doc_id": doc_id,
            "chunks": total_chunks,
            "images": 0,
            "tables": table_count,
            "status": "indexed",
            "chunking_strategy": "streaming",
        }

    async def _process_streaming_batch(
        self,
        doc_id: str,
        filename: str,
        batch: List[Dict[str, Any]],
        start_idx: int,
        batch_num: int,
    ):
        """Process a single batch: embed, upsert to Qdrant, insert to PostgreSQL"""
        import uuid

        print(f"    Batch {batch_num}: processing {len(batch)} chunks (starting at {start_idx})")

        # Get embeddings
        batch_texts = [c["text"] for c in batch]

        max_retries = 3
        for attempt in range(max_retries):
            try:
                embeddings = await self.get_embeddings(batch_texts)
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"    ⚠️ Embedding failed, retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    raise

        # Create Qdrant points and PostgreSQL records
        points = []
        pg_records = []

        for i, (chunk, embedding) in enumerate(zip(batch, embeddings)):
            chunk_idx = start_idx + i
            chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_chunk_{chunk_idx}"))

            payload = {
                "chunk_id": chunk_uuid,
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": chunk_idx,
                "text": chunk["text"],
            }

            if chunk.get("metadata"):
                for key, value in chunk["metadata"].items():
                    if value is not None:
                        payload[key] = value

            points.append(PointStruct(
                id=chunk_uuid,
                vector=embedding,
                payload=payload,
            ))

            pg_records.append((
                chunk_uuid, doc_id, chunk_idx,
                chunk["text"].replace('\x00', ''),
                json.dumps(chunk.get("metadata", {})) if chunk.get("metadata") else None
            ))

        # Upsert to Qdrant
        await self.qdrant.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        # Insert to PostgreSQL
        if self.db_pool and pg_records:
            async with self.db_pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, chunk_index, chunk_text, metadata)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        chunk_text = EXCLUDED.chunk_text,
                        metadata = EXCLUDED.metadata
                    """,
                    pg_records
                )

    def _rerank_results(
        self,
        query_text: str,
        results: List[Any],
        top_k: int
    ) -> List[Any]:
        """
        Rerank search results for better relevance

        Uses multiple signals:
        - Vector similarity score (from initial search)
        - Query-chunk text overlap
        - Chunk quality (length, completeness)
        - Position bias (prefer earlier chunks slightly)

        Args:
            query_text: The search query
            results: Initial search results from Qdrant
            top_k: Number of results to return after reranking

        Returns:
            Reranked results list
        """
        query_lower = query_text.lower()
        query_words = set(query_lower.split())

        scored_results = []

        for result in results:
            if hasattr(result, 'payload'):
                payload = result.payload
            elif isinstance(result, dict):
                payload = result
            else:
                continue

            text = payload.get("text", "").lower()
            text_words = set(text.split())

            # 1. Vector similarity blended with fused RRF signals
            base_similarity = self._extract_result_score(result)
            fused_similarity = max(
                self._get_result_value(result, "multi_query_score"),
                self._get_result_value(result, "hybrid_score")
            )
            vector_score = (base_similarity * 0.7) + (fused_similarity * 0.3)

            # 2. Keyword overlap score (how many query words appear in chunk)
            if query_words:
                keyword_overlap = len(query_words & text_words) / len(query_words)
            else:
                keyword_overlap = 0.0

            # 3. Chunk quality score
            chunk_length = len(payload.get("text", ""))
            # Prefer chunks between 500-2000 chars (not too short, not too long)
            if chunk_length < 500:
                length_score = chunk_length / 500
            elif chunk_length > 2000:
                length_score = 2000 / chunk_length
            else:
                length_score = 1.0

            # 4. Content type bonus (tables often contain key data)
            content_type = payload.get("content_type", "text")
            type_bonus = 1.1 if content_type == "table" else 1.0

            # Combined score (weighted)
            final_score = (
                vector_score * 0.6 +          # Vector similarity is most important
                keyword_overlap * 0.3 +        # Keyword matches are valuable
                length_score * 0.1            # Chunk quality matters less
            ) * type_bonus

            scored_results.append((final_score, result))

        # Sort by final score and return top K
        scored_results.sort(key=lambda x: x[0], reverse=True)
        return [result for _, result in scored_results[:top_k]]

    async def _keyword_search(
        self,
        query_text: str,
        doc_ids: Optional[List[str]] = None,
        limit: int = 30
    ) -> List[Dict[str, Any]]:
        """
        Perform keyword search using PostgreSQL + BM25 ranking

        Uses PostgreSQL full-text search for fast candidate retrieval,
        then applies BM25 scoring for better ranking.

        Args:
            query_text: The search query
            doc_ids: Optional list of document IDs to filter by
            limit: Maximum number of results

        Returns:
            List of matching chunks with BM25 scores
        """
        if not self.db_pool:
            return []

        try:
            # Fetch more candidates than needed (BM25 will rerank)
            candidate_limit = limit * 3

            async with self.db_pool.acquire() as conn:
                # Build query with optional doc_id filter
                if doc_ids:
                    placeholders = ",".join(f"${i+2}" for i in range(len(doc_ids)))
                    query = f"""
                        SELECT
                            chunk_id,
                            doc_id,
                            chunk_text,
                            chunk_index,
                            metadata
                        FROM chunks
                        WHERE text_vector @@ plainto_tsquery('english', $1)
                            AND doc_id IN ({placeholders})
                        LIMIT {candidate_limit}
                    """
                    params = [query_text] + doc_ids
                else:
                    query = """
                        SELECT
                            chunk_id,
                            doc_id,
                            chunk_text,
                            chunk_index,
                            metadata
                        FROM chunks
                        WHERE text_vector @@ plainto_tsquery('english', $1)
                        LIMIT $2
                    """
                    params = [query_text, candidate_limit]

                rows = await conn.fetch(query, *params)

                if not rows:
                    return []

                # Apply BM25 scoring
                from rank_bm25 import BM25Okapi

                # Prepare corpus for BM25
                corpus = [row["chunk_text"] for row in rows]
                tokenized_corpus = [doc.lower().split() for doc in corpus]

                # Create BM25 instance
                bm25 = BM25Okapi(tokenized_corpus)

                # Score query
                tokenized_query = query_text.lower().split()
                scores = bm25.get_scores(tokenized_query)

                # Combine rows with BM25 scores
                results_with_scores = []
                for i, row in enumerate(rows):
                    results_with_scores.append({
                        "chunk_id": row["chunk_id"],
                        "doc_id": row["doc_id"],
                        "text": row["chunk_text"],
                        "chunk_index": row["chunk_index"],
                        "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                        "score": float(scores[i]),
                        "source": "keyword"
                    })

                # Sort by BM25 score and return top K
                results_with_scores.sort(key=lambda x: x["score"], reverse=True)
                return results_with_scores[:limit]

        except Exception as e:
            print(f"Keyword search with BM25 failed: {e}")
            return []

    def _extract_result_score(self, result: Any) -> float:
        """Get the primary similarity score from a result object or dict."""
        if hasattr(result, "score") and getattr(result, "score") is not None:
            try:
                return float(result.score)
            except (TypeError, ValueError):
                return 0.0
        if isinstance(result, dict):
            score = result.get("score")
            if score is not None:
                try:
                    return float(score)
                except (TypeError, ValueError):
                    return 0.0
        return 0.0

    def _get_result_value(self, result: Any, key: str, default: float = 0.0) -> float:
        """Safely fetch an attribute, payload value, or dict value as float."""
        # Check direct attribute first
        if hasattr(result, key):
            value = getattr(result, key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return default

        # Check payload if result has one (for ScoredPoint objects)
        if hasattr(result, 'payload') and isinstance(result.payload, dict):
            value = result.payload.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return default

        # Check if result itself is a dict
        if isinstance(result, dict):
            value = result.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return default

        return default

    def _compute_rrf_score(self, rank: int, list_size: int) -> float:
        """
        Compute an adaptive Reciprocal Rank Fusion contribution.

        Uses a smaller k for shorter lists to maintain score separation,
        while falling back to the standard k=60 for large candidate sets.
        """
        if list_size <= 0:
            list_size = 1

        adaptive_k = list_size // 2
        if adaptive_k < 5:
            adaptive_k = 5
        adaptive_k = min(adaptive_k, 60)

        return 1.0 / (adaptive_k + rank + 1)

    def _merge_hybrid_results(
        self,
        vector_results: List[Any],
        keyword_results: List[Dict[str, Any]],
        top_k: int,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3
    ) -> List[Any]:
        """
        Merge vector and keyword search results using weighted scoring

        Uses Reciprocal Rank Fusion (RRF) to combine rankings fairly

        Args:
            vector_results: Results from vector search
            keyword_results: Results from keyword search
            top_k: Number of final results to return
            vector_weight: Weight for vector search results
            keyword_weight: Weight for keyword search results

        Returns:
            Merged and ranked results
        """
        # Build a map of chunk_id -> combined score
        scores = {}
        result_map = {}
        result_selection_scores = {}

        vector_list_size = len(vector_results)

        # Process vector results
        for rank, result in enumerate(vector_results):
            chunk_id = result.payload.get("chunk_id", f"{result.payload.get('doc_id')}_{result.payload.get('chunk_index')}")
            rrf_score = self._compute_rrf_score(rank, vector_list_size)
            scores[chunk_id] = scores.get(chunk_id, 0) + (rrf_score * vector_weight)

            base_score = self._extract_result_score(result)
            if chunk_id not in result_map or base_score > result_selection_scores.get(chunk_id, float("-inf")):
                result_map[chunk_id] = result
                result_selection_scores[chunk_id] = base_score

        # Process keyword results
        keyword_list_size = len(keyword_results)
        for rank, result in enumerate(keyword_results):
            chunk_id = result.get("chunk_id", f"{result.get('doc_id')}_{result.get('chunk_index')}")
            rrf_score = self._compute_rrf_score(rank, keyword_list_size)
            scores[chunk_id] = scores.get(chunk_id, 0) + (rrf_score * keyword_weight)

            # If we don't have this result from vector search, we need to fetch it from Qdrant
            base_score = self._extract_result_score(result)
            if chunk_id not in result_map or base_score > result_selection_scores.get(chunk_id, float("-inf")):
                result_map[chunk_id] = result
                result_selection_scores[chunk_id] = base_score

        # Sort by combined score
        sorted_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        max_score = sorted_chunks[0][1] if sorted_chunks else 0.0

        # Return top K results
        final_results = []
        for chunk_id, score in sorted_chunks[:top_k]:
            if chunk_id in result_map:
                result = result_map[chunk_id]
                # Attach the hybrid score to the payload (can't modify ScoredPoint directly)
                if hasattr(result, 'payload'):
                    normalized_score = (score / max_score) if max_score else 0.0
                    result.payload['hybrid_score'] = normalized_score
                    result.payload['hybrid_score_raw'] = score
                final_results.append(result)

        return final_results

    def _merge_multi_query_results(
        self,
        results_list: List[List[Any]],
        top_k: int
    ) -> List[Any]:
        """
        Merge results from multiple query variations using Reciprocal Rank Fusion (RRF)

        Args:
            results_list: List of result lists, one per query variation
            top_k: Number of final results to return

        Returns:
            Merged and ranked results
        """
        # Build a map of chunk_id -> combined RRF score
        scores = {}
        result_map = {}
        result_selection_scores = {}

        # Process each result list
        for results in results_list:
            list_size = len(results)
            for rank, result in enumerate(results):
                # Extract chunk identifier
                if hasattr(result, 'payload'):
                    chunk_id = result.payload.get("chunk_id", f"{result.payload.get('doc_id')}_{result.payload.get('chunk_index')}")
                else:
                    # Handle keyword search results
                    chunk_id = result.get("chunk_id", f"{result.get('doc_id')}_{result.get('chunk_index')}")

                rrf_score = self._compute_rrf_score(rank, list_size)
                scores[chunk_id] = scores.get(chunk_id, 0) + rrf_score

                base_score = self._extract_result_score(result)
                if chunk_id not in result_map or base_score > result_selection_scores.get(chunk_id, float("-inf")):
                    result_map[chunk_id] = result
                    result_selection_scores[chunk_id] = base_score

        # Sort by combined score
        sorted_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        max_score = sorted_chunks[0][1] if sorted_chunks else 0.0

        # Return top K results
        final_results = []
        for chunk_id, score in sorted_chunks[:top_k]:
            if chunk_id in result_map:
                result = result_map[chunk_id]
                # Attach the multi-query score to the payload (can't modify ScoredPoint directly)
                if hasattr(result, 'payload'):
                    normalized_score = (score / max_score) if max_score else 0.0
                    result.payload['multi_query_score'] = normalized_score
                    result.payload['multi_query_score_raw'] = score
                final_results.append(result)

        return final_results

    async def _fetch_parent_context(
        self,
        search_results: List[Any],
        context_window: int = 1
    ) -> List[Any]:
        """
        Fetch neighboring chunks (parent context) for each search result

        Smart context: Only fetches neighbors from the same logical section
        (same table, same page, etc.) to avoid mixing unrelated content.

        Args:
            search_results: Original search results
            context_window: Number of chunks before/after to fetch (default: 1)

        Returns:
            Enhanced results with neighboring chunks included
        """
        # Collect chunks to fetch with their context metadata
        chunks_to_fetch = {}  # (doc_id, chunk_index) -> context_metadata
        doc_chunk_map = {}  # doc_id -> set of chunk_indices

        for result in search_results:
            payload = result.payload
            doc_id = payload.get("doc_id")
            chunk_index = payload.get("chunk_index", 0)
            chunk_count = payload.get("chunk_count", 1)

            if not doc_id:
                continue

            # Track which chunks we already have
            if doc_id not in doc_chunk_map:
                doc_chunk_map[doc_id] = set()
            doc_chunk_map[doc_id].add(chunk_index)

            # Extract context metadata (table, page, slide, etc.)
            context_metadata = {
                "table_index": payload.get("table_index"),
                "page": payload.get("page"),
                "slide": payload.get("slide"),
                "content_type": payload.get("content_type"),
            }

            # Determine neighbors to fetch
            for offset in range(-context_window, context_window + 1):
                if offset == 0:  # Skip the current chunk
                    continue
                neighbor_index = chunk_index + offset
                if 0 <= neighbor_index < chunk_count:
                    chunks_to_fetch[(doc_id, neighbor_index)] = context_metadata

        # Fetch neighboring chunks from Qdrant
        neighbor_results = []
        for (doc_id, chunk_index), expected_metadata in chunks_to_fetch.items():
            # Skip if we already have this chunk
            if doc_id in doc_chunk_map and chunk_index in doc_chunk_map[doc_id]:
                continue

            try:
                # Query for specific doc_id + chunk_index
                results = await self.qdrant.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                            FieldCondition(key="chunk_index", match=MatchValue(value=chunk_index)),
                        ]
                    ),
                    limit=1,
                    with_payload=True,
                )

                if results[0]:  # results is tuple (points, next_page_offset)
                    for point in results[0]:
                        neighbor_payload = point.payload
                        if neighbor_payload is None:
                            continue

                        # Smart context: Only include if metadata matches
                        # This prevents mixing content from different tables/sections
                        should_include = True

                        # Check table_index match (most important for tables)
                        if expected_metadata.get("table_index") is not None:
                            if neighbor_payload.get("table_index") != expected_metadata.get("table_index"):
                                should_include = False

                        # Check page match (for non-table content)
                        elif expected_metadata.get("page") is not None:
                            if neighbor_payload.get("page") != expected_metadata.get("page"):
                                should_include = False

                        # Check content type match
                        if expected_metadata.get("content_type") != neighbor_payload.get("content_type"):
                            should_include = False

                        if should_include:
                            neighbor_results.append(point)

            except Exception as e:
                print(f"Error fetching neighbor chunk {doc_id}:{chunk_index}: {e}")
                continue

        # Combine original results with neighbors
        # Sort by doc_id and chunk_index to maintain document order
        all_results = search_results + neighbor_results

        # Sort to group by document and order by chunk index
        def sort_key(result):
            payload = result.payload
            return (
                payload.get("doc_id", ""),
                payload.get("chunk_index", 0)
            )

        all_results_sorted = sorted(all_results, key=sort_key)

        return all_results_sorted

    def _parse_step_query(self, query_text: str) -> Optional[int]:
        """
        Detect if query asks for a specific step number

        Recognizes patterns like:
        - "What is step 3?"
        - "Show me the third step"
        - "Step 5 details"
        - "3rd step"

        Returns:
            Step number if detected, None otherwise
        """
        import re

        # Pattern 1: "step 3", "step three"
        match = re.search(r'\bstep\s+(\d+)\b', query_text, re.IGNORECASE)
        if match:
            return int(match.group(1))

        # Pattern 2: "3rd", "5th" (ordinal numbers)
        match = re.search(r'\b(\d+)(?:st|nd|rd|th)\s+step\b', query_text, re.IGNORECASE)
        if match:
            return int(match.group(1))

        # Pattern 3: "third step", "fifth step" (words)
        word_to_num = {
            'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
            'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10
        }
        for word, num in word_to_num.items():
            if re.search(rf'\b{word}\s+step\b', query_text, re.IGNORECASE):
                return num

        return None

    def _classify_query(self, query_text: str) -> str:
        """
        Classify query type to optimize search strategy

        Query types:
        - "factual": Definition or explanation queries ("What is X?", "Define Y")
        - "procedural": How-to or step-by-step queries ("How to X?", "Steps for Y")
        - "troubleshooting": Problem-solving queries ("Why does X fail?", "X not working")
        - "comparison": Comparing entities ("Compare X vs Y", "Difference between A and B")
        - "general": Default fallback

        Args:
            query_text: The user's query

        Returns:
            Query type classification
        """
        query_lower = query_text.lower().strip()

        # Factual queries (definitions, explanations, counts)
        factual_patterns = [
            "what is", "what are", "what does", "define", "definition of",
            "meaning of", "explain", "tell me about", "how many", "how much",
            "list all", "show all"
        ]
        if any(pattern in query_lower for pattern in factual_patterns):
            return "factual"

        # Procedural queries (how-to, instructions)
        procedural_patterns = [
            "how to", "how do i", "how can i", "steps to", "procedure for",
            "instructions for", "guide to", "tutorial"
        ]
        if any(pattern in query_lower for pattern in procedural_patterns):
            return "procedural"

        # Troubleshooting queries (problems, errors)
        troubleshooting_patterns = [
            "why does", "why is", "why won't", "not working", "doesn't work",
            "error", "issue", "problem", "troubleshoot", "diagnose", "fix"
        ]
        if any(pattern in query_lower for pattern in troubleshooting_patterns):
            return "troubleshooting"

        # Comparison queries
        comparison_patterns = [
            "compare", "comparison", "difference between", "vs", "versus",
            "better than", "or", "which one"
        ]
        if any(pattern in query_lower for pattern in comparison_patterns):
            return "comparison"

        # Default
        return "general"

    def _generate_query_variations(self, query_text: str) -> List[str]:
        """
        Generate query variations to improve recall

        Uses simple heuristics to create variations:
        - Original query
        - Question → Statement form
        - Add common synonyms

        Returns:
            List of query variations (including original)
        """
        variations = [query_text]

        query_lower = query_text.lower().strip()

        # Variation 1: Remove question words for declarative form
        question_words = ["how to", "how do i", "what is", "what are", "where is", "when to", "why does"]
        for qword in question_words:
            if query_lower.startswith(qword):
                # "How to change oil?" → "change oil"
                declarative = query_lower.replace(qword, "").strip("? ")
                if declarative and declarative != query_lower:
                    variations.append(declarative)

                # "How to change oil?" → "procedure to change oil"
                if qword in ["how to", "how do i"]:
                    variations.append(f"procedure {declarative}")
                break

        # Variation 2: Question → Instructions/Steps form
        if any(word in query_lower for word in ["how to", "how do", "how can"]):
            # "How to diagnose engine?" → "engine diagnosis instructions"
            for pattern in ["how to ", "how do i ", "how can i "]:
                if pattern in query_lower:
                    base = query_lower.replace(pattern, "").strip("? ")
                    variations.append(f"{base} instructions")
                    variations.append(f"{base} steps")
                    break

        # Variation 3: Add technical context
        if "?" in query_text and len(query_lower.split()) <= 4:
            # Short questions get expanded
            # "EBITDA?" → "EBITDA definition"
            without_question = query_lower.replace("?", "").strip()
            if " is " not in without_question and " are " not in without_question:
                variations.append(f"{without_question} definition")

        # Deduplicate while preserving order
        seen = set()
        unique_variations = []
        for v in variations:
            v_clean = v.strip()
            if v_clean and v_clean not in seen:
                seen.add(v_clean)
                unique_variations.append(v_clean)

        # Limit to 3 variations max
        return unique_variations[:3]

    async def query(
        self,
        query_text: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = 12,
        use_hybrid: bool = True,
        use_reranking: bool = True,
        use_multi_query: bool = False,
        use_parent_context: bool = False,
    ) -> Dict[str, Any]:
        """
        Query documents using multi-query, hybrid search, reranking, and parent context

        Args:
            query_text: The search query
            doc_ids: Optional list of document IDs to filter by
            top_k: Number of results to return (default 8 for precision)
            use_hybrid: Whether to use hybrid search (vector + keyword)
            use_reranking: Whether to apply reranking to results
            use_multi_query: Whether to generate query variations for better recall
            use_parent_context: Whether to fetch neighboring chunks for broader context

        Returns:
            Dict with results and context (enhanced with structural metadata)
        """
        # Classify query to optimize search strategy
        query_type = self._classify_query(query_text)
        print(f"Query classified as: {query_type}")

        # Adjust search parameters based on query type
        if query_type == "factual":
            # Factual queries benefit more from keyword matching
            keyword_weight = 0.5
            vector_weight = 0.5
        elif query_type == "procedural":
            # Procedural queries benefit from vector search + step awareness
            keyword_weight = 0.2
            vector_weight = 0.8
        elif query_type == "troubleshooting":
            # Troubleshooting needs both semantic and keyword matching
            keyword_weight = 0.4
            vector_weight = 0.6
        else:
            # Default balanced weighting
            keyword_weight = 0.3
            vector_weight = 0.7

        # Check if query asks for specific step
        requested_step = self._parse_step_query(query_text)

        # Build filter if doc_ids provided
        query_filter = None
        if doc_ids:
            query_filter = Filter(
                should=[
                    FieldCondition(
                        key="doc_id",
                        match=MatchValue(value=doc_id),
                    )
                    for doc_id in doc_ids
                ]
            )

        # If specific step requested, add step number filter
        if requested_step is not None:
            step_filter = FieldCondition(
                key="step_number",
                match=MatchValue(value=requested_step),
            )

            if query_filter:
                # Add to existing filter - create new Filter with combined conditions
                existing_must = query_filter.must if query_filter.must else []
                if isinstance(existing_must, list):
                    query_filter = Filter(must=existing_must + [step_filter])
                else:
                    query_filter = Filter(must=[step_filter])
            else:
                # Create new filter
                query_filter = Filter(must=[step_filter])

        # Determine candidate limit (retrieve more candidates for reranking/hybrid/multi-query)
        candidate_limit = top_k * 3 if (use_reranking or use_hybrid or use_multi_query) else top_k

        # Multi-query: Generate variations and search with each
        query_variations = [query_text]
        if use_multi_query:
            query_variations = self._generate_query_variations(query_text)
            print(f"Multi-query enabled. Variations: {query_variations}")

        all_results = []

        for query_var in query_variations:
            # Generate query embedding
            query_embedding = (await self.get_embeddings([query_var]))[0]

            # Step 1: Vector search
            vector_response = await self.qdrant.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=candidate_limit,
                with_payload=True,
            )

            # Extract points from QueryResponse
            vector_results = vector_response.points

            # Step 2: Hybrid search (if enabled and PostgreSQL available)
            if use_hybrid and self.db_pool:
                keyword_results = await self._keyword_search(query_var, doc_ids, limit=candidate_limit)

                if keyword_results:
                    # Merge vector + keyword results (weights adjusted by query type)
                    merged_results = self._merge_hybrid_results(
                        vector_results,
                        keyword_results,
                        top_k=candidate_limit,
                        vector_weight=vector_weight,
                        keyword_weight=keyword_weight
                    )
                else:
                    merged_results = vector_results
            else:
                merged_results = vector_results

            all_results.append(merged_results)

        # Merge results from all query variations using RRF
        if len(all_results) > 1:
            search_results = self._merge_multi_query_results(all_results, top_k=candidate_limit)
        else:
            search_results = all_results[0]

        # Step 3: Reranking (if enabled)
        if use_reranking and len(search_results) > top_k:
            search_results = self._rerank_results(query_text, search_results, top_k)
        else:
            # Limit to top_k if not reranking
            search_results = search_results[:top_k]

        # Step 4: Parent document retrieval (if enabled)
        # Now uses smart context matching to avoid mixing unrelated content
        if use_parent_context:
            search_results = await self._fetch_parent_context(search_results, context_window=1)
            print(f"Smart parent context enabled. Expanded to {len(search_results)} chunks (same-section neighbors only)")

        # Format results with enhanced structural metadata
        documents = []
        metadatas = []
        similarities = []

        for result in search_results:
            payload = result.payload
            if payload:
                documents.append(payload.get("text", ""))
                
                # Extract all metadata including structural information
                metadata = {
                    "doc_id": payload.get("doc_id", ""),
                    "filename": payload.get("filename", ""),
                    "chunk_index": payload.get("chunk_index", 0),
                }
                
                # Add structural metadata if available
                if payload.get("page") is not None:
                    metadata["page"] = payload.get("page")
                if payload.get("slide") is not None:
                    metadata["slide"] = payload.get("slide")
                if payload.get("sheet") is not None:
                    metadata["sheet"] = payload.get("sheet")
                if payload.get("content_type"):
                    metadata["content_type"] = payload.get("content_type")
                if payload.get("table_index") is not None:
                    metadata["table_index"] = payload.get("table_index")
                
                metadatas.append(metadata)
                # Neighbor chunks from scroll() don't have score, use 0.0
                score = getattr(result, 'score', 0.0)
                similarities.append(score)

        # Build context string with rich structural information
        context_parts = []
        for doc, meta in zip(documents, metadatas):
            filename = meta.get("filename", "unknown")
            
            # Build location information from metadata
            location_info = []
            if meta.get("page") is not None:
                location_info.append(f"Page {meta['page']}")
            if meta.get("slide") is not None:
                location_info.append(f"Slide {meta['slide']}")
            if meta.get("sheet") is not None:
                location_info.append(f"Sheet: {meta['sheet']}")
            
            location_str = ", ".join(location_info) if location_info else "Location unknown"
            
            # Add content type if it's not regular text
            content_type = meta.get("content_type", "text")
            type_indicator = f" [{content_type.upper()}]" if content_type != "text" else ""
            
            # Format context header
            context_header = f"[Source: {filename} - {location_str}{type_indicator}]"
            context_parts.append(f"{context_header}\n{doc}\n")

        context = "\n---\n".join(context_parts)

        return {
            "context": context,
            "results": [
                {
                    "text": doc,
                    "metadata": meta,
                    "similarity": sim,
                }
                for doc, meta, sim in zip(documents, metadatas, similarities)
            ],
            "doc_ids": list(set(meta.get("doc_id") for meta in metadatas)),
        }

    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document and all its chunks"""
        try:
            # Delete all points with this doc_id from Qdrant
            await self.qdrant.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="doc_id",
                            match=MatchValue(value=doc_id),
                        )
                    ]
                ),
            )

            # Delete from PostgreSQL (documents and chunks)
            if self.db_pool:
                async with self.db_pool.acquire() as conn:
                    # Delete chunks first (foreign key dependency)
                    await conn.execute(
                        "DELETE FROM chunks WHERE doc_id = $1",
                        doc_id
                    )
                    # Then delete document
                    await conn.execute(
                        "DELETE FROM documents WHERE file_id = $1",
                        doc_id
                    )

            return True
        except Exception as e:
            print(f"Error deleting document {doc_id}: {e}")
            return False

    async def get_document_status(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get document metadata and status"""
        if not self.db_pool:
            return None

        async with self.db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT file_id, filename, file_path, file_size, mime_type, status,
                       chunk_count, image_count, table_count, created_at, indexed_at
                FROM documents
                WHERE file_id = $1
                """,
                doc_id
            )

            if row:
                return dict(row)
            return None

    async def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents"""
        if not self.db_pool:
            return []

        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT file_id, filename, file_path, file_size, mime_type, status,
                       chunk_count, image_count, table_count, created_at, indexed_at
                FROM documents
                ORDER BY created_at DESC
                """
            )

            return [dict(row) for row in rows]
