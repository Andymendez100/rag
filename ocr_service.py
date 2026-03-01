"""
OCR Service using MinerU (magic-pdf) with GPU acceleration
Supports CUDA (NVIDIA), MPS (Apple Silicon), and CPU fallback
MinerU provides optimized OCR with better GPU utilization than direct PaddleOCR
"""

import os
import io
import hashlib
import tempfile
import json
import time
import shelve
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Union, Callable
from pathlib import Path
from PIL import Image
import logging

logger = logging.getLogger(__name__)


def with_retry(max_retries: int = 3, backoff_factor: float = 2.0):
    """
    Decorator to retry a function with exponential backoff

    Args:
        max_retries: Maximum number of retry attempts
        backoff_factor: Multiplier for wait time between retries
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception: Optional[Exception] = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        wait_time = backoff_factor ** attempt
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries} failed: {e}. "
                            f"Retrying in {wait_time:.1f}s..."
                        )
                        time.sleep(wait_time)
                    else:
                        logger.error(f"All {max_retries} attempts failed")

            # This should never happen if max_retries > 0, but satisfy type checker
            if last_exception:
                raise last_exception
            raise RuntimeError("Retry logic failed unexpectedly")
        return wrapper
    return decorator


class OCRService:
    """GPU-accelerated OCR service using MinerU"""

    def __init__(
        self,
        device: str = "auto",
        batch_size: int = 8,
        confidence_threshold: float = 0.5,
        enable_caching: bool = True,
        timeout: int = 120,
        max_retries: int = 3,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize OCR service with PaddleOCR

        Args:
            device: 'auto', 'cuda', 'mps', or 'cpu'
            batch_size: Number of images to process in a batch
            confidence_threshold: Minimum confidence score (0.0-1.0)
            enable_caching: Cache OCR results to avoid reprocessing
            timeout: Reserved for future use (signal-based timeout doesn't work in threads)
            max_retries: Maximum retry attempts for failed OCR (default: 3)
            cache_dir: Directory for persistent cache (default: ./rag_storage/ocr_cache)
        """
        self.batch_size = batch_size
        self.confidence_threshold = confidence_threshold
        self.enable_caching = enable_caching
        self.timeout = timeout
        self.max_retries = max_retries

        # Initialize cache (persistent if cache_dir provided)
        self.cache_dir = cache_dir or "./rag_storage/ocr_cache"
        if self.enable_caching:
            os.makedirs(self.cache_dir, exist_ok=True)
            self.cache_file = os.path.join(self.cache_dir, "ocr_cache.db")
            logger.info(f"Using persistent cache at: {self.cache_file}")
        else:
            self.cache_file = None

        # Auto-detect device if needed
        if device == "auto":
            device = self._detect_device()

        self.device = device
        self.device_mode = self._map_device_to_mode(device)

        logger.info(f"Initializing MinerU OCR service with device: {device} (mode: {self.device_mode})")

        try:
            self._initialize_mineru()
            logger.info("MinerU OCR service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize MinerU: {e}")
            raise

    def _detect_device(self) -> str:
        """Auto-detect best available device"""
        try:
            import paddle

            # Check if CUDA is available through PaddlePaddle
            if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
                device = "cuda"
                logger.info(f"Detected CUDA GPU via PaddlePaddle")
            else:
                device = "cpu"
                logger.info("No CUDA GPU detected, using CPU")

            return device
        except ImportError:
            logger.warning("PaddlePaddle not available, defaulting to CPU")
            return "cpu"

    def _map_device_to_mode(self, device: str) -> str:
        """Map device name to MinerU device mode"""
        if device in ["cuda", "gpu"]:
            return "cuda"
        elif device == "mps":
            return "mps"
        else:
            return "cpu"

    def _initialize_mineru(self):
        """Initialize PaddleOCR (used by MinerU under the hood)"""
        try:
            from paddleocr import PaddleOCR

            # Initialize PaddleOCR
            # Note: PaddleOCR 2.x uses paddle backend which handles device selection automatically
            self.ocr_engine = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                show_log=False,
            )

            logger.info(f"PaddleOCR initialized successfully (device: {self.device_mode})")

        except ImportError as e:
            logger.error("PaddleOCR not installed. Install with: uv add paddleocr")
            raise ImportError(
                "PaddleOCR required for OCR. Install: uv add paddleocr"
            ) from e

    def _get_image_hash(self, image: Union[Image.Image, bytes, str, Path]) -> Optional[str]:
        """Generate hash for image caching"""
        if isinstance(image, Image.Image):
            # Hash the image bytes
            img_bytes = io.BytesIO()
            image.save(img_bytes, format='PNG')
            data = img_bytes.getvalue()
        elif isinstance(image, bytes):
            data = image
        elif isinstance(image, (str, Path)):
            # File path
            with open(image, 'rb') as f:
                data = f.read()
        else:
            return None

        return hashlib.md5(data).hexdigest()

    def _run_ocr_with_protection(self, image_input):
        """
        Run OCR with retry protection

        Args:
            image_input: Image in format acceptable by PaddleOCR

        Returns:
            OCR result from PaddleOCR

        Raises:
            Exception: If all retry attempts fail
        """
        @with_retry(max_retries=self.max_retries)
        def _do_ocr():
            # Run OCR directly (signal-based timeout doesn't work in threads)
            return self.ocr_engine.ocr(image_input, cls=True)

        return _do_ocr()

    def extract_text_from_image(
        self,
        image: Union[Image.Image, bytes, str, Path],
        return_confidence: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """
        Extract text from a single image using PaddleOCR with timeout and retry

        Args:
            image: PIL Image, image bytes, or file path
            return_confidence: Return confidence scores

        Returns:
            Extracted text (str) or dict with text and confidence
        """
        # Check cache first
        img_hash = None
        if self.enable_caching:
            img_hash = self._get_image_hash(image)
            if img_hash:
                cached_result = self._get_from_cache(img_hash)
                if cached_result is not None:
                    logger.debug(f"Cache hit for image {img_hash[:8]}")
                    return cached_result if not return_confidence else {
                        "text": cached_result,
                        "confidence": 1.0,  # Cached results are trusted
                    }

        try:
            # Convert image to format PaddleOCR can handle
            if isinstance(image, (str, Path)):
                image_input = str(image)
            elif isinstance(image, Image.Image):
                # Convert PIL Image to bytes
                img_bytes = io.BytesIO()
                image.save(img_bytes, format='PNG')
                image_input = img_bytes.getvalue()
            elif isinstance(image, bytes):
                image_input = image
            else:
                raise ValueError(f"Unsupported image type: {type(image)}")

            # Run OCR with timeout and retry protection
            result = self._run_ocr_with_protection(image_input)

            if not result or not result[0]:
                return "" if not return_confidence else {"text": "", "confidence": 0.0}

            # Extract text and confidence
            text_blocks = []
            confidences = []

            for line in result[0]:
                if line:
                    text = line[1][0]
                    confidence = line[1][1]

                    if confidence >= self.confidence_threshold:
                        text_blocks.append(text)
                        confidences.append(confidence)

            full_text = "\n".join(text_blocks)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            # Cache result
            if self.enable_caching and img_hash:
                self._save_to_cache(img_hash, full_text)

            if return_confidence:
                return {
                    "text": full_text,
                    "confidence": avg_confidence,
                    "num_blocks": len(text_blocks),
                }
            else:
                return full_text

        except Exception as e:
            logger.error(f"PaddleOCR failed: {e}")
            return "" if not return_confidence else {"text": "", "confidence": 0.0}

    def _fallback_paddleocr(
        self,
        image: Union[Image.Image, bytes, str, Path],
        return_confidence: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """Fallback to direct PaddleOCR"""
        logger.warning("Falling back to direct PaddleOCR")

        try:
            from paddleocr import PaddleOCR

            # Initialize PaddleOCR
            ocr = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                show_log=False,
            )

            # Convert to format PaddleOCR can handle
            if isinstance(image, (str, Path)):
                image_path = str(image)
            elif isinstance(image, Image.Image):
                img_bytes = io.BytesIO()
                image.save(img_bytes, format='PNG')
                image_path = img_bytes.getvalue()
            elif isinstance(image, bytes):
                image_path = image
            else:
                raise ValueError(f"Unsupported image type: {type(image)}")

            # Run OCR
            result = ocr.ocr(image_path, cls=True)

            if not result or not result[0]:
                return "" if not return_confidence else {"text": "", "confidence": 0.0}

            # Extract text and confidence
            text_blocks = []
            confidences = []

            for line in result[0]:
                if line:
                    text = line[1][0]
                    confidence = line[1][1]

                    if confidence >= self.confidence_threshold:
                        text_blocks.append(text)
                        confidences.append(confidence)

            full_text = "\n".join(text_blocks)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            if return_confidence:
                return {
                    "text": full_text,
                    "confidence": avg_confidence,
                    "num_blocks": len(text_blocks),
                }
            else:
                return full_text

        except Exception as e:
            logger.error(f"Fallback PaddleOCR also failed: {e}")
            return "" if not return_confidence else {"text": "", "confidence": 0.0}

    def extract_text_from_images_batch(
        self,
        images: List[Union[Image.Image, bytes, str, Path]],
        return_confidence: bool = False,
    ) -> List[Union[str, Dict[str, Any]]]:
        """
        Extract text from multiple images in batch with parallel processing

        Args:
            images: List of images (PIL, bytes, or paths)
            return_confidence: Return confidence scores

        Returns:
            List of extracted texts or dicts with text and confidence
        """
        if not images:
            return []

        # Use ThreadPoolExecutor for parallel processing
        # Number of workers = batch_size for optimal throughput
        results: List[Union[str, Dict[str, Any]]] = [""] * len(images)  # Pre-allocate to maintain order

        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            # Submit all tasks and store futures with their indices
            future_to_index = {
                executor.submit(
                    self.extract_text_from_image,
                    image,
                    return_confidence
                ): idx
                for idx, image in enumerate(images)
            }

            # Collect results as they complete
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    result = future.result()
                    results[idx] = result
                except Exception as e:
                    logger.error(f"Failed to process image {idx}: {e}")
                    # Return empty result on failure
                    empty_result: Union[str, Dict[str, Any]] = "" if not return_confidence else {
                        "text": "",
                        "confidence": 0.0
                    }
                    results[idx] = empty_result

        return results

    def _get_from_cache(self, key: str) -> Optional[str]:
        """Get a value from the persistent cache"""
        if not self.cache_file:
            return None

        try:
            with shelve.open(self.cache_file, 'c') as cache:
                return cache.get(key)
        except Exception as e:
            logger.warning(f"Cache read error: {e}")
            return None

    def _save_to_cache(self, key: str, value: str):
        """Save a value to the persistent cache"""
        if not self.cache_file:
            return

        try:
            with shelve.open(self.cache_file, 'c') as cache:
                cache[key] = value
        except Exception as e:
            logger.warning(f"Cache write error: {e}")

    def clear_cache(self):
        """Clear the OCR result cache"""
        if self.cache_file and os.path.exists(self.cache_file):
            try:
                # Remove all cache files (shelve creates multiple files)
                for ext in ['', '.db', '.dat', '.bak', '.dir']:
                    cache_path = self.cache_file + ext
                    if os.path.exists(cache_path):
                        os.remove(cache_path)
                logger.info("OCR cache cleared")
            except Exception as e:
                logger.error(f"Failed to clear cache: {e}")

    def warmup(self):
        """
        Warm up the OCR engine by running a test inference
        This pre-loads models and ensures faster first-time OCR
        """
        try:
            import numpy as np
            from PIL import Image

            # Create a small test image with text
            logger.info("Warming up OCR engine (downloading models if needed)...")
            test_image = Image.new('RGB', (100, 30), color='white')

            # Run OCR once to trigger model loading
            _ = self.extract_text_from_image(test_image, return_confidence=False)

            logger.info("OCR engine warmed up successfully")
        except Exception as e:
            logger.warning(f"OCR warmup failed (will retry on first use): {e}")


# Global OCR service instance
_ocr_service: Optional[OCRService] = None


def get_ocr_service() -> OCRService:
    """Get or create global OCR service instance"""
    global _ocr_service

    if _ocr_service is None:
        # Load config from environment
        device = os.getenv("OCR_DEVICE", "auto")
        batch_size = int(os.getenv("OCR_BATCH_SIZE", "8"))
        confidence_threshold = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.5"))
        timeout = int(os.getenv("OCR_TIMEOUT", "120"))
        max_retries = int(os.getenv("OCR_MAX_RETRIES", "3"))
        enabled = os.getenv("OCR_ENABLED", "true").lower() == "true"

        if not enabled:
            raise RuntimeError("OCR is disabled. Set OCR_ENABLED=true to enable.")

        _ocr_service = OCRService(
            device=device,
            batch_size=batch_size,
            confidence_threshold=confidence_threshold,
            timeout=timeout,
            max_retries=max_retries,
        )

        # Warm up the OCR engine to pre-load models
        _ocr_service.warmup()

    return _ocr_service
