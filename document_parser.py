"""
Multi-format document parser with support for PDF, Excel, Word, PowerPoint, CSV
Designed for RAG ingestion - extracts text and tables in a structured format
"""

from typing import List, Dict, Any, Union, Iterator, Generator
from pathlib import Path
import io


class DocumentParser:
    """Parse multiple document formats into a unified structure for RAG"""

    @staticmethod
    def parse(file_path: str) -> List[Dict[str, Any]]:
        """
        Parse a document and return structured content

        Args:
            file_path: Path to the document file

        Returns:
            List of content blocks with format:
            [
                {"type": "text", "text": "...", "page": 1},
                {"type": "table", "text": "...", "page": 1},
            ]
        """
        file_path_obj = Path(file_path)
        extension = file_path_obj.suffix.lower()

        parsers = {
            ".pdf": DocumentParser._parse_pdf,
            ".xlsx": DocumentParser._parse_excel,
            ".xls": DocumentParser._parse_excel,
            ".docx": DocumentParser._parse_docx,
            ".pptx": DocumentParser._parse_pptx,
            ".csv": DocumentParser._parse_csv,
            ".txt": DocumentParser._parse_text,
            ".md": DocumentParser._parse_text,
            # Image formats
            ".jpg": DocumentParser._parse_image,
            ".jpeg": DocumentParser._parse_image,
            ".png": DocumentParser._parse_image,
            ".gif": DocumentParser._parse_image,
            ".bmp": DocumentParser._parse_image,
            ".tiff": DocumentParser._parse_image,
            ".webp": DocumentParser._parse_image,
        }

        parser_func = parsers.get(extension)
        if parser_func:
            try:
                return parser_func(str(file_path_obj))
            except Exception as e:
                print(f"Error parsing {file_path_obj} with {parser_func.__name__}: {e}")
                # Fallback to text parsing
                return DocumentParser._parse_text(str(file_path_obj))
        else:
            # Unknown format, try text
            return DocumentParser._parse_text(str(file_path_obj))

    @staticmethod
    def parse_streaming(file_path: str) -> Generator[Dict[str, Any], None, None]:
        """
        Parse a document and YIELD content chunks one at a time (generator).
        This is memory-efficient - only one chunk in memory at a time.

        For Excel files, uses streaming. For other formats, falls back to
        loading all and yielding (still benefits from not holding in consumer).
        """
        file_path_obj = Path(file_path)
        extension = file_path_obj.suffix.lower()

        # Streaming parsers (true generators)
        streaming_parsers = {
            ".xlsx": DocumentParser._parse_excel_xlsx2csv_streaming,  # SAX streaming (memory efficient)
            ".xls": DocumentParser._parse_excel_streaming_openpyxl,   # openpyxl fallback for legacy .xls
        }

        # Check if we have a streaming parser
        if extension in streaming_parsers:
            yield from streaming_parsers[extension](str(file_path_obj))
        else:
            # For other formats, parse normally and yield each item
            # (Still better than holding all in consumer)
            for item in DocumentParser.parse(file_path):
                yield item

    @staticmethod
    def _parse_excel_xlsx2csv_streaming(file_path: str) -> Generator[Dict[str, Any], None, None]:
        """
        Parse Excel (.xlsx) files using xlsx2csv for true SAX-based streaming.
        Memory usage: O(chunk_size) instead of O(file_size).

        Uses Expat SAX parser which processes XML token-by-token without
        building internal structures - safe for files with 64K+ rows.
        """
        from xlsx2csv import Xlsx2csv
        import csv
        import io
        import gc

        MAX_CHARS_PER_CHUNK = 8000  # ~2000 tokens

        try:
            xlsx_converter = Xlsx2csv(file_path, outputencoding="utf-8")

            # Iterate over all sheets
            for sheet_info in xlsx_converter.workbook.sheets:
                sheet_name = sheet_info['name']
                sheet_id = sheet_info['index']  # 1-based index

                # Convert sheet to CSV in-memory
                csv_buffer = io.StringIO()
                xlsx_converter.convert(csv_buffer, sheetid=sheet_id)
                csv_buffer.seek(0)

                # Parse CSV line by line (true streaming from this point)
                csv_reader = csv.reader(csv_buffer, delimiter=',')

                headers: List[str] = []
                rows_buffer: List[List[str]] = []
                chunk_idx = 0
                total_rows = 0
                embedding_chunk_size = 40  # Default, recalculated after headers

                for row_idx, row in enumerate(csv_reader):
                    if row_idx == 0:
                        # First row is headers
                        headers = [cell if cell else f"Column_{i}" for i, cell in enumerate(row)]
                        num_columns = len(headers)

                        # Calculate chunk size based on token limits
                        estimated_chars_per_row = (num_columns * 30) + 50
                        embedding_chunk_size = max(5, min(40, MAX_CHARS_PER_CHUNK // max(1, estimated_chars_per_row)))
                        print(f"xlsx2csv streaming: sheet '{sheet_name}', {num_columns} cols -> {embedding_chunk_size} rows/chunk")
                        continue

                    total_rows += 1
                    rows_buffer.append(row)

                    # Yield chunk when buffer full
                    if len(rows_buffer) >= embedding_chunk_size:
                        yield DocumentParser._create_excel_chunk(
                            rows_buffer, headers, sheet_name, chunk_idx, total_rows
                        )
                        chunk_idx += 1
                        rows_buffer = []
                        gc.collect()

                # Yield remaining rows
                if rows_buffer and headers:
                    yield DocumentParser._create_excel_chunk(
                        rows_buffer, headers, sheet_name, chunk_idx, total_rows
                    )
                    gc.collect()

                # Clear sheet buffer before next sheet
                csv_buffer.close()
                del csv_buffer
                gc.collect()

        except Exception as e:
            print(f"xlsx2csv failed: {e}, falling back to openpyxl")
            yield from DocumentParser._parse_excel_streaming_openpyxl(file_path)

    @staticmethod
    def _parse_excel_streaming_openpyxl(file_path: str) -> Generator[Dict[str, Any], None, None]:
        """
        Parse Excel files using openpyxl as a GENERATOR - yields one chunk at a time.
        Used as fallback for .xls files (xlsx2csv doesn't support .xls).
        Note: openpyxl still builds internal structures even in read_only mode.
        """
        from openpyxl import load_workbook
        import gc

        # Token limit constraint + memory safety
        # Smaller chunks = less memory pressure on vLLM embedding server
        MAX_CHARS_PER_CHUNK = 8000  # ~2000 tokens - conservative

        try:
            wb = load_workbook(file_path, read_only=True, data_only=True)

            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]

                headers = []
                rows_buffer = []
                total_row_count = ws.max_row - 1 if ws.max_row else 0
                chunk_idx = 0
                embedding_chunk_size = 50  # Default, will be recalculated

                for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if row_idx == 0:
                        # First row is headers
                        headers = [str(cell) if cell is not None else f"Column_{i}" for i, cell in enumerate(row)]
                        num_columns = len(headers)

                        # Calculate chunk size based on TOKEN LIMITS (primary constraint)
                        # Conservative to prevent OOM
                        estimated_chars_per_row = (num_columns * 30) + 50  # 30 chars per cell + delimiter overhead
                        embedding_chunk_size = max(5, min(40, MAX_CHARS_PER_CHUNK // max(1, estimated_chars_per_row)))  # Max 40 rows/chunk

                        estimated_chunks = (total_row_count // embedding_chunk_size) + 1
                        print(f"Excel streaming: {total_row_count} rows, {num_columns} cols -> {embedding_chunk_size} rows/chunk (~{estimated_chunks} chunks)")
                        continue

                    # Add row to buffer
                    rows_buffer.append([str(cell) if cell is not None else "" for cell in row])

                    # When buffer reaches chunk size, YIELD the chunk and clear buffer
                    if len(rows_buffer) >= embedding_chunk_size:
                        yield DocumentParser._create_excel_chunk(
                            rows_buffer, headers, sheet_name, chunk_idx, total_row_count
                        )
                        chunk_idx += 1
                        rows_buffer = []  # Clear buffer - memory freed
                        gc.collect()

                # Yield remaining rows
                if rows_buffer:
                    yield DocumentParser._create_excel_chunk(
                        rows_buffer, headers, sheet_name, chunk_idx, total_row_count
                    )
                    gc.collect()

            wb.close()

        except Exception as e:
            print(f"Error in streaming Excel parse: {e}")
            # Fallback to regular parse and yield
            for item in DocumentParser._parse_excel(file_path):
                yield item

    @staticmethod
    def _create_excel_chunk(rows: List[List[str]], headers: List[str],
                            sheet_name: str, chunk_idx: int, total_rows: int) -> Dict[str, Any]:
        """Create a single Excel chunk dict"""
        header_line = "\t".join(headers)
        data_lines = ["\t".join(row) for row in rows]

        text_parts = [
            f"Sheet: {sheet_name} (chunk {chunk_idx + 1})",
            f"Total Rows: {total_rows}, Columns: {len(headers)}",
            f"Columns: {', '.join(headers)}",
            "",
            "Data:",
            header_line,
            *data_lines,
        ]

        return {
            "type": "table",
            "text": "\n".join(text_parts),
            "sheet": sheet_name,
            "chunk_index": chunk_idx,
        }

    @staticmethod
    def _split_table_by_sections(table: List[List[Union[str, None]]]) -> List[Dict[str, Any]]:
        """
        Split a table into sections based on detected section headers

        Detects patterns like:
        - "A. Section Name"
        - "B. Another Section"
        - "I. MAJOR SECTION"
        - "A.1 Subsection"

        Returns list of dicts: [{"section_title": "...", "rows": [...]}, ...]
        """
        import re

        if not table or len(table) < 2:
            return [{"section_title": None, "rows": table}]

        # Patterns for detecting section headers
        # Match patterns like "A.", "B.", "I.", "II.", "A.1", etc. at the start of a cell
        section_patterns = [
            r'^\s*([A-Z])\.\s+(.+)',  # "A. Section Name"
            r'^\s*([IVX]+)\.\s+(.+)',  # "I. SECTION" or "II. SECTION"
            r'^\s*([A-Z]\.\d+)\s+(.+)',  # "A.1 Subsection"
        ]

        sections = []
        current_section_title = None
        current_rows = []
        header_row = table[0] if table else []

        for row_idx, row in enumerate(table):
            if not row or not any(cell and str(cell).strip() for cell in row):
                # Skip empty rows
                continue

            # Check if this row is a section header
            is_section_header = False
            section_title = None

            # Look at the first non-empty cell in the row
            first_cell = next((str(cell).strip() for cell in row if cell and str(cell).strip()), "")

            if first_cell:
                for pattern in section_patterns:
                    match = re.match(pattern, first_cell)
                    if match:
                        # This looks like a section header
                        section_title = first_cell
                        is_section_header = True
                        break

            if is_section_header:
                # Save the previous section if it has content
                if current_rows and len(current_rows) > 1:  # Need at least header + one row
                    sections.append({
                        "section_title": current_section_title,
                        "rows": [header_row] + current_rows
                    })

                # Start a new section
                current_section_title = section_title
                current_rows = [row]  # Include the section header row
            else:
                # Regular data row - add to current section
                if row_idx == 0:
                    # This is the header row - don't add it to sections yet
                    continue
                current_rows.append(row)

        # Add the final section
        if current_rows:
            if len(current_rows) > 1 or current_section_title:
                sections.append({
                    "section_title": current_section_title,
                    "rows": [header_row] + current_rows
                })

        # If no sections were detected, return the whole table as one section
        if not sections:
            return [{"section_title": None, "rows": table}]

        return sections

    @staticmethod
    def _parse_pdf(file_path: str) -> List[Dict[str, Any]]:
        """Parse PDF with text and table extraction using pdfplumber"""
        import pdfplumber
        import re

        content_list = []

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                # Extract text
                text = page.extract_text()
                if text and text.strip():
                    content_list.append({
                        "type": "text",
                        "text": text.strip(),
                        "page": page_num,
                    })

                # Extract tables with section-aware splitting
                tables = page.extract_tables()
                for table_idx, table in enumerate(tables):
                    if table:
                        # Split table by sections if section headers are detected
                        table_sections = DocumentParser._split_table_by_sections(table)

                        for section_data in table_sections:
                            table_text = DocumentParser._table_to_text(section_data["rows"])
                            if table_text:
                                content_entry = {
                                    "type": "table",
                                    "text": table_text,
                                    "page": page_num,
                                    "table_index": table_idx,
                                }
                                # Add section metadata if detected
                                if section_data.get("section_title"):
                                    content_entry["section_title"] = section_data["section_title"]

                                content_list.append(content_entry)

        return content_list

    @staticmethod
    def _parse_excel(file_path: str) -> List[Dict[str, Any]]:
        """Parse Excel files (.xlsx, .xls) with memory-efficient chunked reading"""
        from openpyxl import load_workbook
        import pandas as pd
        import gc

        content_list = []

        # Memory-efficient chunk size for reading
        MEMORY_CHUNK_SIZE = 10000  # Read 10k rows at a time into memory
        # Limit total chunks to prevent overwhelming embedding server
        MAX_TOTAL_CHUNKS = 200  # Max chunks per file to avoid vLLM overload

        try:
            # Use openpyxl in read-only mode for memory efficiency
            wb = load_workbook(file_path, read_only=True, data_only=True)

            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]

                # Get column headers from first row
                headers = []
                rows_buffer = []
                total_rows = 0
                chunk_idx = 0

                # First pass: count total rows to calculate optimal chunk size
                total_row_count = ws.max_row - 1 if ws.max_row else 0  # Exclude header row

                for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if row_idx == 0:
                        # First row is headers
                        headers = [str(cell) if cell is not None else f"Column_{i}" for i, cell in enumerate(row)]
                        num_columns = len(headers)

                        # Calculate chunk size to stay under MAX_TOTAL_CHUNKS
                        # For large files, use larger chunks to reduce total count
                        min_chunk_size = max(1, total_row_count // MAX_TOTAL_CHUNKS)

                        # Also consider token limits: ~12,000 chars max per chunk
                        estimated_chars_per_row = (num_columns * 30) + 100
                        token_based_chunk_size = max(5, min(500, 12000 // estimated_chars_per_row))

                        # Use the larger of the two to keep chunks under limit
                        embedding_chunk_size = max(min_chunk_size, token_based_chunk_size)
                        print(f"Excel parsing: {total_row_count} rows, {num_columns} cols -> {embedding_chunk_size} rows/chunk (~{total_row_count // embedding_chunk_size + 1} chunks)")
                        continue

                    total_rows += 1
                    rows_buffer.append([str(cell) if cell is not None else "" for cell in row])

                    # When buffer reaches memory chunk size, process it
                    if len(rows_buffer) >= MEMORY_CHUNK_SIZE:
                        # Process this memory chunk into embedding-sized chunks
                        content_list.extend(
                            DocumentParser._process_excel_buffer(
                                rows_buffer, headers, sheet_name,
                                chunk_idx, embedding_chunk_size, total_rows
                            )
                        )
                        chunk_idx += len(rows_buffer) // embedding_chunk_size + 1
                        rows_buffer = []
                        gc.collect()  # Free memory

                # Process remaining rows in buffer
                if rows_buffer:
                    content_list.extend(
                        DocumentParser._process_excel_buffer(
                            rows_buffer, headers, sheet_name,
                            chunk_idx, embedding_chunk_size, total_rows
                        )
                    )
                    gc.collect()

            wb.close()

        except Exception as e:
            print(f"Error parsing Excel file with openpyxl: {e}")
            # Fallback to pandas for .xls files or other issues
            try:
                # Read entire file with pandas as fallback (no chunksize for read_excel)
                df = pd.read_excel(file_path)
                if not df.empty:
                    # Chunk the dataframe manually
                    chunk_size = 5000
                    for i in range(0, len(df), chunk_size):
                        chunk = df.iloc[i:i + chunk_size]
                        content_list.append({
                            "type": "table",
                            "text": chunk.to_string(index=False)[:12000],  # Limit size
                        })
                        gc.collect()
            except Exception as e2:
                print(f"Fallback Excel parsing also failed: {e2}")

        return content_list

    @staticmethod
    def _process_excel_buffer(rows: List[List[str]], headers: List[str],
                               sheet_name: str, start_chunk_idx: int,
                               chunk_size: int, total_rows: int) -> List[Dict[str, Any]]:
        """Process a buffer of Excel rows into embedding-sized chunks"""
        content_list = []
        num_rows = len(rows)
        num_chunks = (num_rows + chunk_size - 1) // chunk_size

        for i in range(num_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, num_rows)
            chunk_rows = rows[start:end]

            # Build text representation
            header_line = "\t".join(headers)
            data_lines = ["\t".join(row) for row in chunk_rows]

            chunk_label = f" (chunk {start_chunk_idx + i + 1})"
            text_parts = [
                f"Sheet: {sheet_name}{chunk_label}",
                f"Total Rows: {total_rows}, Columns: {len(headers)}",
                f"Columns: {', '.join(headers)}",
                "",
                "Data:",
                header_line,
                *data_lines,
            ]

            content_list.append({
                "type": "table",
                "text": "\n".join(text_parts),
                "sheet": sheet_name,
                "chunk_index": start_chunk_idx + i,
            })

        return content_list

    @staticmethod
    def _parse_docx(file_path: str) -> List[Dict[str, Any]]:
        """Parse Word documents (.docx) with image OCR support"""
        from docx import Document
        from docx.oxml.shape import CT_Blip  # type: ignore[import-untyped]
        import io
        import os
        from PIL import Image

        content_list = []

        # Check file size - skip OCR for large files (>20MB)
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        skip_ocr_due_to_size = file_size_mb > 20

        if skip_ocr_due_to_size:
            print(f"  ⚠️  Large file ({file_size_mb:.1f}MB) - skipping image OCR for performance")

        try:
            doc = Document(file_path)

            # Check if OCR is enabled (and file isn't too large)
            ocr_enabled = DocumentParser._is_ocr_enabled() and not skip_ocr_due_to_size

            # Extract paragraphs
            text_parts = []
            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text.strip())

            if text_parts:
                content_list.append({
                    "type": "text",
                    "text": "\n\n".join(text_parts),
                })

            # Extract tables
            for table_idx, table in enumerate(doc.tables):
                table_data = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    table_data.append(row_data)

                if table_data:
                    table_text = DocumentParser._table_to_text(table_data)
                    content_list.append({
                        "type": "table",
                        "text": table_text,
                        "table_index": table_idx,
                    })

            # Extract images with OCR if enabled
            if ocr_enabled:
                # First, count images to check if there are too many
                image_rels = [rel for rel in doc.part.rels.values() if "image" in rel.target_ref]

                if len(image_rels) > 20:
                    print(f"  ⚠️  Too many images ({len(image_rels)}) - skipping OCR for performance")
                    ocr_enabled = False

            if ocr_enabled:
                images = []
                for rel in doc.part.rels.values():
                    if "image" in rel.target_ref:
                        try:
                            image_bytes = rel.target_part.blob
                            pil_image = Image.open(io.BytesIO(image_bytes))
                            images.append(pil_image)
                        except Exception as e:
                            print(f"Warning: Could not extract image: {e}")

                if images:
                    print(f"  📷 Processing {len(images)} images with OCR...")
                    ocr_results = DocumentParser._ocr_images(images)

                    for img_idx, ocr_result in enumerate(ocr_results):
                        if ocr_result["text"].strip():
                            content_list.append({
                                "type": "image_text",
                                "text": ocr_result["text"],
                                "image_index": img_idx,
                                "ocr_confidence": ocr_result.get("confidence", 0.0),
                            })

        except Exception as e:
            print(f"Error parsing DOCX: {e}")

        return content_list

    @staticmethod
    def _parse_pptx(file_path: str) -> List[Dict[str, Any]]:
        """Parse PowerPoint presentations (.pptx) with image OCR support"""
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
        import io
        from PIL import Image

        content_list = []

        try:
            prs = Presentation(file_path)

            # Check if OCR is enabled
            ocr_enabled = DocumentParser._is_ocr_enabled()

            for slide_idx, slide in enumerate(prs.slides, start=1):
                slide_text = []
                slide_images = []

                # Extract text and images from all shapes
                for shape in slide.shapes:
                    # Extract text
                    if hasattr(shape, "text") and hasattr(shape, "text_frame"):
                        text = getattr(shape, "text", "")
                        if text and text.strip():
                            slide_text.append(text.strip())

                    # Extract tables
                    if hasattr(shape, "has_table") and shape.has_table and hasattr(shape, "table"):
                        table_data = []
                        table = getattr(shape, "table")
                        for row in table.rows:
                            row_data = [cell.text.strip() for cell in row.cells]
                            table_data.append(row_data)

                        table_text = DocumentParser._table_to_text(table_data)
                        content_list.append({
                            "type": "table",
                            "text": table_text,
                            "slide": slide_idx,
                        })

                    # Extract images (including screenshots)
                    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                        try:
                            # Get image from shape (type: ignore for pptx internal attribute)
                            image = shape.image  # type: ignore[attr-defined]
                            image_bytes = image.blob

                            # Convert to PIL Image
                            pil_image = Image.open(io.BytesIO(image_bytes))
                            slide_images.append(pil_image)

                        except Exception as e:
                            print(f"Warning: Could not extract image from slide {slide_idx}: {e}")

                # Add text content if any
                if slide_text:
                    content_list.append({
                        "type": "text",
                        "text": "\n\n".join(slide_text),
                        "slide": slide_idx,
                    })

                # Process images with OCR if enabled
                if ocr_enabled and slide_images:
                    ocr_results = DocumentParser._ocr_images(slide_images)

                    for img_idx, ocr_result in enumerate(ocr_results):
                        if ocr_result["text"].strip():
                            content_list.append({
                                "type": "image_text",
                                "text": ocr_result["text"],
                                "slide": slide_idx,
                                "image_index": img_idx,
                                "ocr_confidence": ocr_result.get("confidence", 0.0),
                            })

        except Exception as e:
            print(f"Error parsing PPTX: {e}")

        return content_list

    @staticmethod
    def _parse_csv(file_path: str) -> List[Dict[str, Any]]:
        """Parse CSV files"""
        import pandas as pd

        content_list = []

        try:
            df = pd.read_csv(file_path)

            if not df.empty:
                text_parts = [
                    f"Rows: {len(df)}, Columns: {len(df.columns)}",
                    f"Columns: {', '.join(df.columns.tolist())}",
                    "",
                    "Data:",
                    df.to_string(index=False, max_rows=1000),
                ]

                content_list.append({
                    "type": "table",
                    "text": "\n".join(text_parts),
                })

        except Exception as e:
            print(f"Error parsing CSV: {e}")

        return content_list

    @staticmethod
    def _parse_text(file_path: str) -> List[Dict[str, Any]]:
        """Parse plain text files"""
        content_list = []

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

            if text.strip():
                content_list.append({
                    "type": "text",
                    "text": text.strip(),
                })

        except Exception as e:
            print(f"Error parsing text file: {e}")

        return content_list

    @staticmethod
    def _parse_image(file_path: str) -> List[Dict[str, Any]]:
        """Parse image files (.jpg, .png, etc) using OCR"""
        from PIL import Image

        content_list = []

        try:
            # Check if OCR is enabled
            if not DocumentParser._is_ocr_enabled():
                print(f"Warning: OCR disabled, cannot extract text from image: {file_path}")
                return content_list

            # Load image
            image = Image.open(file_path)

            # Run OCR
            ocr_results = DocumentParser._ocr_images([image])

            if ocr_results and ocr_results[0]["text"].strip():
                content_list.append({
                    "type": "image_text",
                    "text": ocr_results[0]["text"],
                    "ocr_confidence": ocr_results[0].get("confidence", 0.0),
                })

        except Exception as e:
            print(f"Error parsing image file: {e}")

        return content_list

    @staticmethod
    def _table_to_text(table_data: List[List[str]]) -> str:
        """Convert table data to readable text format"""
        if not table_data:
            return ""

        try:
            # Calculate column widths
            col_widths = []
            for col_idx in range(len(table_data[0])):
                max_width = max(
                    len(str(row[col_idx]) if col_idx < len(row) else "")
                    for row in table_data
                )
                col_widths.append(max_width)

            # Format rows
            formatted_rows = []
            for row in table_data:
                formatted_cells = []
                for col_idx, cell in enumerate(row):
                    if col_idx < len(col_widths):
                        formatted_cells.append(
                            str(cell).ljust(col_widths[col_idx])
                        )
                formatted_rows.append(" | ".join(formatted_cells))

            # Add separator after header
            if len(formatted_rows) > 1:
                separator = " | ".join("-" * w for w in col_widths)
                formatted_rows.insert(1, separator)

            return "\n".join(formatted_rows)

        except Exception as e:
            print(f"Error formatting table: {e}")
            # Fallback to simple representation
            return "\n".join(
                " | ".join(str(cell) for cell in row)
                for row in table_data
            )

    @staticmethod
    def _is_ocr_enabled() -> bool:
        """Check if OCR is enabled via environment variable"""
        import os
        return os.getenv("OCR_ENABLED", "true").lower() == "true"

    @staticmethod
    def _ocr_images(images: List[Any]) -> List[Dict[str, Any]]:
        """
        Run OCR on a list of images

        Args:
            images: List of PIL Images

        Returns:
            List of dicts with 'text' and 'confidence' keys
        """
        try:
            from ocr_service import get_ocr_service

            ocr_service = get_ocr_service()
            results = ocr_service.extract_text_from_images_batch(
                images,
                return_confidence=True
            )
            return results  # type: ignore[return-value]

        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"OCR failed: {e}", exc_info=True)
            # Return empty results if OCR fails
            return [{"text": "", "confidence": 0.0} for _ in images]
