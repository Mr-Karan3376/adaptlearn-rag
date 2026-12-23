import re
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

UNIT_PATTERN = re.compile(
    r"^(?:#{1,2}\s*)?(?:unit|module)\s*[-:]?\s*(\d+)\b(.*)$",
    re.IGNORECASE,
)
TOPIC_PATTERN = re.compile(
    r"^(?:(?:#{2,3}\s+)|(?:topic|section|chapter)\s*[-:]?\s*(?:\d+\s*[-:.]?\s*)?)(.+)$",
    re.IGNORECASE,
)


def extract_raw_text(file_path: Path) -> str:
    """Extracts readable text from PDF, DOCX, TXT, or MD files."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'. Supported: PDF, DOCX, TXT, MD.")

    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(text)
        combined = "\n\n".join(pages).strip()
        if not combined:
            raise ValueError(
                "No selectable text found in this PDF (it may be a scanned image PDF). "
                "Please upload a text-based PDF, DOCX, or TXT file."
            )
        return combined

    if ext == ".docx":
        doc = DocxDocument(str(path))
        parts = []
        for para in doc.paragraphs:
            t = para.text.strip()
            if t:
                # Preserve heading style hints for unit/topic detection
                style_name = (para.style.name or "").lower() if para.style else ""
                if style_name.startswith("heading 1") and not UNIT_PATTERN.match(t):
                    parts.append(f"# {t}")
                elif style_name.startswith("heading") and not TOPIC_PATTERN.match(t):
                    parts.append(f"## {t}")
                else:
                    parts.append(t)
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    parts.append(row_txt)
        combined = "\n".join(parts).strip()
        if not combined:
            raise ValueError("The uploaded DOCX document contains no readable text.")
        return combined

    raise ValueError(f"Unsupported file type: {ext}")


def _split_into_chunks(text: str, max_chars: int = 680, overlap_chars: int = 110) -> list[str]:
    """Splits text into sentence-aware overlapping chunks for high-precision RAG retrieval."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap_chars:].strip()
                # Avoid starting overlap mid-word
                if " " in tail:
                    tail = tail.split(" ", 1)[1]
                current = f"{tail} {sent}".strip()
            else:
                # Single sentence longer than max_chars: hard slice cleanly
                for i in range(0, len(sent), max_chars - overlap_chars):
                    chunks.append(sent[i : i + max_chars].strip())
                current = ""

    if current:
        chunks.append(current)
    return chunks


def parse_curriculum_document(
    file_path: Path,
    subject: str,
    default_unit: str = "Unit 1: Core Concepts",
    default_topic: str = "General Overview",
) -> list[dict[str, Any]]:
    """Parses a study file into curriculum-tagged chunks (subject -> unit -> topic)."""
    raw_text = extract_raw_text(file_path)
    return parse_curriculum_text(
        raw_text=raw_text,
        subject=subject,
        source_file=Path(file_path).name,
        default_unit=default_unit,
        default_topic=default_topic,
    )


def parse_curriculum_text(
    raw_text: str,
    subject: str,
    source_file: str = "pasted_notes.txt",
    default_unit: str = "Unit 1: Core Concepts",
    default_topic: str = "General Overview",
) -> list[dict[str, Any]]:
    """Structures raw study notes into Unit/Topic hierarchy and produces indexed chunks."""
    lines = [line.rstrip() for line in raw_text.splitlines()]
    current_unit = default_unit.strip() or "Unit 1: Core Concepts"
    current_topic = default_topic.strip() or "General Overview"

    sections: list[tuple[str, str, str]] = []
    buffer: list[str] = []

    def flush_section() -> None:
        nonlocal buffer
        body = " ".join(x.strip() for x in buffer if x.strip()).strip()
        if len(body) >= 25:
            sections.append((current_unit, current_topic, body))
        buffer = []

    for line in lines:
        s = line.strip()
        if not s:
            continue

        # Detect Unit / Module heading
        m_unit = UNIT_PATTERN.match(s)
        if m_unit and len(s) <= 130:
            flush_section()
            clean_unit = re.sub(r"^#+\s*", "", s).strip()
            current_unit = clean_unit
            current_topic = f"{clean_unit} — Overview"
            continue

        # Detect Topic / Markdown subheading
        m_topic = TOPIC_PATTERN.match(s)
        if m_topic and len(s) <= 130:
            flush_section()
            current_topic = m_topic.group(1).strip().rstrip(":")
            continue

        buffer.append(s)

    flush_section()

    if not sections and raw_text.strip():
        sections.append((current_unit, current_topic, raw_text.strip()))

    chunks: list[dict[str, Any]] = []
    chunk_idx = 0
    for unit_name, topic_name, body in sections:
        for piece in _split_into_chunks(body):
            chunk_idx += 1
            chunks.append({
                "chunk_index": chunk_idx,
                "subject": subject.strip(),
                "unit": unit_name,
                "topic": topic_name,
                "source_file": source_file,
                "text": piece,
            })

    return chunks