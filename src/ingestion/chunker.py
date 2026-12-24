import json
from pathlib import Path
import re
from typing import Any

from src.config import get_settings
from src.schemas import DocumentChunk


# Known metadata for Mehak's 3 starter PDFs (Day 10 API upload will pass these dynamically)
DOC_METADATA_MAP: dict[str, dict[str, str]] = {
    "dpdp_act_2023": {
        "doc_title": "Digital Personal Data Protection Act, 2023",
        "regulator": "MeitY",
        "effective_date": "2023-08-11",
    },
    "rbi_kyc_master_direction": {
        "doc_title": "RBI Master Direction - KYC Direction, 2016 (Updated Aug 2025)",
        "regulator": "RBI",
        "effective_date": "2025-08-14",
    },
    "rbi_kyc_periodic_updation_2025": {
        "doc_title": "RBI Periodic Updation of KYC - Revised Instructions (2025)",
        "regulator": "RBI",
        "effective_date": "2025-06-12",
    },
}

# Regex patterns to detect legal structure headings
CHAPTER_PATTERN = re.compile(
    r"^\s*(CHAPTER\s+[IVXLCDM\d]+[^\n]*)",
    re.IGNORECASE,
)

# Matches legal sections/clauses like "8. General obligations", "Section 16(4)", "38. Periodic Updation"
SECTION_PATTERN = re.compile(
    r"^\s*(?:(Section\s+\d+(?:\([a-zA-Z0-9]+\))*)|(\d{1,3}(?:\.\d{1,2})*)\.)\s+([A-Z][^\n]{2,120})",
)


def _approx_tokens(text: str) -> int:
    """Quick, zero-dependency token estimate (~1 word ≈ 1.3 tokens in legal English)."""
    return int(len(text.split()) * 1.3)


def _build_context_header(
    doc_title: str,
    regulator: str,
    parent_heading: str | None,
    section_ref: str | None,
    page_number: int,
) -> str:
    """Har chunk ke top par source + section breadcrumb lagata hai."""
    parts = [f"Source: {doc_title}", f"Regulator: {regulator}"]
    if parent_heading:
        parts.append(parent_heading.strip())
    if section_ref:
        parts.append(section_ref.strip())
    parts.append(f"Page {page_number}")
    return "[" + " | ".join(parts) + "]"


def _split_long_block(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """
    Agar ek single legal section `max_tokens` se bada ho, tabhi use overlapping
    word windows mein sub-split karta hai (taaki koi bhi clause beech se lost na ho).
    """
    words = text.split()
    max_words = max(40, int(max_tokens / 1.3))
    overlap_words = max(0, min(int(overlap_tokens / 1.3), max_words // 3))

    if len(words) <= max_words:
        return [text.strip()]

    pieces: list[str] = []
    start = 0
    step = max(1, max_words - overlap_words)

    while start < len(words):
        end = start + max_words
        piece = " ".join(words[start:end]).strip()
        if piece:
            pieces.append(piece)
        if end >= len(words):
            break
        start += step

    return pieces


def _segment_page_by_structure(
    page_text: str,
    current_chapter: str | None,
    current_section: str | None,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """
    Page ke lines scan karke CHAPTER aur Section boundaries par blocks banata hai.
    Returns: (list_of_blocks, updated_chapter, updated_section)
    """
    blocks: list[dict[str, Any]] = []
    buffer_lines: list[str] = []
    chapter = current_chapter
    section = current_section

    def flush_buffer() -> None:
        if buffer_lines:
            joined = "\n".join(buffer_lines).strip()
            if joined:
                blocks.append(
                    {
                        "parent_heading": chapter,
                        "section_ref": section,
                        "text": joined,
                    }
                )
            buffer_lines.clear()

    for line in page_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        chapter_match = CHAPTER_PATTERN.match(stripped)
        if chapter_match:
            flush_buffer()
            chapter = re.sub(r"\s+", " ", chapter_match.group(1)).strip()
            section = None  # Naya chapter start -> purana section ref reset karo (no lone heading chunk!)
            continue

        section_match = SECTION_PATTERN.match(stripped)
        if section_match:
            flush_buffer()
            if section_match.group(1):
                section = section_match.group(1).strip()
            else:
                section = f"Section {section_match.group(2).strip()}"
            buffer_lines.append(stripped)
            continue

        buffer_lines.append(stripped)

    flush_buffer()
    return blocks, chapter, section


def chunk_parsed_pages(
    pages: list[dict[str, Any]],
    doc_id: str,
    doc_title: str,
    regulator: str,
    effective_date: str | None = None,
    max_tokens: int = 500,
    overlap_tokens: int = 80,
) -> list[DocumentChunk]:
    """
    Parsed pages list -> validated `DocumentChunk` objects with legal hierarchy metadata
    and contextual header prepended to `text`.
    """
    chunks: list[DocumentChunk] = []
    current_chapter: str | None = None
    current_section: str | None = None

    for page in pages:
        page_num = int(page["page_number"])
        page_text = page["text"]

        blocks, current_chapter, current_section = _segment_page_by_structure(
            page_text, current_chapter, current_section
        )

        # Chhote adjacent blocks ko merge karo agar woh max_tokens ke andar aa jayein
        merged_blocks: list[dict[str, Any]] = []
        for block in blocks:
            if (
                merged_blocks
                and merged_blocks[-1]["section_ref"] == block["section_ref"]
                and _approx_tokens(merged_blocks[-1]["text"] + " " + block["text"]) <= max_tokens
            ):
                merged_blocks[-1]["text"] += "\n" + block["text"]
            else:
                merged_blocks.append(dict(block))

        chunk_idx_on_page = 0
        for block in merged_blocks:
            sub_texts = _split_long_block(block["text"], max_tokens, overlap_tokens)
            for sub_text in sub_texts:
                # Tiny leftover header fragments ignore karo unless alone
                if len(sub_text.strip()) < 25:
                    continue

                chunk_idx_on_page += 1
                chunk_id = f"{doc_id}_p{page_num:02d}_c{chunk_idx_on_page:02d}"
                header = _build_context_header(
                    doc_title=doc_title,
                    regulator=regulator,
                    parent_heading=block["parent_heading"],
                    section_ref=block["section_ref"],
                    page_number=page_num,
                )

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        doc_title=doc_title,
                        regulator=regulator,
                        section_ref=block["section_ref"],
                        parent_heading=block["parent_heading"],
                        page_number=page_num,
                        effective_date=effective_date,
                        status="active",
                        text=f"{header}\n{sub_text}",
                    )
                )

    return chunks


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def save_chunks_jsonl(chunks: list[DocumentChunk], output_path: Path) -> None:
    """Save validated `DocumentChunk` objects to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    # Day 3 run: `python -m src.ingestion.chunker`
    settings = get_settings()
    page_files = sorted(
        p for p in settings.processed_data_dir.glob("*.jsonl") if p.name != "chunks.jsonl"
    )

    if not page_files:
        print(f"No parsed JSONL files found in {settings.processed_data_dir}. Run parser.py first!")
    else:
        all_chunks: list[DocumentChunk] = []
        for pf in page_files:
            doc_id = pf.stem.lower().replace(" ", "_").replace("-", "_")
            meta = DOC_METADATA_MAP.get(
                doc_id,
                {
                    "doc_title": pf.stem.replace("_", " ").title(),
                    "regulator": "UNKNOWN",
                    "effective_date": None,
                },
            )
            pages = load_jsonl(pf)
            doc_chunks = chunk_parsed_pages(
                pages=pages,
                doc_id=doc_id,
                doc_title=meta["doc_title"],
                regulator=meta["regulator"],
                effective_date=meta.get("effective_date"),
                max_tokens=settings.chunk_size_tokens,
                overlap_tokens=settings.chunk_overlap_tokens,
            )
            all_chunks.extend(doc_chunks)
            print(f"Chunked '{pf.name}' ({len(pages)} pages) -> {len(doc_chunks)} legal chunks")

        out_path = settings.processed_data_dir / "chunks.jsonl"
        save_chunks_jsonl(all_chunks, out_path)
        print(f"\nSaved TOTAL {len(all_chunks)} chunks to {out_path}")

        print("\n--- Sample Chunk Preview ---")
        if all_chunks:
            sample = all_chunks[min(2, len(all_chunks) - 1)]
            print(f"ID: {sample.chunk_id} | Section: {sample.section_ref} | Page: {sample.page_number}")
            print(sample.text[:400])