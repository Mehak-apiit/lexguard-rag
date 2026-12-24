from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

import fitz  # PyMuPDF library

from src.config import get_settings


# Standalone page-number lines (e.g., "12", "- 4 -", "Page 3 of 40", "3 / 20")
PAGE_NUM_PATTERN = re.compile(
    r"^\s*(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?\s*$|^\s*[-–—]\s*\d+\s*[-–—]\s*$",
    re.IGNORECASE,
)


def _normalize_line_for_freq(line: str) -> str:
    """Compare lines fairly even if only a page number changes."""
    cleaned = re.sub(r"\s+", " ", line.strip().lower())
    cleaned = re.sub(r"\d+", "#", cleaned)
    return cleaned


def _detect_repeating_edges(
    pages_lines: list[list[str]],
    edge_window: int = 2,
    min_ratio: float = 0.5,
) -> set[str]:
    """
    Har page ki top 2 aur bottom 2 lines count karta hai.
    Agar koi line 50%+ pages par repeat ho rahi hai, toh woh header/footer noise hai.
    """
    total_pages = len(pages_lines)
    if total_pages < 3:
        # 1–2 page ke chhote docs mein frequency check unreliable hota hai
        return set()

    counts: Counter[str] = Counter()

    for lines in pages_lines:
        if not lines:
            continue

        # Top edge (headers) + bottom edge (footers)
        edge_lines = lines[:edge_window] + lines[-edge_window:]
        # Set use karte hain taaki ek hi page pe 2 baar aayi line double-count na ho
        unique_normalized = {
            _normalize_line_for_freq(line)
            for line in edge_lines
            if line.strip()
        }
        counts.update(unique_normalized)

    threshold = max(2, int(total_pages * min_ratio))
    return {line_key for line_key, count in counts.items() if count >= threshold}


def _clean_page_text(raw_lines: list[str], noise_lines: set[str], edge_window: int = 2) -> str:
    """Noise headers/footers, standalone page numbers, aur broken hyphens hatao."""
    cleaned_lines: list[str] = []
    total = len(raw_lines)

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if not stripped:
            continue

        # 1. Standalone page number line drop karo
        if PAGE_NUM_PATTERN.match(stripped):
            continue

        # 2. Top/bottom zone mein repeating header/footer drop karo
        in_edge_zone = idx < edge_window or idx >= (total - edge_window)
        if in_edge_zone and _normalize_line_for_freq(stripped) in noise_lines:
            continue

        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)

    # 3. Hyphen se line break pe toote words jodo (e.g., "comp-\nliance" -> "compliance")
    text = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1\2", text)

    # 4. Multiple spaces / blank lines normalize karo
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def parse_pdf(
    pdf_path: Path,
    doc_id: str | None = None,
    doc_title: str | None = None,
) -> list[dict[str, Any]]:
    """
    Ek PDF ko parse karke list of page dictionaries return karta hai.
    Each item: {doc_id, doc_title, page_number, total_pages, text, char_count}
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    resolved_doc_id = doc_id or pdf_path.stem.lower().replace(" ", "_").replace("-", "_")
    resolved_title = doc_title or pdf_path.stem.replace("_", " ").replace("-", " ")

    raw_pages_lines: list[list[str]] = []

    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        for page in doc:
            # "text" mode preserves clean reading order for legal documents
            raw_text = page.get_text("text")
            lines = [ln for ln in raw_text.splitlines() if ln.strip()]
            raw_pages_lines.append(lines)

    # Pass 1 complete -> ab repeating headers/footers identify karo
    noise_lines = _detect_repeating_edges(raw_pages_lines)

    # Pass 2 -> har page ko clean karo aur metadata attach karo
    parsed_pages: list[dict[str, Any]] = []
    for zero_idx, lines in enumerate(raw_pages_lines):
        clean_text = _clean_page_text(lines, noise_lines)
        if not clean_text:
            continue  # Completely blank/image-only page skip

        parsed_pages.append(
            {
                "doc_id": resolved_doc_id,
                "doc_title": resolved_title,
                "page_number": zero_idx + 1,  # Human-friendly 1-indexed page number
                "total_pages": total_pages,
                "text": clean_text,
                "char_count": len(clean_text),
            }
        )

    return parsed_pages


def save_parsed_pages_jsonl(pages: list[dict[str, Any]], output_path: Path) -> None:
    """Parsed pages ko JSONL format (1 page = 1 JSON line) mein save karta hai."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    # Day 2 quick test: `python -m src.ingestion.parser`
    settings = get_settings()
    pdf_files = sorted(settings.raw_data_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {settings.raw_data_dir}. Add 1-3 PDFs and re-run!")
    else:
        for pdf_file in pdf_files:
            pages = parse_pdf(pdf_file)
            out_file = settings.processed_data_dir / f"{pdf_file.stem}.jsonl"
            save_parsed_pages_jsonl(pages, out_file)
            print(
                f"Parsed '{pdf_file.name}' -> {len(pages)} non-empty pages saved to {out_file.name}"
            )
            if pages:
                preview = pages[0]["text"][:220].replace("\n", " ")
                print(f"  Page 1 preview: {preview}...\n")