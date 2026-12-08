#!/usr/bin/env python3
"""
Extracts text from the USD 405 Lyons Parent-Student Handbook PDF into
a lightweight, searchable RAG index (data/handbook.json, data/handbook.txt,
and handbook-data.js) with page citations and repaired section navigation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "data" / "2025-2026_Parent_Student_Handbook_FINAL.pdf"
JSON_OUT = ROOT / "data" / "handbook.json"
TXT_OUT = ROOT / "data" / "handbook.txt"
JS_OUT = ROOT / "handbook-data.js"

SOURCE_URL = (
    "https://files-backend.assets.thrillshare.com/documents/asset/uploaded_file/"
    "1140/Usd_405/6e9b44d8-9dbb-49ea-a345-ec76c9920154/"
    "2025-2026_Parent_Student_Handbook_FINAL.pdf?disposition=inline"
)

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "this", "that", "these", "those",
    "it", "its", "they", "their", "them", "he", "she", "his", "her", "we", "our",
    "you", "your", "as", "if", "not", "no", "nor", "any", "all", "each", "other",
    "than", "such", "also", "only", "up", "out", "into", "over", "under",
}


def clean_line(line: str) -> str:
    line = line.replace("\u00a0", " ")
    line = re.sub(r"[ \t]+", " ", line)
    return line.strip()


def clean_page_text(raw: str) -> tuple[str, int | None]:
    lines = [clean_line(l) for l in raw.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()

    printed_page: int | None = None
    if lines and re.fullmatch(r"\d{1,3}", lines[0]):
        printed_page = int(lines[0])
        lines.pop(0)
        while lines and not lines[0]:
            lines.pop(0)

    cleaned: list[str] = []
    blank_run = 0
    for l in lines:
        if not l:
            blank_run += 1
            if blank_run <= 1:
                cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(l)

    return "\n".join(cleaned).strip(), printed_page


def parse_toc_titles(reader: PdfReader) -> list[str]:
    titles: list[str] = []
    for p_idx in range(2, min(6, len(reader.pages))):
        raw = reader.pages[p_idx].extract_text() or ""
        for line in raw.splitlines():
            l = clean_line(line)
            l = re.sub(r"\.{2,}.*$", "", l).strip()
            l = re.sub(r"Error!\s*Bookmark\s*not\s*defined\.?", "", l, flags=re.I).strip()
            l = re.sub(r"\s+\d{1,3}$", "", l).strip()
            if (
                len(l) >= 3
                and l.lower() not in {"bookmark not defined.", "not defined."}
                and not l.startswith("A Guide to")
            ):
                titles.append(l)
    seen: set[str] = set()
    unique: list[str] = []
    for t in titles:
        key = re.sub(r"[^a-z0-9]+", "", t.lower())
        if key and key not in seen:
            seen.add(key)
            unique.append(t)
    return unique


def is_probable_heading(line: str, prev_line: str, next_line: str, toc_keys: set[str]) -> bool:
    if not line or len(line) > 95 or not line[0].isupper():
        return False
    if line.startswith(("•", "●", "○", "-", "*", "▪")):
        return False
    if re.match(r"^(\d+[\.\)]|[a-zA-Z][\.\)])\s", line):
        return False
    if line.endswith((".", "?", "!", ",", ";", ":")) and not line.endswith("USD 405"):
        return False
    if ";" in line or "1)" in line or "2)" in line or "3)" in line:
        return False

    norm = re.sub(r"[^a-z0-9]+", "", line.lower())
    if norm in toc_keys:
        return True

    if prev_line.strip():
        return False

    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) > 0.85:
        if len(line.split()) <= 10:
            return True

    words = line.split()
    minor = {"and", "or", "of", "the", "in", "to", "for", "at", "by", "with", "on", "a", "an", "as"}
    if 2 <= len(words) <= 8 and ":" not in line:
        sig_words = [w for w in words if w.lower() not in minor]
        if sig_words and all(w[0].isupper() for w in sig_words):
            if len(next_line) > len(line) + 15:
                return True

    return False


def build_paragraphs(text: str, heading_set: set[str], toc_keys: set[str]) -> list[str]:
    lines = text.splitlines()
    blocks: list[str] = []
    buf: list[str] = []

    def flush():
        if buf:
            blocks.append(" ".join(buf).strip())
            buf.clear()

    for line in lines:
        s = line.strip()
        if not s:
            flush()
            continue
        norm = re.sub(r"[^a-z0-9]+", "", s.lower())
        is_heading = s in heading_set or (len(s) < 100 and norm in toc_keys)
        if is_heading:
            flush()
            blocks.append(s)
            continue

        is_bullet = s.startswith(("•", "●", "○", "▪", "- ")) or bool(
            re.match(r"^(\d+\.|[a-z]\))\s", s)
        )
        if is_bullet:
            flush()
            buf.append(s)
        elif not buf:
            buf.append(s)
        else:
            prev = buf[-1]
            if len(prev) < 85 and not prev.endswith((".", ",", ";", ":", ")")) and prev[0].isupper() and not prev.startswith(("•", "●")):
                if len(s) > 45 and len(prev.split()) <= 10:
                    flush()
            buf.append(s)

    flush()
    return [b for b in blocks if b]


def extract_keywords(text: str, limit: int = 12) -> list[str]:
    counts: dict[str, int] = {}
    for w in re.findall(r"[a-zA-Z]{3,}", text.lower()):
        if w in STOP_WORDS:
            continue
        counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:limit]]


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Missing PDF at {PDF_PATH}")

    reader = PdfReader(str(PDF_PATH))
    toc_titles = parse_toc_titles(reader)
    toc_keys = {re.sub(r"[^a-z0-9]+", "", t.lower()) for t in toc_titles}

    pages: list[dict[str, Any]] = []
    all_txt_parts: list[str] = []

    for idx, page in enumerate(reader.pages):
        pdf_page = idx + 1
        raw = page.extract_text() or ""
        cleaned, printed_page = clean_page_text(raw)
        is_toc = pdf_page in {3, 4, 5, 6}
        pages.append(
            {
                "pdfPage": pdf_page,
                "printedPage": printed_page,
                "isToc": is_toc,
                "text": cleaned,
            }
        )
        label = (
            f"=== PDF PAGE {pdf_page}"
            + (f" (Handbook Page {printed_page})" if printed_page is not None else "")
            + " ==="
        )
        all_txt_parts.append(f"{label}\n{cleaned}\n")

    chunks: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    seen_sections: set[str] = set()

    current_section = "Front Matter & Safety Hotline"
    major_group = "General Information"

    chunk_id = 0
    max_chunk_chars = 1450
    min_chunk_chars = 420

    for p in pages:
        pdf_page = p["pdfPage"]
        printed_page = p["printedPage"]
        text = p["text"]
        if not text or p["isToc"]:
            continue

        if pdf_page == 7:
            major_group = "Pre-K through 12th Grade Policies"
            current_section = "Important Information (Pre-K–12)"
            continue
        if pdf_page == 60:
            major_group = "Student Athletics & Activities"
            current_section = "Student Athletics & Activities Expectations"

        raw_lines = [l.strip() for l in text.splitlines()]
        page_headings: list[str] = []
        for i, l in enumerate(raw_lines):
            if not l:
                continue
            prev_l = raw_lines[i - 1] if i > 0 else ""
            nxt = ""
            for j in range(i + 1, len(raw_lines)):
                if raw_lines[j]:
                    nxt = raw_lines[j]
                    break
            if is_probable_heading(l, prev_l, nxt, toc_keys):
                page_headings.append(l)
                norm = re.sub(r"[^a-z0-9]+", "", l.lower())
                if norm not in seen_sections and len(l) >= 4:
                    seen_sections.add(norm)
                    sections.append(
                        {
                            "title": l,
                            "group": major_group,
                            "pdfPage": pdf_page,
                            "printedPage": printed_page,
                        }
                    )

        blocks = build_paragraphs(text, set(page_headings), toc_keys)
        current_buf: list[str] = []
        buf_section = current_section

        def emit_chunk(buf_items: list[str], sec_title: str) -> None:
            nonlocal chunk_id
            combined = "\n\n".join(buf_items).strip()
            if not combined:
                return
            chunk_id += 1
            chunks.append(
                {
                    "id": f"c{chunk_id:03d}",
                    "pdfPage": pdf_page,
                    "printedPage": printed_page,
                    "group": major_group,
                    "section": sec_title,
                    "text": combined,
                    "keywords": extract_keywords(f"{sec_title} {combined}"),
                }
            )

        for block in blocks:
            is_heading_block = (
                len(block) < 100
                and "\n" not in block
                and (
                    block in page_headings
                    or re.sub(r"[^a-z0-9]+", "", block.lower()) in toc_keys
                )
            )
            if is_heading_block:
                buf_len = sum(len(x) for x in current_buf)
                if current_buf and buf_len >= min_chunk_chars:
                    emit_chunk(current_buf, buf_section)
                    current_buf = []
                current_section = block
                if not current_buf:
                    buf_section = current_section
                current_buf.append(block)
                continue

            cur_len = sum(len(x) for x in current_buf)
            if current_buf and cur_len + len(block) > max_chunk_chars:
                emit_chunk(current_buf, buf_section)
                current_buf = []
                buf_section = current_section

            current_buf.append(block)

        if current_buf:
            emit_chunk(current_buf, buf_section)

    data = {
        "school": "Lyons USD 405",
        "title": "USD 405 Parent-Student Handbook",
        "schoolYear": "2025-2026 / 2026-2027",
        "sourceUrl": SOURCE_URL,
        "totalPages": len(pages),
        "totalChunks": len(chunks),
        "sections": sections,
        "pages": pages,
        "chunks": chunks,
    }

    JSON_OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    TXT_OUT.write_text("\n".join(all_txt_parts), encoding="utf-8")

    compact_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    JS_OUT.write_text(
        f"// Auto-generated from USD 405 Parent-Student Handbook PDF\n"
        f"window.HANDBOOK_DATA = {compact_json};\n",
        encoding="utf-8",
    )

    print(f"Extracted {len(pages)} pages -> {len(chunks)} chunks, {len(sections)} sections")


if __name__ == "__main__":
    main()
