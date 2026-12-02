import json
import re
from collections import Counter
from statistics import median

import pdfplumber

from .gateways import ROOT


SECTION = re.compile(
    r"(?:(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+[.)])\s+)?"
    r"(pendahuluan|latar belakang|tinjauan pustaka|penelitian terkait|"
    r"landasan teori|kajian pustaka|metode(?: penelitian)?|metodologi(?: penelitian)?|"
    r"hasil(?: dan pembahasan)?|pembahasan|kesimpulan(?: dan saran)?|"
    r"simpulan(?: dan saran)?|penutup|daftar pustaka|referensi)\.?",
    re.I,
)
UNNUMBERED = re.compile(r"^\d+(?:\.\d+)+\.?\s+[^\W\d]", re.U)
CAPTION = re.compile(r"^(?:gambar|tabel|diagram|figure|table)\s+(?:\d+|[IVXLCDM]+)[:.\s]", re.I)
INLINE_ABSTRACT = re.compile(r"^(abstrak|intisari|abstract)\s*[:–—-]\s*(.*)$", re.I)
STOP_FRONTMATTER = re.compile(
    r"^(?:kata\s*kunci|keywords?|\*?corresponding author|©|copyright|"
    r"\(?https?://(?:creativecommons|doi)\.)\b", re.I,
)
ABBREVIATIONS = r"(?:dkk|et al|No|Vol|Dr|Prof|Gbr|hlm|dll|dsb|vs)"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"“(]?[A-Z0-9])")


def normalize(text):
    return " ".join(text.replace("\u00ad", "").split())


def sentences(paragraph):
    parts = SENTENCE_END.split(paragraph)
    merged = []
    for part in parts:
        if merged and re.search(rf"\b{ABBREVIATIONS}\.$", merged[-1], re.I):
            merged[-1] += " " + part
        else:
            merged.append(part)
    return merged


def pack_paragraph(paragraph, target=80):
    packed = []
    current = []
    word_count = 0
    for sentence in sentences(paragraph):
        count = len(sentence.split())
        if current and word_count + count > target:
            packed.append(" ".join(current))
            current, word_count = [], 0
        current.append(sentence)
        word_count += count
    if current:
        packed.append(" ".join(current))
    return packed


def article_segments(path, layout, *, document_id=None):
    document_id = document_id or path.stem
    segments = []
    with pdfplumber.open(path) as document:
        title = extract_title(document.pages[0], layout)
        state = {"section": None, "active": False, "abstract": False}
        insert_segments(segments, document_id, 1, "Judul", [title])
        if "abstract_box" in layout:
            abstract = document.pages[0].crop(layout["abstract_box"]).extract_text()
            insert_segments(segments, document_id, 1, "Abstrak", pack_paragraph(normalize(abstract)))
        for number, page in enumerate(document.pages, 1):
            if number < layout.get("first_body_page", 1):
                continue
            for column in page_columns(page, number, layout):
                units = read_column(column, state, strict_table_lines=layout.get("strict_table_lines", False))
                for section, paragraph in units:
                    insert_segments(segments, document_id, number, section, pack_paragraph(paragraph))
                if state["section"] == "pustaka":
                    return segments
    return segments


def insert_segments(segments, doc_id, page, section, texts):
    for text in texts:
        if text:
            segments.append({
                "id": f"{doc_id}:{len(segments)+1:04d}", "document": doc_id,
                "page": page, "section": section, "text": text, "words": len(text.split()),
            })


def extract_title(page, layout):
    if "title_band" in layout:
        start, end = layout["title_band"]
        return normalize(page.crop((0, start, page.width, end)).extract_text())
    candidates = [line for line in page.extract_text_lines() if 55 < line["top"] < 235]
    if not candidates:
        raise ValueError("Title could not be recovered; configure the PDF layout")
    largest = max(median(char["size"] for char in line["chars"]) for line in candidates)
    return normalize(" ".join(
        line["text"] for line in candidates
        if median(char["size"] for char in line["chars"]) >= largest - 0.25
    ))


def page_columns(page, number, layout):
    top = 32 if number == 1 else layout.get("body_top", 65)
    bottom = page.height - 34
    left = layout.get("first_page_left", 0) if number == 1 else 0
    two_columns = layout.get("columns_from_page")
    if two_columns is None or number < two_columns:
        return [page.crop((left, top, page.width, bottom))]
    middle = layout.get("column_split", page.width / 2)
    split_top = layout.get("first_columns_top", top) if number == 1 else top
    header = [page.crop((left, top, page.width, split_top))] if split_top > top else []
    return header + [page.crop((0, split_top, middle, bottom)),
                     page.crop((middle, split_top, page.width, bottom))]


def body_lines(column, *, strict_table_lines=False):
    settings = {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict"} if strict_table_lines else None
    tables = [table.bbox for table in column.find_tables(settings)
              if len(table.rows) >= 2 and len(table.columns) >= 2]
    for line in column.extract_text_lines():
        center = (line["x0"] + line["x1"]) / 2
        if any(x0 <= center <= x1 and top <= line["top"] <= bottom
               for x0, top, x1, bottom in tables):
            continue
        yield line


def heading_kind(text, in_body):
    compact = re.sub(r"[^a-z]", "", text.casefold())
    if compact in {"abstrak", "intisari", "abstract"}:
        return "abstrak" if compact == "intisari" else compact
    label = SECTION.fullmatch(text)
    if label:
        return "pustaka" if label[1].casefold() in {"daftar pustaka", "referensi"} else "body"
    if in_body and len(text.split()) <= 12 and UNNUMBERED.match(text):
        return "body"
    return None


def read_column(column, state, *, strict_table_lines=False):
    lines = list(body_lines(column, strict_table_lines=strict_table_lines))
    widths = Counter(round(line["x0"]) for line in lines if len(line["text"].split()) > 4)
    left_margin = widths.most_common(1)[0][0] if widths else column.bbox[0]
    paragraphs, buffer, previous = [], [], None

    def flush():
        if buffer:
            paragraphs.append((state["section"], normalize(" ".join(buffer))))
            buffer.clear()

    for line in lines:
        text = normalize(line["text"])
        inline = INLINE_ABSTRACT.fullmatch(text)
        if inline:
            flush()
            previous = None
            state["active"] = state["abstract"] = inline[1].casefold() != "abstract"
            state["section"] = "Abstrak" if state["active"] else "abstract"
            if state["active"] and inline[2]:
                buffer.append(inline[2])
            continue
        kind = heading_kind(text, state["section"] not in {None, "Abstrak"})
        if kind:
            flush()
            previous = None
            state["active"] = kind in {"abstrak", "body"}
            state["abstract"] = kind == "abstrak"
            state["section"] = "Abstrak" if kind == "abstrak" else text if kind == "body" else kind
            if kind == "pustaka":
                break
            continue
        if STOP_FRONTMATTER.match(text):
            flush()
            previous = None
            state["active"] = False
            continue
        if not state["active"]:
            continue
        if not prose_line(text):
            flush()
            previous = None
            continue
        if previous and starts_paragraph(previous, line, left_margin):
            flush()
        if buffer and buffer[-1].endswith("-") and text[:1].islower():
            buffer[-1] += text
        else:
            buffer.append(text)
        previous = line
    flush()
    return paragraphs


def prose_line(text):
    return (
        not CAPTION.match(text) and not text.startswith(("http://", "https://"))
        and sum(character.isalpha() for character in text) >= 3
        and not re.search(r"(?i)\b(?:p-ISSN|e-ISSN|Vol\.\s*\d|Received|Published by)\b", text)
    )


def starts_paragraph(previous, line, left_margin):
    return (
        line["top"] - previous["bottom"] >= 7
        or (line["x0"] >= left_margin + 9
            and previous["x0"] < left_margin + 7
            and previous["text"].rstrip().endswith((".", "!", "?")))
    )


def segment_collection(directory, layout_path=None):
    layout_path = layout_path or ROOT / "configs/pdf-layout-pilot.json"
    layouts = json.loads(layout_path.read_text(encoding="utf-8"))
    return [
        segment for file in sorted(directory.glob("*.pdf"))
        for segment in article_segments(file, layouts.get(file.stem, {}))
    ]
