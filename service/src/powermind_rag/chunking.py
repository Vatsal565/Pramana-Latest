"""Chunk splitter for financial documents.

Rules
- Never split inside a sentence. Sentence ends are detected with an
  abbreviation list ("Rs.", "Cr.", "Ltd.", "No.", "FY.", months, initials) and
  never on a decimal point, so "EBITDA at Rs. 7,688 cr" stays in one piece.
- PDF line breaks inside a paragraph are joined; blank lines, bullets and
  heading-like lines start new paragraphs.
- Sentences are packed into chunks of at most ``max_words``. Small sections are packed
  together ("Roads: ... Mining Services: ...") instead of becoming 10-word chunks; a new
  chunk starts at a section boundary once the current one has ``TARGET_WORDS``.
- Filler is dropped: VLM sentences that only say what is absent ("No charts ... detected")
  or describe styling ("a dark blue header and alternating row shading"), and PDF-text
  table residue (a row's cells as loose words) when the page's tables already hold it.
- Tables carry their caption ("Table: Consolidated Financial Highlights (Rs. in crore)").
  A table whose cells are all inside another table on the page is a duplicate and dropped.
  Large tables are split by rows and every piece repeats the header row.
- Page furniture (letterheads, CIN/address footers, icon alt text, page numbers) is
  removed per document before chunking: lines at a page's edges that repeat across pages.
- Every chunk is prefixed with "<document>, page N - <page title>" so it stands alone.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from html import unescape

# Never end a sentence after these ("Mr. Adani", "Adani Enterprises Ltd. said", "e.g. EBITDA").
ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "sr",
    "jr",
    "st",
    "vs",
    "v",
    "ltd",
    "pvt",
    "co",
    "corp",
    "inc",
    "llp",
    "approx",
    "incl",
    "excl",
    "e.g",
    "i.e",
    "etc",
    "viz",
    "fig",
    "figs",
    "ref",
    "sec",
    "vol",
    "dept",
    "govt",
    "intl",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
}
# These only abbreviate when a number follows ("Rs. 7,688", "No. 5", "FY. 26").
NUMBER_PREFIXES = {"rs", "no", "nos", "fy", "q", "h", "inr", "usd"}
_BULLET = re.compile(r"^\s*(?:[-*•▪●◦]|\d{1,2}[.)]|[a-z][.)])\s+")
_SENTENCE_END = re.compile(r"[.!?]['\")\]]?\s+(?=[\"'(\[]?[A-Z0-9₹])")
MIN_CHUNK_WORDS = 6
TARGET_WORDS = 60
TABLE_COVERAGE = 0.6  # a sentence with numbers whose words are >= 60% table cells is table residue

_VISUAL_NOUNS = (
    r"(?:charts?|graphs?|maps?|tables?|images?|icons?|diagrams?|infographics?|legends?|callouts?|figures?|visuals?)"
)
_ABSENCE = re.compile(rf"^(?:there (?:is|are) )?(?:no|none)\b.*\b{_VISUAL_NOUNS}", re.I)
_LAYOUT = re.compile(
    r"^(?:the )?(?:page|slide|layout)\b.*\b(?:contains?|consists?|comprises?|features?|is composed|is organi[sz]ed)\b"
    r".*\b(?:text blocks?|header|shading|structured (?:data )?tables?|columns?|background|white space"
    r"|paragraphs?|stamps?|signatures?|logos?)\b",
    re.I,
)
_EMPTY = re.compile(r"^(?:none|n/?a|not applicable|no tables? detected)\.?$", re.I)
_UNIT_LINE = re.compile(
    r"^\(?\s*(?:rs\.?|₹|inr|usd|\$)\s*(?:in\s+)?(?:crores?|cr|lakhs?|lacs?|millions?|mn|bn|billions?)\.?\s*\)?$", re.I
)
_SEPARATOR = re.compile(r"[|:\-\s]+")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.start() + 1
        before = text[start:end]
        last_token = re.split(r"\s", before.rstrip(".!?\"')]"))[-1].lower().rstrip(".")
        next_char = text[match.end() : match.end() + 1]
        if last_token in ABBREVIATIONS or re.fullmatch(r"[a-z]", last_token):
            continue  # "Adani Enterprises Ltd. announced", "A. Kumar"
        if last_token in NUMBER_PREFIXES and next_char.isdigit():
            continue  # "Rs. 7,688", "No. 5"
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _is_heading(line: str) -> bool:
    line = line.strip()
    if line.startswith("#"):
        return True
    if _BULLET.match(line) or re.search(r"\d%|\(\s*\d", line):
        return False  # bullets and figures like "NDTV (64.71%)" are content, even when all-caps
    words = line.split()
    if not words or len(words) > 10 or line.endswith((".", ",", ";")):
        return False
    letters = [c for c in line if c.isalpha()]
    upper_ratio = sum(c.isupper() for c in letters) / max(1, len(letters))
    return upper_ratio > 0.6 or (line.istitle() and len(words) <= 6 and not re.search(r"\d", line))


def _clean_heading(line: str) -> str:
    return re.sub(r"^#+\s*", "", line).strip().rstrip(":").strip()


def _paragraphs(text: str) -> list[tuple[str, str]]:
    """Return (section heading, paragraph) pairs with PDF line wraps joined.

    Markdown headings (## Page Summary) start a section. Inside a markdown section, short
    heading-like lines ending in a colon ("Under Other:") are sub-headings; loose chart labels
    without a colon ("EBITDA", "H1-25") stay plain text, so they never read as a heading for the
    numbers that follow. Sub-headings stay inline as a label on the
    next paragraph ("Under Other: NDTV (64.71%) ..."), so a list stays in the same chunk as the
    chart description it belongs to. Plain PDF text has no markdown, so there its headings
    start sections.
    """
    pairs: list[tuple[str, str]] = []
    heading, current = "", []
    in_markdown = False
    label = ""

    def flush() -> None:
        nonlocal label
        if current:
            body = " ".join(current)
            pairs.append((heading, f"{label}: {body}" if label else body))
            current.clear()
            label = ""  # the label is written once, before the first item of its group

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if in_markdown and not line.startswith("#") and _is_heading(line) and not line.endswith(":"):
            current.append(line)  # loose chart/axis labels ("EBITDA", "H1-25") are content, not structure
            continue
        if _is_heading(line):
            flush()
            title = _clean_heading(line)
            if line.startswith("#"):
                heading, in_markdown, label = title, True, ""
            elif in_markdown:
                label = f"{label} > {title}" if label else title
            else:
                heading = title
            continue
        if _BULLET.match(line):
            flush()
            line = _BULLET.sub("", line)
        current.append(line)
    flush()
    return pairs


def is_filler(sentence: str) -> bool:
    """VLM boilerplate that carries no information: absences and styling descriptions."""
    sentence = sentence.strip().strip("*").strip()
    if _EMPTY.match(sentence) or _ABSENCE.match(sentence):
        return True
    return bool(_LAYOUT.match(sentence)) and not re.search(r"\d", sentence)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d[\d,.]*\d|\d", text.lower())


def _is_table_residue(sentence: str, covered: set[str]) -> bool:
    if not covered or not re.search(r"\d", sentence):
        return False
    tokens = _tokens(sentence)
    return bool(tokens) and sum(t in covered for t in tokens) / len(tokens) >= TABLE_COVERAGE


def chunk_prose(text: str, max_words: int = 180, covered: set[str] | None = None) -> list[str]:
    """Pack sentences into chunks; small sections share a chunk, each written as "Heading: ..."."""
    covered = covered or set()
    sections: list[tuple[str, list[str]]] = []
    for heading, paragraph in _paragraphs(text):
        sentences = [s for s in split_sentences(paragraph) if not is_filler(s) and not _is_table_residue(s, covered)]
        if not sentences:
            continue
        if sections and sections[-1][0] == heading:
            sections[-1][1].extend(sentences)
        else:
            sections.append((heading, sentences))

    chunks: list[str] = []
    buffer: list[str] = []
    count = 0

    def flush() -> None:
        nonlocal count
        if buffer:
            chunks.append(" ".join(buffer))
            buffer.clear()
        count = 0

    for heading, sentences in sections:
        label = f"{heading}: " if heading else ""
        if count >= TARGET_WORDS:
            flush()
        pending = label  # the heading is written once per chunk, before its first sentence
        for sentence in sentences:
            piece = pending + sentence
            if buffer and count + len(piece.split()) > max_words:
                flush()
                piece = label + sentence  # a section continued in a new chunk repeats its heading
            words = piece.split()
            if len(words) > max_words:  # one huge "sentence" (e.g. a run-on list): hard wrap by words
                body = sentence.split()
                step = max(1, max_words - len(label.split()))
                chunks += [label + " ".join(body[i : i + step]) for i in range(0, len(body), step)]
            else:
                buffer.append(piece)
                count += len(words)
            pending = ""
    flush()
    return [c for c in chunks if len(c.split()) >= MIN_CHUNK_WORDS]


def html_table_to_markdown(html: str) -> str:
    """HTML table -> markdown, expanding colspan/rowspan so every value sits under its column."""
    grid: list[list[str]] = []
    pending: dict[int, tuple[str, int]] = {}  # column -> (text, rows still covered) from a rowspan above
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I):
        row: list[str] = []
        cells = re.findall(r"<t[hd]([^>]*)>(.*?)</t[hd]>", row_html, flags=re.S | re.I)
        cells_iter = iter(cells)
        col = 0
        while True:
            if col in pending:
                text, left = pending[col]
                row.append(text)
                pending[col] = (text, left - 1)
                if left - 1 == 0:
                    del pending[col]
                col += 1
                continue
            try:
                attrs, cell = next(cells_iter)
            except StopIteration:
                break
            text = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", cell))).strip()
            colspan = int(m.group(1)) if (m := re.search(r'colspan="?(\d+)', attrs)) else 1
            rowspan = int(m.group(1)) if (m := re.search(r'rowspan="?(\d+)', attrs)) else 1
            for _ in range(colspan):
                row.append(text)
                if rowspan > 1:
                    pending[col] = (text, rowspan - 1)
                col += 1
        if any(row):
            grid.append(row)
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    lines = ["| " + " | ".join(grid[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in grid[1:]]
    return "\n".join(lines)


def _caption_above(lines: list[str], start: int) -> str:
    """The table's title: the nearest short line above it, plus a unit line ("(Rs. in crore)") between."""
    unit, title = "", ""
    for line in reversed(lines[:start]):
        line = line.strip().strip("*").strip()
        if not line:
            continue
        if line.startswith("|") or re.match(r"^#{1,2}\s", line):
            break  # another table, or a section heading such as "## Tables"
        if _UNIT_LINE.match(line) and not unit:
            unit = line
            continue
        cleaned = re.sub(r"^#+\s*", "", line).strip("*").strip()
        cleaned = re.sub(r"^table\s*\d*\s*[:.\-–]\s*", "", cleaned, flags=re.I).strip()
        words = cleaned.split()
        if (
            0 < len(words) <= 14
            and not cleaned.endswith((".", ","))
            and not cleaned.lower().startswith("note")
            and re.search(r"[A-Za-z]{3}", cleaned)
        ):
            title = cleaned.rstrip(":")
        break
    return " ".join(part for part in (title, unit) if part)


def extract_captioned_tables(text: str) -> list[tuple[str, str]]:
    """(caption, markdown) for every HTML or markdown table in the text."""
    found: list[tuple[str, str]] = []
    for match in re.finditer(r"<table.*?</table>", text, flags=re.S | re.I):
        lines = text[: match.start()].splitlines()
        found.append((_caption_above(lines, len(lines)), html_table_to_markdown(match.group(0))))
    lines = re.sub(r"<table.*?</table>", "\n", text, flags=re.S | re.I).splitlines()
    block: list[str] = []
    for i, line in enumerate(lines + [""]):
        if line.strip().startswith("|") and line.count("|") >= 2:
            block.append(line.strip())
            continue
        if len(block) >= 2:
            found.append((_caption_above(lines, i - len(block)), "\n".join(block)))
        block = []
    return [(caption, table) for caption, table in found if table]


def extract_tables(ocr_output: str) -> list[str]:
    """Pull every table (HTML or markdown) out of OCR output as markdown."""
    return [table for _, table in extract_captioned_tables(ocr_output)]


def table_cells(table_markdown: str) -> set[str]:
    cells = set()
    for line in table_markdown.splitlines():
        if not line.strip() or _SEPARATOR.fullmatch(line):
            continue
        cells |= {normalize_for_dedupe(c) for c in line.strip().strip("|").split("|")}
    cells.discard("")
    return cells


def dedupe_tables(tables: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Drop tables whose cells all appear in another table (OCR and VLM often read the same one).

    The larger table is kept; a captionless table that mostly overlaps a captioned one borrows
    its caption.
    """
    cells = [table_cells(t) for _, t in tables]
    kept = []
    for i, (caption, table) in enumerate(tables):
        duplicate = any(j != i and cells[i] <= cells[j] and (cells[i] != cells[j] or j < i) for j in range(len(tables)))
        if duplicate or not cells[i]:
            continue
        if not caption:
            overlaps = [
                (len(cells[i] & cells[j]) / len(cells[i]), tables[j][0])
                for j in range(len(tables))
                if j != i and tables[j][0]
            ]
            best = max(overlaps, default=(0.0, ""))
            caption = best[1] if best[0] >= 0.5 else ""
        kept.append((caption, table))
    return kept


def with_unit(caption: str, page_text: str) -> str:
    """Append the unit printed under the caption in the page text ("(Rs. in crore)") if missing."""
    if not caption or re.search(r"crore|lakh|lac|million|mn\b|bn\b", caption, re.I):
        return caption
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        if normalize_for_dedupe(line) == normalize_for_dedupe(caption):
            for nxt in lines[i + 1 : i + 3]:
                if _UNIT_LINE.match(nxt):
                    return f"{caption} {nxt}"
    return caption


def chunk_table(table_markdown: str, title: str = "", max_words: int = 220) -> list[str]:
    lines = [line for line in table_markdown.splitlines() if line.strip()]
    if not lines:
        return []
    header = lines[:2] if len(lines) > 1 and _SEPARATOR.fullmatch(lines[1]) else lines[:1]
    body = lines[len(header) :]
    prefix = f"Table: {title}\n" if title else "Table:\n"
    if len(table_markdown.split()) <= max_words or not body:
        return [prefix + "\n".join(lines)]
    chunks, current = [], []
    for row in body:
        current.append(row)
        if len(" ".join(header + current).split()) >= max_words:
            chunks.append(prefix + "\n".join(header + current))
            current = []
    if current:
        chunks.append(prefix + "\n".join(header + current))
    return chunks


def normalize_for_dedupe(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def chunk_page(page_markdown: str, tables: list[str] | None = None, max_words: int = 180) -> list[tuple[str, str]]:
    """Split one page into (kind, chunk) pairs, kind = "table" | "text".

    ``page_markdown`` is the page text plus the VLM analysis; ``tables`` are extra tables
    without captions (GLM-OCR). Tables become table chunks (caption + header repeated);
    the rest is prose, minus filler and minus loose table cells already held by a table.
    """
    found = extract_captioned_tables(page_markdown) + [("", t) for t in tables or []]
    found = [(with_unit(caption, page_markdown), table) for caption, table in dedupe_tables(found)]
    covered = {tok for _, table in found for tok in _tokens(table)}
    prose = re.sub(r"<table.*?</table>", "\n", page_markdown, flags=re.S | re.I)
    prose = "\n".join(
        line for line in prose.splitlines() if not (line.strip().startswith("|") and line.count("|") >= 2)
    )
    out: list[tuple[str, str]] = []
    for caption, table in found:
        out += [("table", c) for c in chunk_table(table, caption)]
    out += [("text", c) for c in chunk_prose(prose, max_words=max_words, covered=covered)]
    return out


# ---- per-document cleanup and context -------------------------------------------------

EDGE_LINES = 6  # headers/footers live in the first and last few text lines of a page


def _edge_key(line: str) -> str:
    return re.sub(r"[^a-z#]+", "", re.sub(r"\d+", "#", line.lower()))


def _edges(text: str) -> tuple[list[str], set[int]]:
    lines = text.splitlines()
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return lines, set(filled[:EDGE_LINES] + filled[-EDGE_LINES:])


def _repeated_edge_lines(page_texts: list[str]) -> dict[str, str]:
    """key -> one original line, for lines at page edges repeating on >= 25% of pages (min 3)."""
    counts: Counter[str] = Counter()
    sample: dict[str, str] = {}
    for text in page_texts:
        lines, edge = _edges(text)
        keys = {}
        for i in edge:
            if len(re.findall(r"[a-z]", lines[i].lower())) >= 4:
                keys[_edge_key(lines[i])] = lines[i].strip()
        counts.update(keys.keys())
        for key, line in keys.items():
            sample.setdefault(key, line)
    min_pages = max(3, math.ceil(0.25 * len(page_texts)))
    return {key: sample[key] for key, n in counts.items() if n >= min_pages}


def _drop_word_runs(line: str, vocab: list[str]) -> str:
    """Remove runs of tokens made only of furniture words ("home outline Hamburgersolid fill Menu Icon with")."""
    tokens = line.split()
    keep = [True] * len(tokens)
    i = 0
    while i < len(tokens):
        j, hits = i, 0
        while j < len(tokens):
            rest, n = tokens[j].lower(), 0
            for word in vocab:
                n += rest.count(word)
                rest = rest.replace(word, " ")
            if n == 0 or re.search(r"[a-z]", rest):
                break
            hits += n
            j += 1
        if hits >= 2:
            keep[i:j] = [False] * (j - i)
        i = max(j, i + 1)
    return " ".join(t for t, k in zip(tokens, keep, strict=True) if k)


def strip_page_furniture(page_texts: list[str], detect_texts: list[str] | None = None) -> list[str]:
    """Remove letterheads, footers, icon alt text and page numbers from each page's text.

    Furniture = lines at a page edge (first/last few lines) that, digits ignored, repeat at
    the edge of >= 25% of pages (min 3). ``detect_texts`` is the unsorted text layer, where
    such labels are clean lines; the sorted layer often merges them into content
    ("... total home outline Hamburgersolid fill Menu Icon with"), so on edge lines runs of
    words from short furniture labels are cut out too. The bare page number goes as well.
    """
    furniture = _repeated_edge_lines(page_texts)
    if detect_texts:
        furniture |= _repeated_edge_lines(detect_texts)
    vocab = sorted(
        {w for line in furniture.values() if len(line.split()) <= 6 for w in re.findall(r"[a-z]{3,}", line.lower())},
        key=len,
        reverse=True,
    )
    cleaned = []
    for page, text in enumerate(page_texts, start=1):
        lines, edge = _edges(text)
        out = []
        for i, line in enumerate(lines):
            if i in edge:
                if line.strip() == str(page) or _edge_key(line) in furniture:
                    continue
                line = _drop_word_runs(line, vocab) if vocab else line
                if not line.strip() or line.strip() == str(page):
                    continue
            out.append(line)
        cleaned.append("\n".join(out))
    return cleaned


def page_title(page_text: str) -> str:
    """The first line of the page when it reads like a title (slides: "AEL : Primary Industry")."""
    for line in page_text.splitlines():
        line = line.strip()
        if not line:
            continue
        words = line.split()
        if (
            len(words) <= 12
            and re.search(r"[A-Za-z]{3}", line)
            and not line.endswith((".", ",", ";"))
            and line[0] not in "\"'“‘("
            and not words[-1].islower()
            and line.count(",") < 2  # addresses ("Near ... Circle, S. G. Highway, Khodiyar, Ahmedabad")
        ):
            return line.rstrip(":").strip()
        return ""
    return ""


def context_header(document_name: str, page: int, title: str = "") -> str:
    name = re.sub(r"[\s_-]*copy$", "", document_name, flags=re.I).replace("_", " ").strip()
    return f"{name}, page {page}" + (f" - {title}" if title else "")
