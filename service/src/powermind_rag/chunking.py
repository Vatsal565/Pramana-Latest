"""Chunk splitter for financial documents.

Rules
- Never split inside a sentence. Sentence ends are detected with an
  abbreviation list ("Rs.", "Cr.", "Ltd.", "No.", "FY.", months, initials) and
  never on a decimal point, so "EBITDA at Rs. 7,688 cr" stays in one piece.
- PDF line breaks inside a paragraph are joined; blank lines, bullets and
  heading-like lines start new paragraphs.
- Sentences are packed into chunks of at most ``max_words``; the current
  section heading is prefixed to every chunk so a chunk is self-describing.
- Tables are kept whole when small; large tables are split by rows and every
  piece repeats the header row, so a row is never separated from its columns.
"""

from __future__ import annotations

import re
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


def chunk_prose(text: str, max_words: int = 180) -> list[str]:
    chunks: list[str] = []
    by_heading: dict[str, list[str]] = {}
    order: list[str] = []
    for heading, paragraph in _paragraphs(text):
        if heading not in by_heading:
            by_heading[heading] = []
            order.append(heading)
        by_heading[heading].extend(split_sentences(paragraph))

    for heading in order:
        prefix = f"{heading}: " if heading else ""
        buffer: list[str] = []
        count = 0
        for sentence in by_heading[heading]:
            words = len(sentence.split())
            if buffer and count + words > max_words:
                chunks.append(prefix + " ".join(buffer))
                buffer, count = [], 0
            if words > max_words:  # one huge "sentence" (e.g. a run-on list): hard wrap by words
                tokens = sentence.split()
                for i in range(0, len(tokens), max_words):
                    chunks.append(prefix + " ".join(tokens[i : i + max_words]))
                continue
            buffer.append(sentence)
            count += words
        if buffer:
            chunks.append(prefix + " ".join(buffer))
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


def extract_tables(ocr_output: str) -> list[str]:
    """Pull every table (HTML or markdown) out of OCR output as markdown."""
    tables = [html_table_to_markdown(t) for t in re.findall(r"<table.*?</table>", ocr_output, flags=re.S | re.I)]
    remainder = re.sub(r"<table.*?</table>", "\n", ocr_output, flags=re.S | re.I)
    block: list[str] = []
    for line in remainder.splitlines() + [""]:
        if line.strip().startswith("|") and line.count("|") >= 2:
            block.append(line.strip())
        elif block:
            if len(block) >= 2:
                tables.append("\n".join(block))
            block = []
    return [t for t in tables if t]


def chunk_table(table_markdown: str, title: str = "", max_words: int = 220) -> list[str]:
    lines = [line for line in table_markdown.splitlines() if line.strip()]
    if not lines:
        return []
    header = lines[:2] if len(lines) > 1 and re.fullmatch(r"[|:\-\s]+", lines[1]) else lines[:1]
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


def chunk_page(page_markdown: str, max_words: int = 180) -> list[tuple[str, str]]:
    """Split one page's combined text into (kind, chunk) pairs, kind = "table" | "text".

    Markdown/HTML tables become table chunks (header repeated); everything else is
    prose split on sentence boundaries under its nearest heading.
    """
    out: list[tuple[str, str]] = []
    tables = extract_tables(page_markdown)
    prose = re.sub(r"<table.*?</table>", "\n", page_markdown, flags=re.S | re.I)
    prose = "\n".join(
        line
        for line in prose.splitlines()
        if not (line.strip().startswith("|") and line.count("|") >= 2)
        and line.strip().lower() not in {"no table detected.", "- no table detected."}
    )
    for table in tables:
        out += [("table", c) for c in chunk_table(table)]
    out += [("text", c) for c in chunk_prose(prose, max_words=max_words)]
    return out

