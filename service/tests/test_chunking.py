from powermind_rag.chunking import (
    chunk_page,
    chunk_prose,
    chunk_table,
    context_header,
    extract_captioned_tables,
    extract_tables,
    is_filler,
    page_title,
    split_sentences,
    strip_page_furniture,
)


def test_rupee_amounts_are_not_split():
    sentences = split_sentences(
        "Consolidated EBITDA at Rs. 7,688 cr up 3.5% YoY. AEL Board approves Rights Issue of Rs.25,000 cr."
    )
    assert sentences == [
        "Consolidated EBITDA at Rs. 7,688 cr up 3.5% YoY.",
        "AEL Board approves Rights Issue of Rs.25,000 cr.",
    ]


def test_abbreviations_initials_and_decimals():
    text = "Mr. A. Kumar of Adani Enterprises Ltd. said growth was 12.4%. No. 5 plant opened."
    assert split_sentences(text) == [
        "Mr. A. Kumar of Adani Enterprises Ltd. said growth was 12.4%.",
        "No. 5 plant opened.",
    ]


def test_pdf_line_wraps_are_joined_and_heading_prefixed():
    text = "FINANCIAL HIGHLIGHTS\nConsolidated EBITDA at Rs.\n7,688 cr for H1 FY26 driven by airports and roads."
    [chunk] = chunk_prose(text)
    assert (
        chunk == "FINANCIAL HIGHLIGHTS: Consolidated EBITDA at Rs. 7,688 cr for H1 FY26 driven by airports and roads."
    )


def test_large_table_split_repeats_header():
    rows = "\n".join(f"| Segment {i} | {i * 100} | {i * 90} |" for i in range(60))
    table = "| Segment | H1-26 | H1-25 |\n|---|---|---|\n" + rows
    chunks = chunk_table(table, max_words=80)
    assert len(chunks) > 1
    assert all("| Segment | H1-26 | H1-25 |" in c for c in chunks)


def test_html_and_markdown_tables_are_extracted():
    html = "<table><tr><th>Metric</th><th>H1-26</th></tr><tr><td>EBITDA</td><td>7,688</td></tr></table>"
    [table] = extract_tables(html)
    assert table.splitlines()[0] == "| Metric | H1-26 |"
    assert "| EBITDA | 7,688 |" in table


def test_chunk_page_separates_tables_from_prose():
    page = "## Tables\n| A | B |\n|---|---|\n| 1 | 2 |\nNo table detected.\n\n## Page Summary\n- Results for H1 FY26 with segment-level detail."
    kinds = [k for k, _ in chunk_page(page)]
    assert kinds == ["table", "text"]


def test_html_colspan_keeps_columns_aligned():
    html = '<table><tr><th>Site</th><th colspan="2">Qty</th></tr><tr><td>A</td><td>1</td><td>2</td></tr></table>'
    [table] = extract_tables(html)
    assert table.splitlines()[0] == "| Site | Qty | Qty |"


def test_html_rowspan_fills_cells_below():
    html = (
        '<table><tr><th rowspan="2">Site</th><th colspan="2">Qty</th></tr>'
        "<tr><th>Q2-25</th><th>Q2-26</th></tr><tr><td>A</td><td>1</td><td>2</td></tr></table>"
    )
    lines = extract_tables(html)[0].splitlines()
    assert lines[2] == "| Site | Q2-25 | Q2-26 |"
    assert lines[3] == "| A | 1 | 2 |"


def test_acronym_bullets_are_content_not_headings():
    text = "Under Other:\n- NDTV⁶ (64.71%)\n- GCC (100%)\n- AWL⁷ Food FMCG (20.00%)\n- Specialist Manufacturing⁸ (100%)"
    [chunk] = chunk_prose(text)
    assert chunk.startswith("Under Other: NDTV⁶ (64.71%)")
    assert "GCC (100%)" in chunk


def test_sub_headings_stay_inline_with_their_section():
    text = (
        "## Visual Chart And Infographic Data\n"
        "The chart titled Adani Portfolio has four main columns.\n\n"
        "Under Energy & Utility:\n- AGEL Renewables (62.43%)\n- AESL T&D (71.19%)\n\n"
        "Under Other:\n- NDTV⁶ (64.71%)\n- GCC (100%)"
    )
    [chunk] = chunk_prose(text)
    assert chunk.startswith("Visual Chart And Infographic Data: The chart titled Adani Portfolio")
    assert "Under Energy & Utility: AGEL Renewables (62.43%) AESL T&D (71.19%)" in chunk
    assert "Under Other: NDTV⁶ (64.71%) GCC (100%)" in chunk


def test_loose_chart_labels_are_not_chained_as_headings():
    text = "## OCR Text\nResults at glance\nTotal Income\nEBITDA\nPBT\n49,263 17,287 31,976 44,281\nH1-25\nH1-26"
    [chunk] = chunk_prose(text)
    assert ">" not in chunk
    assert "Total Income EBITDA PBT 49,263" in chunk


TABLE = (
    "| Particulars | Q2 FY25 | Q2 FY26 |\n|---|---|---|\n| Total Income | 23,196 | 21,844 |\n| EBITDA | 4,354 | 3,902 |"
)


def test_vlm_absence_and_styling_sentences_are_filler():
    assert is_filler("No charts, graphs, maps, icons, legends, or diagrams detected.")
    assert is_filler("The page contains a single structured table with a dark blue header and alternating row shading.")
    assert is_filler("No table detected.")
    assert not is_filler("No dividend was declared for H1 FY26.")
    assert not is_filler("The page features a pie chart of 140.1 MMTPA peak capacity.")


def test_filler_only_section_produces_no_chunk():
    text = (
        "## Visual, Chart, And Infographic Data\nNo charts, graphs, maps, icons, or diagrams are present on this page."
    )
    assert chunk_prose(text) == []


def test_table_caption_from_vlm_heading_and_unit_line():
    analysis = f"## Tables\n### Table 1: Consolidated Financial Highlights\n{TABLE}"
    assert extract_captioned_tables(analysis)[0][0] == "Consolidated Financial Highlights"
    ocr_text = f"Consolidated Financial Highlights\n\n(Rs. in crore)\n\n{TABLE}"
    assert extract_captioned_tables(ocr_text)[0][0] == "Consolidated Financial Highlights (Rs. in crore)"


def test_note_line_is_not_a_caption():
    assert extract_captioned_tables(f"Note: 1. PAT attributable to owners\n{TABLE}")[0][0] == ""


def test_chunk_page_captions_table_adds_unit_and_drops_ocr_duplicate():
    pdf_text = "Consolidated Financial Highlights\n(Rs. in crore)\nTotal Income\n23,196\n21,844"
    analysis = f"## Tables\n### Table 1: Consolidated Financial Highlights\n{TABLE}"
    ocr_subset = "| Particulars | Q2 FY25 |\n|---|---|\n| Total Income | 23,196 |"
    chunks = chunk_page(pdf_text + "\n\n" + analysis, [ocr_subset])
    tables = [c for k, c in chunks if k == "table"]
    assert len(tables) == 1  # the GLM-OCR table is inside the VLM table
    assert tables[0].startswith("Table: Consolidated Financial Highlights (Rs. in crore)\n| Particulars |")
    assert not any("23,196" in c for k, c in chunks if k == "text")  # PDF-text row residue dropped


def test_captionless_table_borrows_caption_from_overlapping_table():
    wide = TABLE.replace("Q2 FY26 |", "Q2 FY26 | Note |").replace("|---|---|---|", "|---|---|---|---|")
    wide = wide.replace("21,844 |", "21,844 | a |").replace("3,902 |", "3,902 | b |")
    chunks = chunk_page(f"## Tables\n### Table 1: Financials\n{TABLE}", [wide])
    [table] = [c for k, c in chunks if k == "table"]  # the captioned table is inside the wider one
    assert table.startswith("Table: Financials\n") and "| Note |" in table


def test_small_sections_are_packed_into_one_chunk():
    text = "ROADS\nConstruction rose to 456.1 lane km.\n\nMINING SERVICES\nDispatch rose to 10.5 MMT in Q2."
    assert chunk_prose(text) == [
        "ROADS: Construction rose to 456.1 lane km. MINING SERVICES: Dispatch rose to 10.5 MMT in Q2."
    ]


def test_page_furniture_removed_from_every_page():
    footer = "Adani Enterprises Ltd (CIN No : L51100GJ1993PLC019067)"
    topics = ["Airports traffic grew", "Roads construction rose", "Mining dispatch rose", "Data center progressed"]
    pages = [
        f"{footer}\n{t}.\nHome outline   Hamburgersolid fill   Menu Icon with {i}" for i, t in enumerate(topics, 1)
    ]
    unsorted = [
        f"{footer}\n{t}.\nHome outline\nHamburger Menu Icon with\nsolid fill\n{i}" for i, t in enumerate(topics, 1)
    ]
    assert strip_page_furniture(pages, unsorted) == [f"{t}." for t in topics]


def test_page_title_and_context_header():
    assert page_title("AEL : Primary Industry\nMining Services Portfolio") == "AEL : Primary Industry"
    assert page_title("“With disciplined execution and strategic diversification, AEL continues to\nmore") == ""
    assert context_header("AEL_Earnings_Presentation_Q2-FY26_copy", 20, "AEL : Primary Industry") == (
        "AEL Earnings Presentation Q2-FY26, page 20 - AEL : Primary Industry"
    )
