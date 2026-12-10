from powermind_rag.chunking import chunk_page, chunk_prose, chunk_table, extract_tables, split_sentences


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

