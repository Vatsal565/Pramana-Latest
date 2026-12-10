from powermind_rag.ingest import analysis_for_index

ANALYSIS = (
    "## Page Summary\nResults at glance.\n\n"
    "## OCR Text\nTotal Income EBITDA PBT 49,263 17,287 31,976 44,281\n\n"
    "## Visual, Chart, And Infographic Data\nH1-26: Total 44,281\n\n## Tables\nNo table detected."
)


def test_vlm_ocr_section_dropped_when_pdf_has_text():
    kept = analysis_for_index(ANALYSIS, "word " * 40)
    assert "49,263 17,287" not in kept
    assert "## Page Summary" in kept and "H1-26: Total 44,281" in kept and "## Tables" in kept


def test_vlm_ocr_section_kept_for_image_only_pages():
    assert analysis_for_index(ANALYSIS, "Thank you") == ANALYSIS
