from src.ingestion.chunker import _build_context_header, _split_long_block, chunk_parsed_pages


SAMPLE_LEGAL_PAGES = [
    {
        "page_number": 7,
        "text": (
            "CHAPTER II OBLIGATIONS OF DATA FIDUCIARY\n"
            "8. General obligations of Data Fiduciary.\n"
            "A Data Fiduciary shall protect personal data in its possession by taking "
            "reasonable security safeguards to prevent personal data breach.\n"
            "9. Processing of personal data of children.\n"
            "The Data Fiduciary shall, before processing any personal data of a child, "
            "obtain verifiable consent of the parent or lawful guardian."
        ),
    }
]


def test_splits_on_section_boundaries():
    chunks = chunk_parsed_pages(
        pages=SAMPLE_LEGAL_PAGES,
        doc_id="dpdp_act_2023",
        doc_title="Digital Personal Data Protection Act, 2023",
        regulator="MeitY",
        effective_date="2023-08-11",
    )
    # Chapter+Section 8 should stay separate from Section 9
    assert len(chunks) == 2
    assert chunks[0].section_ref == "Section 8"
    assert chunks[1].section_ref == "Section 9"
    assert chunks[0].parent_heading == "CHAPTER II OBLIGATIONS OF DATA FIDUCIARY"
    assert chunks[1].parent_heading == "CHAPTER II OBLIGATIONS OF DATA FIDUCIARY"


def test_prepends_contextual_header():
    chunks = chunk_parsed_pages(
        pages=SAMPLE_LEGAL_PAGES,
        doc_id="dpdp_act_2023",
        doc_title="Digital Personal Data Protection Act, 2023",
        regulator="MeitY",
    )
    expected_prefix = (
        "[Source: Digital Personal Data Protection Act, 2023 | "
        "Regulator: MeitY | CHAPTER II OBLIGATIONS OF DATA FIDUCIARY | Section 8 | Page 7]"
    )
    assert chunks[0].text.startswith(expected_prefix)
    assert chunks[0].chunk_id == "dpdp_act_2023_p07_c01"
    assert chunks[1].chunk_id == "dpdp_act_2023_p07_c02"


def test_split_long_block_with_overlap():
    long_text = " ".join([f"clause{i}" for i in range(600)])
    parts = _split_long_block(long_text, max_tokens=200, overlap_tokens=40)
    assert len(parts) > 1
    # Ensure overlap actually carries trailing words into the next chunk
    last_words_first = set(parts[0].split()[-15:])
    first_words_second = set(parts[1].split()[:30])
    assert len(last_words_first.intersection(first_words_second)) > 0


def test_build_context_header_omits_missing_optional_fields():
    header = _build_context_header(
        doc_title="RBI KYC",
        regulator="RBI",
        parent_heading=None,
        section_ref="Section 38",
        page_number=2,
    )
    assert header == "[Source: RBI KYC | Regulator: RBI | Section 38 | Page 2]"