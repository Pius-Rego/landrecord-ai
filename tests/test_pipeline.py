from app.pipeline.areas import area_to_sqm, parse_area_details
from app.pipeline.extract import extract_fields, normalize_date
from app.pipeline.ocr import OcrLine


def L(text, conf=0.95):
    return OcrLine(text, conf, [0, 0, 10, 10])


def test_two_labels_on_one_line():
    ex = extract_fields([L("District: Bengaluru Urban Taluk: Bengaluru North")])
    assert ex["district"].value == "Bengaluru Urban"
    assert ex["tehsil"].value == "Bengaluru North"


def test_label_with_value_on_next_line():
    ex = extract_fields([L("Survey Number"), L("45/2")])
    assert ex["survey_number"].value == "45/2"


def test_fuzzy_label_and_ocr_digit_fix():
    ex = extract_fields([L("Survay Numbar : 4O/2")])
    assert ex["survey_number"].value == "40/2"


def test_hindi_labels():
    ex = extract_fields([L("खसरा नंबर: 123"), L("गाँव: रामपुर")])
    assert ex["khasra_number"].value == "123"
    assert ex["village"].value == "रामपुर"


def test_kannada_labels():
    ex = extract_fields([L("ಸರ್ವೆ ನಂಬರ್: 45/2"), L("ಗ್ರಾಮ: ಯಲಹಂಕ")])
    assert ex["survey_number"].value == "45/2"
    assert ex["village"].value == "ಯಲಹಂಕ"


def test_owner_word_inside_value_is_not_a_label():
    ex = extract_fields([L("Ownership: Absolute owner")])
    assert ex["ownership_type"].value == "Absolute owner"
    assert "owner_name" not in ex


def test_prefixed_mutation_number_and_dates():
    ex = extract_fields([L("Mutation Number: MR 17/2019"), L("Mutation Date: 14/03/2019")])
    assert ex["mutation_number"].value == "MR 17/2019"
    assert ex["mutation_date"].value == "2019-03-14"
    assert normalize_date("31-12-2020") == "2020-12-31"


def test_area_parsing_and_unit_consistency():
    assert round(area_to_sqm("2 acres 10 guntas")) == round(2 * 4046.8564224 + 10 * 101.17141056)
    assert round(area_to_sqm("2-10", "acre_gunta")) == round(2 * 4046.8564224 + 10 * 101.17141056)
    assert area_to_sqm("1.5 hectares") == 15000
    assert area_to_sqm("1200 sq ft") == round(1200 * 0.09290304, 6) or abs(area_to_sqm("1200 sq ft") - 111.48) < 0.1
    assert area_to_sqm("n/a") is None

    # Unit consistency checks
    _, _, w_ok = parse_area_details("2 acres 10 guntas", "acre_gunta")
    assert w_ok == []
    _, _, w_overflow = parse_area_details("2 acres 45 guntas", "acre_gunta")
    assert any("40 guntas" in m for m in w_overflow)
    _, _, w_missing_unit = parse_area_details("2.5", "acre_gunta")
    assert any("missing an explicit unit" in m for m in w_missing_unit)
    _, _, w_nonstd = parse_area_details("1200 sq ft", "acre_gunta")
    assert any("standard acre/gunta" in m for m in w_nonstd)
