from app.pipeline.areas import area_to_sqm, parse_area_details
from app.pipeline.extract import detect_document_type, extract_fields, extract_table_rows, normalize_date
from app.pipeline.metrics import cer, evaluate_fields, wer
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


def test_formal_cer_wer_and_coverage_metrics():
    assert cer("Ramesh Gowda", "Ramesh Gowda") == 0.0
    assert cer("Ramesh M Gowda", "Ramesh Gowda") > 0.0
    assert wer("2 acres 10 guntas", "2 acres 10 guntas") == 0.0
    assert wer("2 acres 12 guntas", "2 acres 10 guntas") == 0.25
    res = evaluate_fields(
        {"survey_number": "45/2", "owner_name": "Ramesh Gowda", "village": ""},
        {"survey_number": "45/2", "owner_name": "Ramesh M Gowda", "village": "Jakkur"},
    )
    assert res["evaluated_fields"] == 3
    assert round(res["extraction_coverage"], 2) == 0.67
    assert round(res["field_accuracy"], 2) == 0.33
    assert res["cer"] > 0 and res["wer"] > 0


def test_tabular_joint_holder_extraction():
    sample = (
        "ವಡ್ಡರಮುನಿವೆಂಕಟಪ್ಪ 0.00.00.00 | 80 RR 513 MR 18/96-97\n"
        "ಸಿ ಬಾಬುರೆಡ್ಡಿ ಬಿನ್ ಚಿನ್ನಪ್ಪ 0.00.00.00 | 80\n"
        "ನಾರಾಯಣ ಬಿನ್ ಎಂ ಗೋಪಾಲರೆಡ್ಡಿ ಮೇಲಿನ ಜಂಟಿ\n"
    )
    rows = extract_table_rows(sample)
    assert len(rows) >= 3
    assert any("ಬಾಬುರೆಡ್ಡಿ ಬಿನ್ ಚಿನ್ನಪ್ಪ" in r["holder_name"] for r in rows)
    assert any("Joint holder" in r["share_note"] for r in rows)


def test_document_type_classification_and_deed_extraction():
    assert detect_document_type("RECORD OF RIGHTS, TENANCY AND CROPS (RTC)\nKhata Number: 118") == "rtc"
    assert detect_document_type("ABSOLUTE SALE DEED\nVendor: A\nVendee: B\nSale Consideration: Rs. 25,00,000") == "sale_deed"
    assert detect_document_type("INDIA NON JUDICIAL\nAGREEMENT OF SALE\nOffice of the Sub-Registrar, Devanahalli") == "registration_agreement"

    deed_lines = [
        L("ABSOLUTE SALE DEED"),
        L("Registration Number: BNG-1-04521-2024"),
        L("Registration Date: 18/06/2024"),
        L("Sub-Registrar Office: Sub-Registrar Yelahanka"),
        L("Seller Name: Mahesh Kumar"),
        L("Buyer Name: Anita Rao"),
        L("Survey Number: 78/4"),
        L("Village: Yelahanka"),
        L("District: Bengaluru Urban"),
        L("Total Area: 1 acre 20 guntas"),
        L("Sale Consideration: Rs. 45,00,000/-"),
        L("Stamp Duty: Rs. 2,25,000/-"),
        L("Witnesses: Suresh Babu, Kavitha Devi"),
    ]
    ex = extract_fields(deed_lines)
    assert ex["seller_name"].value == "Mahesh Kumar"
    assert ex["buyer_name"].value == "Anita Rao"
    assert ex["owner_name"].value == "Anita Rao"
    assert ex["consideration_amount"].value == "Rs. 45,00,000"
    assert ex["stamp_duty"].value == "Rs. 2,25,000"
    assert "Yelahanka" in ex["sub_registrar_office"].value
    assert ex["registration_number"].value == "BNG-1-04521-2024"
    assert ex["registration_date"].value == "2024-06-18"
    assert "Suresh Babu" in ex["witness_names"].value


def test_historical_archival_register_classification_and_extraction():
    archival_lines = [
        L("Land Records during 1875-76"),
        L("ಭೂಮಿಯ ರಜಿಸ್ಟರ ಮೌಜೆ ಹುಲಕೋಟಿ ತಾಲೂಕ ಗದಗ ಜಿಲ್ಲಾ ಧಾರವಾಡ"),
        L("ಗ್ರಾಮ ನಮೂನೆ ನಂಬರು ೧ ಸನೆ 1875-76"),
    ]
    raw = "\n".join(l.text for l in archival_lines)
    assert detect_document_type(raw) == "historical_register"
    ex = extract_fields(archival_lines)
    assert ex["record_year"].value == "1875-76"
    assert "Village Form No. 1" in ex["form_type"].value
    assert ex["tehsil"].value == "Gadag"
    assert ex["district"].value == "Dharwad"
    assert ex["village"].value == "ಹುಲಕೋಟಿ"
