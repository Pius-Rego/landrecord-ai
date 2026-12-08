"""Reproducible benchmark CLI (Papers [3], [6], [10]): measures Field Accuracy, Coverage, CER, WER, and Processing Time.
Usage: .venv/bin/python scripts/evaluate.py
"""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import make_sample
from app.pipeline.extract import extract_fields
from app.pipeline.metrics import evaluate_fields
from app.pipeline.ocr import ocr_image
from app.pipeline.preprocess import preprocess

GROUND_TRUTH = {
    "district": "Bengaluru Urban",
    "tehsil": "Bengaluru North",
    "village": "Jakkur",
    "survey_number": "45/2",
    "khata_number": "118/3",
    "owner_name": "Ramesh Gowda",
    "plot_area": "2 acres 10 guntas",
    "land_classification": "Dry",
    "ownership_type": "Absolute owner",
    "mutation_number": "MR 17/2019",
    "mutation_date": "2019-03-14",
    "registration_number": "2231/2018",
    "registration_date": "2018-11-02",
}


def run_benchmark():
    cases = [
        ("Clean Synthetic RTC", False, False),
        ("Skewed Synthetic RTC", True, False),
        ("Skewed + Noisy RTC", True, True),
    ]
    print(f"{'Scenario':24s} | {'Acc':>6s} | {'Cov':>6s} | {'CER':>6s} | {'WER':>6s} | {'Time':>7s}")
    print("-" * 70)
    with tempfile.TemporaryDirectory() as td:
        for name, skew, noisy in cases:
            p = make_sample.make(str(Path(td) / f"{name}.png"), skew=skew, noisy=noisy)
            t0 = time.perf_counter()
            gray = preprocess(cv2.imread(p))
            lines = ocr_image(gray, 1)
            found = {k: e.value for k, e in extract_fields(lines).items()}
            ms = int((time.perf_counter() - t0) * 1000)
            m = evaluate_fields(found, GROUND_TRUTH)
            print(
                f"{name:24s} | {m['field_accuracy']*100:5.1f}% | {m['extraction_coverage']*100:5.1f}% "
                f"| {m['cer']*100:5.1f}% | {m['wer']*100:5.1f}% | {ms:5d}ms"
            )


if __name__ == "__main__":
    run_benchmark()
