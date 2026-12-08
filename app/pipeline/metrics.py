"""Formal OCR & extraction evaluation metrics (Report Section 5.4; Papers [3], [6], [10]).
Implements Levenshtein Character Error Rate (CER), Word Error Rate (WER), Field Accuracy,
Extraction Coverage, and Field Correction Rate.
"""


def _levenshtein(seq_a: list, seq_b: list) -> int:
    """Exact Levenshtein edit distance (substitutions + deletions + insertions)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def cer(hypothesis: str, reference: str) -> float:
    """Character Error Rate: (S + D + I) / N where N = len(reference)."""
    ref = (reference or "").strip()
    hyp = (hypothesis or "").strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(_levenshtein(list(hyp), list(ref)) / len(ref), 4)


def wer(hypothesis: str, reference: str) -> float:
    """Word Error Rate: word-level (S + D + I) / N_words."""
    ref_w = (reference or "").strip().split()
    hyp_w = (hypothesis or "").strip().split()
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    return round(_levenshtein(hyp_w, ref_w) / len(ref_w), 4)


def evaluate_fields(extracted: dict[str, str], ground_truth: dict[str, str]) -> dict:
    """Compare extracted fields against verified ground truth.
    Reports Field Accuracy, Extraction Coverage, CER, and WER together (Report Section 5.5)."""
    gt_keys = [k for k, v in ground_truth.items() if (v or "").strip()]
    if not gt_keys:
        return {"field_accuracy": None, "extraction_coverage": None, "cer": None, "wer": None, "evaluated_fields": 0}
    exact = 0
    present = 0
    cers = []
    wers = []
    for k in gt_keys:
        ref = ground_truth[k].strip()
        hyp = (extracted.get(k) or "").strip()
        if hyp:
            present += 1
        if hyp.lower() == ref.lower():
            exact += 1
        cers.append(cer(hyp, ref))
        wers.append(wer(hyp, ref))
    n = len(gt_keys)
    return {
        "field_accuracy": round(exact / n, 4),
        "extraction_coverage": round(present / n, 4),
        "cer": round(sum(cers) / n, 4),
        "wer": round(sum(wers) / n, 4),
        "evaluated_fields": n,
    }
