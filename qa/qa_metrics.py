import collections
import string
import unicodedata
from typing import Dict, List, Optional, Tuple


def normalize_answer(text: str) -> str:
    """Chuẩn hóa tiếng Việt: Unicode NFC -> chữ thường -> bỏ dấu câu -> gộp khoảng trắng."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).lower()
    cleaned = [
        " " if (ch in string.punctuation or unicodedata.category(ch).startswith("P")) else ch
        for ch in text
    ]
    return " ".join("".join(cleaned).split())


def get_tokens(text: str) -> List[str]:
    return normalize_answer(text).split() if text else []


def compute_exact(a_gold: str, a_pred: str) -> float:
    return float(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    if not gold_toks or not pred_toks:
        return float(gold_toks == pred_toks)

    num_same = sum((collections.Counter(gold_toks) & collections.Counter(pred_toks)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]) -> float:
    if not ground_truths:
        return metric_fn("", prediction)
    return max(metric_fn(gt, prediction) for gt in ground_truths)


def _extract_gold_answers(sample: Dict) -> List[str]:
    if sample.get("is_impossible", False):
        return []
    raw_ans = sample.get("answers", {})
    if isinstance(raw_ans, dict):
        return [t for t in raw_ans.get("text", []) if normalize_answer(t)]
    if isinstance(raw_ans, list):
        return [a["text"] for a in raw_ans if normalize_answer(a.get("text", ""))]
    return []


def evaluate_qa(
    samples: List[Dict],
    predictions: Dict[str, str],
    null_score_diff: Optional[Dict[str, float]] = None,
    null_threshold: float = 0.0,
) -> Dict[str, float]:
    """Tính EM và F1 cho toàn tập (All), HasAns và NoAns."""
    exact_scores, f1_scores = {}, {}
    has_ans_qids, no_ans_qids = [], []

    for sample in samples:
        qid = str(sample["id"])
        golds = _extract_gold_answers(sample)
        (no_ans_qids if not golds else has_ans_qids).append(qid)

        pred = predictions.get(qid, "")
        if null_score_diff is not None and null_score_diff.get(qid, -1e9) > null_threshold:
            pred = ""

        exact_scores[qid] = metric_max_over_ground_truths(compute_exact, pred, golds)
        f1_scores[qid] = metric_max_over_ground_truths(compute_f1, pred, golds)

    total = len(exact_scores)
    if total == 0:
        return {"EM": 0.0, "F1": 0.0, "total": 0}

    results = {
        "EM": round(100.0 * sum(exact_scores.values()) / total, 2),
        "F1": round(100.0 * sum(f1_scores.values()) / total, 2),
        "total": total,
    }
    if has_ans_qids:
        n = len(has_ans_qids)
        results["HasAns_EM"] = round(100.0 * sum(exact_scores[q] for q in has_ans_qids) / n, 2)
        results["HasAns_F1"] = round(100.0 * sum(f1_scores[q] for q in has_ans_qids) / n, 2)
        results["HasAns_total"] = n
    if no_ans_qids:
        n = len(no_ans_qids)
        results["NoAns_EM"] = round(100.0 * sum(exact_scores[q] for q in no_ans_qids) / n, 2)
        results["NoAns_F1"] = round(100.0 * sum(f1_scores[q] for q in no_ans_qids) / n, 2)
        results["NoAns_total"] = n

    return results


def find_best_null_threshold(
    val_samples: List[Dict],
    predictions: Dict[str, str],
    null_score_diff: Dict[str, float],
) -> Tuple[float, float]:
    """Quét chính xác toàn bộ ngưỡng null trên tập Validation trong O(N log N) để tối ưu F1."""
    if not val_samples or not null_score_diff:
        return 0.0, 0.0

    rows = []
    for sample in val_samples:
        qid = str(sample["id"])
        golds = _extract_gold_answers(sample)
        s_span = metric_max_over_ground_truths(compute_f1, predictions.get(qid, ""), golds)
        s_null = 1.0 if not golds else 0.0
        rows.append((float(null_score_diff.get(qid, 0.0)), s_span, s_null))

    rows.sort(key=lambda x: x[0])
    total = len(rows)

    # Khởi đầu: ngưỡng < min(diff) nên mọi câu đều dự đoán "" (NoAns)
    cur_sum = sum(r[2] for r in rows)
    best_thresh = rows[0][0] - 1.0
    best_f1 = 100.0 * cur_sum / total

    # Quét tăng dần: khi ngưỡng đi qua d, các câu có diff == d chuyển từ NoAns sang span
    i = 0
    while i < total:
        d = rows[i][0]
        while i < total and rows[i][0] == d:
            cur_sum += rows[i][1] - rows[i][2]
            i += 1
        f1 = 100.0 * cur_sum / total
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = d

    return float(best_thresh), round(best_f1, 2)
