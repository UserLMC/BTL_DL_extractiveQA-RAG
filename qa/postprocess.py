import collections
from typing import Dict, List, Tuple
import numpy as np


def _masked_log_softmax(logits: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Chuẩn hóa log-softmax chỉ trên các vị trí hợp lệ (CLS + context)."""
    masked = np.where(valid_mask, logits.astype(np.float64), -1e9)
    shifted = masked - np.max(masked)
    log_z = np.log(np.sum(np.where(valid_mask, np.exp(shifted), 0.0)) + 1e-12)
    return shifted - log_z


def postprocess_qa_predictions(
    examples: List[Dict],
    features: List[Dict],
    raw_predictions: Tuple[np.ndarray, np.ndarray],
    n_best_size: int = 20,
    max_answer_length: int = 80,
) -> Tuple[Dict[str, str], Dict[str, float], Dict[str, List[Dict]]]:
    """
    Hậu xử lý start_logits và end_logits thành span tốt nhất và null_score_diff:
    - Chuẩn hóa log-softmax trên (CLS + context) để so sánh công bằng giữa các cửa sổ trượt.
    - Tính `window_null_diff = null_score_w - span_score_w` ngay trong từng cửa sổ,
      rồi chọn ứng viên có `window_null_diff` nhỏ nhất (tự tin có đáp án nhất).
    """
    all_start_logits, all_end_logits = raw_predictions
    assert len(features) == len(all_start_logits) == len(all_end_logits), (
        "Số lượng features và logits không khớp nhau!"
    )

    features_per_example = collections.defaultdict(list)
    for feat_idx, feat in enumerate(features):
        features_per_example[str(feat["example_id"])].append(feat_idx)

    best_non_null_predictions: Dict[str, str] = {}
    null_score_diffs: Dict[str, float] = {}
    nbest_predictions: Dict[str, List[Dict]] = {}

    for example in examples:
        qid = str(example["id"])
        context = example["context"]
        valid_answers = []

        for feat_idx in features_per_example.get(qid, []):
            start_logits = np.asarray(all_start_logits[feat_idx], dtype=np.float64)
            end_logits = np.asarray(all_end_logits[feat_idx], dtype=np.float64)
            offsets = features[feat_idx]["offset_mapping"]
            cls_index = int(features[feat_idx]["cls_index"])

            ctx_mask = np.array([o[0] >= 0 for o in offsets], dtype=bool)
            valid_mask = ctx_mask.copy()
            valid_mask[cls_index] = True

            s_scores = _masked_log_softmax(start_logits, valid_mask)
            e_scores = _masked_log_softmax(end_logits, valid_mask)
            feature_null_score = float(s_scores[cls_index] + e_scores[cls_index])

            # Chỉ lấy top n_best_size từ các token thuộc context
            ctx_indices = np.flatnonzero(ctx_mask)
            if ctx_indices.size == 0:
                continue
            k = min(n_best_size, int(ctx_indices.size))
            start_indexes = ctx_indices[np.argsort(s_scores[ctx_indices])[-1 : -k - 1 : -1]].tolist()
            end_indexes = ctx_indices[np.argsort(e_scores[ctx_indices])[-1 : -k - 1 : -1]].tolist()

            for start_index in start_indexes:
                for end_index in end_indexes:
                    if end_index < start_index or (end_index - start_index + 1) > max_answer_length:
                        continue
                    start_char, end_char = offsets[start_index][0], offsets[end_index][1]
                    text = context[start_char:end_char].strip()
                    if not text:
                        continue
                    span_score = float(s_scores[start_index] + e_scores[end_index])
                    valid_answers.append(
                        {
                            "score": span_score,
                            "window_null_diff": float(feature_null_score - span_score),
                            "text": text,
                            "start_char": start_char,
                            "end_char": end_char,
                        }
                    )

        # Sắp xếp ứng viên theo window_null_diff tăng dần (tự tin nhất lên đầu) và lọc trùng
        valid_answers.sort(key=lambda x: x["window_null_diff"])
        unique_answers, seen = [], set()
        for ans in valid_answers:
            if ans["text"] not in seen:
                seen.add(ans["text"])
                unique_answers.append(ans)
            if len(unique_answers) >= n_best_size:
                break

        if unique_answers:
            best_non_null_predictions[qid] = unique_answers[0]["text"]
            null_score_diffs[qid] = unique_answers[0]["window_null_diff"]
        else:
            best_non_null_predictions[qid] = ""
            null_score_diffs[qid] = 1e6

        nbest_predictions[qid] = unique_answers

    return best_non_null_predictions, null_score_diffs, nbest_predictions


def apply_null_threshold(
    predictions: Dict[str, str],
    null_score_diffs: Dict[str, float],
    null_threshold: float,
) -> Dict[str, str]:
    """Ép dự đoán về chuỗi rỗng '' nếu null_score_diff vượt ngưỡng đã chọn trên validation."""
    return {
        qid: ("" if null_score_diffs.get(qid, -1e9) > null_threshold else pred)
        for qid, pred in predictions.items()
    }
