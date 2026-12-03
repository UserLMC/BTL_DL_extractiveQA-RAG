import unittest
import unicodedata
import numpy as np
from qa.postprocess import postprocess_qa_predictions
from qa.qa_metrics import (
    normalize_answer,
    compute_exact,
    compute_f1,
    evaluate_qa,
    find_best_null_threshold,
)


class TestQAMetrics(unittest.TestCase):
    def test_unicode_nfc_normalization(self):
        s_nfc = unicodedata.normalize("NFC", "Đại học Quốc gia Hà Nội")
        s_nfd = unicodedata.normalize("NFD", "Đại học Quốc gia Hà Nội")
        self.assertNotEqual(s_nfc, s_nfd)
        self.assertEqual(normalize_answer(s_nfc), normalize_answer(s_nfd))
        self.assertEqual(compute_exact(s_nfc, s_nfd), 1.0)

    def test_punctuation_and_case(self):
        gold = "“Quyết định số 3626/QĐ-ĐHQGHN”."
        pred = "quyết định số 3626 qđ đhqghn"
        self.assertEqual(compute_exact(gold, pred), 1.0)
        self.assertEqual(compute_f1(gold, pred), 1.0)

    def test_hand_calculated_f1(self):
        gold = "Đại học Quốc gia Hà Nội"
        pred = "trường Đại học Quốc gia"
        self.assertEqual(compute_exact(gold, pred), 0.0)
        self.assertAlmostEqual(compute_f1(gold, pred), 8.0 / 11.0, places=5)

    def test_no_answer_handling(self):
        self.assertEqual(compute_exact("", ""), 1.0)
        self.assertEqual(compute_f1("", ""), 1.0)
        self.assertEqual(compute_exact("", "20 tín chỉ"), 0.0)
        self.assertEqual(compute_f1("", "20 tín chỉ"), 0.0)

    def test_evaluate_qa_and_threshold(self):
        samples = [
            {"id": "q1", "is_impossible": False, "answers": {"text": ["Hà Nội"]}},
            {"id": "q2", "is_impossible": True, "answers": {"text": []}},
        ]
        preds = {"q1": "hà nội.", "q2": "đáp án bừa"}
        diffs = {"q1": -1.5, "q2": 1.2}

        best_th, best_f1 = find_best_null_threshold(samples, preds, diffs)
        self.assertEqual(best_f1, 100.0)
        res = evaluate_qa(samples, preds, null_score_diff=diffs, null_threshold=best_th)
        self.assertEqual(res["EM"], 100.0)
        self.assertEqual(res["F1"], 100.0)

    def test_postprocess_multi_window(self):
        context = "Đại học Quốc gia Hà Nội thành lập năm 1993."
        s_1993 = context.index("1993")
        examples = [{"id": "q1", "context": context}]
        features = [
            {"example_id": "q1", "cls_index": 0, "offset_mapping": [(-1, -1), (-1, -1), (0, 7), (8, 16)]},
            {"example_id": "q1", "cls_index": 0, "offset_mapping": [(-1, -1), (-1, -1), (s_1993, s_1993 + 4), (s_1993 + 4, s_1993 + 5)]},
        ]
        # Cửa sổ 0 có CLS > span (dù raw logit lớn hơn), cửa sổ 1 có span "1993" > CLS
        logits = np.array([[12.0, 20.0, 8.0, 7.0], [-2.0, 15.0, 4.0, -3.0]])
        preds, diffs, _ = postprocess_qa_predictions(examples, features, (logits, logits), n_best_size=5, max_answer_length=10)
        self.assertEqual(preds["q1"], "1993")
        self.assertLess(diffs["q1"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
