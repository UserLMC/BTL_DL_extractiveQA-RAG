import argparse
import inspect
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from qa.postprocess import apply_null_threshold, postprocess_qa_predictions
from qa.preprocess import ViQuADDataset, convert_samples_to_features
from qa.qa_metrics import (
    compute_exact,
    compute_f1,
    evaluate_qa,
    find_best_null_threshold,
    metric_max_over_ground_truths,
    normalize_answer,
)


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ddp_barrier() -> None:
    """Đồng bộ các process khi chạy đa GPU DDP (no-op trên 1 GPU / DataParallel)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def predict_logits(
    model, dataset: ViQuADDataset, batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """
    Suy luận lấy (start_logits, end_logits, avg_loss) trong 1 lần forward duy nhất.
    - Hỗ trợ cả `token_type_ids` (mBERT, ELECTRA, DeBERTa...).
    - Nếu dataset có `start_positions`/`end_positions`, tính kèm luôn `avg_loss`.
    """
    unwrapped = model.module if hasattr(model, "module") else model
    was_training = unwrapped.training
    device = next(unwrapped.parameters()).device
    unwrapped.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    starts, ends = [], []
    loss_sum, n_samples = 0.0, 0

    with torch.no_grad():
        for batch in loader:
            model_inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
            }
            if "token_type_ids" in batch:
                model_inputs["token_type_ids"] = batch["token_type_ids"].to(device)
            if "start_positions" in batch and "end_positions" in batch:
                model_inputs["start_positions"] = batch["start_positions"].to(device)
                model_inputs["end_positions"] = batch["end_positions"].to(device)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                out = unwrapped(**model_inputs)

            starts.append(out.start_logits.float().cpu().numpy())
            ends.append(out.end_logits.float().cpu().numpy())
            if out.loss is not None:
                bs = int(model_inputs["input_ids"].size(0))
                loss_sum += float(out.loss.item()) * bs
                n_samples += bs

    if was_training:
        unwrapped.train()

    avg_loss = round(loss_sum / n_samples, 4) if n_samples > 0 else None
    return np.concatenate(starts, axis=0), np.concatenate(ends, axis=0), avg_loss


class SaveBestByValF1Callback(TrainerCallback):
    """
    Cuối mỗi epoch: chạy 1 lần forward duy nhất lấy cả eval_loss lẫn logits,
    chấm Val EM / F1 + chọn ngưỡng null và lưu `best_model/` khi Val F1 đạt đỉnh mới.
    """

    def __init__(self, tokenizer, val_samples, val_features, val_dataset, output_dir, tb_dir, args):
        self.tokenizer = tokenizer
        self.val_samples = val_samples
        self.val_features = val_features
        self.val_dataset = val_dataset
        self.best_model_dir = os.path.join(output_dir, "best_model")
        self.history_path = os.path.join(output_dir, "epoch_history.json")
        self.tb_dir = tb_dir
        self.args = args
        self.best_f1 = -1.0
        self.best_epoch = 0.0
        self.history: List[Dict] = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        _ddp_barrier()
        if state.is_world_process_zero and model is not None:
            start_l, end_l, eval_loss = predict_logits(
                model, self.val_dataset, batch_size=self.args.batch_size * 2
            )
            preds, diffs, _ = postprocess_qa_predictions(
                self.val_samples, self.val_features, (start_l, end_l),
                n_best_size=self.args.n_best_size,
                max_answer_length=self.args.max_answer_length,
            )
            best_th, _ = find_best_null_threshold(self.val_samples, preds, diffs)
            val_m = evaluate_qa(self.val_samples, preds, diffs, null_threshold=best_th)

            epoch = round(float(state.epoch or 0.0), 2)
            step = int(state.global_step)
            is_best = val_m["F1"] > self.best_f1
            print(
                f"\n[Epoch {epoch:.1f}] eval_loss={eval_loss} | "
                f"Val EM={val_m['EM']:.2f} | Val F1={val_m['F1']:.2f} | "
                f"HasAns_F1={val_m.get('HasAns_F1', 0):.2f} | NoAns_EM={val_m.get('NoAns_EM', 0):.2f} | "
                f"tau={best_th:+.4f}" + (" *BEST*" if is_best else "")
            )

            # Ghi trực tiếp eval_loss & các chỉ số Val QA lên TensorBoard
            writer = SummaryWriter(log_dir=self.tb_dir)
            if eval_loss is not None:
                writer.add_scalar("val/eval_loss", eval_loss, step)
            for key in ("EM", "F1", "HasAns_F1", "NoAns_EM"):
                if key in val_m:
                    writer.add_scalar(f"val/{key}", val_m[key], step)
            writer.add_scalar("val/tau", float(best_th), step)
            writer.close()

            self.history.append({
                "epoch": epoch,
                "global_step": step,
                "eval_loss": eval_loss,
                "best_null_threshold": round(best_th, 6),
                "val_metrics_tuned": val_m,
            })
            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump(self.history, f, ensure_ascii=False, indent=2)

            if is_best:
                self.best_f1 = val_m["F1"]
                self.best_epoch = epoch
                unwrapped = model.module if hasattr(model, "module") else model
                os.makedirs(self.best_model_dir, exist_ok=True)
                unwrapped.save_pretrained(self.best_model_dir)
                self.tokenizer.save_pretrained(self.best_model_dir)
                print(f"[INFO] Đã lưu best_model (Val F1={self.best_f1:.2f}) -> {self.best_model_dir}")

        _ddp_barrier()
        return control


def save_detailed_predictions(samples, raw_preds, final_preds, null_diffs, output_path: str) -> None:
    """Lưu dự đoán từng câu trên tập Test để chạy qa/error_analysis.py."""
    records = []
    for s in samples:
        qid = str(s["id"])
        is_imp = bool(s.get("is_impossible", False))
        golds = [] if is_imp else [t for t in s.get("answers", {}).get("text", []) if normalize_answer(t)]
        pred = final_preds.get(qid, "")
        records.append({
            "id": qid,
            "question": s["question"],
            "context": s["context"],
            "is_impossible": is_imp or not golds,
            "gold_answers": golds,
            "raw_span_pred": raw_preds.get(qid, ""),
            "final_pred": pred,
            "null_score_diff": round(null_diffs.get(qid, 0.0), 4),
            "em": metric_max_over_ground_truths(compute_exact, pred, golds),
            "f1": round(metric_max_over_ground_truths(compute_f1, pred, golds), 4),
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune XLM-R cho Extractive QA (UIT-ViQuAD 2.0)")
    parser.add_argument("--model_name", type=str, default=None, help="Mặc định xlm-roberta-base (hoặc best_model khi --eval_only)")
    parser.add_argument("--train_file", type=str, default="data/processed/train.jsonl")
    parser.add_argument("--val_file", type=str, default="data/processed/val.jsonl")
    parser.add_argument("--test_file", type=str, default="data/processed/test.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/xlmr_v2")
    parser.add_argument("--log_dir", type=str, default="logs/tensorboard")
    parser.add_argument("--run_name", type=str, default=None)

    # Siêu tham số huấn luyện
    parser.add_argument("--max_len", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2, help="Batch hiệu dụng = batch_size * grad_accum (8*2=16)")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--seed", type=int, default=42)

    # Hậu xử lý & ablation
    parser.add_argument("--n_best_size", type=int, default=20)
    parser.add_argument("--max_answer_length", type=int, default=80)
    parser.add_argument("--no_sliding_window", action="store_true", help="Tắt cửa sổ trượt (Ablation E2)")
    parser.add_argument("--grad_checkpointing", action="store_true", help="Tiết kiệm VRAM khi chạy bản large")
    parser.add_argument("--debug_fraction", type=float, default=1.0)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--eval_only", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    best_model_dir = os.path.join(args.output_dir, "best_model")

    # Tránh đánh giá nhầm backbone gốc chưa fine-tune khi chạy --eval_only
    if args.model_name is None:
        if args.eval_only:
            if not os.path.isdir(best_model_dir):
                raise ValueError(
                    f"Chế độ --eval_only không tìm thấy {best_model_dir}. "
                    "Hãy truyền rõ --model_name tới thư mục checkpoint cần đánh giá."
                )
            args.model_name = best_model_dir
            print(f"[INFO] --eval_only: tự động nạp checkpoint tại {best_model_dir}")
        else:
            args.model_name = "xlm-roberta-base"

    use_sw = not args.no_sliding_window
    run_name = args.run_name or f"xlmr_lr{args.lr}_ep{args.epochs}_len{args.max_len}"
    tb_dir = os.path.join(args.log_dir, run_name)
    os.makedirs(tb_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)

    # 1. Nạp dữ liệu
    train_samples = load_jsonl(args.train_file) if not args.eval_only else []
    val_samples = load_jsonl(args.val_file)
    test_samples = load_jsonl(args.test_file) if os.path.exists(args.test_file) else []
    if 0.0 < args.debug_fraction < 1.0:
        train_samples = train_samples[: max(10, int(len(train_samples) * args.debug_fraction))]
        val_samples = val_samples[: max(10, int(len(val_samples) * args.debug_fraction))]
        test_samples = test_samples[: max(10, int(len(test_samples) * args.debug_fraction))]

    # 2. Tiền xử lý sliding window
    # Lưu ý: qa/preprocess.py luôn mask offset_mapping của câu hỏi về (-1, -1) và sinh cùng số cửa sổ
    # ở cả is_training=True/False; tách rõ val_ds_eval (is_training=False) cho suy luận cuối cùng.
    val_features = convert_samples_to_features(
        val_samples, tokenizer, max_len=args.max_len, stride=args.stride,
        use_sliding_window=use_sw, is_training=(not args.eval_only),
    )
    val_ds_callback = ViQuADDataset(val_features, is_training=(not args.eval_only))
    val_ds_pred = ViQuADDataset(val_features, is_training=False)

    callback = SaveBestByValF1Callback(
        tokenizer, val_samples, val_features, val_ds_callback, args.output_dir, tb_dir, args
    )

    # 3. Huấn luyện (tắt eval_strategy của Trainer để tránh forward tập Val 2 lần mỗi epoch)
    global_step = 0
    if not args.eval_only:
        train_features = convert_samples_to_features(
            train_samples, tokenizer, max_len=args.max_len, stride=args.stride,
            use_sliding_window=use_sw, is_training=True,
        )
        train_ds = ViQuADDataset(train_features, is_training=True)
        print(f"[INFO] Features: train={len(train_features)}, val={len(val_features)}")

        os.environ["TENSORBOARD_LOGGING_DIR"] = tb_dir
        ta_kwargs = dict(
            output_dir=args.output_dir,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            fp16=torch.cuda.is_available(),
            gradient_checkpointing=args.grad_checkpointing,
            save_strategy="no",
            logging_steps=args.logging_steps,
            report_to=["tensorboard"],
            run_name=run_name,
            dataloader_num_workers=2 if torch.cuda.is_available() else 0,
            seed=args.seed,
        )
        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        ta_kwargs["eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"] = "no"
        if args.grad_checkpointing and "gradient_checkpointing_kwargs" in ta_params:
            ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        if "logging_dir" in ta_params:
            ta_kwargs["logging_dir"] = tb_dir
        if "warmup_ratio" in ta_params:
            ta_kwargs["warmup_ratio"] = args.warmup_ratio
        elif args.warmup_ratio > 0:
            n_gpu = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
            total_steps = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum * n_gpu)) * args.epochs
            ta_kwargs["warmup_steps"] = max(1, round(args.warmup_ratio * total_steps))

        trainer = Trainer(
            model=model,
            args=TrainingArguments(**ta_kwargs),
            train_dataset=train_ds,
            callbacks=[callback],
        )
        train_result = trainer.train()
        global_step = int(train_result.global_step)
        _ddp_barrier()

        # Chỉ rank 0 thực hiện đánh giá cuối cùng và ghi file kết quả
        if int(os.environ.get("RANK", "0")) != 0:
            return

        if callback.best_f1 < 0:
            trainer.save_model(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)

        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eval_model = AutoModelForQuestionAnswering.from_pretrained(best_model_dir).to(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eval_model = model.to(device)

    # 4. Đánh giá Validation & chốt ngưỡng null tối ưu
    val_s, val_e, _ = predict_logits(eval_model, val_ds_pred, batch_size=args.batch_size * 2)
    val_preds, val_diffs, _ = postprocess_qa_predictions(
        val_samples, val_features, (val_s, val_e),
        n_best_size=args.n_best_size, max_answer_length=args.max_answer_length,
    )
    val_m0 = evaluate_qa(val_samples, val_preds, val_diffs, null_threshold=0.0)
    best_th, _ = find_best_null_threshold(val_samples, val_preds, val_diffs)
    val_mt = evaluate_qa(val_samples, val_preds, val_diffs, null_threshold=best_th)
    print(f"[VAL  tau=0.0]     {val_m0}")
    print(f"[VAL  tau={best_th:+.4f}] {val_mt}")

    summary = {
        "run_name": run_name,
        "tb_log_dir": tb_dir,
        "config": vars(args),
        "best_epoch": callback.best_epoch if not args.eval_only else None,
        "best_null_threshold": best_th,
        "val_metrics_thresh_0": val_m0,
        "val_metrics_tuned": val_mt,
        "epoch_history": callback.history if not args.eval_only else [],
    }

    # 5. Đánh giá Test (dùng ngưỡng null cố định đã chốt trên Validation)
    summary_name = "eval_metrics_summary.json" if args.eval_only else "metrics_summary.json"
    pred_name = "eval_test_predictions.json" if args.eval_only else "test_predictions.json"

    if test_samples:
        test_features = convert_samples_to_features(
            test_samples, tokenizer, max_len=args.max_len, stride=args.stride,
            use_sliding_window=use_sw, is_training=False,
        )
        test_s, test_e, _ = predict_logits(
            eval_model, ViQuADDataset(test_features, is_training=False), batch_size=args.batch_size * 2
        )
        test_preds, test_diffs, _ = postprocess_qa_predictions(
            test_samples, test_features, (test_s, test_e),
            n_best_size=args.n_best_size, max_answer_length=args.max_answer_length,
        )
        test_m = evaluate_qa(test_samples, test_preds, test_diffs, null_threshold=best_th)
        print(f"[TEST tau={best_th:+.4f}] {test_m}")
        summary["test_metrics"] = test_m

        writer = SummaryWriter(log_dir=tb_dir)
        for key in ("EM", "F1", "HasAns_F1", "NoAns_EM"):
            if key in test_m:
                writer.add_scalar(f"test/{key}", test_m[key], global_step)
        writer.close()

        final_test_preds = apply_null_threshold(test_preds, test_diffs, best_th)
        save_detailed_predictions(
            test_samples, test_preds, final_test_preds, test_diffs,
            os.path.join(args.output_dir, pred_name),
        )

    out_summary = os.path.join(args.output_dir, summary_name)
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Đã lưu kết quả tại: {out_summary}")


if __name__ == "__main__":
    main()
