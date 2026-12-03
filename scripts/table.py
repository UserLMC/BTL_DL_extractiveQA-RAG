"""Tái tạo toàn bộ các bảng kết quả Extractive QA & Reader S6 (TV1) -> results/qa/TABLES.md

Chạy từ thư mục gốc của repo:
    python scripts/table.py

Đọc dữ liệu từ:
- data/processed/{train,val,test}.jsonl : (tùy chọn) tự tính thống kê Bảng 1
- results/qa/run/metrics_summary_*.json : các cấu hình huấn luyện XLM-R
- results/qa/error_report.json          : báo cáo phân tích lỗi từ qa/error_analysis.py
- results/rag/s6_*_metrics.json         : kết quả dùng XLM-R làm Extractive Reader trong RAG (S6)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

RUN_ORDER = [
    ("run1_xlmr_lr2e-5_ep4_len384", "Vòng 1: lr=2e-5, ep=4, len=384"),
    ("run1_xlmr_lr3e-5_ep4_len384", "Vòng 1: lr=3e-5, ep=4, len=384"),
    ("run1_xlmr_lr5e-5_ep4_len384", "Vòng 1: lr=5e-5, ep=4, len=384"),
    ("run2_xlmr_lr5e-5_ep4_len512", "Vòng 2: lr=5e-5, ep=4, len=512"),
    ("run2_xlmr_lr5e-5_ep4_nosw", "Vòng 2: lr=5e-5, ep=4, len=384 (No SW)"),
]

SHORT_TEX_NAMES = {
    "run1_xlmr_lr2e-5_ep4_len384": "lr=2e-5, ep=4, L=384",
    "run1_xlmr_lr3e-5_ep4_len384": "lr=3e-5, ep=4, L=384",
    "run1_xlmr_lr5e-5_ep4_len384": "lr=5e-5, ep=4, L=384",
    "run2_xlmr_lr5e-5_ep4_len512": "lr=5e-5, ep=4, L=512",
    "run2_xlmr_lr5e-5_ep4_nosw": "lr=5e-5, ep=4, L=384 (No SW)",
}

# Thống kê mặc định của bộ taidng/UIT-ViQuAD2.0 sau khi chia theo bài viết (seed=42, 0% rò rỉ)
DEFAULT_DATASET_STATS = [
    ("Train (90% train gốc)", 124, 3588, 24932, 16875, 8057, 32.32, 179.8, 10.1),
    ("Validation (10% train gốc)", 14, 513, 3522, 2363, 1159, 32.91, 186.6, 9.2),
    ("Test (Official Dev, độc lập)", 19, 557, 3814, 2653, 1161, 30.44, 170.7, 9.8),
]


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def load_runs(run_dir: Path) -> List[Dict]:
    by_name: Dict[str, Dict] = {}
    for p in sorted(run_dir.glob("metrics_summary_*.json")):
        d = load_json(p)
        by_name[d["run_name"]] = d

    ordered = []
    for key, label in RUN_ORDER:
        if key in by_name:
            item = dict(by_name.pop(key))
            item["_label"] = label
            ordered.append(item)
    for key, d in sorted(by_name.items()):
        item = dict(d)
        item["_label"] = key
        ordered.append(item)
    return ordered


def _stats_from_jsonl(path: Path, label: str):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    arts = len({r["title"] for r in rows})
    paras = len({r["context"] for r in rows})
    noans = sum(1 for r in rows if r.get("is_impossible"))
    hasans = n - noans
    avg_ctx = round(sum(len(r["context"].split()) for r in rows) / max(1, n), 1)
    ans_lens = [
        len(r["answers"]["text"][0].split())
        for r in rows
        if (not r.get("is_impossible")) and r.get("answers", {}).get("text")
    ]
    avg_ans = round(sum(ans_lens) / max(1, len(ans_lens)), 1)
    pct_no = round(100.0 * noans / max(1, n), 2)
    return (label, arts, paras, n, hasans, noans, pct_no, avg_ctx, avg_ans)


def build_dataset_table(data_dir: Path) -> List[str]:
    """Bảng 1: Thống kê bộ dữ liệu taidng/UIT-ViQuAD2.0 (tự tính từ data/processed nếu có)."""
    split_files = [
        (data_dir / "train.jsonl", "Train (90% train gốc)"),
        (data_dir / "val.jsonl", "Validation (10% train gốc)"),
        (data_dir / "test.jsonl", "Test (Official Dev, độc lập)"),
    ]
    if all(p.exists() for p, _ in split_files):
        stats = [_stats_from_jsonl(p, lbl) for p, lbl in split_files]
    else:
        stats = DEFAULT_DATASET_STATS

    lines = [
        "## Bảng 1. Thống kê bộ dữ liệu `taidng/UIT-ViQuAD2.0` sau khi chia theo bài viết (seed=42, 0% rò rỉ)\n",
        "| Tập dữ liệu | Số bài viết | Số đoạn văn | Tổng câu hỏi | Có đáp án (HasAns) | Không đáp án (NoAns) | % NoAns | Dài Context TB (từ) | Dài Đáp án TB (từ) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arts, paras, tot, has, no, pct, ctx_w, ans_w in stats:
        lines.append(
            f"| {label} | {arts} | {fmt_int(paras)} | {fmt_int(tot)} | {fmt_int(has)} "
            f"| {fmt_int(no)} | {pct:.2f}% | {ctx_w:.1f} | {ans_w:.1f} |"
        )
    return lines


def build_tuning_tables(runs: List[Dict]) -> List[str]:
    """Bảng 2, Bảng 3 & Bảng 3B: Tinh chỉnh siêu tham số, ngưỡng null và diễn biến theo epoch."""
    if not runs:
        return ["\n## Bảng 2. Tinh chỉnh siêu tham số XLM-R\n", "_Chưa tìm thấy file run trong `results/qa/run/`._"]

    best_run = max(runs, key=lambda r: r.get("val_metrics_tuned", {}).get("F1", 0.0))
    best_name = best_run["run_name"]

    ref_cfg = best_run.get("config", {})
    ref_val = best_run.get("val_metrics_tuned", {})
    ref_test = best_run.get("test_metrics", {})
    eff_bs = int(ref_cfg.get("batch_size", 8)) * int(ref_cfg.get("grad_accum", 2))
    val_tot = int(ref_val.get("total", 0))
    test_tot = int(ref_test.get("total", 0))
    test_has = int(ref_test.get("HasAns_total", 0))
    test_no = int(ref_test.get("NoAns_total", 0))
    max_ans = int(ref_cfg.get("max_answer_length", 80))
    sched = ref_cfg.get("lr_scheduler_type", "cosine")

    lines = [
        "\n## Bảng 2. Kết quả tinh chỉnh siêu tham số & Ablation `xlm-roberta-base` (Validation & Test)\n",
        f"Tất cả các cấu hình dùng `doc_stride = 128` (trừ run tắt sliding window), batch hiệu dụng = {eff_bs}, "
        f"`{sched}` schedule, `max_answer_length = {max_ans}`, `fp16`, chọn checkpoint theo **Val F1** tốt nhất qua mỗi epoch "
        f"và chốt ngưỡng từ chối $\\tau_{{\\text{{null}}}}$ trên Validation ({fmt_int(val_tot)} câu) trước khi đánh giá cố định "
        f"trên Test ({fmt_int(test_tot)} câu: {fmt_int(test_has)} HasAns, {fmt_int(test_no)} NoAns).\n",
        "| Cấu hình | `lr` | Epochs (Best) | `max_len` | $\\tau_{\\text{null}}$ (Val) | Val EM | Val F1 | Test EM | Test F1 | Test HasAns EM / F1 | Test NoAns Acc (EM) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in runs:
        cfg = r.get("config", {})
        val_t = r.get("val_metrics_tuned", {})
        test = r.get("test_metrics", {})
        thresh = r.get("best_null_threshold", 0.0)
        best_ep = r.get("best_epoch")
        ep_str = f"{cfg.get('epochs')} ({int(best_ep)})" if best_ep else f"{cfg.get('epochs')}"
        is_best = r["run_name"] == best_name
        b = "**" if is_best else ""
        lbl = f"{r['_label']} (**Best Val F1**)" if is_best else r["_label"]

        lines.append(
            f"| {lbl} | `{cfg.get('lr'):.0e}` | {ep_str} | {cfg.get('max_len')} "
            f"| {thresh:+.4f} | {b}{val_t.get('EM', 0):.2f}{b} | {b}{val_t.get('F1', 0):.2f}{b} "
            f"| {b}{test.get('EM', 0):.2f}{b} | {b}{test.get('F1', 0):.2f}{b} "
            f"| {test.get('HasAns_EM', 0):.2f} / {test.get('HasAns_F1', 0):.2f} "
            f"| {test.get('NoAns_EM', 0):.2f} |"
        )

    # Bảng 3: Ảnh hưởng của tinh chỉnh ngưỡng null trên Validation
    lines += [
        f"\n## Bảng 3. Ảnh hưởng của tinh chỉnh ngưỡng từ chối $\\tau_{{\\text{{null}}}}$ trên tập Validation (n = {fmt_int(val_tot)})\n",
        "| Cấu hình | Val F1 ($\\tau=0$) | Val HasAns F1 ($\\tau=0$) | Val NoAns Acc ($\\tau=0$) | $\\tau_{\\text{null}}^*$ tối ưu | Val F1 ($\\tau^*$) | Val HasAns F1 ($\\tau^*$) | Val NoAns Acc ($\\tau^*$) | $\\Delta$ Val F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        v0 = r.get("val_metrics_thresh_0", {})
        vt = r.get("val_metrics_tuned", {})
        thresh = r.get("best_null_threshold", 0.0)
        diff = vt.get("F1", 0.0) - v0.get("F1", 0.0)
        lines.append(
            f"| {r['_label']} | {v0.get('F1', 0):.2f} | {v0.get('HasAns_F1', 0):.2f} | {v0.get('NoAns_EM', 0):.2f} "
            f"| {thresh:+.4f} | {vt.get('F1', 0):.2f} | {vt.get('HasAns_F1', 0):.2f} | {vt.get('NoAns_EM', 0):.2f} "
            f"| {diff:+.2f} |"
        )

    # Bảng 3B: Diễn biến eval_loss vs Val EM/F1 qua từng epoch của run tốt nhất
    hist = best_run.get("epoch_history") or []
    if hist:
        lines += [
            f"\n### Bảng 3B. Diễn biến `eval_loss` và Val EM/F1 qua từng epoch (`{best_name}`)\n",
            "| Epoch | Step | `eval_loss` | $\\tau_{\\text{null}}^*$ | Val EM | Val F1 | Val HasAns F1 | Val NoAns Acc |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for ep in hist:
            vm = ep.get("val_metrics_tuned", {})
            lines.append(
                f"| {int(ep.get('epoch', 0))} | {ep.get('global_step', '')} | {ep.get('eval_loss', 0):.4f} "
                f"| {ep.get('best_null_threshold', 0):+.4f} | {vm.get('EM', 0):.2f} | {vm.get('F1', 0):.2f} "
                f"| {vm.get('HasAns_F1', 0):.2f} | {vm.get('NoAns_EM', 0):.2f} |"
            )

    return lines


def _match_error_model_name(err_data: Dict, runs: List[Dict]) -> str:
    if err_data.get("model_id"):
        return str(err_data["model_id"])
    ov = err_data.get("overall", {})
    for r in runs:
        tm = r.get("test_metrics", {})
        if tm.get("EM") == ov.get("EM") and tm.get("F1") == ov.get("F1"):
            return r["run_name"]
    return "xlm-roberta-base"


def build_error_tables(err_path: Path, runs: List[Dict]) -> List[str]:
    """Bảng 4 & Bảng 5: Đọc trực tiếp error_report.json (đầu ra qa/error_analysis.py)."""
    if not err_path.exists():
        return ["\n## Bảng 4. Phân tích lỗi trên tập Test\n", f"_Chưa có `{err_path}`._"]

    d = load_json(err_path)
    model_id = _match_error_model_name(d, runs)
    ov = d.get("overall", {})
    total = int(ov.get("count") or d.get("total") or 0)
    eb = d.get("error_breakdown", {})

    c_exact = int(eb.get("HasAns_Exact (EM=1)", {}).get("count", 0))
    c_partial = int(eb.get("HasAns_Partial (0<F1<1)", {}).get("count", 0))
    c_wrong = int(eb.get("HasAns_WrongSpan (F1=0, pred!='')", {}).get("count", 0))
    c_fn = int(eb.get("HasAns_FalseAbstain (bỏ qua câu có đáp án)", {}).get("count", 0))
    c_tn = int(eb.get("NoAns_CorrectAbstain (từ chối đúng)", {}).get("count", 0))
    c_fp = int(eb.get("NoAns_FalseAnswer (trả lời bừa câu NoAns)", {}).get("count", 0))

    n_has = c_exact + c_partial + c_wrong + c_fn
    n_no = c_tn + c_fp
    total = total or (n_has + n_no)

    rows_err = [
        ("HasAns (Có đáp án)", "Đúng hoàn toàn (`EM = 1`)", c_exact, n_has, total),
        ("HasAns (Có đáp án)", "Đúng một phần / lệch biên (`0 < F1 < 1`)", c_partial, n_has, total),
        ("HasAns (Có đáp án)", "Trích xuất sai hoàn toàn (`F1 = 0, pred != ''`)", c_wrong, n_has, total),
        ("HasAns (Có đáp án)", "Từ chối sai / bỏ sót đáp án (False Negative)", c_fn, n_has, total),
        ("NoAns (Không đáp án)", "Từ chối đúng (True Negative)", c_tn, n_no, total),
        ("NoAns (Không đáp án)", "Trả lời bừa câu không có đáp án (False Positive)", c_fp, n_no, total),
    ]

    lines = [
        f"\n## Bảng 4. Phân rã kết quả và lỗi trên tập Test (`{model_id}`, EM = {ov.get('EM', 0):.2f}, F1 = {ov.get('F1', 0):.2f})\n",
        "| Nhóm câu hỏi | Phân loại kết quả / lỗi | Số câu | Tỉ lệ trong nhóm (%) | Tỉ lệ toàn tập Test (%) |",
        "|---|---|---:|---:|---:|",
    ]
    for grp, desc, cnt, grp_tot, all_tot in rows_err:
        p_grp = 100.0 * cnt / grp_tot if grp_tot else 0.0
        p_all = 100.0 * cnt / all_tot if all_tot else 0.0
        lines.append(f"| {grp} | {desc} | {cnt:,} | {p_grp:.2f}% | {p_all:.2f}% |")

    qtypes = d.get("by_question_type", {})
    if isinstance(qtypes, dict) and qtypes:
        lines += [
            f"\n## Bảng 5A. Hiệu năng theo loại câu hỏi trên tập Test (n = {fmt_int(total)})\n",
            "| Loại câu hỏi | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for qtype, st in sorted(qtypes.items(), key=lambda kv: kv[1].get("F1", 0), reverse=True):
            cnt = int(st.get("count", 0))
            pct = 100.0 * cnt / total if total else 0.0
            lines.append(f"| {qtype} | {cnt:,} | {pct:.2f}% | {st.get('EM', 0):.2f} | {st.get('F1', 0):.2f} |")

    alens = d.get("by_answer_length", {})
    if isinstance(alens, dict) and alens:
        bucket_order = ["Ngắn (1–3 từ)", "Trung bình (4–10 từ)", "Dài (>10 từ)", "NoAns (0 từ)"]
        ordered_keys = [k for k in bucket_order if k in alens] + [k for k in alens if k not in bucket_order]
        notes = {
            "Ngắn (1–3 từ)": "Thực thể/con số ngắn: EM khá cao, nhưng dễ bị từ chối nhầm nếu lệch cách diễn đạt",
            "Trung bình (4–10 từ)": "Cụm từ vừa phải: F1 cao nhất trong nhóm HasAns",
            "Dài (>10 từ)": "Mệnh đề/giải thích dài: dễ lệch biên (F1 cao hơn EM ~16 điểm)",
            "NoAns (0 từ)": "Câu không có đáp án: đo độ chính xác từ chối (EM = F1)",
        }
        lines += [
            f"\n## Bảng 5B. Hiệu năng theo độ dài đáp án trên tập Test (n = {fmt_int(total)})\n",
            "| Nhóm độ dài đáp án | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) | Nhận xét |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for k in ordered_keys:
            st = alens[k]
            cnt = int(st.get("count", 0))
            pct = 100.0 * cnt / total if total else 0.0
            lines.append(
                f"| {k} | {cnt:,} | {pct:.2f}% | {st.get('EM', 0):.2f} | {st.get('F1', 0):.2f} | {notes.get(k, '')} |"
            )

    return lines


def build_s6_table(rag_dir: Path) -> List[str]:
    """Bảng 6: Kết quả Extractive Reader XLM-R trong RAG (cấu hình S6)."""
    dense_p = rag_dir / "s6_dense_k3_metrics.json"
    bm25_p = rag_dir / "s6_bm25_k3_metrics.json"
    items = []
    if dense_p.exists():
        items.append(("S6 – Dense (`e5-base`, top-3)", load_json(dense_p)))
    if bm25_p.exists():
        items.append(("S6_bm25 – BM25 (`pyvi`, top-3)", load_json(bm25_p)))

    if not items:
        return ["\n## Bảng 6. Kết quả Extractive Reader XLM-R trong RAG (S6)\n", "_Chưa có file `results/rag/s6_*`._"]

    ref_s6 = items[0][1]
    s6_model = ref_s6.get("model_id", "xlm-roberta-base")
    s6_tau = ref_s6.get("null_thresh", 0.0)
    s6_total = int(ref_s6.get("total", 124))
    s6_ans_n = int(ref_s6.get("answerable", {}).get("n", 92))
    s6_ooc_n = int(ref_s6.get("out_of_corpus", {}).get("n", 32))

    lines = [
        f"\n## Bảng 6. Kết quả dùng XLM-R làm Extractive Reader trong RAG (Cấu hình S6, {s6_total} câu hỏi)\n",
        f"Mô hình `{s6_model}` ($\\tau_{{\\text{{null}}}} = {s6_tau:+.4f}$) đọc độc lập từng chunk trong top-3, "
        f"chọn span có `null_score_diff` nhỏ nhất (tự tin có đáp án nhất) rồi áp ngưỡng từ chối.\n",
        f"| Cấu hình Reader + Retriever | Overall Token-F1 | In-corpus Token-F1 (n={s6_ans_n}) | Hit Token-F1 | Miss Token-F1 | Từ chối sai trên câu có đáp án | Từ chối đúng trên câu ngoài kho (n={s6_ooc_n}) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in items:
        ans = m.get("answerable", {})
        hm = m.get("hit_miss", {})
        hit = hm.get("hit", {})
        miss = hm.get("miss", {})
        ooc = m.get("out_of_corpus", {})
        lines.append(
            f"| {label} | **{m.get('overall_token_f1', 0):.2f}** | {ans.get('token_f1', 0):.2f} "
            f"| {hit.get('token_f1', 0):.2f} (n={hit.get('n', 0)}) "
            f"| {miss.get('token_f1', 0):.2f} (n={miss.get('n', 0)}) "
            f"| {ans.get('false_refusal_rate', 0):.2f}% | **{ooc.get('refusal_accuracy', 0):.2f}%** |"
        )

    lines += [
        f"\n### Bảng 6B. Phân tích S6 theo loại câu hỏi trên bộ test RAG ({s6_total} câu)\n",
        "| Loại câu hỏi | Số câu (n) | S6 (Dense top-3) Token-F1 | S6 (Dense) Tỉ lệ từ chối | S6 (BM25 top-3) Token-F1 | S6 (BM25) Tỉ lệ từ chối |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    d_bt = items[0][1].get("by_type", {}) if items else {}
    b_bt = items[1][1].get("by_type", {}) if len(items) > 1 else {}
    type_labels = {
        "fact": "`fact` (Tra cứu sự kiện)",
        "number": "`number` (Con số / Thời hạn)",
        "condition": "`condition` (Điều kiện)",
        "multi": "`multi` (Ghép nhiều Điều)",
        "out_of_corpus": "`out_of_corpus` (Ngoài kho)",
    }
    for t in ["fact", "number", "condition", "multi", "out_of_corpus"]:
        if t not in d_bt and t not in b_bt:
            continue
        dr = d_bt.get(t, {})
        br = b_bt.get(t, {})
        n = dr.get("n") or br.get("n") or 0
        lines.append(
            f"| {type_labels.get(t, t)} | {n} | {dr.get('token_f1', 0):.2f} | {dr.get('refusal_rate', 0):.2f}% "
            f"| {br.get('token_f1', 0):.2f} | {br.get('refusal_rate', 0):.2f}% |"
        )

    return lines


def build_latex_appendix(runs: List[Dict]) -> List[str]:
    """Sinh sẵn mã LaTeX chuẩn ACL (booktabs) cho bảng kết quả chính của TV1."""
    if not runs:
        return []
    best_run = max(runs, key=lambda r: r.get("val_metrics_tuned", {}).get("F1", 0.0))
    best_name = best_run["run_name"]
    val_n = int(best_run.get("val_metrics_tuned", {}).get("total", 3522))
    test_n = int(best_run.get("test_metrics", {}).get("total", 3814))
    val_tex = f"{val_n:,}".replace(",", "{,}")
    test_tex = f"{test_n:,}".replace(",", "{,}")

    tex = [
        "\n## Phụ lục: Mã LaTeX chuẩn ACL (`booktabs`) cho Báo cáo Overleaf\n",
        "```latex",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{Cấu hình XLM-R} & $\\tau_{\\text{null}}$ & \\textbf{Val F1} & \\textbf{Test EM} & \\textbf{Test F1} & \\textbf{HasAns F1} & \\textbf{NoAns EM} \\\\",
        "\\midrule",
    ]
    for r in runs:
        raw_name = SHORT_TEX_NAMES.get(r["run_name"], r["run_name"].replace("_", "\\_"))
        vt = r.get("val_metrics_tuned", {})
        te = r.get("test_metrics", {})
        th = r.get("best_null_threshold", 0.0)
        if r["run_name"] == best_name:
            tex.append(
                f"\\textbf{{{raw_name}}} & {th:+.2f} & \\textbf{{{vt.get('F1', 0):.2f}}} & "
                f"\\textbf{{{te.get('EM', 0):.2f}}} & \\textbf{{{te.get('F1', 0):.2f}}} & "
                f"{te.get('HasAns_F1', 0):.2f} & {te.get('NoAns_EM', 0):.2f} \\\\"
            )
        else:
            tex.append(
                f"{raw_name} & {th:+.2f} & {vt.get('F1', 0):.2f} & "
                f"{te.get('EM', 0):.2f} & {te.get('F1', 0):.2f} & "
                f"{te.get('HasAns_F1', 0):.2f} & {te.get('NoAns_EM', 0):.2f} \\\\"
            )
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{Kết quả tinh chỉnh siêu tham số và ablation của XLM-RoBERTa-base trên UIT-ViQuAD 2.0 (Val $n={val_tex}$; Test $n={test_tex}$).}}",
        "\\label{tab:qa-results}",
        "\\end{table}",
        "```",
    ]
    return tex


def main():
    ap = argparse.ArgumentParser(description="Tái tạo bảng kết quả Extractive QA & S6 (TV1)")
    ap.add_argument("--data-dir", default="data/processed", help="Thư mục chứa train/val/test.jsonl")
    ap.add_argument("--run-dir", default="results/qa/run", help="Thư mục chứa metrics_summary_*.json")
    ap.add_argument("--error-file", default="results/qa/error_report.json", help="File báo cáo lỗi từ qa/error_analysis.py")
    ap.add_argument("--rag-dir", default="results/rag", help="Thư mục chứa kết quả S6")
    ap.add_argument("--out", default="results/qa/TABLES.md", help="File Markdown đầu ra")
    args = ap.parse_args()

    runs = load_runs(Path(args.run_dir))

    md: List[str] = [
        "# Kết quả thực nghiệm Extractive QA & Reader S6 (TV1)\n",
        "Tệp này được tạo tự động bởi `python scripts/table.py` từ các file kết quả trong `results/qa/` và `results/rag/`.\n",
    ]
    md += build_dataset_table(Path(args.data_dir))
    md += build_tuning_tables(runs)
    md += build_error_tables(Path(args.error_file), runs)
    md += build_s6_table(Path(args.rag_dir))
    md += build_latex_appendix(runs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n-> Đã ghi bảng tổng hợp vào: {out_path}")


if __name__ == "__main__":
    main()
