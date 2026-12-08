"""Vẽ hình kiến trúc pipeline RAG (khổ hai cột ACL) -> results/figures/rag_architecture.{pdf,png}

    python scripts/plot_architecture.py
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# Cùng bảng màu và chuẩn font với scripts/plot_figures.py
BLUE = "#257de0"
BLUE_BG = "#eef5fd"
ORANGE = "#f47230"
ORANGE_BG = "#fef3ed"
GREEN = "#00b894"
GREEN_BG = "#e8f8f4"
TEXT = "#222222"
MUTED = "#4a5568"
WHITE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TEXT,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "pdf.fonttype": 42,
})


def draw_box(ax, x, y, w, h, title, subtitle="", edge=BLUE, face=WHITE,
             title_size=9.2, sub_size=7.4, lw=1.35):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        linewidth=lw, edgecolor=edge, facecolor=face, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2
    if subtitle:
        ax.text(cx, y + h * 0.73, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=TEXT, zorder=4)
        ax.text(cx, y + h * 0.31, subtitle, ha="center", va="center",
                fontsize=sub_size, color=MUTED, linespacing=1.32, zorder=4)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=TEXT, zorder=4)


def draw_zone(ax, x, y, w, h, label, edge, face):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        linewidth=1.1, linestyle=(0, (5, 3)), edgecolor=edge, facecolor=face, zorder=1,
    )
    ax.add_patch(patch)
    ax.text(x + 0.18, y + h - 0.14, label, ha="left", va="top",
            fontsize=8.6, fontweight="bold", color=edge, linespacing=1.25, zorder=2)


def arrow(ax, p1, p2, color=MUTED, lw=1.35, ls="-"):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=5,
    )
    ax.add_patch(a)


def build_figure(out_dir: Path):
    # Canvas 12.2 x 6.1 inch; tỉ lệ 2:1 chuẩn khổ figure* ACL, không tràn/chồng chữ
    fig, ax = plt.subplots(figsize=(12.2, 6.1))
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    # ------------------------------------------------------------------
    # ZONE 1 (Hàng trên): XÂY DỰNG KHO & LẬP CHỈ MỤC (OFFLINE)
    # ------------------------------------------------------------------
    draw_zone(ax, 0.20, 6.05, 16.00, 2.25,
              "1. Xây dựng kho quy chế & lập chỉ mục (Offline)", BLUE, BLUE_BG)

    y1, h1 = 6.28, 1.46
    w1 = 3.45
    xs1 = [0.45, 4.45, 8.45, 12.45]

    draw_box(ax, xs1[0], y1, w1, h1,
             "Kho 6 văn bản PDF",
             "ĐHQGHN & ĐHCN (~43.000 từ)\n4 văn bản lớp chữ + 2 bản scan",
             edge=BLUE)
    draw_box(ax, xs1[1], y1, w1, h1,
             "Trích xuất & làm sạch",
             "PyMuPDF / EasyOCR + sửa lỗi OCR\nBỏ header/footer; chép tay phụ lục",
             edge=BLUE)
    draw_box(ax, xs1[2], y1, w1, h1,
             "Chia đoạn theo Điều",
             "224 chunk (≤300 từ, gối 50 từ)\nKèm metadata văn bản, Điều",
             edge=BLUE)
    draw_box(ax, xs1[3], y1, w1, h1,
             "Chỉ mục truy hồi",
             "BM25 (tách từ pyvi)\nDense (e5-base / bkai + FAISS)",
             edge=BLUE)

    for i in range(3):
        arrow(ax, (xs1[i] + w1 + 0.06, y1 + h1 / 2), (xs1[i + 1] - 0.06, y1 + h1 / 2), color=BLUE)

    # ------------------------------------------------------------------
    # ZONE 2 (Hàng dưới trái): TRUY HỒI & SINH CÂU TRẢ LỜI (ONLINE)
    # ------------------------------------------------------------------
    draw_zone(ax, 0.20, 0.20, 10.75, 4.75,
              "2. Truy hồi & tạo câu trả lời\n(7 cấu hình S0–S6, Online)", ORANGE, ORANGE_BG)

    # Câu hỏi đầu vào
    draw_box(ax, 0.45, 1.65, 2.45, 1.72,
             "Câu hỏi đầu vào",
             "Bộ test 124 câu:\n92 trong kho (4 loại)\n32 ngoài kho",
             edge=ORANGE)

    # Bộ truy hồi top-k
    draw_box(ax, 3.45, 1.65, 2.85, 1.72,
             "Truy hồi top-k",
             "BM25 (S1) · Dense (S2, S4–S6)\nOracle (S3) · Rỗng (S0)\nk = 3 (chính), k = 5 (S4)",
             edge=ORANGE)

    # Hai nhánh sinh / trích xuất
    draw_box(ax, 6.90, 2.75, 3.80, 1.64,
             "LLM sinh câu trả lời (S0–S5)",
             "Qwen2.5-7B-Instruct (4-bit NF4, greedy)\nPrompt v2: trích dẫn [n] + lệnh từ chối\nPrompt v1 (S5): bỏ lệnh từ chối",
             edge=ORANGE)
    draw_box(ax, 6.90, 0.52, 3.80, 1.64,
             "Reader trích xuất (S6)",
             "XLM-RoBERTa-base (fine-tune ViQuAD 2.0)\nĐọc độc lập top-3 chunk + ngưỡng null\n(τ = −0,8125 chọn trên Validation)",
             edge=ORANGE)

    # Mũi tên trong Zone 2
    arrow(ax, (2.96, 2.51), (3.39, 2.51), color=ORANGE)
    ax.plot([6.36, 6.62, 6.62], [2.51, 2.51, 3.57], color=ORANGE, linewidth=1.35, zorder=4)
    arrow(ax, (6.62, 3.57), (6.84, 3.57), color=ORANGE)
    ax.plot([6.62, 6.62], [2.51, 1.34], color=ORANGE, linewidth=1.35, zorder=4)
    arrow(ax, (6.62, 1.34), (6.84, 1.34), color=ORANGE)

    # ------------------------------------------------------------------
    # ZONE 3 (Hàng dưới phải): ĐÁNH GIÁ ĐA TẦNG
    # ------------------------------------------------------------------
    draw_zone(ax, 11.75, 0.20, 4.45, 4.75,
              "3. Đánh giá đa tầng", GREEN, GREEN_BG)

    draw_box(ax, 12.00, 3.20, 3.95, 1.24,
             "Đánh giá truy hồi",
             "Recall@1/3/5/10, MRR@10\nKhớp đoạn trích nguyên văn (≥50%)",
             edge=GREEN)

    draw_box(ax, 12.00, 1.80, 3.95, 1.24,
             "Gán nhãn ảo giác thủ công",
             "60 câu × S0, S2, S3 (180 mục ẩn)\n6 nhãn + trích dẫn sai; hit vs miss",
             edge=GREEN)

    draw_box(ax, 12.00, 0.42, 3.95, 1.22,
             "Chấm tự động (NLI & F1)",
             "mDeBERTa-v3 XNLI (τ = 0,2) đối chiếu\nnhãn người; Token-F1 & từ chối",
             edge=GREEN)

    # ------------------------------------------------------------------
    # CÁC MŨI TÊN LIÊN KẾT GIỮA CÁC ZONE (trong hành lang trắng y = 5.05..5.95)
    # ------------------------------------------------------------------
    # (1) Chỉ mục truy hồi (Zone 1) -> Truy hồi top-k (Zone 2): hành lang trên y = 5.66
    ax.plot([14.18, 14.18, 4.65, 4.65], [6.24, 5.66, 5.66, 3.55],
            color=BLUE, linewidth=1.4, zorder=4)
    arrow(ax, (4.65, 3.64), (4.65, 3.43), color=BLUE, lw=1.4)
    ax.text(9.80, 5.74, "Chỉ mục & 224 chunk", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none"), zorder=6)

    # (2) Truy hồi top-k (Zone 2) -> Đánh giá truy hồi (Zone 3): hành lang dưới y = 5.26 (nét đứt xanh)
    ax.plot([5.18, 5.18, 11.42, 11.42], [3.43, 5.26, 5.26, 3.82],
            color=GREEN, linewidth=1.25, linestyle=(0, (4, 2)), zorder=4)
    arrow(ax, (11.42, 3.82), (11.94, 3.82), color=GREEN, lw=1.25)
    ax.text(8.35, 5.26, "Top-10 chunk truy hồi", ha="center", va="center",
            fontsize=7.7, color=GREEN,
            bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none"), zorder=6)

    # (3) Đầu ra LLM (S0–S5) & Reader (S6) -> Gán nhãn thủ công & Chấm tự động (đường riêng ở x = 11.20)
    ax.plot([10.76, 11.20, 11.20], [3.57, 3.57, 1.03], color=GREEN, linewidth=1.35, zorder=4)
    ax.plot([10.76, 11.20], [1.34, 1.34], color=GREEN, linewidth=1.35, zorder=4)
    arrow(ax, (11.20, 2.42), (11.94, 2.42), color=GREEN, lw=1.35)
    arrow(ax, (11.20, 1.03), (11.94, 1.03), color=GREEN, lw=1.35)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "rag_architecture.pdf"
    png_path = out_dir / "rag_architecture.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("->", pdf_path)
    print("->", png_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    build_figure(Path(args.out))


if __name__ == "__main__":
    main()
