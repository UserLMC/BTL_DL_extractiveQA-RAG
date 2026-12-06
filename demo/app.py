"""Demo Gradio 2 tab (TV3).

Tab 1 – Extractive QA : dán đoạn văn + câu hỏi -> XLM-R (TV1) trích đoạn trả lời.
Tab 2 – Hỏi đáp quy chế: câu hỏi -> truy hồi top-k chunk (TV2) -> Qwen sinh câu trả lời
                         có trích dẫn [n] -> hiển thị văn bản / Điều nguồn.

Chạy (từ thư mục gốc repo):
    # Không cần GPU, không tải mô hình – kiểm tra giao diện và luồng dữ liệu
    python demo/app.py --mock

    # Đầy đủ (Kaggle/Colab GPU)
    python demo/app.py --reader_dir <thư mục best_model XLM-R> \
                       --generator hf --retriever dense --share

Ghi chú:
- Ngưỡng null mặc định -0.8125 là ngưỡng chọn trên validation cho mô hình run1_xlmr_lr5e-5_ep4_len384 (README, TV1).
- Tab 2 dùng đúng prompt v2 và đúng hàm nhận diện từ chối của pipeline đánh giá,
  nên hành vi trong demo giống cấu hình S1/S2.
"""
import argparse
import html
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.generation.generate import make_backend, read_jsonl  # noqa: E402
from rag.generation.prompts import (  # noqa: E402
    REFUSAL_TEXT, build_messages, extract_citations, format_chunk_header, is_refusal)

DEFAULT_NULL_THRESH = -0.8125
MOCK_NULL_THRESH = 0.3477  # chỉ dùng cho MockReader


# --------------------------------------------------------------------------- Tab 1
class ExtractiveReader:
    """XLM-R fine-tune (TV1). Dùng đúng hậu xử lý qa/postprocess.py như S6."""

    def __init__(self, model_dir, null_thresh=DEFAULT_NULL_THRESH, max_len=384, stride=128):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_dir).to(self.device).eval()
        self.null_thresh, self.max_len, self.stride = null_thresh, max_len, stride

    def answer(self, question, context, null_thresh=None):
        import numpy as np
        from qa.postprocess import apply_null_threshold, postprocess_qa_predictions

        thr = self.null_thresh if null_thresh is None else null_thresh
        q = unicodedata.normalize("NFC", question)
        c = unicodedata.normalize("NFC", context)
        enc = self.tok(q, c, truncation="only_second", max_length=self.max_len, stride=self.stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
                       return_tensors="pt")
        feats = []
        for i in range(enc["input_ids"].shape[0]):
            seq = enc.sequence_ids(i)
            offs = [tuple(map(int, o)) if seq[k] == 1 else (-1, -1)
                    for k, o in enumerate(enc["offset_mapping"][i].tolist())]
            ids = enc["input_ids"][i].tolist()
            cls = ids.index(self.tok.cls_token_id) if self.tok.cls_token_id in ids else 0
            feats.append({"example_id": "x", "offset_mapping": offs, "cls_index": cls})
        with self.torch.no_grad():
            out = self.model(input_ids=enc["input_ids"].to(self.device),
                             attention_mask=enc["attention_mask"].to(self.device))
        raw = (out.start_logits.cpu().numpy(), out.end_logits.cpu().numpy())
        preds, diffs, nbest = postprocess_qa_predictions(
            [{"id": "x", "context": c}], feats, raw, n_best_size=20, max_answer_length=50)
        diff = float(diffs.get("x", float("inf")))
        final = apply_null_threshold(preds, {"x": diff}, thr)["x"]
        return {"answer": final, "best_span": preds.get("x", ""), "null_score_diff": diff,
                "threshold": thr, "nbest": nbest.get("x", [])[:5]}


class MockReader:
    """Chọn câu trùng âm tiết nhiều nhất với câu hỏi – chỉ để thử giao diện, KHÔNG phải mô hình thật."""

    null_thresh = MOCK_NULL_THRESH

    def answer(self, question, context, null_thresh=None):
        import re
        qtok = set(re.findall(r"\w+", question.lower()))
        best, best_s = "", 0.0
        for sent in re.split(r"(?<=[.;?!])\s+", context.strip()):
            s = len(qtok & set(re.findall(r"\w+", sent.lower()))) / max(1, len(qtok))
            if s > best_s:
                best, best_s = sent.strip(), s
        thr = MOCK_NULL_THRESH if null_thresh is None else null_thresh   # điểm giả lập có thang khác mô hình thật
        diff = round(1.0 - 2 * best_s, 4)  # giả lập: trùng nhiều -> diff thấp
        return {"answer": best if diff <= thr else "", "best_span": best, "null_score_diff": diff,
                "threshold": thr, "nbest": []}


def run_tab1(reader, question, context, thr):
    if not (question or "").strip() or not (context or "").strip():
        return "Hãy nhập cả đoạn văn và câu hỏi.", ""
    r = reader.answer(question, context, thr)
    if r["answer"]:
        ans = f"**{r['answer']}**"
        # đánh dấu đáp án trong đoạn văn
        ctx_html = html.escape(context)
        span = html.escape(r["answer"])
        ctx_html = ctx_html.replace(span, f"<mark>{span}</mark>", 1) if span in ctx_html else ctx_html
    else:
        ans = f"_{REFUSAL_TEXT}_ (mô hình cho rằng đoạn văn không chứa đáp án)"
        ctx_html = html.escape(context)
    detail = (f"null_score_diff = **{r['null_score_diff']:.3f}** · ngưỡng = **{r['threshold']:.3f}** "
              f"(diff > ngưỡng ⇒ từ chối)")
    if r["best_span"] and not r["answer"]:
        detail += f"\n\nỨng viên tốt nhất trước khi áp ngưỡng: “{r['best_span']}”"
    return ans + "\n\n" + detail, f"<div style='line-height:1.6;white-space:pre-wrap'>{ctx_html}</div>"


# --------------------------------------------------------------------------- Tab 2
class RegulationQA:
    def __init__(self, chunks_file, retriever="bm25", k=3, backend="mock", model_id="Qwen/Qwen2.5-7B-Instruct",
                 max_new_tokens=200, dense_model="e5-base"):
        self.chunks = read_jsonl(chunks_file)
        self.k = k
        if retriever == "dense":
            from rag.retrieval.dense import DenseRetriever
            self.retriever = DenseRetriever(self.chunks, dense_model)
        else:
            from rag.retrieval.bm25 import BM25Retriever
            self.retriever = BM25Retriever(self.chunks)
        self.backend = make_backend(backend, model_id, max_new_tokens)
        self.backend_name = backend

    def ask(self, question, k=None):
        k = k or self.k
        hits = self.retriever.search(question, k)
        chunks = [self.chunks[i] for i, _ in hits]
        scores = [s for _, s in hits]
        raw, _ = self.backend.generate(build_messages(question, chunks, version="v2"))
        return {"raw": raw, "chunks": chunks, "scores": scores,
                "refused": is_refusal(raw), "cited": extract_citations(raw)}


def render_sources(res):
    if not res["chunks"]:
        return "_Không có nguồn._"
    out = []
    for i, (ch, sc) in enumerate(zip(res["chunks"], res["scores"]), start=1):
        used = i in res["cited"]
        tag = "✅ được trích dẫn" if used else "· không được trích dẫn"
        head = format_chunk_header(ch) or ch.get("doc_id", "")
        txt = " ".join((ch.get("text") or "").split())
        snippet = txt[:600] + ("…" if len(txt) > 600 else "")
        out.append(f"**[{i}] {head}** — điểm truy hồi {sc:.3f} — {tag}\n\n> {snippet}")
    return "\n\n---\n\n".join(out)


def run_tab2(qa, question, k):
    if not (question or "").strip():
        return "Hãy nhập câu hỏi.", ""
    res = qa.ask(question, int(k))
    if res["refused"]:
        answer = f"🚫 **{REFUSAL_TEXT}.**\n\nHệ thống không tìm thấy căn cứ trong kho văn bản để trả lời."
    else:
        answer = res["raw"]
        if not res["cited"]:
            answer += "\n\n⚠️ _Câu trả lời không kèm trích dẫn [n] – hãy kiểm tra với nguồn bên dưới._"
    if qa.backend_name == "mock":
        answer = "🧪 _Chế độ giả lập (không dùng LLM)_\n\n" + answer
    return answer, render_sources(res)


# --------------------------------------------------------------------------- UI
EX_CONTEXT = ("Đại học Quốc gia Hà Nội được thành lập năm 1993 trên cơ sở sắp xếp lại ba trường đại học "
              "lớn ở Hà Nội. Trụ sở chính đặt tại Cầu Giấy, Hà Nội.")
EX_Q1 = ["Đại học Quốc gia Hà Nội được thành lập năm nào?", "Ai là hiệu trưởng đầu tiên?"]
EX_Q2 = ["Sinh viên bị cảnh báo học tập khi nào?", "Điều kiện để được xét tốt nghiệp là gì?",
         "Học phí học kỳ hè là bao nhiêu?"]


def build_ui(reader, qa):
    import gradio as gr

    with gr.Blocks(title="Hỏi đáp tiếng Việt – Extractive QA & RAG") as demo:
        gr.Markdown("# Hỏi đáp tiếng Việt: Extractive QA & RAG\n"
                    "Đề tài 10 – Nhóm XX. Tab 1: trích đáp án từ đoạn văn. Tab 2: hỏi đáp quy chế có dẫn nguồn.")
        with gr.Tab("1. Extractive QA"):
            ctx = gr.Textbox(label="Đoạn văn", lines=8, value=EX_CONTEXT)
            q1 = gr.Textbox(label="Câu hỏi", value=EX_Q1[0])
            thr = gr.Slider(-3, 3, value=getattr(reader, "null_thresh", DEFAULT_NULL_THRESH), step=0.01,
                            label="Ngưỡng null (cao hơn ⇒ ít từ chối hơn)")
            b1 = gr.Button("Trả lời", variant="primary")
            out1 = gr.Markdown()
            hl = gr.HTML(label="Đoạn văn (đáp án được tô)")
            b1.click(lambda q, c, t: run_tab1(reader, q, c, t), [q1, ctx, thr], [out1, hl])
            gr.Examples([[x] for x in EX_Q1], inputs=[q1])
        with gr.Tab("2. Hỏi đáp quy chế"):
            q2 = gr.Textbox(label="Câu hỏi về quy chế đào tạo", value=EX_Q2[0])
            kk = gr.Slider(1, 5, value=qa.k, step=1, label="Số đoạn truy hồi (k)")
            b2 = gr.Button("Hỏi", variant="primary")
            out2 = gr.Markdown(label="Câu trả lời")
            gr.Markdown("### Nguồn")
            src = gr.Markdown()
            b2.click(lambda q, k: run_tab2(qa, q, k), [q2, kk], [out2, src])
            gr.Examples([[x] for x in EX_Q2], inputs=[q2])
        gr.Markdown("_Lưu ý: câu trả lời do mô hình sinh, luôn đối chiếu với văn bản gốc ở phần Nguồn._")
    return demo


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="không tải mô hình; reader và generator giả lập")
    p.add_argument("--reader_dir", default=None, help="thư mục best_model XLM-R (TV1)")
    p.add_argument("--null_thresh", type=float, default=DEFAULT_NULL_THRESH)
    p.add_argument("--chunks_file", default="data/corpus/chunks.jsonl")
    p.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    p.add_argument("--generator", choices=["hf", "mock"], default="hf")
    p.add_argument("--model_id", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args(argv)

    if a.mock:
        reader, gen = MockReader(), "mock"
    else:
        if not a.reader_dir:
            p.error("thiếu --reader_dir (hoặc dùng --mock)")
        reader, gen = ExtractiveReader(a.reader_dir, a.null_thresh), a.generator
    qa = RegulationQA(a.chunks_file, a.retriever, a.k, gen, a.model_id)
    build_ui(reader, qa).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
