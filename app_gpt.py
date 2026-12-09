"""Gradio demo of the final pipeline: events -> storyboard (gpt-6.1-terra) -> panels (gpt-image-2) -> comic pages + PDF.

  python app_gpt.py      then open http://localhost:8765 in the remote desktop's Firefox

No GPU needed. Calls the OpenAI API (paid): one storyboard call plus 3 image calls per filled month.
Tab 2 shows the finished comic (Version 2) without any API call, as a safe fallback for the live demo.
"""
import time
from pathlib import Path

import gradio as gr
from openai import OpenAI

import config
from gpt_panels import REF, generate, panel_prompt
from layout import build_book
from storyboard import make_storyboard

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
FINAL_BOOK = config.OUT_DIR / "gpt_v2" / "book"
EXAMPLE = {"November": "Before a Halloween event, I went pumpkin picking at a farm in the afternoon, painted a picture on my pumpkin, and then relaxed with a cup of coffee."}


def run(ref_img, *texts, progress=gr.Progress()):
    events = [{"month": m, "event": t.strip()} for m, t in zip(MONTHS, texts) if t and t.strip()]
    if not events:
        raise gr.Error("Enter at least one event.")
    ref_path = Path(ref_img) if ref_img else REF
    if not ref_path.exists():
        raise gr.Error("No reference portrait. Upload one, or put outputs/reference_gpt.png in place.")

    t0 = time.time()
    run_dir = config.OUT_DIR / "app_runs" / time.strftime("%Y%m%d_%H%M%S")
    (run_dir / "panels").mkdir(parents=True, exist_ok=True)

    progress(0.02, desc="Writing the storyboard (gpt-6.1-terra)")
    sb = make_storyboard(events)
    (run_dir / "storyboard.json").write_text(sb.model_dump_json(indent=2))

    client = OpenAI()
    total = 3 * len(sb.months)
    records, k = [], 0
    for mi, month in enumerate(sb.months):
        for pi, p in enumerate(month.panels):
            k += 1
            progress(k / (total + 1), desc=f"Drawing panel {k}/{total} with gpt-image-2 ({month.month})")
            path = run_dir / "panels" / f"{mi:02d}_{pi}.png"
            if not generate(client, panel_prompt(p.scene, p.caption, p.dialogue), path, ref_path=ref_path):
                raise gr.Error(f"Image generation failed for {month.month} panel {pi + 1}. Try again.")
            records.append({"month": month.month, "month_idx": mi, "panel_idx": pi, "path": str(path)})

    progress(0.98, desc="Laying out the comic")
    pdf = build_book(sb, records, run_dir / "book", reference_path=ref_path)
    pages = sorted((run_dir / "book").glob("page_*.png"))
    story = "\n\n".join(
        f"**{m.month}: {m.title}**\n" + "\n".join(f"{i + 1}. {p.caption}" for i, p in enumerate(m.panels))
        for m in sb.months)
    status = f"Done in {time.time() - t0:.0f} s: {len(sb.months)} month(s), {total} panels. Saved in {run_dir}"
    return [str(p) for p in pages], str(pdf), story, status


def load_final():
    pages = sorted(FINAL_BOOK.glob("page_*.png"))
    pdfs = sorted(FINAL_BOOK.glob("*.pdf"))
    if not pages:
        raise gr.Error(f"No finished comic found in {FINAL_BOOK}")
    return [str(p) for p in pages], str(pdfs[-1]) if pdfs else None


with gr.Blocks(title="My Year in Comics") as demo:
    gr.Markdown("# My Year in Comics\nTurn your year into a personalized comic book. "
                "Storyboard: gpt-6.1-terra · Panels: gpt-image-2 · Layout: Pillow")
    with gr.Tabs():
        with gr.Tab("Create a comic"):
            with gr.Row():
                with gr.Column(scale=1):
                    ref = gr.Image(label="Character reference (comic portrait)", type="filepath",
                                   value=str(REF) if REF.exists() else None)
                    gr.Markdown("One event per month. Leave a month empty to skip it. "
                                "Each month makes 3 panels (about 2 minutes).")
                    boxes = [gr.Textbox(label=m, lines=2, value=EXAMPLE.get(m, "")) for m in MONTHS]
                    btn = gr.Button("Generate my comic", variant="primary")
                with gr.Column(scale=2):
                    status = gr.Markdown()
                    gallery = gr.Gallery(label="Comic pages", columns=1, height=900)
                    pdf = gr.File(label="Download PDF")
                    story = gr.Markdown(label="Storyboard")
            btn.click(run, inputs=[ref, *boxes], outputs=[gallery, pdf, story, status])
        with gr.Tab("My Year in Comics 2026 (finished)"):
            show = gr.Button("Show the finished comic")
            final_gallery = gr.Gallery(label="Version 2", columns=1, height=900)
            final_pdf = gr.File(label="Download PDF")
            show.click(load_final, outputs=[final_gallery, final_pdf])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=8765, allowed_paths=[str(config.OUT_DIR)])
