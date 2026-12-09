"""Step 6: Gradio interface. Run inside the GPU session, then open http://localhost:7860"""
import time

import gradio as gr
from PIL import Image

import config
from generate import enable_faceid, generate_panels, load_pipeline, set_faceid_photos
from layout import build_book
from storyboard import make_storyboard

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

print("Loading models...")
PIPE = load_pipeline()
DEFAULT_ID = enable_faceid(PIPE, config.PHOTOS)
COVER = config.OUT_DIR / "reference.png"


def run(photo, *texts, progress=gr.Progress()):
    events = [{"month": m, "event": t.strip()} for m, t in zip(MONTHS, texts) if t and t.strip()]
    if not events:
        raise gr.Error("Enter at least one event.")

    run_dir = config.OUT_DIR / "app_runs" / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    if photo is not None:
        progress(0, desc="Reading your face")
        try:
            id_embeds = set_faceid_photos(PIPE, [photo.convert("RGB")])
        except ValueError:
            raise gr.Error("No face found in the photo. Try a clear front-facing photo.")
    else:
        id_embeds = set_faceid_photos(PIPE, config.PHOTOS)

    progress(0, desc="Writing storyboard")
    sb = make_storyboard(events)
    (run_dir / "storyboard.json").write_text(sb.model_dump_json(indent=2))

    recs = generate_panels(PIPE, sb, run_dir / "panels", id_embeds=id_embeds, progress=progress)
    cover_img = recs[0]["path"] if photo is not None or not COVER.exists() else COVER
    pdf = build_book(sb, recs, run_dir / "book", reference_path=cover_img)
    pages = sorted((run_dir / "book").glob("page_*.png"))
    return [str(p) for p in pages], str(pdf)


with gr.Blocks(title="My Year in Comics") as demo:
    gr.Markdown("# My Year in Comics\nEnter up to one memorable event per month. Leave a month blank to skip it.")
    with gr.Row():
        with gr.Column(scale=1):
            photo = gr.Image(label="Your photo (optional, front-facing)", type="pil")
            boxes = [gr.Textbox(label=m, lines=2) for m in MONTHS]
            btn = gr.Button("Generate my comic", variant="primary")
        with gr.Column(scale=2):
            gallery = gr.Gallery(label="Pages", columns=1, height=900)
            pdf = gr.File(label="Download PDF")
    btn.click(run, inputs=[photo, *boxes], outputs=[gallery, pdf])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860)
