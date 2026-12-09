# My Year in Comics

CSC 578 Generative AI final project (Fall 2026, South Dakota State University). A user enters one memorable event
per month; the system turns the year into a personalized comic book with the user as a consistent main character.

Pipeline: events → LLM storyboard (gpt-6.1-terra, OpenAI Responses API + Pydantic) → panel images → Pillow comic
layout (PNG + PDF) → evaluation (CLIPScore, ArcFace identity similarity and cross-panel consistency).

Panel images were produced with four methods on the same storyboard:

| Mode | Model | Identity source |
|---|---|---|
| `text_only` | DreamShaper 8 (SD 1.5 fine-tune) | none (baseline) |
| `plusface` | DreamShaper 8 + IP-Adapter Plus Face | comic reference portrait |
| `faceid` | DreamShaper 8 + IP-Adapter FaceID Plus v2 (+ its LoRA via peft) | ArcFace embedding of a real photo |
| `gpt_image` (final) | gpt-image-2 (OpenAI Images edit endpoint) | comic reference portrait |

## Results (V1 storyboard, 36 panels per method)

| Metric | text_only | plusface | faceid | gpt_image |
|---|---|---|---|---|
| CLIPScore | 34.76 ± 3.04 | 31.74 ± 2.64 | 32.58 ± 2.05 | 33.98 ± 3.06 |
| CLIP similarity to reference | 0.558 | 0.716 | 0.712 | 0.672 |
| Face detection rate | 0.972 | 1.000 | 1.000 | 1.000 |
| ArcFace similarity to photo | 0.015 | 0.062 | 0.351 | 0.096 |
| ArcFace cross-panel consistency | 0.328 ± 0.163 | 0.645 ± 0.143 | 0.694 ± 0.065 | 0.656 ± 0.087 |

FaceID scores highest on the ArcFace metrics, which share the embedding that guides it. gpt-image-2 was chosen
for the final comic by qualitative judgment (comic style, expression, story fit); no user study was run.
No model was trained or fine-tuned; FaceID's LoRA is the pretrained one shipped with the checkpoint.

See `TECHNICAL_SUMMARY.md` for the full technical description, results and status.

## Main files

| File | Purpose |
|---|---|
| `config.py` | models, style/character prompts, negative prompt, generation settings |
| `storyboard.py` | events → structured storyboard (3 panels per month), validation, retries |
| `generate.py` | DreamShaper pipeline, Plus Face, FaceID Plus v2, 77-token prompt fitting |
| `gpt_panels.py` | panels with gpt-image-2 (final method) |
| `make_v2.py` | Version 2 of the final comic (revised Jan/Jun/Sep), V1 kept frozen |
| `layout.py` | comic pages (captions, speech bubbles, cover) and PDF |
| `evaluate.py` | CLIPScore, CLIP reference similarity, ArcFace identity metrics |
| `run_all.py` | batch stages: storyboard, all, evaluate, layout, ablation, reference |
| `app_gpt.py` | Gradio demo of the final pipeline (gpt-image-2) |
| `app.py` | earlier Gradio interface for the SD FaceID route (not used for the demo) |
| `package_results.py` | bundles experiment outputs into `experiment_results.zip` |
| development scripts | `style_test.py`, `reference_sweep.py`, `faceid_sweep.py`, `scene_test.py`, `scene_test_v2.py`, `preview_v2.py` |

## Setup (DSU cluster, Apptainer container)

```bash
python3 -m venv --system-site-packages venv && source venv/bin/activate   # reuses the container's PyTorch
pip install -r requirements.txt
export HF_HOME=~/comics/hf_cache
export OPENAI_API_KEY=...        # never commit it
mkdir -p fonts && wget -q -P fonts https://github.com/google/fonts/raw/main/ofl/comicneue/ComicNeue-{Regular,Bold}.ttf
```

## Run

```bash
python run_all.py storyboard    # LLM storyboard → outputs/storyboard.json
python gpt_panels.py            # final panels with gpt-image-2
python run_all.py all           # text_only / plusface / faceid + books + evaluation
python gpt_panels.py            # re-registers gpt_image in records.json (no API calls if panels exist)
python run_all.py evaluate      # evaluate all modes in records.json
python make_v2.py               # final comic Version 2
python app_gpt.py               # Gradio demo at http://localhost:8765
```

`photos/` and `outputs/` are git-ignored: they hold a real person's photos and generated likenesses.
