"""Collect experiment outputs into experiment_results.zip (run on the cluster, inside the venv).

  python package_results.py                 # PDFs, grids, CSVs, storyboards, logs of what exists
  python package_results.py --with-panels   # also every individual panel PNG (larger)

Read-only: it never generates or deletes anything. Missing items are listed in MANIFEST.md instead of failing.
Excluded on purpose: photos/ (real photos), any crop of a real photo, model weights, venv, hf_cache.
"""
import argparse
import hashlib
import importlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

import config

O = config.OUT_DIR
ZIP = config.ROOT / "experiment_results.zip"

# (path inside outputs/, path inside the zip)
ITEMS = [
    # final comic
    ("gpt_v2/book/My_Year_in_Comics_2026_V2.pdf", "1_final_comic/My_Year_in_Comics_2026_V2.pdf"),
    ("gpt_v2/storyboard.json", "1_final_comic/storyboard_v2.json"),
    ("gpt_v2/events.json", "1_final_comic/events_v2.json"),
    ("gpt_v1/book/My_Year_in_Comics_2026_V1.pdf", "1_final_comic/My_Year_in_Comics_2026_V1.pdf"),
    ("book_gpt_image/my_year_in_comics.pdf", "1_final_comic/book_gpt_image_current.pdf"),
    ("reference_gpt.png", "1_final_comic/reference_gpt.png"),
    # main experiment: 4 methods, same storyboard (V1), same seeds for the SD methods
    ("storyboard.json", "2_main_experiment/storyboard_v1.json"),
    ("records.json", "2_main_experiment/records.json"),
    ("results/summary.csv", "2_main_experiment/summary.csv"),
    ("results/per_panel.csv", "2_main_experiment/per_panel.csv"),
    ("results/comparison_grid.png", "2_main_experiment/comparison_grid.png"),
    ("book_text_only/my_year_in_comics.pdf", "2_main_experiment/book_text_only.pdf"),
    ("book_plusface/my_year_in_comics.pdf", "2_main_experiment/book_plusface.pdf"),
    ("book_faceid/my_year_in_comics.pdf", "2_main_experiment/book_faceid.pdf"),
    ("reference.png", "2_main_experiment/reference_used_by_plusface_and_faceid.png"),
    ("reference_sd_old.png", "2_main_experiment/reference_sd_old.png"),
    # FaceID scale ablation (only if run_all.py ablation was run)
    ("ablation/results/summary.csv", "3_ablation/summary.csv"),
    ("ablation/results/per_panel.csv", "3_ablation/per_panel.csv"),
    # development experiments (Dec 6-7)
    ("test.png", "4_development/01_first_test_original_sd15.png"),
    ("style_test.png", "4_development/02_style_test_dreamshaper.png"),
    ("reference_sweep_photo1/sweep_grid.png", "4_development/03_plusface_reference_sweep_photo1.png"),
    ("reference_sweep/sweep_grid.png", "4_development/04_plusface_reference_sweep_selfie.png"),
    ("faceid_sweep_nopeft/faceid_grid.png", "4_development/05_faceid_without_peft_lora.png"),
    ("faceid_sweep_v1/faceid_grid.png", "4_development/06_faceid_with_peft_lora.png"),
    ("faceid_sweep_truncated/faceid_grid.png", "4_development/07_faceid_prompt_truncated.png"),
    ("faceid_sweep/faceid_grid.png", "4_development/08_faceid_prompt_fixed.png"),
    ("scene_test/scene_test_grid.png", "4_development/09_scene_test_v1_plusface.png"),
    ("scene_test/params.json", "4_development/09_scene_test_v1_params.json"),
    ("scene_test_v2_plusface/grid.png", "4_development/10_scene_test_v2_plusface.png"),
    ("scene_test_v2_faceid_me2first/grid.png", "4_development/11_scene_test_v2_faceid_me2_first.png"),
    ("scene_test_v2_faceid/grid.png", "4_development/12_scene_test_v2_faceid_me_first.png"),
    ("preview_v2/grid.png", "4_development/13_preview_v2.png"),
]
DIRS_PANELS = ["panels_text_only", "panels_plusface", "panels_faceid", "panels_gpt_image",
               "gpt_v2/panels", "panels_gpt_image_v1", "preview_january"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else "missing"


def versions() -> dict:
    out = {}
    for m in ["torch", "diffusers", "transformers", "peft", "insightface", "onnxruntime", "cv2",
              "openai", "gradio", "PIL", "pydantic", "numpy"]:
        try:
            out[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception as e:
            out[m] = f"not importable ({type(e).__name__})"
    try:
        import torch
        out["cuda_available"] = torch.cuda.is_available()
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-panels", action="store_true")
    args = ap.parse_args()

    found, missing = [], []
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for src, dst in ITEMS:
            p = O / src
            if p.exists():
                z.write(p, f"experiment_results/{dst}")
                found.append(dst)
            else:
                missing.append(f"outputs/{src}")
        if args.with_panels:
            for d in DIRS_PANELS:
                for p in sorted((O / d).glob("*.png")):
                    z.write(p, f"experiment_results/5_panels/{d.replace('/', '_')}/{p.name}")

        counts = {d: len(list((O / d).glob("*.png"))) for d in DIRS_PANELS}
        cfg = {k: getattr(config, k) for k in dir(config) if k.isupper()}
        cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}
        verify = {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reference_png_md5": md5(O / "reference.png"),
            "reference_gpt_png_md5": md5(O / "reference_gpt.png"),
            "reference_sd_old_png_md5": md5(O / "reference_sd_old.png"),
            "reference_png_is_gpt_portrait": md5(O / "reference.png") == md5(O / "reference_gpt.png"),
            "panel_counts": counts,
            "records_modes": list(json.loads((O / "records.json").read_text()).keys())
            if (O / "records.json").exists() else None,
            "config": cfg,
            "versions": versions(),
        }
        try:
            verify["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                                                  timeout=20).stdout.strip()
        except Exception:
            verify["nvidia_smi"] = "unavailable"
        z.writestr("experiment_results/VERIFY.json", json.dumps(verify, indent=2, default=str))

        manifest = ["# experiment_results manifest", "", f"Created {verify['created']}.", "",
                    "## Included", *[f"- {x}" for x in found], "",
                    "## Not found (not run yet, or renamed)", *[f"- {x}" for x in missing], "",
                    "## Panel counts per folder", *[f"- {k}: {v}" for k, v in counts.items()], "",
                    "Real photos and crops of real photos are excluded on purpose."]
        z.writestr("experiment_results/MANIFEST.md", "\n".join(manifest))

    print(f"saved {ZIP}  ({ZIP.stat().st_size / 1e6:.1f} MB)")
    print(f"included {len(found)} items, missing {len(missing)}; see MANIFEST.md inside the zip")


if __name__ == "__main__":
    main()
