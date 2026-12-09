"""Version 2 of the GPT comic: revised January, June and September.

  python make_v2.py                    # back up V1, build the V2 storyboard, regenerate only the 9 changed panels, lay out V2
  python make_v2.py --redo June:1      # throw away one V2 panel and generate it again (month:panel, panel 0-2)
  python make_v2.py --layout-only      # rebuild the V2 pages/PDF without any API call (e.g. after editing captions)

What it touches:
  reads   outputs/storyboard.json, outputs/panels_gpt_image/, outputs/book_gpt_image/, events.json   (never modified)
  writes  outputs/gpt_v1/   frozen copy of Version 1 (panels, storyboard, events, book, V1 PDF)
          outputs/gpt_v2/   Version 2 (storyboard, events, panels, records, book, My_Year_in_Comics_2026_V2.pdf)
Untouched: the text_only / plusface / faceid experiment folders and records.json. The experiment keeps comparing
all four methods on the SAME storyboard (V1); V2 is the final product.
"""
import argparse
import json
import shutil

from openai import OpenAI

import config
from gpt_panels import OUT as V1_PANELS, REF, generate, panel_prompt
from layout import build_book
from storyboard import MonthPage, Panel, Storyboard

V1 = config.OUT_DIR / "gpt_v1"
V2 = config.OUT_DIR / "gpt_v2"
PDF_V1 = "My_Year_in_Comics_2026_V1.pdf"
PDF_V2 = "My_Year_in_Comics_2026_V2.pdf"

# The friend is described the same way in all three January panels so she stays one person,
# and clearly different from the main character (who has long wavy black hair).
FRIEND = ("her close female friend, a different woman with a short dark-brown bob haircut, "
          "a rounder face and a grey knit sweater")

STORIES = {
    "January": ("A Warm Start to the Year",
                "In January, my close female friend returned from a trip to Hainan and celebrated the New Year "
                "with me at my home. I prepared a delicious seafood dinner for her and gave her a special "
                "commemorative calendar as a New Year's gift."),
    "June": ("Closing My Hospital Chapter",
             "In June, I began the process of resigning from my job at the hospital. Wearing my white lab coat and "
             "holding my resignation form, I waited outside the department director's office for approval. I also "
             "spent time having afternoon tea with my colleagues, who already knew about my upcoming departure. "
             "After completing my final shift, I packed my personal belongings and left the hospital, closing an "
             "important chapter of my professional life."),
    "September": ("Building a New Life",
                  "In September, I began settling into my new life in the United States. I assembled an electric "
                  "standing desk by myself in my nearly empty room. During the Labor Day weekend, I traveled to "
                  "Omaha, Nebraska, and visited Blackstone Plaza, a location associated with Warren Buffett. I also "
                  "secured an on-campus job as a Graduate and Global Admissions Ambassador, where I worked in an "
                  "admissions office, responding to emails and assisting prospective students."),
}

# month -> (title, [(scene, caption, dialogue), ...]); None keeps the V1 value
EDITS = {
    "January": ("A Warm Start to the Year", [
        (f"At home, the woman in a cozy winter sweater sets a seafood dinner on the table for {FRIEND}, "
         f"who has just arrived. Wide, welcoming view.",
         "My close friend returned from Hainan, just in time to celebrate the New Year together.", None),
        (f"The woman in a cozy winter sweater offers a wrapped commemorative calendar across the dinner table "
         f"to {FRIEND}. Warm close framing.",
         "I gave her a special calendar to mark our new year.", None),
        (f"The woman in a cozy winter sweater and {FRIEND} raise their glasses beside a seafood feast. "
         f"Intimate, cheerful view.",
         None, None),
    ]),
    "June": ("Closing My Hospital Chapter", [
        ("The woman is wearing a white lab coat and holding a resignation form while standing outside the "
         "department director's office in a Chinese hospital corridor, waiting for the director's signature.",
         "It was time to take the first step toward a new chapter.", ""),
        ("The woman is having afternoon tea with several hospital colleagues in a staff break room. Drinks, "
         "pastries and snacks are on the table. Her colleagues already know she will be leaving the hospital. "
         "The atmosphere is warm and slightly bittersweet.",
         "I shared one more afternoon tea with my colleagues before saying goodbye.", ""),
        ("After completing her final shift, the woman leaves the hospital carrying a box of her personal "
         "belongings. Her expression mixes nostalgia with anticipation for the future.",
         "After my final shift, I packed my belongings and said goodbye to my hospital days.", ""),
    ]),
    "September": ("Building a New Life", [
        ("The woman is assembling an electric height-adjustable standing desk by herself in a nearly empty "
         "apartment bedroom, kneeling on the floor among desk parts, metal legs, tools, screws and cardboard "
         "packaging. The room is clean, simple and mostly unfurnished. Late-summer light.",
         "Piece by piece, I began building my new home.", ""),
        ("During Labor Day weekend, the woman stands outside an office building at Blackstone Plaza in Omaha, "
         "Nebraska, enjoying her trip and exploring the city. Pleasant late-summer weather, green trees, no snow.",
         "During Labor Day weekend, I explored Omaha and visited a place associated with Warren Buffett.", ""),
        ("The woman works as a Graduate and Global Admissions Ambassador in a university admissions office, "
         "sitting at an office desk and using a computer to answer emails from prospective students. She wears "
         "neat business-casual clothing. A professional university administrative office, not a classroom or "
         "a hospital.",
         "I started my first campus job as a Graduate and Global Admissions Ambassador.", ""),
    ]),
}


def backup_v1():
    """Freeze Version 1 once. Later runs never overwrite it."""
    if (V1 / "panels").exists():
        return
    print("[v1] saving Version 1 to", V1)
    shutil.copytree(V1_PANELS, V1 / "panels")
    shutil.copy(config.OUT_DIR / "storyboard.json", V1 / "storyboard.json")
    shutil.copy(config.ROOT / "events.json", V1 / "events.json")
    book = config.OUT_DIR / "book_gpt_image"
    if book.exists():
        shutil.copytree(book, V1 / "book")
        pdf = V1 / "book" / "my_year_in_comics.pdf"
        if pdf.exists():
            shutil.copy(pdf, V1 / "book" / PDF_V1)


def build_v2_storyboard() -> Storyboard:
    sb = Storyboard.model_validate_json((V1 / "storyboard.json").read_text())
    for month, (title, panels) in EDITS.items():
        m = next(x for x in sb.months if x.month == month)
        old = m.panels
        new = []
        for i, (scene, caption, dialogue) in enumerate(panels):
            new.append(Panel(scene=scene,
                             caption=caption if caption is not None else old[i].caption,
                             dialogue=dialogue if dialogue is not None else old[i].dialogue))
        m.title = title
        m.panels = new
    return sb


def build_v2_events():
    events = json.loads((V1 / "events.json").read_text())
    for e in events:
        if e["month"] in STORIES:
            title, text = STORIES[e["month"]]
            e["event"] = f"Title: {title}. {text}"
    (V2 / "events.json").write_text(json.dumps(events, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="append", default=[], help="Month:panel to regenerate, e.g. June:1")
    ap.add_argument("--layout-only", action="store_true")
    args = ap.parse_args()

    backup_v1()
    (V2 / "panels").mkdir(parents=True, exist_ok=True)
    sb_path = V2 / "storyboard.json"
    if sb_path.exists():
        sb = Storyboard.model_validate_json(sb_path.read_text())   # keeps your own caption edits
    else:
        sb = build_v2_storyboard()
        sb_path.write_text(sb.model_dump_json(indent=2))
        build_v2_events()
    names = [m.month for m in sb.months]

    for r in args.redo:
        month, pi = r.split(":")
        f = V2 / "panels" / f"{names.index(month):02d}_{int(pi)}.png"
        if f.exists():
            f.unlink()
            print("[redo] removed", f.name)

    client = None if args.layout_only else OpenAI()
    records, failed, calls = [], [], 0
    for mi, m in enumerate(sb.months):
        for pi, p in enumerate(m.panels):
            dst = V2 / "panels" / f"{mi:02d}_{pi}.png"
            prompt = panel_prompt(p.scene, p.caption, p.dialogue)
            if not dst.exists():
                if m.month not in EDITS and not any(r.startswith(m.month + ":") for r in args.redo):
                    shutil.copy(V1 / "panels" / dst.name, dst)          # unchanged month: reuse V1
                elif args.layout_only:
                    failed.append(f"{m.month} {pi} (missing, run without --layout-only)")
                    continue
                else:
                    calls += 1
                    ok = generate(client, prompt, dst)
                    print(f"[v2] {m.month} panel {pi}: {'ok' if ok else 'FAILED'}")
                    if not ok:
                        failed.append(f"{m.month} {pi}")
                        continue
            records.append({"month": m.month, "month_idx": mi, "panel_idx": pi,
                            "prompt": f"{config.STYLE}, {config.CHARACTER}, {p.scene}",
                            "gpt_prompt": prompt, "seed": None, "path": str(dst)})

    (V2 / "records.json").write_text(json.dumps(records, indent=2))
    print(f"[v2] API calls this run: {calls}")
    if failed:
        print("[v2] not done:", failed, "- run the same command again to retry")
        return
    pdf = build_book(sb, records, V2 / "book", reference_path=REF, pdf_name=PDF_V2)
    print("[v2] saved", pdf)


if __name__ == "__main__":
    main()
