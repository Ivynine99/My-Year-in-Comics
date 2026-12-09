"""Step 5: arrange panels, captions and speech bubbles into comic pages (PNG + PDF)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import config

PAGE_W = 1100
MARGIN = 40
GUTTER = 28
PANEL = 500                 # panels are drawn at 500x500
TITLE_H = 110
ROW_H = PANEL + GUTTER
PAGE_H = TITLE_H + MARGIN + config.PANELS_PER_MONTH * ROW_H + MARGIN - GUTTER
TEXT_W = PAGE_W - 2 * MARGIN - PANEL - GUTTER

BG = (250, 247, 240)
INK = (25, 25, 25)
CAPTION_BG = (255, 236, 150)


def _font(size: int, bold: bool = False):
    name = "ComicNeue-Bold.ttf" if bold else "ComicNeue-Regular.ttf"
    for p in [config.FONT_DIR / name,
              Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
                   else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


def _wrap(draw, text: str, font, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _text_block_h(draw, lines, font, spacing=8):
    if not lines:
        return 0
    h = font.getbbox("Ag")[3]
    return len(lines) * h + (len(lines) - 1) * spacing


def _draw_lines(draw, xy, lines, font, spacing=8):
    x, y = xy
    h = font.getbbox("Ag")[3]
    for line in lines:
        draw.text((x, y), line, font=font, fill=INK)
        y += h + spacing


def _caption_box(draw, x, y, w, text, font) -> int:
    pad = 16
    lines = _wrap(draw, text, font, w - 2 * pad)
    h = _text_block_h(draw, lines, font) + 2 * pad
    draw.rectangle([x, y, x + w, y + h], fill=CAPTION_BG, outline=INK, width=3)
    _draw_lines(draw, (x + pad, y + pad), lines, font)
    return h


def _speech_bubble(draw, x, y, w, text, font, tail_left: bool) -> int:
    pad = 22
    lines = _wrap(draw, f"“{text}”", font, w - 2 * pad)
    h = _text_block_h(draw, lines, font) + 2 * pad
    draw.rounded_rectangle([x, y, x + w, y + h], radius=28, fill="white", outline=INK, width=3)
    # tail points toward the panel
    cy = y + h // 2
    if tail_left:
        tail = [(x + 2, cy - 14), (x - 30, cy + 10), (x + 2, cy + 14)]
    else:
        tail = [(x + w - 2, cy - 14), (x + w + 30, cy + 10), (x + w - 2, cy + 14)]
    draw.polygon(tail, fill="white")
    draw.line([tail[0], tail[1], tail[2]], fill=INK, width=3)
    _draw_lines(draw, (x + pad, y + pad), lines, font)
    return h


def make_page(month_page, panel_paths: list[str]) -> Image.Image:
    page = Image.new("RGB", (PAGE_W, PAGE_H), BG)
    draw = ImageDraw.Draw(page)

    title_font = _font(52, bold=True)
    draw.text((MARGIN, 30), month_page.month.upper(), font=title_font, fill=INK)
    mw = draw.textlength(month_page.month.upper(), font=title_font)
    draw.text((MARGIN + mw + 24, 44), month_page.title, font=_font(34), fill=INK)
    draw.line([MARGIN, TITLE_H, PAGE_W - MARGIN, TITLE_H], fill=INK, width=4)

    cap_font, dia_font = _font(28), _font(30, bold=True)
    for i, (panel, path) in enumerate(zip(month_page.panels, panel_paths)):
        y = TITLE_H + MARGIN + i * ROW_H
        img_left = i % 2 == 0                      # zigzag layout
        img_x = MARGIN if img_left else PAGE_W - MARGIN - PANEL
        txt_x = MARGIN + PANEL + GUTTER if img_left else MARGIN

        img = Image.open(path).convert("RGB").resize((PANEL, PANEL), Image.LANCZOS)
        page.paste(img, (img_x, y))
        draw.rectangle([img_x, y, img_x + PANEL, y + PANEL], outline=INK, width=5)

        # measure the text block first, then centre it vertically beside the panel
        cap_pad, dia_pad, gap = 16, 22, 30
        cap_lines = _wrap(draw, panel.caption, cap_font, TEXT_W - 2 * cap_pad)
        cap_h = _text_block_h(draw, cap_lines, cap_font) + 2 * cap_pad
        has_dia = bool(panel.dialogue.strip())
        bubble_x, bubble_w = txt_x + 30, TEXT_W - 60
        dia_h = 0
        if has_dia:
            dia_lines = _wrap(draw, f"\u201c{panel.dialogue}\u201d", dia_font, bubble_w - 2 * dia_pad)
            dia_h = _text_block_h(draw, dia_lines, dia_font) + 2 * dia_pad
        block_h = cap_h + (gap + dia_h if has_dia else 0)
        ty = y + max((PANEL - block_h) // 2, 0)
        _caption_box(draw, txt_x, ty, TEXT_W, panel.caption, cap_font)
        if has_dia:
            _speech_bubble(draw, bubble_x, ty + cap_h + gap, bubble_w, panel.dialogue, dia_font,
                           tail_left=img_left)
    return page


def make_cover(reference_path: Path | None, year: str = "2026", name: str = "") -> Image.Image:
    page = Image.new("RGB", (PAGE_W, PAGE_H), BG)
    draw = ImageDraw.Draw(page)
    f_big, f_mid = _font(96, bold=True), _font(48)
    for text, font, y in [("MY YEAR", f_big, 120), ("IN COMICS", f_big, 230), (year, f_mid, 360)]:
        w = draw.textlength(text, font=font)
        draw.text(((PAGE_W - w) / 2, y), text, font=font, fill=INK)
    if reference_path and Path(reference_path).exists():
        ref = Image.open(reference_path).convert("RGB").resize((640, 640), Image.LANCZOS)
        x = (PAGE_W - 640) // 2
        page.paste(ref, (x, 470))
        draw.rectangle([x, 470, x + 640, 1110], outline=INK, width=6)
    if name:
        w = draw.textlength(name, font=f_mid)
        draw.text(((PAGE_W - w) / 2, 1160), name, font=f_mid, fill=INK)
    return page


def build_book(storyboard, records: list[dict], out_dir: Path,
               reference_path: Path | None = None, name: str = "",
               pdf_name: str = "my_year_in_comics.pdf") -> Path:
    """Save one PNG per page and a combined PDF. Returns the PDF path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = [make_cover(reference_path, name=name)]
    for mi, month in enumerate(storyboard.months):
        paths = [r["path"] for r in sorted(
            (r for r in records if r["month_idx"] == mi), key=lambda r: r["panel_idx"])]
        pages.append(make_page(month, paths))
    for i, p in enumerate(pages):
        p.save(out_dir / f"page_{i:02d}.png")
    pdf = out_dir / pdf_name
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=150)
    return pdf
