"""Step 4: turn monthly event notes into a structured storyboard with the OpenAI API."""
import json
from pathlib import Path

from pydantic import BaseModel, ValidationError

import config


class Panel(BaseModel):
    scene: str       # visual description for Stable Diffusion
    caption: str     # narration box text
    dialogue: str    # one short line, or "" for none


class MonthPage(BaseModel):
    month: str
    title: str
    panels: list[Panel]


class Storyboard(BaseModel):
    months: list[MonthPage]


SYSTEM_PROMPT = f"""You are a comic book storyboard writer.
The user gives you memorable events from their year, at most one per month.
For each month, write a short page title (if the event starts with "Title: ...", use that title exactly) and exactly {config.PANELS_PER_MONTH} panels that tell that event as a small story (setup, key moment, outcome).

Rules for each panel:
- scene: a visual description for an image model, at most 30 words. Describe setting, action, pose, camera framing and mood.
  Refer to the main character only as "the woman". Do not describe her face, hair or age.
  Always state what she is wearing, suited to the month, season and place (e.g. "in a red winter sweater").
  The woman is the only clearly visible person. Other people may appear only "seen from behind" or "in the background",
  and never describe their hair, glasses, face or clothes (the image model copies those details onto the woman).
  At most one animal per panel. If the event has several animals, show them in different panels.
  Do not ask for any text, signs or letters in the image.
- caption: narration in first person, at most 20 words.
- dialogue: one short spoken line, at most 12 words, or an empty string.
Keep months in chronological order and keep the month names exactly as given."""


def _validate(sb: Storyboard, events: list[dict]) -> None:
    expected = [e["month"] for e in events]
    got = [m.month for m in sb.months]
    if got != expected:
        raise ValueError(f"month mismatch: expected {expected}, got {got}")
    for m in sb.months:
        if len(m.panels) != config.PANELS_PER_MONTH:
            raise ValueError(f"{m.month}: {len(m.panels)} panels")
        for p in m.panels:
            if not p.scene.strip():
                raise ValueError(f"{m.month}: empty scene")


def make_storyboard(events: list[dict], max_retries: int = 2) -> Storyboard:
    """events: [{"month": "January", "event": "..."}, ...]"""
    from openai import OpenAI

    client = OpenAI()
    user_msg = "\n".join(f"{e['month']}: {e['event']}" for e in events)
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.responses.parse(
                model=config.LLM_MODEL,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                text_format=Storyboard,
            )
            sb = resp.output_parsed
            if sb is None:
                raise ValueError("model returned no parsed output")
            _validate(sb, events)
            return sb
        except (ValidationError, ValueError) as e:
            last_err = e
            print(f"[storyboard] attempt {attempt + 1} invalid: {e}")
    raise RuntimeError(f"storyboard failed after {max_retries + 1} attempts: {last_err}")


def load_or_make(events: list[dict], cache: Path) -> Storyboard:
    """Reuse a saved storyboard so reruns do not call the API again."""
    if cache.exists():
        return Storyboard.model_validate_json(cache.read_text())
    sb = make_storyboard(events)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(sb.model_dump_json(indent=2))
    return sb


if __name__ == "__main__":
    events = json.loads((config.ROOT / "events.json").read_text())
    sb = make_storyboard(events)
    print(sb.model_dump_json(indent=2))
