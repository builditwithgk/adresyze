"""A synthetic sample ad, so the package does something useful without any model.

``adresyze demo`` draws a made-up ad (shapes and text, no third-party artwork), writes
the layout a vision model would have produced for it, and reflows it into other aspect
ratios. It touches no GPU and no network, and the ad is brand-free so it can ship in
the package.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .normalize import normalize
from .preview import contact_sheet, strip
from .resize import plan, render
from .schema import Layout, RawLayout

WIDTH, HEIGHT = 1200, 628
DEMO_TARGETS = ("1:1", "4:5", "9:16")


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _text_box(draw: ImageDraw.ImageDraw, xy, text: str, font, fill) -> list[float]:
    """Draw text and return its exact pixel box."""
    draw.text(xy, text, font=font, fill=fill)
    x1, y1, x2, y2 = draw.textbbox(xy, text, font=font)
    return [x1, y1, x2, y2]


def demo_ad() -> tuple[Image.Image, dict]:
    """Return the sample ad and its layout in the shape a model would emit."""
    image = Image.new("RGB", (WIDTH, HEIGHT), (20, 33, 61))
    draw = ImageDraw.Draw(image)
    # Soft vertical gradient, so the background is not a flat colour.
    for y in range(HEIGHT):
        shade = int(20 + 30 * y / HEIGHT)
        draw.line([(0, y), (WIDTH, y)], fill=(shade, shade + 20, 61 + shade // 2))

    elements: list[dict] = []

    def add(kind: str, box, priority: int = 1) -> None:
        elements.append(
            {"type": kind, "bbox": [float(v) for v in box], "priority": priority, "must_preserve": True}
        )

    add("background", (0, 0, WIDTH, HEIGHT), priority=3)

    # Logo: a circle and a word.
    draw.ellipse((60, 50, 120, 110), fill=(252, 163, 17))
    word = _text_box(draw, (136, 62), "Brightly", _font(40), (255, 255, 255))
    add("logo", (60, 50, word[2], 110))

    # Headline, two lines.
    head1 = _text_box(draw, (60, 190), "Fresh juice,", _font(78), (255, 255, 255))
    head2 = _text_box(draw, (60, 280), "delivered daily", _font(78), (252, 163, 17))
    add("headline", (head1[0], head1[1], max(head1[2], head2[2]), head2[3]))

    # Call-to-action button.
    draw.rounded_rectangle((60, 440, 360, 530), radius=18, fill=(252, 163, 17))
    _text_box(draw, (104, 462), "Order now", _font(44), (20, 33, 61))
    add("cta", (60, 440, 360, 530))  # the text sits inside the button; the button is the element

    # Product: a bottle drawn from two shapes.
    draw.rounded_rectangle((840, 150, 1000, 540), radius=40, fill=(255, 255, 255))
    draw.rounded_rectangle((890, 90, 950, 160), radius=14, fill=(200, 200, 210))
    add("product", (840, 90, 1000, 540))

    # Price badge.
    draw.ellipse((980, 70, 1140, 230), fill=(224, 49, 49))
    _text_box(draw, (1003, 125), "Rs 99", _font(44), (255, 255, 255))
    add("price", (980, 70, 1140, 230))

    raw = {
        "elements": elements,
        "dominant_colors": ["#14213d", "#fca311", "#ffffff"],
        "aspect_ratio": "1.91:1",
        "platform_guess": "display banner",
        "image_file": "demo_ad.jpg",
        "source_width": WIDTH,
        "source_height": HEIGHT,
        # The boxes above are already in image pixels, so the model's grid is the image.
        "grid_width": WIDTH,
        "grid_height": HEIGHT,
    }
    return image, raw


def demo_layout() -> tuple[Image.Image, Layout]:
    """The sample ad with its layout, normalised the same way a real model's output is."""
    image, raw = demo_ad()
    layout, _ = normalize(RawLayout.model_validate(raw))
    return image, layout


def run_demo(out_dir: Path, targets: tuple[str, ...] = DEMO_TARGETS) -> list[str]:
    """Write the sample ad, its layout and the reflowed versions. Returns report lines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    image, raw = demo_ad()
    layout, _ = normalize(RawLayout.model_validate(raw))

    image.save(out_dir / "demo_ad.jpg", quality=92)
    (out_dir / "demo_ad.json").write_text(json.dumps(raw, indent=2))
    lines = [f"wrote {out_dir / 'demo_ad.jpg'} and {out_dir / 'demo_ad.json'}"]

    for target in targets:
        p = plan(layout, target)
        name = f"demo_{target.replace(':', 'x')}.jpg"
        render(image, p).save(out_dir / name, quality=92)
        lines.append(f"{name:<18} {p.describe()}")

    row, _ = strip(image, layout, targets)
    contact_sheet([row]).save(out_dir / "demo_sheet.png")
    lines.append(f"wrote {out_dir / 'demo_sheet.png'} (before and after)")
    return lines
