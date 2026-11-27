"""Build icon templates for rebuild_icons.json from a game screenshot.

The HUD draws each resource as a dark glyph on a pale pill.  Templates are
square grayscale crops rescaled to 30x30, the frame the vision matcher resizes
them to at runtime.  Boxes are measured on the source screenshot; the glyph
should fill about 26 of the 30 pixels, as the existing templates do.

    python rebuild_icon_templates.py --image field_data/screenshots/stage.png \
        --icon steel=349,45,414,110 --icon fire=348,192,413,257

    python rebuild_icon_templates.py --image ... --icon ... --preview out.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 30
from rebuild_app import asset_path


ICONS = asset_path("rebuild_icons.json")


def build(image: Image.Image, box: tuple[int, int, int, int]) -> np.ndarray:
    crop = image.convert("L").crop(box)
    return np.asarray(crop.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def parse_box(text: str) -> tuple[str, tuple[int, int, int, int]]:
    key, _, values = text.partition("=")
    parts = [int(value) for value in values.split(",")]
    if not key or len(parts) != 4 or parts[0] >= parts[2] or parts[1] >= parts[3]:
        raise argparse.ArgumentTypeError(f"图标区域应写成 name=x0,y0,x1,y1，收到 {text}")
    return key, tuple(parts)


def main():
    parser = argparse.ArgumentParser(description="从游戏截图生成资源图标模板")
    parser.add_argument("--image", type=Path, required=True, help="包含图标的任务栏截图")
    parser.add_argument("--icon", type=parse_box, action="append", required=True,
                        help="模板名与截图中的方框，可重复")
    parser.add_argument("--preview", type=Path, help="把新模板放大后写到该图片，便于核对")
    parser.add_argument("--output", type=Path, default=ICONS, help="模板 JSON，默认就地更新")
    args = parser.parse_args()

    image = Image.open(args.image)
    data = json.loads(ICONS.read_text(encoding="utf-8"))
    templates = []
    for key, box in args.icon:
        gray = build(image, box)
        data[key] = gray.astype(np.uint8).tobytes().hex()
        templates.append((key, gray))
        print(f"{key}: {box} -> {SIZE}x{SIZE}，灰度均值 {gray.mean():.0f}")
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写入 {args.output}")

    if args.preview:
        tiles = [Image.fromarray(gray.astype(np.uint8)).resize((240, 240), Image.NEAREST)
                 for _, gray in templates]
        canvas = Image.new("L", (240 * len(tiles), 240), 255)
        for index, tile in enumerate(tiles):
            canvas.paste(tile, (index * 240, 0))
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(args.preview)
        print(f"预览 {args.preview}")


if __name__ == "__main__":
    main()
