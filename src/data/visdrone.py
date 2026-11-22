"""VisDrone2019-DET annotation converter and ignored-region prediction filter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

# VisDrone2019-DET class IDs:
# 0: ignored regions, 1: pedestrian, 2: people, 3: bicycle, 4: car, 5: van,
# 6: truck, 7: tricycle, 8: awning-tricycle, 9: bus, 10: motor, 11: others
VISDRONE_POLICIES: dict[str, dict[int, int]] = {
    "strict_4wheel": {
        1: 6,  # pedestrian -> person
        2: 6,  # people -> person
        4: 5,  # car -> vehicle
        5: 5,  # van -> vehicle
        6: 5,  # truck -> vehicle
        9: 5,  # bus -> vehicle
    },
    "broad_vehicle": {
        1: 6,  # pedestrian -> person
        2: 6,  # people -> person
        3: 5,  # bicycle -> vehicle
        4: 5,  # car -> vehicle
        5: 5,  # van -> vehicle
        6: 5,  # truck -> vehicle
        7: 5,  # tricycle -> vehicle
        8: 5,  # awning-tricycle -> vehicle
        9: 5,  # bus -> vehicle
        10: 5,  # motor -> vehicle
    },
}

VISDRONE_IGNORED_CATEGORY = 0
VISDRONE_OTHERS_CATEGORY = 11

AITOD_2CLASS_CATEGORIES: list[dict[str, Any]] = [
    {"id": 5, "name": "vehicle"},
    {"id": 6, "name": "person"},
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _parse_visdrone_line(line: str) -> tuple[float, float, float, float, int, int] | None:
    """Parse one VisDrone annotation line into (x, y, w, h, score, category_id)."""
    stripped = line.strip()
    if not stripped:
        return None
    parts = [p.strip() for p in stripped.split(",") if p.strip() != ""]
    if len(parts) < 6:
        return None
    x, y, w, h = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    score = int(float(parts[4]))
    category_id = int(float(parts[5]))
    return x, y, w, h, score, category_id


def convert_visdrone_to_coco(
    images_dir: Path,
    annotations_dir: Path,
    *,
    policy: str = "strict_4wheel",
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Convert VisDrone2019-DET .txt annotations to 2-class AI-TOD COCO JSON.

    Drops score == 0 entries, category 11 (others), category 0 (ignored regions),
    and non-positive bounding boxes.
    """
    if policy not in VISDRONE_POLICIES:
        raise ValueError(
            f"Unknown VisDrone policy {policy!r}; expected one of {sorted(VISDRONE_POLICIES)}"
        )

    images_dir = Path(images_dir)
    annotations_dir = Path(annotations_dir)
    cat_map = VISDRONE_POLICIES[policy]

    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, img_path in enumerate(image_files, start=1):
        with Image.open(img_path) as im:
            width, height = im.size
        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": int(width),
                "height": int(height),
            }
        )

        txt_path = annotations_dir / f"{img_path.stem}.txt"
        if not txt_path.is_file():
            continue

        for line in txt_path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_visdrone_line(line)
            if parsed is None:
                continue
            x, y, w, h, score, vis_cat = parsed
            if score == 0 or vis_cat in (VISDRONE_IGNORED_CATEGORY, VISDRONE_OTHERS_CATEGORY):
                continue
            if vis_cat not in cat_map:
                continue
            if w <= 0.0 or h <= 0.0:
                continue

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_map[vis_cat],
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {"description": f"VisDrone2019-DET ({policy})"},
        "images": images,
        "categories": [dict(c) for c in AITOD_2CLASS_CATEGORIES],
        "annotations": annotations,
    }

    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(coco, indent=2), encoding="utf-8")

    return coco


def extract_visdrone_ignored_regions(
    annotations_dir: Path,
    coco: dict[str, Any],
) -> dict[int, list[list[float]]]:
    """Extract VisDrone category-0 ignored regions keyed by COCO image_id."""
    annotations_dir = Path(annotations_dir)
    ignored: dict[int, list[list[float]]] = {}

    for img in coco.get("images", []):
        stem = Path(img["file_name"]).stem
        txt_path = annotations_dir / f"{stem}.txt"
        if not txt_path.is_file():
            continue
        regions: list[list[float]] = []
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_visdrone_line(line)
            if parsed is None:
                continue
            x, y, w, h, _score, vis_cat = parsed
            if vis_cat == VISDRONE_IGNORED_CATEGORY and w > 0.0 and h > 0.0:
                regions.append([x, y, w, h])
        if regions:
            ignored[int(img["id"])] = regions

    return ignored


def filter_predictions_in_ignored_regions(
    predictions: list[dict[str, Any]],
    ignored_regions: dict[int, list[list[float]]],
    *,
    ioa_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Drop predictions whose Intersection-over-Prediction-Area exceeds ioa_threshold."""
    if not (0.0 <= ioa_threshold <= 1.0):
        raise ValueError("ioa_threshold must be in [0.0, 1.0]")

    filtered: list[dict[str, Any]] = []
    for pred in predictions:
        regions = ignored_regions.get(int(pred["image_id"]))
        if not regions:
            filtered.append(pred)
            continue

        px, py, pw, ph = (float(v) for v in pred["bbox"])
        pred_area = pw * ph
        if pred_area <= 0.0:
            continue

        in_ignored = False
        for ix, iy, iw, ih in regions:
            inter_w = max(0.0, min(px + pw, ix + iw) - max(px, ix))
            if inter_w <= 0.0:
                continue
            inter_h = max(0.0, min(py + ph, iy + ih) - max(py, iy))
            if inter_h <= 0.0:
                continue
            if (inter_w * inter_h) / pred_area > ioa_threshold:
                in_ignored = True
                break

        if not in_ignored:
            filtered.append(pred)

    return filtered
