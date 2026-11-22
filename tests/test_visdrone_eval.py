"""Unit tests for VisDrone2019-DET conversion, ignored-region filtering, and category_map forwarding."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image
from sahi.prediction import ObjectPrediction, PredictionResult
from ultralytics.engine.results import Results

from src.data.visdrone import (
    convert_visdrone_to_coco,
    extract_visdrone_ignored_regions,
    filter_predictions_in_ignored_regions,
)
from src.eval.coco_eval import evaluate_coco
from src.infer.high_res import export_high_res_predictions
from src.infer.sahi import export_sahi_predictions
from src.infer.utils import CANONICAL_CLASSES


def _make_visdrone_fixture(tmp_path: Path) -> tuple[Path, Path]:
    images_dir = tmp_path / "images"
    anns_dir = tmp_path / "annotations"
    images_dir.mkdir(parents=True)
    anns_dir.mkdir(parents=True)

    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(images_dir / "img_001.jpg")
    Image.new("RGB", (640, 480), color=(0, 0, 0)).save(images_dir / "img_002.jpg")

    # Format: x,y,w,h,score,category,truncation,occlusion
    (anns_dir / "img_001.txt").write_text(
        """\
10,10,50,50,0,0,0,0
20,20,10,20,1,1,0,0
40,20,15,25,1,2,0,0
80,30,20,20,1,3,0,0
120,40,40,30,1,4,0,0
180,40,50,35,1,5,0,0
250,40,60,40,1,6,0,0
320,40,25,20,1,7,0,0
360,40,25,20,1,8,0,0
400,40,70,45,1,9,0,0
490,40,20,20,1,10,0,0
530,40,20,20,1,11,0,0
560,40,20,20,0,4,0,0
590,40,0,20,1,4,0,0
""",
        encoding="utf-8",
    )
    (anns_dir / "img_002.txt").write_text("100,100,30,20,1,4,0,0\n", encoding="utf-8")
    return images_dir, anns_dir


def test_convert_visdrone_strict_and_broad_policies(tmp_path: Path) -> None:
    images_dir, anns_dir = _make_visdrone_fixture(tmp_path)

    strict = convert_visdrone_to_coco(images_dir, anns_dir, policy="strict_4wheel")
    assert [c["id"] for c in strict["categories"]] == [5, 6]
    assert len(strict["images"]) == 2
    # img_001: 2 person (1,2) + 4 vehicle (4,5,6,9) = 6; img_002: 1 vehicle (4) => 7 total
    assert len(strict["annotations"]) == 7
    assert sum(1 for a in strict["annotations"] if a["category_id"] == 6) == 2
    assert sum(1 for a in strict["annotations"] if a["category_id"] == 5) == 5

    broad = convert_visdrone_to_coco(images_dir, anns_dir, policy="broad_vehicle")
    # Adds bicycle(3), tricycle(7), awning-tricycle(8), motor(10) => +4 => 11 total
    assert len(broad["annotations"]) == 11
    assert sum(1 for a in broad["annotations"] if a["category_id"] == 6) == 2
    assert sum(1 for a in broad["annotations"] if a["category_id"] == 5) == 9

    # Must pass evaluate_coco() without ignore=1 validation errors
    metrics, _ = evaluate_coco(strict, [])
    assert metrics["category_ids"] == [5, 6]


def test_ignored_region_prediction_filtering(tmp_path: Path) -> None:
    images_dir, anns_dir = _make_visdrone_fixture(tmp_path)
    coco = convert_visdrone_to_coco(images_dir, anns_dir, policy="strict_4wheel")
    ignored = extract_visdrone_ignored_regions(anns_dir, coco)

    assert 1 in ignored
    assert ignored[1] == [[10.0, 10.0, 50.0, 50.0]]
    assert 2 not in ignored

    preds = [
        # Fully inside [10, 10, 50, 50] -> IoA = 1.0 > 0.5 -> dropped
        {"image_id": 1, "category_id": 5, "bbox": [15.0, 15.0, 20.0, 20.0], "score": 0.9},
        # Partially overlapping: x in [50, 60] overlaps [10, 60] by 10x20 / 40x20 = 0.25 <= 0.5 -> kept
        {"image_id": 1, "category_id": 5, "bbox": [50.0, 20.0, 40.0, 20.0], "score": 0.8},
        # Image 2 has no ignored regions -> kept
        {"image_id": 2, "category_id": 5, "bbox": [15.0, 15.0, 20.0, 20.0], "score": 0.7},
    ]
    kept = filter_predictions_in_ignored_regions(preds, ignored, ioa_threshold=0.5)
    assert len(kept) == 2
    assert [p["score"] for p in kept] == [0.8, 0.7]


def test_export_high_res_forwards_category_map(tmp_path: Path) -> None:
    images_dir, anns_dir = _make_visdrone_fixture(tmp_path)
    coco_path = tmp_path / "visdrone_val.json"
    convert_visdrone_to_coco(images_dir, anns_dir, policy="strict_4wheel", output_json=coco_path)

    weights = tmp_path / "dummy.pt"
    weights.write_bytes(b"weights")

    mock_model = MagicMock()
    mock_model.names = CANONICAL_CLASSES
    res = Results(
        orig_img=np.zeros((480, 640, 3), dtype=np.uint8),
        path="img_001.jpg",
        names=CANONICAL_CLASSES,
        boxes=torch.tensor(
            [
                [10.0, 10.0, 40.0, 40.0, 0.9, 0.0],  # airplane (0) -> filtered out
                [50.0, 50.0, 90.0, 80.0, 0.8, 5.0],  # vehicle (5) -> kept as 5
                [100.0, 50.0, 115.0, 85.0, 0.7, 6.0],  # person (6) -> kept as 6
            ],
            dtype=torch.float32,
        ),
    )
    res.speed = {"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5}
    mock_model.predict.return_value = [res]

    out_dir = tmp_path / "high_res_out"
    with patch("src.infer.high_res.YOLO", return_value=mock_model):
        manifest = export_high_res_predictions(
            weights=weights,
            data=coco_path,
            output_dir=out_dir,
            image_root=images_dir,
            image_size=800,
            category_map={5: 5, 6: 6},
        )

    assert manifest["total_images"] == 2
    preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
    # 2 kept detections per image * 2 images = 4
    assert len(preds) == 4
    assert {p["category_id"] for p in preds} == {5, 6}


def test_export_sahi_forwards_category_map(tmp_path: Path) -> None:
    images_dir, anns_dir = _make_visdrone_fixture(tmp_path)
    coco_path = tmp_path / "visdrone_val.json"
    convert_visdrone_to_coco(images_dir, anns_dir, policy="strict_4wheel", output_json=coco_path)

    weights = tmp_path / "dummy.pt"
    weights.write_bytes(b"weights")

    mock_det_model = MagicMock()
    mock_det_model.category_names = list(CANONICAL_CLASSES.values())

    sahi_preds = [
        ObjectPrediction(bbox=[10.0, 10.0, 30.0, 30.0], category_id=0, category_name="airplane", score=0.9),
        ObjectPrediction(bbox=[50.0, 50.0, 90.0, 80.0], category_id=5, category_name="vehicle", score=0.8),
        ObjectPrediction(bbox=[100.0, 50.0, 115.0, 85.0], category_id=6, category_name="person", score=0.7),
    ]
    mock_sahi_result = PredictionResult(
        object_prediction_list=sahi_preds,
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        durations_in_seconds={"slice": 0.01, "prediction": 0.02, "postprocess": 0.005},
    )

    out_dir = tmp_path / "sahi_out"
    with (
        patch("src.infer.sahi.AutoDetectionModel.from_pretrained", return_value=mock_det_model),
        patch("src.infer.sahi.get_sliced_prediction", return_value=mock_sahi_result),
    ):
        manifest = export_sahi_predictions(
            weights=weights,
            data=coco_path,
            output_dir=out_dir,
            image_root=images_dir,
            category_map={5: 5, 6: 6},
        )

    assert manifest["total_images"] == 2
    preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
    assert len(preds) == 4
    assert {p["category_id"] for p in preds} == {5, 6}
