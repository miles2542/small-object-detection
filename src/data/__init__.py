"""Data loading, dataset conversion, EDA, and preprocessing utilities."""

from src.data.converter import (
    convert_coco_to_yolo,
    create_stratified_mini_dataset,
    generate_ultralytics_yaml,
    sanitize_bbox,
)
from src.data.download import (
    download_aitod,
    download_datasets,
    download_visdrone,
)
from src.data.eda import (
    analyze_split,
    run_eda,
)
from src.data.subset import (
    AITOD_CLASSES,
    CLASS_TO_ID,
    SCALE_BINS,
    get_scale_bin,
    select_stratified_subset,
)
from src.data.visdrone import (
    AITOD_2CLASS_CATEGORIES,
    VISDRONE_POLICIES,
    convert_visdrone_to_coco,
    extract_visdrone_ignored_regions,
    filter_predictions_in_ignored_regions,
)

__all__ = [
    "AITOD_2CLASS_CATEGORIES",
    "AITOD_CLASSES",
    "CLASS_TO_ID",
    "SCALE_BINS",
    "VISDRONE_POLICIES",
    "analyze_split",
    "convert_coco_to_yolo",
    "convert_visdrone_to_coco",
    "create_stratified_mini_dataset",
    "download_aitod",
    "download_datasets",
    "download_visdrone",
    "extract_visdrone_ignored_regions",
    "filter_predictions_in_ignored_regions",
    "generate_ultralytics_yaml",
    "get_scale_bin",
    "run_eda",
    "sanitize_bbox",
    "select_stratified_subset",
]
