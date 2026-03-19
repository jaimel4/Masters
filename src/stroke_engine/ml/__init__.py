"""
Machine Learning module for stroke detection.

Provides:
    - LVO (Large Vessel Occlusion) detection using 2D ResNet (transfer learning)
    - ICH (Intracerebral Hemorrhage) detection using 3D U-Net encoder

All imports are lazy — the module can be imported without numpy/torch installed.
Actual ML classes are loaded on first access via ``__getattr__``.
"""

import importlib as _importlib

# Whether heavy ML deps (numpy, torch) are available
ML_AVAILABLE = True
try:
    import numpy  # noqa: F401
except ImportError:
    ML_AVAILABLE = False

__all__ = [
    "ML_AVAILABLE",
    # LVO Models
    "LVODetector",
    "LVODetectorLarge",
    # ICH 2D Model (trained on RSNA 2019)
    "MultiWindowICHDetector",
    # LVO Inference
    "LVOInferenceService",
    "LVOPrediction",
    "get_inference_service",
    "predict_lvo",
    # LVO Preprocessing
    "preprocess_ct_image",
    "apply_ct_window",
    "get_inference_transform",
    "get_training_transform",
    "create_dummy_ct_image",
    # ICH Model
    "ICHDetector",
    # ICH Inference
    "ICHInferenceService",
    "ICHPrediction",
    "ICHSubtype",
    "get_ich_service",
    "predict_ich",
    # ICH Preprocessing
    "apply_ct_window_3d",
    "multi_window_ct",
    "crop_or_pad_volume",
    "preprocess_ct_volume",
    "create_dummy_ct_volume",
]

_SUBMODULE_MAP: dict[str, str] = {
    "ICHInferenceService": "stroke_engine.ml.ich_inference",
    "ICHPrediction": "stroke_engine.ml.ich_inference",
    "ICHSubtype": "stroke_engine.ml.ich_inference",
    "get_ich_service": "stroke_engine.ml.ich_inference",
    "predict_ich": "stroke_engine.ml.ich_inference",
    "ICHDetector": "stroke_engine.ml.ich_model",
    "LVOInferenceService": "stroke_engine.ml.inference",
    "LVOPrediction": "stroke_engine.ml.inference",
    "get_inference_service": "stroke_engine.ml.inference",
    "predict_lvo": "stroke_engine.ml.inference",
    "LVODetector": "stroke_engine.ml.models",
    "LVODetectorLarge": "stroke_engine.ml.models",
    "MultiWindowICHDetector": "stroke_engine.ml.models",
    "preprocess_ct_image": "stroke_engine.ml.preprocessing",
    "apply_ct_window": "stroke_engine.ml.preprocessing",
    "get_inference_transform": "stroke_engine.ml.preprocessing",
    "get_training_transform": "stroke_engine.ml.preprocessing",
    "create_dummy_ct_image": "stroke_engine.ml.preprocessing",
    "apply_ct_window_3d": "stroke_engine.ml.volume_preprocessing",
    "multi_window_ct": "stroke_engine.ml.volume_preprocessing",
    "crop_or_pad_volume": "stroke_engine.ml.volume_preprocessing",
    "preprocess_ct_volume": "stroke_engine.ml.volume_preprocessing",
    "create_dummy_ct_volume": "stroke_engine.ml.volume_preprocessing",
}


def __getattr__(name: str):
    if name in _SUBMODULE_MAP:
        module = _importlib.import_module(_SUBMODULE_MAP[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
