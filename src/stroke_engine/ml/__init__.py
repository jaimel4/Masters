"""
Machine Learning module for stroke detection.

Provides:
    - LVO (Large Vessel Occlusion) detection using 2D ResNet (transfer learning)
    - ICH (Intracerebral Hemorrhage) detection using 3D U-Net encoder

Example — LVO:
    from stroke_engine.ml import predict_lvo, LVOPrediction

    prediction = predict_lvo(ct_image)
    print(f"LVO detected: {prediction.detected}")
    print(f"Probability: {prediction.probability:.2%}")

Example — ICH:
    from stroke_engine.ml import predict_ich, ICHPrediction

    prediction = predict_ich(ct_volume)
    print(f"ICH detected: {prediction.detected}")
    print(f"Volume: {prediction.volume_ml} mL")
"""

from stroke_engine.ml.ich_inference import (
    ICHInferenceService,
    ICHPrediction,
    ICHSubtype,
    get_ich_service,
    predict_ich,
)
from stroke_engine.ml.ich_model import ICHDetector
from stroke_engine.ml.inference import (
    LVOInferenceService,
    LVOPrediction,
    get_inference_service,
    predict_lvo,
)
from stroke_engine.ml.models import LVODetector, LVODetectorLarge, MultiWindowICHDetector
from stroke_engine.ml.preprocessing import (
    apply_ct_window,
    create_dummy_ct_image,
    get_inference_transform,
    get_training_transform,
    preprocess_ct_image,
)
from stroke_engine.ml.volume_preprocessing import (
    apply_ct_window_3d,
    create_dummy_ct_volume,
    crop_or_pad_volume,
    multi_window_ct,
    preprocess_ct_volume,
)

__all__ = [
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
