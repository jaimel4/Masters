"""
Machine Learning module for stroke detection.

Provides LVO (Large Vessel Occlusion) detection using deep learning.

Example:
    from stroke_engine.ml import predict_lvo, LVOPrediction

    prediction = predict_lvo(ct_image)
    print(f"LVO detected: {prediction.detected}")
    print(f"Probability: {prediction.probability:.2%}")
"""

from stroke_engine.ml.inference import (
    LVOInferenceService,
    LVOPrediction,
    get_inference_service,
    predict_lvo,
)
from stroke_engine.ml.models import LVODetector, LVODetectorLarge
from stroke_engine.ml.preprocessing import (
    apply_ct_window,
    create_dummy_ct_image,
    get_inference_transform,
    get_training_transform,
    preprocess_ct_image,
)

__all__ = [
    # Models
    "LVODetector",
    "LVODetectorLarge",
    # Inference
    "LVOInferenceService",
    "LVOPrediction",
    "get_inference_service",
    "predict_lvo",
    # Preprocessing
    "preprocess_ct_image",
    "apply_ct_window",
    "get_inference_transform",
    "get_training_transform",
    "create_dummy_ct_image",
]
