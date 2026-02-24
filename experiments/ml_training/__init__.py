"""
ML training pipeline for ICH detection model comparison.

This package implements the training, evaluation, and comparison of classical
machine learning and deep learning approaches for automated intracranial
haemorrhage (ICH) detection on non-contrast CT. It supports training on the
RSNA 2019 Intracranial Hemorrhage Detection dataset and external validation
on the CQ500 dataset.

Research context:
    This pipeline addresses RQ5 of the thesis: How do classical ML approaches
    compare with deep CNNs for automated ICH detection on non-contrast CT?

Modules:
    datasets    — Dataset classes, DICOM loading, patient-level splitting
    features    — Handcrafted feature extraction (histograms, GLCM, spatial)
    models      — MultiWindowResNet50 for 2D slice-level classification
    train_baselines — SVM, LogReg, RF training with GridSearchCV
    train_deep  — ResNet-50 training loop with MPS/CUDA support
    evaluate    — Metrics, bootstrap CIs, external validation
    visualization — Grad-CAM, ROC curves, confusion matrices, training curves
    compare_models — Unified comparison table and figure generation
"""
