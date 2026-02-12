# Model Card: LVO Detector

**Model name:** LVO Detector (Large Vessel Occlusion)
**Version:** lvo-detector-small-v1 / lvo-detector-large-v1
**Last updated:** 2026-02-02
**Status:** Research/education only; not validated for clinical use.

---

## 1. Intended use

- **Primary use:** Output a probability of large vessel occlusion (LVO) from a single CT (or synthetic) image for use in **research and education** within the Stroke Decision Engine.
- **Intended users:** Researchers and educators; not for direct clinical decision-making.
- **Out of scope:** Diagnosis or treatment decisions in patient care; use on populations or imaging protocols other than those described below without validation.

---

## 2. Model architecture

- **Small variant:** ResNet18 backbone (ImageNet pre-trained), custom classification head: dropout → linear(512 → 256) → ReLU → dropout → linear(256 → 1) → Sigmoid. Input: 3×224×224. Output: single scalar probability in [0, 1].
- **Large variant:** ResNet50 backbone (ImageNet pre-trained), same style head (2048 → 256 → 1). Input/output same as small.
- **Framework:** PyTorch; inference via `stroke_engine.ml.inference.LVOInferenceService`.
- **Training:** Currently **transfer learning from ImageNet only**; no stroke/LVO-specific training in this repository. For demo, a synthetic prediction path is available when no trained weights are loaded.

---

## 3. Data

- **Training data (current):** ImageNet pre-training only. No LVO/CT training data is included or required to run the demo.
- **Expected input at inference:** Preprocessed 2D image (e.g. single slice or projection) resized and normalized to 3×224×224; in production this would be derived from NCCT/CTA with appropriate windowing (see `stroke_engine.ml.preprocessing`).
- **Data limitations:** No formal train/validation/test split for LVO in this repo; performance characteristics are not established for any specific dataset or protocol.

---

## 4. Performance and validation

- **Validation status:** Not validated on LVO datasets (e.g. RSNA, ISLES, or institutional data). Metrics (sensitivity, specificity, AUC, etc.) are **not** reported.
- **Known limitations:** (1) Architecture is generic; (2) no LVO-specific training in this codebase; (3) preprocessing and slice selection are simplified; (4) single-image input may not reflect full CT exam. Use only in a research/educational context.

---

## 5. Ethical and safety considerations

- **Bias and fairness:** Not assessed; no demographic or site-level evaluation.
- **Safety:** The model is used only as an **optional** input (LVO probability) to the decision engine. Treatment recommendations do not rely solely on this output; eligibility and benefit logic use multiple clinical inputs. See [RISK_ANALYSIS.md](RISK_ANALYSIS.md) and intended use statement in [README.md](../README.md).

---

## 6. Maintenance and versioning

- **Versioning:** Model version is exposed in API responses (e.g. `model_version`: `lvo-detector-small-v1`).
- **Retraining:** Not part of this repository; any future LVO-specific training would require separate data, labeling, and validation and should be documented in an updated model card.
- **References:** ResNet: He et al.; ImageNet: Russakovsky et al. Clinical LVO references: AHA/ASA 2019, HERMES, DAWN, DEFUSE 3. See `configs/clinical_parameters.yaml` and [SRS.md](SRS.md).
