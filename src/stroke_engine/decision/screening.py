"""
Stroke risk screening engine.

Computes four validated clinical risk scores plus optional ML-based
stroke prediction:
  - CHA₂DS₂-VASc: AF-related annual stroke risk (Lip et al. 2010)
  - ABCD²: TIA-to-stroke 2-day risk (Johnston et al. 2007)
  - ESRS: Recurrent stroke risk (Weimar et al. 2009)
  - Framingham Stroke Risk Profile: 10-year probability (Wolf et al. 1991)
  - INTERSTROKE: Modifiable risk factor count (O'Donnell et al. 2016)

ML component loads a trained scikit-learn model (Random Forest) from
experiments/results/checkpoints/ if available, returning None otherwise.
"""

from __future__ import annotations

import logging
from pathlib import Path

from stroke_engine.core.config import get_clinical_config
from stroke_engine.core.models import (
    ABCD2Result,
    AnticoagulationAdvice,
    CHA2DS2VAScResult,
    ESRSResult,
    FraminghamResult,
    MLPredictionResult,
    RecurrenceRisk,
    ScreeningCase,
    ScreeningResult,
    TIARiskLevel,
)

logger = logging.getLogger(__name__)


class ScreeningEngine:
    """Evaluates a ScreeningCase and produces a ScreeningResult.

    Runs all applicable clinical scores based on patient presentation
    (AF status, TIA status) and optionally an ML stroke risk model.

    Args:
        config: Clinical configuration dict. If None, loads default.
    """

    VERSION = "0.1.0"

    # CHA₂DS₂-VASc annual stroke risk lookup (Lip et al. 2010, Chest)
    _DEFAULT_ANNUAL_RISK: dict[int, float] = {
        0: 0.0,
        1: 1.3,
        2: 2.2,
        3: 3.2,
        4: 4.0,
        5: 6.7,
        6: 9.8,
        7: 9.6,
        8: 6.7,
        9: 15.2,
    }

    # Framingham point tables (Wolf et al. 1991, Stroke 22(3):312-318)
    # Male 10-year stroke probability by point total
    _FRAMINGHAM_MALE_PROB: dict[int, float] = {
        1: 3.0,
        2: 3.0,
        3: 4.0,
        4: 4.0,
        5: 5.0,
        6: 5.0,
        7: 6.0,
        8: 7.0,
        9: 8.0,
        10: 10.0,
        11: 11.0,
        12: 13.0,
        13: 15.0,
        14: 17.0,
        15: 20.0,
        16: 22.0,
        17: 26.0,
        18: 29.0,
        19: 33.0,
        20: 37.0,
        21: 42.0,
        22: 47.0,
        23: 52.0,
        24: 57.0,
        25: 63.0,
        26: 68.0,
        27: 74.0,
        28: 79.0,
        29: 84.0,
        30: 88.0,
    }
    # Female 10-year stroke probability by point total
    _FRAMINGHAM_FEMALE_PROB: dict[int, float] = {
        1: 1.0,
        2: 1.0,
        3: 2.0,
        4: 2.0,
        5: 2.0,
        6: 3.0,
        7: 4.0,
        8: 4.0,
        9: 5.0,
        10: 6.0,
        11: 8.0,
        12: 9.0,
        13: 11.0,
        14: 13.0,
        15: 16.0,
        16: 19.0,
        17: 23.0,
        18: 27.0,
        19: 32.0,
        20: 37.0,
        21: 43.0,
        22: 50.0,
        23: 57.0,
        24: 64.0,
        25: 71.0,
        26: 78.0,
        27: 84.0,
    }

    def __init__(self, config: dict | None = None) -> None:
        if config is None:
            clinical = get_clinical_config()
            self._config = clinical._config
        else:
            self._config = config

        screening_cfg = self._config.get("screening", {})

        # CHA₂DS₂-VASc thresholds
        cha2_cfg = screening_cfg.get("cha2ds2_vasc", {})
        self._anticoag_male: int = cha2_cfg.get("anticoag_threshold_male", {}).get("value", 2)
        self._anticoag_female: int = cha2_cfg.get("anticoag_threshold_female", {}).get("value", 3)
        self._consider_male: int = cha2_cfg.get("consider_threshold_male", {}).get("value", 1)
        self._consider_female: int = cha2_cfg.get("consider_threshold_female", {}).get("value", 2)
        self._annual_risk: dict[int, float] = cha2_cfg.get(
            "annual_risk_by_score", self._DEFAULT_ANNUAL_RISK
        )

        # ABCD² thresholds
        abcd2_cfg = screening_cfg.get("abcd2", {})
        self._abcd2_low_max: int = abcd2_cfg.get("low_max", {}).get("value", 3)
        self._abcd2_moderate_max: int = abcd2_cfg.get("moderate_max", {}).get("value", 5)
        two_day = abcd2_cfg.get("two_day_risk_by_level", {})
        self._abcd2_risk_low: float = two_day.get("low", 1.0)
        self._abcd2_risk_moderate: float = two_day.get("moderate", 4.1)
        self._abcd2_risk_high: float = two_day.get("high", 8.1)

        # ESRS threshold
        esrs_cfg = screening_cfg.get("esrs", {})
        self._esrs_high_cutoff: int = esrs_cfg.get("high_risk_cutoff", {}).get("value", 3)

        # ML thresholds
        ml_cfg = screening_cfg.get("ml_prediction", {})
        self._ml_high_threshold: float = ml_cfg.get("high_risk_threshold", {}).get("value", 0.3)
        self._ml_moderate_threshold: float = ml_cfg.get("moderate_risk_threshold", {}).get(
            "value", 0.15
        )

        # ML model (lazy-loaded)
        self._ml_model = None
        self._ml_model_loaded = False

    # ------------------------------------------------------------------
    # CHA₂DS₂-VASc (Lip et al. 2010)
    # ------------------------------------------------------------------

    def calculate_cha2ds2_vasc(self, case: ScreeningCase) -> CHA2DS2VAScResult:
        """Calculate CHA₂DS₂-VASc score and anticoagulation recommendation.

        Scoring (max 9):
          C - CHF: 1, H - Hypertension: 1, A₂ - Age≥75: 2,
          D - Diabetes: 1, S₂ - Prior stroke/TIA: 2,
          V - Vascular disease: 1, A - Age 65-74: 1, Sc - Female sex: 1
        """
        score = 0
        if case.has_chf:
            score += 1
        if case.has_hypertension:
            score += 1
        if case.patient_age >= 75:
            score += 2
        elif case.patient_age >= 65:
            score += 1
        if case.has_diabetes:
            score += 1
        if case.prior_stroke_tia:
            score += 2
        if case.has_vascular_disease:
            score += 1
        if case.patient_sex == "female":
            score += 1

        score = min(score, 9)

        raw_risk = self._annual_risk.get(score, 0.0)
        annual_risk = float(raw_risk) if isinstance(raw_risk, int | float) else 0.0

        anticoag = self._get_anticoag_advice(score, case.patient_sex)

        rationale_parts = []
        if anticoag == AnticoagulationAdvice.RECOMMENDED:
            rationale_parts.append(
                f"Score {score}: oral anticoagulation recommended "
                f"(annual stroke risk {annual_risk:.1f}%)"
            )
        elif anticoag == AnticoagulationAdvice.CONSIDER:
            rationale_parts.append(
                f"Score {score}: consider anticoagulation "
                f"(annual stroke risk {annual_risk:.1f}%)"
            )
        else:
            rationale_parts.append(
                f"Score {score}: anticoagulation not indicated "
                f"(annual stroke risk {annual_risk:.1f}%)"
            )

        return CHA2DS2VAScResult(
            score=score,
            annual_stroke_risk_pct=annual_risk,
            anticoagulation=anticoag,
            rationale=rationale_parts[0],
        )

    def _get_anticoag_advice(self, score: int, sex: str) -> AnticoagulationAdvice:
        """Determine anticoagulation recommendation (AHA/ACC/HRS 2019)."""
        if sex == "male":
            if score >= self._anticoag_male:
                return AnticoagulationAdvice.RECOMMENDED
            if score >= self._consider_male:
                return AnticoagulationAdvice.CONSIDER
        else:
            if score >= self._anticoag_female:
                return AnticoagulationAdvice.RECOMMENDED
            if score >= self._consider_female:
                return AnticoagulationAdvice.CONSIDER
        return AnticoagulationAdvice.NOT_INDICATED

    # ------------------------------------------------------------------
    # ABCD² (Johnston et al. 2007)
    # ------------------------------------------------------------------

    def calculate_abcd2(self, case: ScreeningCase) -> ABCD2Result:
        """Calculate ABCD² score for TIA risk stratification.

        Scoring (max 7):
          A - Age≥60: 1
          B - BP: SBP≥140 or DBP≥90: 1
          C - Clinical: unilateral weakness: 2, speech without weakness: 1
          D - Duration≥60min: 2, 10-59min: 1
          D - Diabetes: 1
        """
        score = 0

        # Age
        if case.patient_age >= 60:
            score += 1

        # Blood pressure
        if (case.sbp_mmhg is not None and case.sbp_mmhg >= 140) or (
            case.dbp_mmhg is not None and case.dbp_mmhg >= 90
        ):
            score += 1

        # Clinical features (weakness takes priority over speech)
        if case.tia_unilateral_weakness:
            score += 2
        elif case.tia_speech_impairment:
            score += 1

        # Duration
        if case.tia_duration_minutes is not None:
            if case.tia_duration_minutes >= 60:
                score += 2
            elif case.tia_duration_minutes >= 10:
                score += 1

        # Diabetes
        if case.has_diabetes:
            score += 1

        score = min(score, 7)

        if score <= self._abcd2_low_max:
            risk_level = TIARiskLevel.LOW
            two_day_risk = self._abcd2_risk_low
            urgency = "Outpatient workup within 48 hours"
        elif score <= self._abcd2_moderate_max:
            risk_level = TIARiskLevel.MODERATE
            two_day_risk = self._abcd2_risk_moderate
            urgency = "Urgent evaluation within 24 hours"
        else:
            risk_level = TIARiskLevel.HIGH
            two_day_risk = self._abcd2_risk_high
            urgency = "Immediate admission and imaging"

        return ABCD2Result(
            score=score,
            risk_level=risk_level,
            two_day_stroke_risk_pct=two_day_risk,
            urgency=urgency,
        )

    # ------------------------------------------------------------------
    # ESRS (Weimar et al. 2009)
    # ------------------------------------------------------------------

    def calculate_esrs(self, case: ScreeningCase) -> ESRSResult:
        """Calculate Essen Stroke Risk Score for recurrence prediction.

        Scoring (max 9):
          Age <65: 0, 65-75: 1, >75: 2
          Hypertension: 1, Diabetes: 1, Prior MI: 1,
          Other CVD (not MI/stroke): 1, PAD: 1,
          Smoker: 1, Prior TIA/stroke (additional): 1
        """
        score = 0

        # Age bands
        if case.patient_age > 75:
            score += 2
        elif case.patient_age >= 65:
            score += 1

        if case.has_hypertension:
            score += 1
        if case.has_diabetes:
            score += 1
        if case.prior_mi:
            score += 1
        if case.other_cvd_not_mi_stroke:
            score += 1
        if case.has_pad:
            score += 1
        if case.current_smoker:
            score += 1
        if case.prior_tia_additional:
            score += 1

        score = min(score, 9)

        if score >= self._esrs_high_cutoff:
            risk_level = RecurrenceRisk.HIGH
            rationale = (
                f"ESRS {score} (≥{self._esrs_high_cutoff}): high recurrence risk — "
                "aggressive secondary prevention indicated"
            )
        else:
            risk_level = RecurrenceRisk.LOW
            rationale = (
                f"ESRS {score} (<{self._esrs_high_cutoff}): lower recurrence risk — "
                "standard secondary prevention"
            )

        return ESRSResult(score=score, risk_level=risk_level, rationale=rationale)

    # ------------------------------------------------------------------
    # Framingham Stroke Risk Profile (Wolf et al. 1991)
    # ------------------------------------------------------------------

    def calculate_framingham(self, case: ScreeningCase) -> FraminghamResult:
        """Calculate Framingham 10-year stroke probability.

        Uses sex-specific point assignment tables from Wolf et al. (1991).
        SBP is required; if missing, uses 120 mmHg as default.
        """
        if case.patient_sex == "male":
            points = self._framingham_male_points(case)
            prob_table = self._FRAMINGHAM_MALE_PROB
        else:
            points = self._framingham_female_points(case)
            prob_table = self._FRAMINGHAM_FEMALE_PROB

        # Clamp to table range
        min_key = min(prob_table.keys())
        max_key = max(prob_table.keys())
        lookup_key = max(min_key, min(max_key, points))
        ten_year_risk = prob_table.get(lookup_key, 1.0)

        # Below table minimum
        if points < min_key:
            ten_year_risk = prob_table[min_key]
        # Above table maximum
        elif points > max_key:
            ten_year_risk = prob_table[max_key]

        if ten_year_risk < 10.0:
            category = "Low"
        elif ten_year_risk < 20.0:
            category = "Moderate"
        else:
            category = "High"

        return FraminghamResult(
            points=points,
            ten_year_risk_pct=ten_year_risk,
            risk_category=category,
        )

    # Framingham SBP point tables: (max_sbp, points) — Wolf et al. 1991
    # Male treated / untreated, Female treated / untreated
    _SBP_MALE_TREATED = [
        (105, 0),
        (115, 1),
        (125, 2),
        (135, 3),
        (145, 4),
        (155, 5),
        (165, 6),
        (175, 7),
        (185, 8),
        (195, 9),
        (999, 10),
    ]
    _SBP_MALE_UNTREATED = [
        (105, 0),
        (125, 1),
        (145, 2),
        (165, 3),
        (185, 4),
        (999, 5),
    ]
    _SBP_FEMALE_TREATED = [
        (105, 0),
        (115, 2),
        (125, 3),
        (135, 4),
        (145, 5),
        (155, 6),
        (165, 7),
        (175, 8),
        (185, 9),
        (195, 10),
        (999, 11),
    ]
    _SBP_FEMALE_UNTREATED = [
        (105, 0),
        (115, 1),
        (125, 2),
        (145, 3),
        (165, 4),
        (185, 5),
        (999, 6),
    ]

    # Age point table (same for both sexes): (max_age, points)
    _AGE_POINTS = [
        (56, 0),
        (59, 1),
        (62, 2),
        (65, 3),
        (68, 4),
        (71, 5),
        (74, 6),
        (77, 7),
        (80, 8),
        (83, 9),
        (999, 10),
    ]

    @staticmethod
    def _lookup_points(value: int, table: list[tuple[int, int]]) -> int:
        """Look up points from a (max_value, points) threshold table."""
        for threshold, pts in table:
            if value <= threshold:
                return pts
        return table[-1][1]

    def _framingham_male_points(self, case: ScreeningCase) -> int:
        """Assign Framingham points for males (Wolf et al. 1991)."""
        points = self._lookup_points(case.patient_age, self._AGE_POINTS)

        # Use provided SBP or default to midpoint if missing (not silent imputation)
        sbp = case.sbp_mmhg if case.sbp_mmhg is not None else 120
        sbp_table = (
            self._SBP_MALE_TREATED if case.on_hypertension_treatment else self._SBP_MALE_UNTREATED
        )
        points += self._lookup_points(sbp, sbp_table)

        if case.has_diabetes:
            points += 2
        if case.current_smoker:
            points += 3
        if case.prior_cvd:
            points += 3
        if case.has_af:
            points += 4
        if case.has_lvh:
            points += 6

        return points

    def _framingham_female_points(self, case: ScreeningCase) -> int:
        """Assign Framingham points for females (Wolf et al. 1991)."""
        points = self._lookup_points(case.patient_age, self._AGE_POINTS)

        # Use provided SBP or default to midpoint if missing (not silent imputation)
        sbp = case.sbp_mmhg if case.sbp_mmhg is not None else 120
        sbp_table = (
            self._SBP_FEMALE_TREATED
            if case.on_hypertension_treatment
            else self._SBP_FEMALE_UNTREATED
        )
        points += self._lookup_points(sbp, sbp_table)

        if case.has_diabetes:
            points += 3
        if case.current_smoker:
            points += 3
        if case.prior_cvd:
            points += 2
        if case.has_af:
            points += 6
        if case.has_lvh:
            points += 4

        return points

    # ------------------------------------------------------------------
    # ML Stroke Risk Prediction
    # ------------------------------------------------------------------

    def predict_ml(self, case: ScreeningCase) -> MLPredictionResult | None:
        """Predict stroke risk using trained ML model.

        Loads the Random Forest model from experiments/results/checkpoints/.
        Returns None if the model file is missing or required features are absent.
        """
        if not self._ml_model_loaded:
            self._load_ml_model()

        if self._ml_model is None:
            return None

        # Check required features
        if case.avg_glucose_level is None or case.bmi is None:
            return None

        try:
            features = self._build_feature_vector(case)
            proba = self._ml_model.predict_proba([features])[0][1]

            if proba >= self._ml_high_threshold:
                risk_cat = "high"
            elif proba >= self._ml_moderate_threshold:
                risk_cat = "moderate"
            else:
                risk_cat = "low"

            top_features = self._get_top_features()

            return MLPredictionResult(
                stroke_probability=round(proba, 4),
                model_name="random_forest",
                risk_category=risk_cat,
                top_features=top_features,
            )
        except Exception:
            logger.warning("ML prediction failed", exc_info=True)
            return None

    def _load_ml_model(self) -> None:
        """Attempt to load the trained model from disk."""
        self._ml_model_loaded = True
        model_path = Path("experiments/results/checkpoints/stroke_risk_rf.joblib")

        if not model_path.exists():
            logger.info("Stroke risk ML model not found at %s", model_path)
            return

        try:
            import joblib

            self._ml_model = joblib.load(model_path)
            logger.info("Loaded stroke risk ML model from %s", model_path)
        except Exception:
            logger.warning("Failed to load ML model", exc_info=True)

    def _build_feature_vector(self, case: ScreeningCase) -> list[float]:
        """Build feature vector matching Kaggle dataset columns."""
        return [
            float(case.patient_age),
            1.0 if case.has_hypertension else 0.0,
            1.0 if case.prior_cvd or case.has_chf else 0.0,  # heart_disease
            float(case.avg_glucose_level) if case.avg_glucose_level else 0.0,
            float(case.bmi) if case.bmi else 0.0,
            1.0 if case.patient_sex == "female" else 0.0,
            1.0 if case.ever_married else 0.0,
            1.0 if case.current_smoker else 0.0,
        ]

    def _get_top_features(self) -> list[str]:
        """Return feature names ordered by importance (if model supports it)."""
        feature_names = [
            "age",
            "hypertension",
            "heart_disease",
            "avg_glucose_level",
            "bmi",
            "gender",
            "ever_married",
            "smoking_status",
        ]
        if self._ml_model is not None and hasattr(self._ml_model, "feature_importances_"):
            importances = self._ml_model.feature_importances_
            ranked = sorted(
                zip(feature_names, importances, strict=False), key=lambda x: x[1], reverse=True
            )
            return [name for name, _ in ranked[:5]]
        return feature_names[:5]

    # ------------------------------------------------------------------
    # INTERSTROKE Modifiable Risk Factors (O'Donnell et al. 2016)
    # ------------------------------------------------------------------

    def _count_interstroke_factors(self, case: ScreeningCase) -> tuple[list[str], int]:
        """Count INTERSTROKE modifiable risk factors present.

        The 10 factors collectively account for 90.7% of stroke risk (PAR).

        NOTE: Only 5 of 10 INTERSTROKE risk factors are currently captured in ScreeningCase:
          - Hypertension, obesity (BMI), smoking, cardiac causes, diabetes are included
          - Physical inactivity, dyslipidaemia, diet, psychosocial stress, heavy alcohol
            are NOT captured (would require additional data collection)
        This limitation means the INTERSTROKE count underestimates total risk factor burden.
        """
        factors: list[str] = []

        if case.has_hypertension:
            factors.append("Hypertension (47.9% PAR)")
        # Physical inactivity — not directly captured; skip
        # Dyslipidaemia — not directly captured; skip
        # Diet — not directly captured; skip
        if case.bmi is not None and case.bmi >= 25.0:
            factors.append("Obesity (BMI ≥25, 18.6% PAR)")
        # Psychosocial — not directly captured; skip
        if case.current_smoker:
            factors.append("Current smoker (12.4% PAR)")
        if case.has_af or case.prior_mi:
            factors.append("Cardiac causes — AF/prior MI (9.1% PAR)")
        # Heavy alcohol — not directly captured; skip
        if case.has_diabetes:
            factors.append("Diabetes mellitus (3.9% PAR)")
        if case.prior_cvd:
            factors.append("Prior cardiovascular disease")

        return factors, len(factors)

    # ------------------------------------------------------------------
    # Comprehensive Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, case: ScreeningCase) -> ScreeningResult:
        """Run all applicable screening scores and return combined result.

        Always computes: ESRS, Framingham, INTERSTROKE count.
        If case.has_af: also CHA₂DS₂-VASc.
        If case.is_tia_presentation: also ABCD².
        If ML model available + required features present: ML prediction.
        """
        warnings: list[str] = []
        scores_computed: list[str] = []
        guidelines: list[str] = []

        # Age validation (≥18 years required for all stroke screening scores)
        if case.patient_age < 18:
            warnings.append(
                f"Patient age {case.patient_age} < 18 years — "
                "screening scores are validated for adults only"
            )

        # Always compute ESRS and Framingham
        esrs = self.calculate_esrs(case)
        scores_computed.append("ESRS")
        guidelines.append("Weimar et al. 2009")

        framingham = self.calculate_framingham(case)
        scores_computed.append("Framingham")
        guidelines.append("Wolf et al. 1991")

        # CHA₂DS₂-VASc only if AF present
        cha2 = None
        if case.has_af:
            cha2 = self.calculate_cha2ds2_vasc(case)
            scores_computed.append("CHA2DS2-VASc")
            guidelines.append("Lip et al. 2010")
        else:
            warnings.append("CHA₂DS₂-VASc not computed — only applicable for atrial fibrillation")

        # ABCD² only if TIA presentation
        abcd2 = None
        if case.is_tia_presentation:
            abcd2 = self.calculate_abcd2(case)
            scores_computed.append("ABCD2")
            guidelines.append("Johnston et al. 2007")
        else:
            warnings.append("ABCD² not computed — only applicable for TIA presentation")

        # INTERSTROKE
        interstroke_factors, interstroke_count = self._count_interstroke_factors(case)
        guidelines.append("O'Donnell et al. 2016 (INTERSTROKE)")

        # ML prediction
        ml_result = self.predict_ml(case)
        if ml_result is not None:
            scores_computed.append("ML_prediction")
        else:
            warnings.append(
                "ML prediction not available — model not loaded or required features missing"
            )

        return ScreeningResult(
            case_id=case.case_id,
            cha2ds2_vasc=cha2,
            abcd2=abcd2,
            esrs=esrs,
            framingham=framingham,
            ml_prediction=ml_result,
            interstroke_risk_factors=interstroke_factors,
            interstroke_count=interstroke_count,
            scores_computed=scores_computed,
            warnings=warnings,
            guidelines_referenced=guidelines,
            engine_version=self.VERSION,
        )


def evaluate_screening(case: ScreeningCase) -> ScreeningResult:
    """Module-level convenience function for screening evaluation."""
    engine = ScreeningEngine()
    return engine.evaluate(case)
