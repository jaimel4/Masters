/**
 * Client-side Triage Engine — mirrors Python TriageEngine logic exactly.
 *
 * This module runs entirely in the browser with no network dependency,
 * enabling offline stroke triage in resource-constrained settings.
 *
 * Evidence basis:
 *   - RACE: Perez de la Ossa et al. (2014), AUROC 0.81
 *   - LAMS: Nazliel et al. (2008), AUROC 0.80
 *   - FAST: Population-level screening, not LVO-specific
 *
 * IMPORTANT: Any change to the Python TriageEngine MUST be mirrored here.
 */

const TriageEngine = (() => {
  'use strict';

  const VERSION = '0.1.0';

  // --- Default configuration (mirrors clinical_parameters.yaml) ---
  const DEFAULT_CONFIG = {
    race_lvo_cutoff: 5,
    lams_lvo_cutoff: 4,
    race_prob_curve: { '0_2': 0.05, '3_4': 0.20, '5_6': 0.55, '7_9': 0.80 },
    lams_prob_curve: { '0_1': 0.05, '2_3': 0.25, '4_5': 0.70 },
    fast_stroke_prob: 0.72,
    tpa_window_hours: 4.5,
  };

  // --- Enums ---
  const Urgency = Object.freeze({
    EMERGENT: 'emergent',
    URGENT: 'urgent',
    ROUTINE: 'routine',
    OBSERVE: 'observe',
  });

  // -----------------------------------------------------------------
  // Scale Helpers
  // -----------------------------------------------------------------

  /**
   * Calculate RACE total score from components.
   * @param {Object} race - { facial_palsy, arm_motor, leg_motor, gaze_deviation, aphasia_agnosia }
   * @returns {number|null} Total score 0-9, or null if incomplete
   */
  function raceTotal(race) {
    if (!race) return null;
    const components = [
      race.facial_palsy,
      race.arm_motor,
      race.leg_motor,
      race.gaze_deviation,
      race.aphasia_agnosia,
    ];
    if (components.every(c => c != null)) {
      return components.reduce((a, b) => a + b, 0);
    }
    // Partial score
    const available = components.filter(c => c != null);
    return available.length > 0 ? available.reduce((a, b) => a + b, 0) : null;
  }

  /**
   * Calculate LAMS total score from components.
   * @param {Object} lams - { facial_droop, arm_drift, grip_strength }
   * @returns {number|null} Total score 0-5, or null if incomplete
   */
  function lamsTotal(lams) {
    if (!lams) return null;
    const components = [lams.facial_droop, lams.arm_drift, lams.grip_strength];
    if (components.every(c => c != null)) {
      return components.reduce((a, b) => a + b, 0);
    }
    const available = components.filter(c => c != null);
    return available.length > 0 ? available.reduce((a, b) => a + b, 0) : null;
  }

  /**
   * Determine best available scale and score (RACE > LAMS > FAST).
   * Mirrors TriageCase.best_lvo_score property.
   */
  function bestLvoScore(caseData) {
    const rScore = raceTotal(caseData.race);
    if (rScore != null) return ['race', rScore];

    const lScore = lamsTotal(caseData.lams);
    if (lScore != null) return ['lams', lScore];

    if (caseData.fast) {
      const assessed = [caseData.fast.face_droop, caseData.fast.arm_weakness, caseData.fast.speech_difficulty]
        .filter(v => v != null).length;
      if (assessed > 0) return ['fast', null];
    }

    return ['none', null];
  }

  // -----------------------------------------------------------------
  // LVO Probability
  // -----------------------------------------------------------------

  function raceScoreToProbability(score, config) {
    const curve = config.race_prob_curve;
    if (score <= 2) return curve['0_2'];
    if (score <= 4) return curve['3_4'];
    if (score <= 6) return curve['5_6'];
    return curve['7_9'];
  }

  function lamsScoreToProbability(score, config) {
    const curve = config.lams_prob_curve;
    if (score <= 1) return curve['0_1'];
    if (score <= 3) return curve['2_3'];
    return curve['4_5'];
  }

  function estimateLvoProbability(scaleName, scaleScore, config) {
    if (scaleName === 'race' && scaleScore != null) {
      return raceScoreToProbability(scaleScore, config);
    }
    if (scaleName === 'lams' && scaleScore != null) {
      return lamsScoreToProbability(scaleScore, config);
    }
    if (scaleName === 'fast') {
      return 0.15; // FAST-positive has low LVO discrimination
    }
    return 0.0;
  }

  // -----------------------------------------------------------------
  // Clinical Assessment
  // -----------------------------------------------------------------

  function isLvoSuspected(scaleName, scaleScore, config) {
    if (scaleName === 'race' && scaleScore != null) {
      return scaleScore >= config.race_lvo_cutoff;
    }
    if (scaleName === 'lams' && scaleScore != null) {
      return scaleScore >= config.lams_lvo_cutoff;
    }
    return false;
  }

  function isStrokeSuspected(caseData) {
    if (caseData.fast && isFastPositive(caseData.fast)) return true;
    const rScore = raceTotal(caseData.race);
    if (rScore != null && rScore >= 1) return true;
    const lScore = lamsTotal(caseData.lams);
    if (lScore != null && lScore >= 1) return true;
    // Partial scores
    if (caseData.race) {
      const partial = [caseData.race.facial_palsy, caseData.race.arm_motor, caseData.race.leg_motor,
        caseData.race.gaze_deviation, caseData.race.aphasia_agnosia]
        .filter(c => c != null).reduce((a, b) => a + b, 0);
      if (partial >= 2) return true;
    }
    if (caseData.lams) {
      const assessed = [caseData.lams.facial_droop, caseData.lams.arm_drift, caseData.lams.grip_strength]
        .filter(c => c != null).length;
      if (assessed > 0 && (caseData.lams.facial_droop === 1 ||
          (caseData.lams.arm_drift != null && caseData.lams.arm_drift >= 1))) {
        return true;
      }
    }
    return false;
  }

  function isFastPositive(fast) {
    if (!fast) return false;
    return fast.face_droop === true || fast.arm_weakness === true || fast.speech_difficulty === true;
  }

  function timeSinceOnsetMinutes(caseData) {
    const ref = caseData.symptom_onset || caseData.last_known_well;
    if (!ref) return null;
    const refDate = ref instanceof Date ? ref : new Date(ref);
    if (isNaN(refDate.getTime())) return null;
    return (Date.now() - refDate.getTime()) / 60000;
  }

  function isWithinWindow(timeSinceOnset, config) {
    if (timeSinceOnset == null) return null;
    return timeSinceOnset <= config.tpa_window_hours * 60;
  }

  // -----------------------------------------------------------------
  // Urgency & Destination
  // -----------------------------------------------------------------

  function determineUrgency(strokeSuspected, lvoSuspected, withinWindow, timeSinceOnset) {
    if (!strokeSuspected) return Urgency.OBSERVE;
    if (lvoSuspected) {
      if (withinWindow === true || withinWindow === null) return Urgency.EMERGENT;
      if (timeSinceOnset != null && timeSinceOnset <= 24 * 60) return Urgency.URGENT;
      return Urgency.ROUTINE;
    }
    if (withinWindow === true || withinWindow === null) return Urgency.URGENT;
    return Urgency.ROUTINE;
  }

  function recommendDestination(lvoSuspected, strokeSuspected, urgency, transferMinutes) {
    if (!strokeSuspected) return 'Current facility — observe and reassess';
    if (lvoSuspected && urgency === Urgency.EMERGENT) {
      if (transferMinutes != null && transferMinutes <= 180) {
        return 'EVT-capable centre (direct transport)';
      }
      if (transferMinutes != null && transferMinutes > 180) {
        return 'Nearest stroke centre for thrombolysis (EVT centre too distant)';
      }
      return 'EVT-capable centre if reachable; otherwise nearest stroke centre';
    }
    if (urgency === Urgency.URGENT) {
      return 'Nearest stroke centre with CT and thrombolysis capability';
    }
    return 'Nearest hospital with CT capability';
  }

  // -----------------------------------------------------------------
  // Treatment Guidance
  // -----------------------------------------------------------------

  function thrombolyticRecommendation(strokeSuspected, withinWindow, onBloodThinners) {
    if (!strokeSuspected) return null;
    if (withinWindow !== true) return null;
    if (onBloodThinners === true) {
      return 'Thrombolysis may be contraindicated — check anticoagulation status at receiving facility';
    }
    return 'Consider tenecteplase 0.25 mg/kg IV bolus (AHA/ASA 2026) at receiving facility';
  }

  function generateImmediateActions(strokeSuspected, lvoSuspected, urgency, sbp) {
    const actions = [];
    if (!strokeSuspected) {
      actions.push('Monitor vital signs and neurological status');
      actions.push('Reassess in 15 minutes if symptoms persist');
      return actions;
    }
    actions.push('Maintain NPO (nil per os)');
    actions.push('Establish IV access if possible');
    actions.push('Record vital signs (BP, HR, SpO2)');
    actions.push('Record exact symptom onset time or last known well time');

    if (sbp != null && sbp > 220) {
      actions.push('CRITICAL: SBP > 220 mmHg — urgent BP management needed');
    } else if (sbp != null && sbp > 185) {
      actions.push('CAUTION: SBP > 185 mmHg — BP reduction may be needed before thrombolysis');
    }
    if (lvoSuspected) {
      actions.push('Pre-notify receiving facility: suspected LVO stroke');
    }
    if (urgency === Urgency.EMERGENT) {
      actions.push('EMERGENT: Minimise scene time — rapid transport');
    }
    actions.push('Position head of bed at 30 degrees if available');
    actions.push('Do NOT give aspirin or other antiplatelet agents');
    return actions;
  }

  // -----------------------------------------------------------------
  // Pre-notification
  // -----------------------------------------------------------------

  function generatePreNotification(caseData, lvoSuspected, scaleName, scaleScore, timeSinceOnset) {
    if (!isStrokeSuspected(caseData)) return null;
    const parts = ['STROKE ALERT:'];
    if (caseData.age) parts.push(`${caseData.age}yo ${caseData.sex || 'unknown'}`);
    parts.push(lvoSuspected ? '— suspected LVO' : '— suspected stroke');
    if (scaleName !== 'none' && scaleScore != null) {
      parts.push(`| ${scaleName.toUpperCase()} score: ${scaleScore}`);
    }
    if (timeSinceOnset != null) {
      const h = Math.floor(timeSinceOnset / 60);
      const m = Math.floor(timeSinceOnset % 60);
      parts.push(`| Onset: ${h}h${String(m).padStart(2, '0')}m ago`);
    } else if (caseData.onset_unknown) {
      parts.push('| Onset: UNKNOWN');
    }
    if (caseData.sbp_mmhg) parts.push(`| BP: ${caseData.sbp_mmhg}/${caseData.dbp_mmhg || '?'}`);
    if (caseData.on_blood_thinners) parts.push('| On anticoagulation');
    if (caseData.estimated_transfer_minutes) {
      parts.push(`| ETA: ${caseData.estimated_transfer_minutes} min`);
    }
    return parts.join(' ');
  }

  // -----------------------------------------------------------------
  // Confidence
  // -----------------------------------------------------------------

  function identifyMissingData(caseData) {
    const missing = [];
    if (caseData.age == null) missing.push('Patient age');
    if (caseData.sbp_mmhg == null) missing.push('Blood pressure');
    if (!caseData.symptom_onset && !caseData.last_known_well && !caseData.onset_unknown) {
      missing.push('Symptom onset time');
    }
    if (caseData.on_blood_thinners == null) missing.push('Anticoagulation status');
    if (!caseData.race && !caseData.lams && !caseData.fast) {
      missing.push('Stroke assessment scale (RACE, LAMS, or FAST)');
    }
    return missing;
  }

  function calculateConfidence(caseData, scaleName, scaleScore, missingData) {
    let confidence = 0.80;

    if (scaleName === 'none') confidence -= 0.40;
    else if (scaleName === 'fast') confidence -= 0.15;
    else if (scaleName === 'race' && caseData.race && raceTotal(caseData.race) === null) {
      confidence -= 0.10;
    } else if (scaleName === 'lams' && caseData.lams && lamsTotal(caseData.lams) === null) {
      confidence -= 0.10;
    }

    confidence -= 0.03 * missingData.length;

    if (caseData.onset_unknown || caseData.wake_up_stroke) confidence -= 0.10;

    // Boost for multiple scales
    let scalesCompleted = 0;
    if (caseData.race && raceTotal(caseData.race) != null) scalesCompleted++;
    if (caseData.lams && lamsTotal(caseData.lams) != null) scalesCompleted++;
    if (caseData.fast) {
      const assessed = [caseData.fast.face_droop, caseData.fast.arm_weakness, caseData.fast.speech_difficulty]
        .filter(v => v != null).length;
      if (assessed >= 2) scalesCompleted++;
    }
    if (scalesCompleted >= 2) confidence += 0.05;

    confidence = Math.max(0.1, Math.min(1.0, confidence));
    const level = confidence >= 0.7 ? 'high' : confidence >= 0.4 ? 'medium' : 'low';
    return { confidence: Math.round(confidence * 100) / 100, level };
  }

  // -----------------------------------------------------------------
  // Main Evaluate Function
  // -----------------------------------------------------------------

  /**
   * Evaluate a triage case. Mirrors Python TriageEngine.evaluate() exactly.
   *
   * @param {Object} caseData - Triage case data (see TriageCase model)
   * @param {Object} [config] - Optional config overrides
   * @returns {Object} Triage result matching TriageResult schema
   */
  function evaluate(caseData, config) {
    const cfg = Object.assign({}, DEFAULT_CONFIG, config || {});
    const warnings = [];
    const caseId = caseData.case_id || crypto.randomUUID();

    // Step 1: Best available scale
    const [scaleName, scaleScore] = bestLvoScore(caseData);
    const lvoProbability = estimateLvoProbability(scaleName, scaleScore, cfg);
    const lvoSuspected = isLvoSuspected(scaleName, scaleScore, cfg);
    const strokeSuspected = isStrokeSuspected(caseData);

    if (scaleName === 'none') {
      warnings.push('No prehospital scale data — clinical judgement required');
    }

    // Step 2: Scale cutoff
    let scaleCutoff = null;
    if (scaleName === 'race') scaleCutoff = cfg.race_lvo_cutoff;
    else if (scaleName === 'lams') scaleCutoff = cfg.lams_lvo_cutoff;

    // Step 3: Time assessment
    const timeSinceOnset = timeSinceOnsetMinutes(caseData);
    const withinWindow = isWithinWindow(timeSinceOnset, cfg);

    if (caseData.onset_unknown || caseData.wake_up_stroke) {
      warnings.push('Onset time unknown — advanced imaging needed to determine eligibility');
    }
    if (timeSinceOnset != null && timeSinceOnset > cfg.tpa_window_hours * 60) {
      warnings.push(
        `Patient may be outside standard thrombolysis window ` +
        `(${Math.round(timeSinceOnset)} min since onset, window is ${cfg.tpa_window_hours * 60} min)`
      );
    }

    // Step 4: Missing data
    const missingData = identifyMissingData(caseData);
    if (scaleName === 'none') {
      // Already tracked in missing data list via identifyMissingData
    }

    // Step 5: Urgency and destination
    const urgency = determineUrgency(strokeSuspected, lvoSuspected, withinWindow, timeSinceOnset);
    const destination = recommendDestination(
      lvoSuspected, strokeSuspected, urgency, caseData.estimated_transfer_minutes
    );
    const transferRecommended = urgency === Urgency.EMERGENT || urgency === Urgency.URGENT;

    // Step 6: Thrombolytic
    const thrombolyticRec = thrombolyticRecommendation(
      strokeSuspected, withinWindow, caseData.on_blood_thinners
    );

    // Step 7: Actions
    const actions = generateImmediateActions(
      strokeSuspected, lvoSuspected, urgency, caseData.sbp_mmhg
    );

    // Step 8: Pre-notification
    const preNotify = generatePreNotification(
      caseData, lvoSuspected, scaleName, scaleScore, timeSinceOnset
    );

    // Step 9: Confidence
    const { confidence, level: confidenceLevel } = calculateConfidence(
      caseData, scaleName, scaleScore, missingData
    );

    return {
      case_id: caseId,
      stroke_suspected: strokeSuspected,
      lvo_suspected: lvoSuspected,
      lvo_probability: lvoProbability,
      urgency,
      recommended_destination: destination,
      transfer_recommended: transferRecommended,
      thrombolytic_recommendation: thrombolyticRec,
      scale_used: scaleName,
      scale_score: scaleScore,
      scale_cutoff: scaleCutoff,
      within_treatment_window: withinWindow,
      time_since_onset_minutes: timeSinceOnset != null ? Math.round(timeSinceOnset) : null,
      confidence,
      confidence_level: confidenceLevel,
      warnings,
      missing_data: missingData,
      immediate_actions: actions,
      pre_notification: preNotify,
      engine_version: VERSION,
      evaluated_at: new Date().toISOString(),
      evaluated_offline: !navigator.onLine,
    };
  }

  // Public API
  return {
    VERSION,
    Urgency,
    evaluate,
    // Expose helpers for testing
    _raceTotal: raceTotal,
    _lamsTotal: lamsTotal,
    _bestLvoScore: bestLvoScore,
  };
})();

// Export for module systems (if available)
if (typeof module !== 'undefined' && module.exports) {
  module.exports = TriageEngine;
}
