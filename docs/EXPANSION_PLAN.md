# Stroke Care Suite — Expansion Plan

> Expanding from acute stroke decision support to a full stroke care continuum:
> **Prevention → Acute Care → Post-Acute → Recovery → Analytics**

**Created**: 2026-03-24
**Context**: Masters thesis at Stellenbosch University — "A Telestroke Decision Support System for South Africa"
**Timeline**: April–August 2026

---

## Overview

This plan extends the existing telestroke decision support system into a comprehensive stroke care suite covering the full patient journey. The current system handles acute stroke (3 decision engines, ML detection, telestroke platform). The expansion adds 4 new modules covering prevention, post-stroke follow-up, registry/analytics, and community-level screening — transforming this from an acute intervention tool into an end-to-end stroke care platform for South Africa.

## Current System (What Exists)

- **3 decision engines**: Standard tPA/EVT, prehospital triage (RACE/LAMS/FAST), inter-hospital transfer with mothership vs drip-and-ship comparison
- **ML detection**: ICH ResNet-50 AUROC 0.973 (RSNA), 0.856 (CQ500); ischaemic detection patient-level AUROC 0.811 (ISLES)
- **Telestroke platform**: Spoke (mobile-first) + Hub (desktop) frontends, WebSocket real-time sync, Jitsi video, CT image viewer
- **PWA**: Offline triage capability via service worker + IndexedDB
- **Infrastructure**: PostgreSQL (Supabase), JWT auth, Docker, Vercel deployment
- **552 tests**, 82% coverage, 105 bib entries

---

## Module 1: Stroke Risk Screening & Prevention

### 1.1 Clinical Foundation

#### CHA₂DS₂-VASc Score (AF-Related Stroke Risk)

Estimates annual stroke risk in patients with atrial fibrillation to guide anticoagulation decisions.

| Component | Points |
|-----------|--------|
| **C**ongestive heart failure | 1 |
| **H**ypertension (or treated) | 1 |
| **A**ge ≥75 years | 2 |
| **D**iabetes mellitus | 1 |
| **S**troke/TIA/thromboembolism history | 2 |
| **V**ascular disease (MI, PAD, aortic plaque) | 1 |
| **A**ge 65–74 years | 1 |
| **Sc**: Female sex | 1 |

**Score range**: 0–9

**Anticoagulation thresholds** (2019 AHA/ACC/HRS):
- Males: Score ≥2 → anticoagulation recommended; Score 1 → consider; Score 0 → none
- Females: Score ≥3 → anticoagulation recommended; Score 2 → consider; Score 0–1 → none

**Annual stroke risk by score**: 0→0%, 1→1.3%, 2→2.2%, 3→3.2%, 4→4.0%, 5→6.7%, 6→9.8%, 7→9.6%, 8→6.7%, 9→15.2%

**Reference**: Lip GY et al. (2010) Chest 137(2):263-272. DOI: 10.1378/chest.09-1584

#### ABCD² Score (TIA → Stroke Risk)

Risk stratification after transient ischaemic attack.

| Component | Points |
|-----------|--------|
| **A**ge ≥60 years | 1 |
| **B**lood pressure: SBP ≥140 or DBP ≥90 | 1 |
| **C**linical: Unilateral weakness | 2 |
| **C**linical: Speech impairment without weakness | 1 |
| **D**uration ≥60 minutes | 2 |
| **D**uration 10–59 minutes | 1 |
| **D**iabetes | 1 |

**Score range**: 0–7

**Risk stratification**:
- 0–3 (Low): 1.0% 2-day stroke risk → outpatient workup within 48h
- 4–5 (Moderate): 4.1% 2-day risk → urgent evaluation within 24h
- 6–7 (High): 8.1% 2-day risk → immediate admission + imaging

**Reference**: Johnston SC et al. (2007) Lancet 369(9558):283-292. DOI: 10.1016/S0140-6736(07)60150-0

#### Framingham Stroke Risk Profile

10-year stroke probability using: age, SBP, hypertension treatment status, diabetes, smoking, prior CVD, AF, LVH. Sex-specific Cox regression coefficients. Output: 10-year probability (%).

**Reference**: Wolf PA et al. (1991) Stroke 22(3):312-318. DOI: 10.1161/01.STR.22.3.312

#### Essen Stroke Risk Score (ESRS)

Predicts recurrent stroke in patients with prior cerebrovascular events.

| Factor | Points |
|--------|--------|
| Age <65 | 0 |
| Age 65–75 | 1 |
| Age >75 | 2 |
| Hypertension | 1 |
| Diabetes | 1 |
| Prior MI | 1 |
| Other CVD (not MI or stroke) | 1 |
| Peripheral arterial disease | 1 |
| Current smoker | 1 |
| Prior TIA or ischaemic stroke (in addition to qualifying event) | 1 |

**Score range**: 0–9. Score ≥3 = high recurrence risk.

**Reference**: Weimar C et al. (2009) Stroke 40(2):350-354. DOI: 10.1161/STROKEAHA.108.521419

#### INTERSTROKE Findings

The INTERSTROKE study (O'Donnell MJ et al. 2016, Lancet) — largest case-control study of stroke risk factors (26,919 participants, 32 countries including SA):

**10 modifiable risk factors account for 90.7% of stroke risk (PAR)**:
1. Hypertension — 47.9% PAR (strongest single factor)
2. Physical inactivity — 35.8%
3. Apolipoprotein ratio (dyslipidaemia) — 26.8%
4. Diet (low fruit/veg, high salt) — 23.2%
5. Waist-to-hip ratio (obesity) — 18.6%
6. Psychosocial factors (depression, stress) — 17.4%
7. Smoking — 12.4%
8. Cardiac causes (AF, prior MI) — 9.1%
9. Alcohol (heavy episodic) — 5.8%
10. Diabetes mellitus — 3.9%

**Reference**: O'Donnell MJ et al. (2016) Lancet 388(10046):761-775. DOI: 10.1016/S0140-6736(16)30506-2

### 1.2 Implementation Design

#### Data Model

```python
class ScreeningCase(BaseModel):
    """Stroke risk screening assessment."""
    case_id: str
    patient_age: int  # years
    patient_sex: Literal["male", "female"]
    # CHA₂DS₂-VASc inputs
    has_chf: bool = False
    has_hypertension: bool = False
    has_diabetes: bool = False
    prior_stroke_tia: bool = False
    has_vascular_disease: bool = False  # MI, PAD, aortic plaque
    has_af: bool = False
    # ABCD² inputs (if TIA presentation)
    is_tia_presentation: bool = False
    sbp_mmhg: int | None = None
    dbp_mmhg: int | None = None
    tia_unilateral_weakness: bool = False
    tia_speech_impairment: bool = False
    tia_duration_minutes: int | None = None
    # Framingham inputs
    on_hypertension_treatment: bool = False
    current_smoker: bool = False
    prior_cvd: bool = False
    has_lvh: bool = False
    # ESRS inputs
    prior_mi: bool = False
    has_pad: bool = False
    prior_tia_additional: bool = False
```

#### Screening Engine Logic

New file: `src/stroke_engine/decision/screening.py`

```python
class ScreeningEngine:
    def calculate_cha2ds2_vasc(self, case: ScreeningCase) -> int: ...
    def calculate_abcd2(self, case: ScreeningCase) -> int: ...
    def calculate_esrs(self, case: ScreeningCase) -> int: ...
    def get_anticoagulation_recommendation(self, score: int, sex: str) -> str: ...
    def get_tia_risk_level(self, score: int) -> str: ...
    def evaluate(self, case: ScreeningCase) -> ScreeningResult: ...
```

#### API Endpoints

```
POST /api/screening/cha2ds2-vasc     → CHA₂DS₂-VASc score + anticoagulation recommendation
POST /api/screening/abcd2            → ABCD² score + risk level + urgency
POST /api/screening/esrs             → Essen score + recurrence risk
POST /api/screening/comprehensive    → All applicable scores
```

#### UI Views

- Step-by-step screening wizard (progressive disclosure)
- Risk report with traffic-light visualisation (green/yellow/red)
- Patient education output (plain language, printable)
- Screening history dashboard

### 1.3 SA Context

- Integrates with CHW/WBOT programs for community-level screening
- Hypertension is #1 modifiable risk factor — CHWs already do BP screening
- No existing stroke risk screening tool in SA primary care
- WHO HEARTS technical package piloted in Western Cape (2018-2020) provides policy framework

### 1.4 Key References

```bibtex
@article{Lip2010,
  author  = {Lip, Gregory Y. H. and Nieuwlaat, Robby and Pisters, Ron and Lane, Deirdre A. and Crijns, Harry J. G. M.},
  title   = {Refining clinical risk stratification for predicting stroke and thromboembolism in atrial fibrillation},
  journal = {Chest},
  year    = {2010},
  volume  = {137},
  number  = {2},
  pages   = {263--272},
  doi     = {10.1378/chest.09-1584}
}

@article{Johnston2007,
  author  = {Johnston, S. Claiborne and Rothwell, Peter M. and Nguyen-Huynh, Mai N. and others},
  title   = {Validation and refinement of scores to predict very early stroke risk after transient ischaemic attack},
  journal = {The Lancet},
  year    = {2007},
  volume  = {369},
  number  = {9558},
  pages   = {283--292},
  doi     = {10.1016/S0140-6736(07)60150-0}
}

@article{ODonnell2016,
  author  = {O'Donnell, Martin J. and Chin, Siu Lim and Rangarajan, Sumathy and others},
  title   = {Global and regional effects of potentially modifiable risk factors associated with acute stroke in 32 countries ({INTERSTROKE})},
  journal = {The Lancet},
  year    = {2016},
  volume  = {388},
  number  = {10046},
  pages   = {761--775},
  doi     = {10.1016/S0140-6736(16)30506-2}
}

@article{Wolf1991,
  author  = {Wolf, Philip A. and D'Agostino, Ralph B. and Belanger, Albert J. and Kannel, William B.},
  title   = {Probability of stroke: a risk profile from the {F}ramingham {S}tudy},
  journal = {Stroke},
  year    = {1991},
  volume  = {22},
  number  = {3},
  pages   = {312--318},
  doi     = {10.1161/01.STR.22.3.312}
}

@article{Weimar2009,
  author  = {Weimar, Christian and Diener, Hans-Christoph and Alberts, Mark J. and others},
  title   = {The {E}ssen {S}troke {R}isk {S}core predicts recurrent cardiovascular events},
  journal = {Stroke},
  year    = {2009},
  volume  = {40},
  number  = {2},
  pages   = {350--354},
  doi     = {10.1161/STROKEAHA.108.521419}
}
```

---

## Module 2: Post-Stroke Follow-up & Secondary Prevention

### 2.1 Clinical Foundation

#### Modified Rankin Scale (mRS)

The gold standard for global functional disability after stroke.

| Score | Description |
|-------|-------------|
| 0 | No symptoms |
| 1 | No significant disability — able to carry out all usual duties |
| 2 | Slight disability — unable to do all previous activities, but independent |
| 3 | Moderate disability — requires some help, walks without assistance |
| 4 | Moderately severe — unable to walk or attend to bodily needs without help |
| 5 | Severe — bedridden, incontinent, requires constant nursing |
| 6 | Dead |

**Assessment timing**: 30 days (early recovery), **90 days** (primary endpoint in trials), 365 days (long-term)

#### NIHSS Serial Assessment

Quantitative neurological deficit scale. 15 items, score 0–42.

**Severity**: 0 = no deficit, 1–4 = minor, 5–15 = moderate, 16–20 = moderate-severe, 21–42 = severe

**Assessment frequency**: Baseline → 2h post-thrombolysis → 24h → discharge → 30/90-day follow-up

#### Barthel Index (ADL, 0–100)

**Interpretation**: 0–20 total dependence, 21–60 severe, 61–90 moderate, 91–99 slight, 100 independent

#### Secondary Prevention Protocols

| Intervention | Protocol | Evidence |
|-------------|----------|----------|
| **Anticoagulation** (AF) | DOACs preferred. 1-3-6-12 day rule post-stroke | ESC 2020, AHA 2019 |
| **DAPT** (non-AF) | Aspirin + clopidogrel 21 days, then mono | CHANCE (Wang 2013), POINT |
| **Statin** | Atorvastatin 80mg, target LDL <1.8 mmol/L | SPARCL (Amarenco 2006) |
| **BP** | Target <130/80 mmHg, start 24-72h post-acute | SPRINT, SPS3 |

#### Complication Screening

| Tool | What it measures | Scoring | Action threshold |
|------|-----------------|---------|-----------------|
| **PHQ-9** | Depression | 0–27 | ≥10 → treat (SSRIs safe post-stroke) |
| **MoCA** | Cognitive function | 0–30 | <26 → cognitive impairment |
| **Berg Balance** | Falls risk | 0–56 | <45 → increased fall risk |
| **Water swallow** | Dysphagia | Pass/fail | Fail → NPO, SLP referral |

33% of stroke patients develop depression within first year. Screen at 30, 90, 365 days.

### 2.2 Implementation Design

#### Data Model

```python
class FollowUpAssessment(BaseModel):
    assessment_id: str
    patient_id: str
    session_id: str | None  # link to original telestroke session
    assessment_date: datetime
    days_post_stroke: int
    mrs_score: int  # 0-6
    nihss_score: int | None  # 0-42
    barthel_index: int | None  # 0-100
    phq9_score: int | None  # 0-27
    moca_score: int | None  # 0-30
    berg_balance_score: int | None  # 0-56
    on_anticoagulation: bool = False
    on_antiplatelet: bool = False
    on_statin: bool = False
    on_antihypertensive: bool = False
    bp_at_followup: tuple[int, int] | None = None
    medication_adherence: Literal["good", "partial", "poor"] | None = None
```

#### API Endpoints

```
POST /api/followup/{patient_id}/assessment       → Submit assessment
GET  /api/followup/{patient_id}/trajectory        → mRS/NIHSS over time
GET  /api/followup/{patient_id}/alerts            → Active flags
POST /api/followup/{patient_id}/phq9              → Depression screen
POST /api/followup/{patient_id}/moca              → Cognitive screen
```

#### UI Views

- Follow-up dashboard with patient timeline
- mRS trajectory chart (discharge → 30d → 90d → 1yr)
- Medication adherence tracker with traffic lights
- Complication alert cards

### 2.3 SA Context

- Limited rehab access in public hospitals
- CHW follow-up visits at 30 days for mRS + medication adherence
- Caregiver education module needed (family bears burden)

### 2.4 Key References

```bibtex
@article{SPARCL2006,
  author  = {Amarenco, Pierre and Bogousslavsky, Julien and Callahan, Alfred and others},
  title   = {High-dose atorvastatin after stroke or transient ischemic attack},
  journal = {New England Journal of Medicine},
  year    = {2006},
  volume  = {355},
  pages   = {549--559},
  doi     = {10.1056/NEJMoa061894}
}

@article{Wang2013,
  author  = {Wang, Yongjun and others},
  title   = {Clopidogrel with aspirin in acute minor stroke or transient ischemic attack ({CHANCE})},
  journal = {New England Journal of Medicine},
  year    = {2013},
  volume  = {369},
  pages   = {11--19},
  doi     = {10.1056/NEJMoa1215340}
}

@article{Kroenke2001,
  author  = {Kroenke, Kurt and Spitzer, Robert L. and Williams, Janet B. W.},
  title   = {The {PHQ-9}: validity of a brief depression severity measure},
  journal = {Journal of General Internal Medicine},
  year    = {2001},
  volume  = {16},
  pages   = {606--613},
  doi     = {10.1046/j.1525-1497.2001.016009606.x}
}

@article{Nasreddine2005,
  author  = {Nasreddine, Ziad S. and others},
  title   = {The {M}ontreal {C}ognitive {A}ssessment, {MoCA}},
  journal = {Journal of the American Geriatrics Society},
  year    = {2005},
  volume  = {53},
  pages   = {695--699},
  doi     = {10.1111/j.1532-5415.2005.53221.x}
}
```

---

## Module 3: Patient Registry & Analytics Dashboard

### 3.1 Clinical Foundation

#### Global Stroke Registry Models

**GWTG-S (Get With The Guidelines–Stroke, US)**:
- 2,500+ hospitals, 4M+ patient records
- Data: demographics, risk factors, arrival mode, NIHSS, process times (DTN, DTP), treatments, complications, discharge disposition
- Quality metrics: DTN ≤60min, DVT prophylaxis, discharge on antithrombotics/anticoagulants/statins, stroke education, smoking cessation
- Benchmarking: quarterly reports, Gold/Gold Plus/Honor Roll awards, risk-adjusted outcomes
- Reference: Fonarow GC et al. (2010) Circ Cardiovasc Qual Outcomes 3(3):291-302

**SSNAP (Sentinel Stroke National Audit Programme, UK)**:
- Mandatory for all acute stroke services in England, Wales, NI
- A–E rating system (A=best) based on 10 domain scores
- Domains: scanning (<1h, <12h), stroke unit, thrombolysis, specialist assessment, OT/PT/SLP, MDT planning, discharge standards
- Quarterly public reporting by hospital — drives improvement
- Reference: SSNAP Annual Report 2023, King's College London

**AuSCR (Australian Stroke Clinical Registry)**:
- Minimum dataset: 40 core fields
- 90-day follow-up (mRS by phone/mail)
- Benchmarking across 80+ hospitals
- Linked to Medicare claims for cost analysis
- Reference: Cadilhac DA et al. (2014) Int J Stroke 9(1):113-116

**Riksstroke (Swedish Stroke Register)**:
- Running since 1994 — longest continuous national stroke registry
- 72 hospitals, >95% coverage
- 3-month and 12-month follow-up surveys
- Quality indicators: stroke unit care, reperfusion therapy, secondary prevention, patient-reported outcomes
- Reference: Asplund K et al. (2011) Cerebrovasc Dis 31(5):472-479

**South Africa**: No national stroke registry. van Niekerk et al. (2021) documented this gap. **This system could be the first.**

#### Quality KPIs

| KPI | Target | Source |
|-----|--------|--------|
| Door-to-needle (tPA) | ≤60 min | AHA Target: Stroke |
| Door-to-puncture (EVT) | ≤90 min | AHA 2019 |
| Onset-to-needle | ≤270 min (4.5h) | ECASS III |
| Thrombolysis rate | 15–20% of ischaemic stroke | GWTG-S benchmark |
| Stroke unit admission | >90% | SSNAP target |
| 30-day mortality | <15% (ischaemic), <30% (haemorrhagic) | Riksstroke data |
| 90-day mRS 0–2 | >50% (with reperfusion) | HERMES pooled |
| Symptomatic ICH post-tPA | <6% | SITS-MOST |
| Discharge on antithrombotics | >95% | GWTG-S |
| Discharge on statins | >85% | GWTG-S |
| AF anticoagulation at discharge | >90% | GWTG-S |
| 30-day readmission | <12% | CMS benchmark |

### 3.2 Implementation Design

#### Data Aggregation Layer

The registry aggregates from existing data:
- **TelestrokeSession** → arrival time, NIHSS, treatment times, decisions
- **DecisionResult** → tPA/EVT eligibility, contraindications, recommendations
- **TransferDecision** → transfer times, route comparison
- **FollowUpAssessment** → 30/90-day mRS, mortality, complications

#### Dashboard Metrics

- **Time-series KPI tracking**: DTN trend over months, thrombolysis rate trend
- **Funnel charts**: door → CT → decision → needle/puncture pipeline with median times
- **Outcome distributions**: mRS histogram at 90 days (stacked bar)
- **Geographic heatmap**: outcomes by facility (if multi-site)

#### Hospital Benchmarking

- Peer comparison (anonymised) — where does this facility sit vs national median?
- Risk-adjusted metrics (adjust for case severity using NIHSS at admission)
- Trend analysis — improving or deteriorating over time?
- Defect-free care composite (all applicable quality measures achieved for a case)

#### Risk-Adjusted Benchmarking (ML-Enhanced)

Reuses the IST outcome prediction models (Phase B6) to compute expected outcomes per facility, enabling fair comparison between hospitals with different case mixes.

**Observed vs Expected (O/E) ratios**:
- For each facility, predict expected mortality/poor outcome using the LR model (AUROC 0.786) trained on IST data
- Sum predictions → expected count (E). Compare with observed count (O).
- O/E < 1.0 → facility performs better than expected; O/E > 1.0 → worse than expected
- 95% confidence intervals via exact Poisson method (Breslow & Day 1987)

**Funnel plots** (Spiegelhalter 2005):
- X-axis: case volume per facility. Y-axis: O/E ratio (or mortality rate).
- 95% and 99.8% control limits (2σ and 3σ) that widen for low-volume facilities
- Points outside limits → statistically unusual performance → triggers investigation
- Handles SA's reality: rural district hospitals (~5 strokes/month) vs tertiary centres (~50+/month)
- Small-volume guard: facilities with <20 cases display "Insufficient data" instead of a point

**Bayesian shrinkage** (optional enhancement):
- Small facilities' estimates pulled toward regional mean to reduce noise
- Empirical Bayes with DerSimonian-Laird heterogeneity estimate

**References**:
- Spiegelhalter DJ (2005) "Funnel plots for comparing institutional performance" Stat Med 24(8):1185-1202. DOI: 10.1002/sim.1970
- Breslow NE, Day NE (1987) "Statistical Methods in Cancer Research Vol II" IARC Scientific Publications No. 82

#### Anomaly Detection — Statistical Process Control (ML-Enhanced)

Monitors KPI time series to detect process drift before it becomes a crisis. Classical SPC adapted for healthcare.

**CUSUM (Cumulative Sum) charts** (Page 1954, adapted by Rogers et al. 2004 for surgical outcomes):
- Tracks cumulative deviation of each case outcome from a target (e.g., DTN ≤60 min)
- Signal when cumulative sum crosses threshold h (calibrated for ARL₀ ≈ 500 — one false alarm per ~500 cases)
- Two-sided: detects both deterioration (upper CUSUM) and improvement (lower CUSUM)
- Parameters: k = 0.5σ (allowable slack), h = 4σ or 5σ (decision threshold)
- Applied to: DTN times, mortality, tPA complication rate

**EWMA (Exponentially Weighted Moving Average) charts** (Lucas & Saccucci 1990):
- Smoothed average with λ = 0.2 (weight for latest observation)
- Better than Shewhart charts for detecting small persistent shifts (1–2σ)
- Control limits: μ ± L × σ × √(λ/(2-λ)) where L ≈ 2.7–3.0
- Applied to: connection latency, override rate, offline sync delay

**Alert logic**:
- CUSUM signal → "Process change detected" alert with date of likely shift (changepoint)
- EWMA outside limits for 3+ consecutive points → "Sustained drift" alert
- Alerts surfaced on dashboard + optional email/notification to quality officer
- Each alert links to the specific KPI, time window, and affected cases

**References**:
- Page ES (1954) "Continuous Inspection Schemes" Biometrika 41(1-2):100-115. DOI: 10.1093/biomet/41.1-2.100
- Rogers CA et al. (2004) "Monitoring surgical performance using CUSUM" Biostatistics 5(3):441-452. DOI: 10.1093/biostatistics/kxh043
- Lucas JM, Saccucci MS (1990) "Exponentially weighted moving average control schemes" Technometrics 32(1):1-12. DOI: 10.2307/1269835

#### Insurance/Payer Analytics

- Cost-per-case by treatment pathway (tPA only, EVT, conservative)
- Length of stay distribution
- Readmission rates by discharge disposition
- Cost-effectiveness: cost per QALY gained from reperfusion therapy
- Standardised outcome reports for medical aid schemes

#### Data Export

- CSV/Excel for basic reporting
- JSON/FHIR-compatible for interoperability
- De-identified datasets for research (k-anonymity, POPIA compliant)
- DHIS2 format for SA national health information system

#### API Endpoints

```
GET  /api/analytics/kpis?period=quarterly&facility=all  → KPI summary
GET  /api/analytics/benchmarks                          → Peer comparison
GET  /api/analytics/funnel?metric=mortality              → Funnel plot data (O/E + control limits)
GET  /api/analytics/spc?kpi=dtn&chart=cusum             → SPC chart data (CUSUM or EWMA)
GET  /api/analytics/alerts                               → Active SPC alerts
GET  /api/analytics/outcomes?metric=mrs90               → Outcome distributions
GET  /api/analytics/trends?kpi=dtn&months=12            → Time-series data
POST /api/analytics/export                              → Generate export file
GET  /api/analytics/case-volume                         → Volume statistics
```

### 3.3 SA Context

- No national stroke registry — this would be first
- POPIA compliance required (opt-out consent for quality improvement, de-identification for benchmarking)
- DHIS2 integration (SA national PHC data system)
- Could support Discovery Health / medical aid outcomes reporting

### 3.4 Key References

```bibtex
@article{Fonarow2010,
  author  = {Fonarow, Gregg C. and Reeves, Mathew J. and Smith, Eric E. and others},
  title   = {Characteristics, performance measures, and in-hospital outcomes of the first one million stroke and transient ischemic attack admissions in {G}et {W}ith {T}he {G}uidelines--{S}troke},
  journal = {Circulation: Cardiovascular Quality and Outcomes},
  year    = {2010},
  volume  = {3},
  number  = {3},
  pages   = {291--302},
  doi     = {10.1161/CIRCOUTCOMES.109.921858}
}

@article{Cadilhac2014,
  author  = {Cadilhac, Dominique A. and Lannin, Natasha A. and Anderson, Craig S. and others},
  title   = {The {A}ustralian {S}troke {C}linical {R}egistry ({AuSCR})},
  journal = {International Journal of Stroke},
  year    = {2014},
  volume  = {9},
  number  = {1},
  pages   = {113--116},
  doi     = {10.1111/ijs.12120}
}

@article{Asplund2011,
  author  = {Asplund, Kjell and Hulter {A}sberg, Kerstin and Appelros, Peter and others},
  title   = {The {R}iksstroke story: building a sustainable national register for quality assessment of stroke care},
  journal = {Cerebrovascular Diseases},
  year    = {2011},
  volume  = {31},
  number  = {5},
  pages   = {472--479},
  doi     = {10.1159/000324077}
}

@article{Spiegelhalter2005,
  author  = {Spiegelhalter, David J.},
  title   = {Funnel plots for comparing institutional performance},
  journal = {Statistics in Medicine},
  year    = {2005},
  volume  = {24},
  number  = {8},
  pages   = {1185--1202},
  doi     = {10.1002/sim.1970}
}

@article{Rogers2004,
  author  = {Rogers, Chris A. and Reeves, Barnaby C. and Caputo, Massimo and Ganesh, Jai S. and Bonser, Robert S. and Angelini, Gianni D.},
  title   = {Control chart methods for monitoring cardiac surgical performance and their interpretation},
  journal = {The Journal of Thoracic and Cardiovascular Surgery},
  year    = {2004},
  volume  = {128},
  number  = {6},
  pages   = {811--819},
  doi     = {10.1016/j.jtcvs.2004.03.011}
}

@article{Page1954,
  author  = {Page, E. S.},
  title   = {Continuous inspection schemes},
  journal = {Biometrika},
  year    = {1954},
  volume  = {41},
  number  = {1-2},
  pages   = {100--115},
  doi     = {10.1093/biomet/41.1-2.100}
}

@article{Lucas1990,
  author  = {Lucas, James M. and Saccucci, Michael S.},
  title   = {Exponentially weighted moving average control schemes: properties and enhancements},
  journal = {Technometrics},
  year    = {1990},
  volume  = {32},
  number  = {1},
  pages   = {1--12},
  doi     = {10.2307/1269835}
}
```

---

## Module 4: CHW Mobile Screening Tool

### 4.1 Clinical Foundation

#### BEFAST for Stroke Recognition (recommended for CHW use)

| Component | Question for CHW |
|-----------|-----------------|
| **B**alance | "Does the person have sudden trouble walking or staying balanced?" |
| **E**yes | "Has the person lost vision in one or both eyes, or seeing double?" |
| **F**ace | "Ask the person to smile. Does one side of the face droop?" |
| **A**rms | "Ask the person to raise both arms. Does one arm drift down?" |
| **S**peech | "Ask the person to repeat a simple sentence. Is speech slurred or strange?" |
| **T**ime | "When did symptoms start?" |

**Performance**: Sensitivity 90–95% (vs 79–85% for FAST alone). Captures posterior circulation strokes missed by FAST.
**Suitability for CHWs**: HIGH — 5 yes/no questions, no equipment needed, teachable in 30–60 minutes.

**References**: Aroor S et al. (2017) Stroke 48(2):479-481. DOI: 10.1161/STROKEAHA.116.015169; Harbison J et al. (2003) Stroke 34(1):71-76

#### Simplified Risk Factor Screening (WHO PEN + HEARTS)

CHW-level protocol using BP cuff + glucose meter:

**Urgent referral (same day)**:
- Any BEFAST symptom positive
- SBP ≥180 or DBP ≥110 (hypertensive emergency)
- Random glucose ≥16.7 mmol/L (300 mg/dL)

**Routine referral (within 2 weeks)**:
- SBP 140–179 or DBP 90–109
- Random glucose 11.1–16.6 mmol/L
- 10-year CVD risk ≥20% (WHO chart)

**Follow-up (next CHW visit)**:
- BP 130–139 / 85–89 (prehypertension)
- BMI ≥25 (lifestyle counselling)

### 4.2 Implementation Design

#### New User Role: CHW (4th role)

```python
# Extends existing 3-role system (paramedic, clinician, specialist)
# CHW role: community-level screening, NOT a spoke user
# Data path: CHW app → cloud DB → clinic dashboard → (if stroke) → spoke telestroke
```

#### Data Model

```python
class CHWScreeningCase(BaseModel):
    case_id: str
    chw_id: str
    patient_id: str
    screening_date: datetime
    gps_lat: float | None = None
    gps_lon: float | None = None
    language: Literal["en", "af", "xh", "zu"] = "en"
    # BEFAST
    befast_balance: Literal["normal", "abnormal", "unable"] = "normal"
    befast_eyes: Literal["normal", "abnormal", "unable"] = "normal"
    befast_face: Literal["normal", "abnormal", "unable"] = "normal"
    befast_arms: Literal["normal", "left_drift", "right_drift", "unable"] = "normal"
    befast_speech: Literal["normal", "slurred", "mute", "unable"] = "normal"
    symptom_onset_time: datetime | None = None
    # Vitals
    sbp_mmhg: int | None = None
    dbp_mmhg: int | None = None
    random_glucose_mmol: float | None = None
    weight_kg: float | None = None
    height_cm: float | None = None
    # Risk factors
    known_hypertension: bool = False
    known_diabetes: bool = False
    current_smoker: bool = False
    previous_stroke: bool = False
    has_af: bool = False
    # Consent
    consent_given: bool = False
    consent_date: datetime | None = None
```

#### CHW Screening Engine

New file: `src/stroke_engine/decision/chw_engine.py`

```python
class CHWScreeningEngine:
    def evaluate(self, case: CHWScreeningCase) -> CHWReferralResult:
        # 1. BEFAST: ANY positive → URGENT
        # 2. BP: ≥180/110 → URGENT, 140-179/90-109 → ROUTINE
        # 3. Glucose: ≥16.7 → URGENT, 11.1-16.6 → ROUTINE
        # 4. CVD risk factors → risk category
        ...
```

#### Offline-First Architecture

- PWA with service worker (extends existing triage PWA)
- IndexedDB stores screening cases offline
- Background sync when connectivity available
- PIN-based device unlock (no server call needed)
- Batch sync every 4 hours (battery-efficient)

#### Multi-Language Support

Minimum 4 SA languages: English, Afrikaans, isiXhosa, isiZulu

```json
{
  "en": { "befast_face": "Ask the person to smile. Does one side droop?" },
  "zu": { "befast_face": "Cela umuntu ukuba amoyizele. Ingabe uhlangothi olulodwa luyehlela?" },
  "xh": { "befast_face": "Cela umntu ancume. Ngaba icala elinye liyehla?" },
  "af": { "befast_face": "Vra die persoon om te glimlag. Hang een kant af?" }
}
```

#### Low-Literacy UI Design

- Large touch targets (≥48px)
- Traffic light colours (green/yellow/red)
- Icons over text
- Voice prompts (Android TTS)
- High contrast for outdoor use

#### POPIA Compliance

- Verbal consent recorded in app
- Device encryption (Android 10+ default)
- App-level PIN/biometric lock
- Remote wipe capability if device stolen
- Audit log of all patient data access
- 30-day retention on device, then server-only

### 4.3 SA Context

- WBOTs: 1 nurse + 5–6 CHWs per 2,000–3,500 households
- CHWs already do BP + glucose screening — stroke screening is a natural extension
- MomConnect (2.7M users) proves national-scale mHealth works in SA
- **Research gap**: No published evidence of CHW-administered BEFAST in SA — novel thesis contribution
- Community Health Toolkit (CHT) model: CouchDB sync, offline-first, used by 30K+ CHWs in Kenya/Nepal/Mali

### 4.4 Key References

```bibtex
@article{Aroor2017,
  author  = {Aroor, Sangappa and Singh, Ravindra and Goldstein, Larry B.},
  title   = {{BE-FAST}: Reducing the Proportion of Strokes Missed Using the {FAST} Mnemonic},
  journal = {Stroke},
  year    = {2017},
  volume  = {48},
  pages   = {479--481},
  doi     = {10.1161/STROKEAHA.116.015169}
}

@article{Gaziano2015,
  author  = {Gaziano, Thomas A. and Abrahams-Gessel, Shafika and Denman, Carol A. and others},
  title   = {An assessment of community health workers' ability to screen for cardiovascular disease risk},
  journal = {The Lancet Global Health},
  year    = {2015},
  volume  = {3},
  pages   = {e556--e563},
  doi     = {10.1016/S2214-109X(15)00143-6}
}

@article{Surka2014,
  author  = {Surka, Sarah and others},
  title   = {Evaluating the use of mobile phone technology to enhance cardiovascular disease screening by community health workers},
  journal = {International Journal of Medical Informatics},
  year    = {2014},
  volume  = {83},
  pages   = {648--654},
  doi     = {10.1016/j.ijmedinf.2014.06.008}
}

@manual{WHO2018HEARTS,
  author  = {{World Health Organization}},
  title   = {{HEARTS} Technical Package for Cardiovascular Disease Management in Primary Health Care},
  year    = {2018},
  url     = {https://www.who.int/publications/i/item/hearts-technical-package}
}

@article{Harbison2003,
  author  = {Harbison, J. and Hossain, O. and Jenkinson, D. and Davis, J. and Louw, S. J. and Ford, G. A.},
  title   = {Diagnostic accuracy of stroke referrals from primary care, emergency room physicians, and ambulance staff using the {FAST}},
  journal = {Stroke},
  year    = {2003},
  volume  = {34},
  pages   = {71--76},
  doi     = {10.1161/01.STR.0000044170.46643.5E}
}
```

---

## Module 5: Hospital & Insurance Benchmarking

This is the analytics/reporting layer built on top of Module 3.

### Outcome Analytics
- Risk-adjusted mortality comparison across facilities
- Treatment effectiveness by pathway (tPA only vs EVT vs conservative)
- Geographic disparity analysis (Western Cape vs Gauteng vs rural)
- Temporal trends (quarterly improvement tracking)

### Insurance Reporting
- Standardised outcome reports per medical aid scheme
- Cost-per-QALY calculations for reperfusion therapy
- Length of stay analysis by stroke type and treatment
- Prior authorisation decision support (EVT cost-effectiveness data)
- Readmission rate tracking (30-day, 90-day)

### Implementation
- Built as dashboard views on Module 3 registry data
- Role-based access: hospital admin, medical aid analyst, researcher
- Anonymised by default, identifiable only with explicit consent
- Export formats: PDF reports, CSV, FHIR bundles

---

## Implementation Roadmap

### Phase A: Risk Screening Engine (April 2026)

#### A1. Data Models (`core/models.py`)
- [x] `ScreeningCase` — input model (demographics, comorbidities, vitals, AF status, TIA fields)
- [x] `ScreeningResult` — output model (scores, risk levels, recommendations, rationale)
- [x] Add `ScreeningCase` / `ScreeningResult` to `__init__.py` exports
- [x] Pydantic validators (age ranges, BP ranges, mutual exclusivity checks)

#### A2. Screening Engine (`decision/screening.py`)
- [x] `ScreeningEngine` class skeleton (config loader, version)
- [x] `calculate_cha2ds2_vasc(case) -> int` — CHA₂DS₂-VASc scoring (Lip 2010)
- [x] `get_anticoagulation_recommendation(score, sex) -> str` — AHA/ACC/HRS 2019 thresholds
- [x] `get_annual_stroke_risk(score) -> float` — lookup table from Lip 2010
- [x] `calculate_abcd2(case) -> int` — ABCD² scoring (Johnston 2007)
- [x] `get_tia_risk_level(score) -> tuple[str, str]` — risk category + urgency
- [x] `calculate_esrs(case) -> int` — Essen Stroke Risk Score (Weimar 2009)
- [x] `calculate_framingham(case) -> float` — 10-year stroke probability (Wolf 1991)
- [x] `evaluate(case) -> ScreeningResult` — comprehensive evaluation (runs all applicable scores)
- [x] INTERSTROKE modifiable risk factor checklist (O'Donnell 2016)

#### A3. Clinical Config (`configs/clinical_parameters.yaml`)
- [x] Add `screening` section with CHA₂DS₂-VASc thresholds + evidence refs
- [x] Add ABCD² risk strata + evidence refs
- [x] Add ESRS high-risk cutoff + evidence ref
- [x] Add Framingham coefficients (sex-specific) + evidence ref

#### A4. API Endpoints (`api/routes/screening.py`)
- [x] `POST /api/screening/cha2ds2-vasc` — single score endpoint
- [x] `POST /api/screening/abcd2` — single score endpoint
- [x] `POST /api/screening/esrs` — single score endpoint
- [x] `POST /api/screening/comprehensive` — all applicable scores
- [x] Register router in `api/main.py`

#### A5. Tests (`tests/unit/test_screening_engine.py`)
- [x] CHA₂DS₂-VASc: score 0 (young male, no risk factors)
- [x] CHA₂DS₂-VASc: score 9 (max — all risk factors)
- [x] CHA₂DS₂-VASc: anticoag recommended (male ≥2, female ≥3)
- [x] CHA₂DS₂-VASc: consider anticoag (male 1, female 2)
- [x] CHA₂DS₂-VASc: no anticoag (score 0)
- [x] CHA₂DS₂-VASc: female sex category scoring (1 point only with other factors)
- [x] ABCD²: score 0 (low risk)
- [x] ABCD²: score 7 (max — all components)
- [x] ABCD²: low/moderate/high risk thresholds
- [x] ABCD²: duration scoring (0/<10, 1/10-59, 2/≥60 min)
- [x] ESRS: score 0 (low risk)
- [x] ESRS: score ≥3 (high recurrence risk)
- [x] ESRS: age band scoring (0/<65, 1/65-75, 2/>75)
- [x] Framingham: male vs female coefficient paths
- [x] Framingham: 10-year probability within [0, 1]
- [x] Comprehensive: runs all applicable scores
- [x] Comprehensive: TIA → includes ABCD², non-TIA → skips ABCD²
- [x] Comprehensive: AF → includes CHA₂DS₂-VASc, no AF → skips it
- [x] INTERSTROKE risk factor count
- [x] Edge cases: missing optional fields, boundary values

#### A6. UI (if time permits this phase)
- [x] Screening wizard template (`ui/templates/spoke/screening.html`)
- [x] Risk report with traffic-light visualisation (`ui/templates/spoke/screening_result.html`)
- [x] Route in `ui/routes.py`

#### A7. Thesis
- [x] Add §8.4 Risk Screening Engine to Ch8
- [x] Add BibTeX entries (Lip2010, Johnston2007, Weimar2009, Wolf1991, ODonnell2016) to `references.bib`

---

### Phase B: Follow-up Tracking (May 2026)

#### B1. Data Models (`core/models.py`)
- [x] `FollowUpAssessment` — mRS, NIHSS, Barthel, PHQ-9, MoCA, Berg, medication adherence
- [x] `FollowUpResult` — trajectory analysis, alerts, secondary prevention compliance
- [x] Validators for score ranges (mRS 0-6, NIHSS 0-42, Barthel 0-100, PHQ-9 0-27, MoCA 0-30)

#### B2. Follow-up Engine (`decision/followup.py`)
- [x] `FollowUpEngine` class skeleton
- [x] mRS trajectory tracking (30/90/365 day assessments)
- [x] Secondary prevention compliance checker (DAPT, statins, BP, DOACs)
- [x] Depression screening (PHQ-9 ≥10 → flag)
- [x] Cognitive screening (MoCA <26 → flag)
- [x] Falls risk (Berg Balance <45 → flag)
- [x] `evaluate(assessment) -> FollowUpResult`

#### B3. API Endpoints (`api/routes/followup.py`)
- [x] `POST /api/followup/assess` — submit follow-up assessment
- [x] `POST /api/followup/assess-with-history` — evaluate with trajectory
- [x] Register router in `api/main.py`

#### B4. Tests (`tests/unit/test_followup_engine.py`)
- [x] mRS trajectory detection (improving, stable, worsening)
- [x] Secondary prevention flags (missing meds, subtherapeutic BP)
- [x] PHQ-9 depression threshold
- [x] MoCA cognitive threshold
- [x] Scheduling logic (30/90/365 day windows)
- [x] Edge cases

#### B5. Thesis
- [x] Add §8.5 Follow-up Engine to Ch8
- [x] Add BibTeX entries (SPARCL2006, Wang2013, Kroenke2001, Nasreddine2005)

#### B6. Outcome Prediction (Added March 2026)

##### B6.1 Models (`core/models.py`)
- [x] `TrajectoryClass` enum — 4 recovery trajectory classes (Lee et al. 2021)
- [x] `OutcomePrediction` model — clinical scores, ML prediction, trajectory prediction
- [x] Export in `core/__init__.py`

##### B6.2 Clinical Prediction Scores (`decision/followup.py`)
- [x] `compute_astral()` — ASTRAL score 0-49 (Ntaios et al. 2012, AUC 0.89-0.93)
- [x] `compute_dragon()` — DRAGON score 0-10 (Strbian et al. 2012, AUC 0.84)
- [x] `compute_thrive()` — THRIVE score 0-9 (Flint et al. 2010, AUC 0.71-0.76)
- [x] `compute_plan()` — PLAN score 0-11 (O'Donnell et al. 2012, C-stat 0.83)
- [x] `compute_outcome_prediction()` — computes all available scores + trajectory

##### B6.3 Recovery Trajectory Prediction (`decision/followup.py`)
- [x] `predict_recovery_trajectory()` — 4-class prediction from baseline features
- [x] `predict_mrs_at_time()` — exponential recovery model (Winters et al. 2015, R²=0.93)

##### B6.4 Clinical Config (`configs/clinical_parameters.yaml`)
- [x] Outcome prediction section with ASTRAL, DRAGON, THRIVE, PLAN parameters
- [x] Recovery trajectory parameters with evidence references
- [x] ML baseline performance from literature

##### B6.5 API Endpoint (`api/routes/followup.py`)
- [x] `POST /api/v1/followup/predict-outcome` — outcome prediction endpoint

##### B6.6 Tests (`tests/unit/test_outcome_prediction.py`)
- [x] ASTRAL score: 10 tests (boundary values, all components, glucose bands, consciousness)
- [x] DRAGON score: 8 tests (all components, age/NIHSS bands, tPA-specific features)
- [x] THRIVE score: 5 tests (NIHSS/age bands, comorbidities)
- [x] PLAN score: 6 tests (pre-mRS, consciousness, age bands, NIHSS bands)
- [x] Trajectory class: 9 tests (all 4 classes, edge cases, missing data handling)
- [x] Exponential recovery: 7 tests (monotonicity, clamping, tau values)
- [x] Integration: 10 tests (full data, missing data, probability ranges, Pydantic model)
- [x] Edge cases: 8 tests (extreme values, case-insensitive consciousness, synonyms)
- [x] 65 total tests, all passing

##### B6.7 ML Training Pipeline (`experiments/`)
- [x] `datasets_outcome.py` — IST data loader + synthetic data generator
- [x] `features_outcome.py` — feature engineering for tabular data (~30 features)
- [x] `train_outcome.py` — LR, RF, Gradient Boosting, SVM with GridSearchCV
- [x] `evaluate_outcome.py` — ROC, calibration, confusion matrices, feature importance
- [x] `run_outcome_comparison.py` — clinical scores vs ML comparison + DeLong tests

##### B6.8 Kaggle Notebook
- [x] `experiments/notebooks/stroke-outcome/kernel-metadata.json`
- [x] `experiments/notebooks/stroke-outcome/Stroke_Outcome_Prediction.ipynb`
- [ ] Push to Kaggle and verify execution

##### B6.9 Thesis
- [x] §8.followup.scores: Clinical Outcome Prediction Scores (~650 words)
- [x] §8.followup.ml: ML-Based Outcome Prediction (~550 words)
- [x] §8.followup.trajectory: Recovery Trajectory Modeling (~650 words)
- [x] Updated §8.followup.sa with score availability at different facility tiers
- [x] Updated §8.11 Summary with outcome prediction
- [x] 9 new BibTeX entries (Ntaios2012, Strbian2012, Flint2010, ODonnell2012PLAN, Winters2015, Lee2021, Sandercock2011IST, Heo2019, Abedi2020)

---

### Phase C: Registry & Analytics (June 2026)

#### C1. Data Aggregation (`db/analytics.py`)
- [ ] KPI calculation from existing session data (DTN, DTP, thrombolysis rate, override rate, connection latency)
- [ ] Time-series aggregation (monthly/quarterly trends)
- [ ] Cohort filtering (by facility, time period, stroke type)

#### C2. Risk-Adjusted Benchmarking (`analytics/benchmarking.py`) — ML
- [ ] O/E ratio calculator — reuse IST outcome LR model to predict expected mortality per facility
- [ ] Poisson exact confidence intervals for O/E ratios (Breslow & Day 1987)
- [ ] Funnel plot data generator — O/E vs case volume with 95%/99.8% control limits (Spiegelhalter 2005)
- [ ] Small-volume guards (<20 cases → "Insufficient data", <50 → "Interpret with caution")
- [ ] Risk-adjusted league table (facilities ranked by O/E with CIs)

#### C3. Anomaly Detection — Statistical Process Control (`analytics/spc.py`) — ML
- [ ] CUSUM chart engine — cumulative sum with configurable k (slack) and h (threshold) parameters
- [ ] Two-sided CUSUM — detect both deterioration and improvement
- [ ] EWMA chart engine — exponentially weighted moving average with λ=0.2, control limits at L≈2.7σ
- [ ] Alert generator — CUSUM signal → "Process change detected" with estimated changepoint date
- [ ] Alert generator — EWMA outside limits for 3+ consecutive points → "Sustained drift"
- [ ] Applied to: DTN times, mortality rate, tPA complication rate, connection latency, override rate

#### C4. API Endpoints (`api/routes/analytics.py`)
- [ ] `GET /api/analytics/kpis` — facility KPIs
- [ ] `GET /api/analytics/benchmarks` — comparison with GWTG-S/SSNAP targets
- [ ] `GET /api/analytics/funnel` — funnel plot data (O/E ratios + control limits per facility)
- [ ] `GET /api/analytics/spc` — SPC chart data (CUSUM or EWMA for a given KPI)
- [ ] `GET /api/analytics/alerts` — active SPC alerts (process drift warnings)
- [ ] `GET /api/analytics/export` — CSV/JSON export (de-identified, POPIA compliant)
- [ ] Register router in `api/main.py`

#### C5. Dashboard UI
- [ ] Analytics dashboard template with Plotly.js (interactive charts)
- [ ] KPI cards (DTN, DTP, thrombolysis rate, 90-day mRS, override rate)
- [ ] Trend charts (monthly volumes, time metrics)
- [ ] Funnel plot view — interactive scatter with control limit curves, hover for facility details
- [ ] SPC chart view — CUSUM and EWMA charts with alert markers, drill-down to individual cases
- [ ] Benchmarking view (facility vs GWTG-S/SSNAP targets + risk-adjusted league table)

#### C6. Tests (`tests/unit/test_analytics.py`)
- [ ] KPI calculation from mock session data
- [ ] Time-series aggregation correctness
- [ ] O/E ratio calculation (known inputs → known O/E)
- [ ] Funnel plot control limits (verify 95%/99.8% bands widen at low N)
- [ ] CUSUM: signal detection with known shift in synthetic data
- [ ] CUSUM: no false alarm with stable synthetic data (ARL₀ check)
- [ ] EWMA: detect 1σ persistent drift
- [ ] EWMA: consecutive-points alert rule
- [ ] Small-volume guards trigger correctly
- [ ] Export format validation (CSV columns, de-identification)

#### C7. Thesis
- [ ] Update Ch10 with registry/analytics section (KPIs, benchmarking, SPC, funnel plots)
- [ ] Add BibTeX entries (Fonarow2010, Cadilhac2014, Asplund2011, Spiegelhalter2005, Page1954, Rogers2004, Lucas1990)
- [ ] Add thesis-ready figures: example funnel plot, example CUSUM chart

---

### Phase D: CHW Mobile Tool (July 2026)

#### D1. Data Models (`core/models.py`)
- [ ] `CHWScreeningCase` — BEFAST components, vitals, risk factors, consent, GPS
- [ ] `CHWScreeningResult` — urgency, referral recommendation, education materials

#### D2. CHW Engine (`decision/chw_engine.py`)
- [ ] `CHWScreeningEngine` class
- [ ] BEFAST scoring (≥1 positive → urgent referral)
- [ ] BP/glucose risk flags (hypertension, diabetes screening)
- [ ] Referral urgency logic (immediate/24h/routine)
- [ ] `evaluate(case) -> CHWScreeningResult`

#### D3. Offline PWA (`ui/static/js/chw-app.js`)
- [ ] Service worker for offline CHW screening
- [ ] IndexedDB storage for offline cases
- [ ] Background sync when connectivity restored
- [ ] PIN-based offline auth

#### D4. Multi-language (`ui/static/i18n/`)
- [ ] English (`en.json`)
- [ ] Afrikaans (`af.json`)
- [ ] isiXhosa (`xh.json`)
- [ ] isiZulu (`zu.json`)

#### D5. API Endpoints (`api/routes/chw.py`)
- [ ] `POST /api/chw/screen` — submit CHW screening
- [ ] `POST /api/chw/sync` — batch sync offline cases
- [ ] Register router in `api/main.py`

#### D6. Tests (`tests/unit/test_chw_engine.py`)
- [ ] BEFAST positive → urgent referral
- [ ] BEFAST all normal → routine
- [ ] BP threshold flags
- [ ] Glucose threshold flags
- [ ] Offline case creation + sync

#### D7. Thesis
- [ ] Add §8.6 CHW Screening Engine to Ch8
- [ ] Add §9.x CHW Mobile Tool to Ch9
- [ ] Add BibTeX entries (Harbison2003, Aroor2017, Gaziano2015, Surka2014)

---

### Phase E: Integration & Thesis (August 2026)

- [ ] Cross-module integration testing (screening → acute → follow-up → registry)
- [ ] Production testing on real devices (phone as spoke/CHW, laptop as hub)
- [ ] Measured latency, sync delay, offline performance documented
- [ ] Update Ch10 architecture diagram with all 4 new modules
- [ ] Update Ch11 conclusion — expanded scope, updated future work
- [ ] Stroke care continuum diagram (TikZ)
- [ ] All new UI screenshots captured and placed
- [ ] Final thesis review + submission preparation

---

## New Files Required

| File | Module | Purpose |
|------|--------|---------|
| `src/stroke_engine/decision/screening.py` | 1 | CHA₂DS₂-VASc, ABCD², ESRS, Framingham engines |
| `src/stroke_engine/decision/followup.py` | 2 | Follow-up assessment + trajectory tracking |
| `src/stroke_engine/decision/chw_engine.py` | 4 | CHW BEFAST + BP/glucose screening engine |
| `src/stroke_engine/api/routes/screening.py` | 1 | Screening API endpoints |
| `src/stroke_engine/api/routes/followup.py` | 2 | Follow-up API endpoints |
| `src/stroke_engine/analytics/benchmarking.py` | 3 | O/E ratios, funnel plots, risk-adjusted league tables (reuses IST models) |
| `src/stroke_engine/analytics/spc.py` | 3 | CUSUM + EWMA anomaly detection on KPI time series |
| `src/stroke_engine/api/routes/analytics.py` | 3 | Registry/analytics/SPC API endpoints |
| `src/stroke_engine/api/routes/chw.py` | 4 | CHW screening API endpoints |
| `src/stroke_engine/db/analytics.py` | 3 | Aggregation queries for KPIs |
| `src/stroke_engine/ui/static/js/chw-app.js` | 4 | CHW offline screening PWA |
| `src/stroke_engine/ui/static/i18n/*.json` | 4 | Language files (en, af, xh, zu) |
| `tests/unit/test_screening_engine.py` | 1 | Screening engine tests |
| `tests/unit/test_followup_engine.py` | 2 | Follow-up engine tests |
| `tests/unit/test_chw_engine.py` | 4 | CHW engine tests |
| `tests/unit/test_analytics.py` | 3 | Analytics/KPI tests |

---

## Thesis Impact

### Chapters to Update
- **Ch5 (Related Work)**: Add prevention tools, follow-up literature, registry models, CHW screening evidence
- **Ch8 (Decision Engines)**: Add §8.4 Risk Screening Engine, §8.5 Follow-up Engine, §8.6 CHW Screening Engine
- **Ch9 (Telestroke Platform)**: Add §9.x CHW Mobile Tool interface
- **Ch10 (Architecture)**: Update architecture diagram, add registry/analytics layer, 4th user role
- **Ch11 (Conclusion)**: Expand scope, update future work

### New Figures Needed
- Stroke care continuum diagram (prevention → acute → post-acute → recovery → analytics)
- Risk screening UI screenshots
- Follow-up dashboard with mRS trajectory
- Analytics dashboard with KPI charts
- CHW mobile screening UI mockup
- Data flow diagram (CHW → clinic → hospital → registry)

### Research Contribution
- First SA stroke risk screening decision support tool
- First SA stroke outcome registry prototype with ML-based risk-adjusted benchmarking
- Risk-adjusted funnel plots adapted for low-volume SA district hospitals (Spiegelhalter 2005)
- CUSUM/EWMA anomaly detection applied to telestroke KPIs (novel — no prior published use in telestroke)
- Novel CHW-level BEFAST screening (no prior published evidence in SA)
- End-to-end stroke care continuum platform for LMICs
