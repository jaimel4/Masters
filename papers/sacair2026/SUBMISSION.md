# SACAIR 2026 — Submission Info

**Deadlines (SAST, strict):** abstract **10 Aug 2026** · full paper **17 Aug 2026** · notification 28 Sep · camera-ready 5 Oct
**Submission:** via the SACAIR 2026 system (link on <https://2026.sacair.org.za/call-for-papers/>)
**Track:** Traditional/Data-Driven AI (Computer Science) — secondary fit: Responsible and Ethical AI
**Format:** Springer LNCS (`llncs`). Requirement: 12–15 pp excluding references, references max 2 pp.
**Current build:** 17 pp total = 15 pp body + credits block + 2 pp references ✔ compliant
(Body content ends on p15; only the required Disclosure of Interests block sits on p16 before References.)

## Title
Knowing When to Defer: Uncertainty-Aware Selective Decision Support for Stroke Treatment in Low-Resource Telestroke Networks

## Authors
Jaime L. Kruger, Mkhuseli Ngxande — Department of Computer Science, Stellenbosch University

## Keywords
Selective prediction; Uncertainty quantification; Clinical decision support; Human-in-the-loop; Stroke; Global South

## Abstract (for the 10 Aug registration — plain text)
Time-critical stroke reperfusion decisions in low-resource settings are increasingly supported by
clinical decision-support systems operated by non-specialist clinicians, yet such systems
typically emit a single point recommendation that conceals how sensitive that recommendation is to
noisy, incomplete inputs. In a district hospital without a neurologist, a confidently wrong
recommendation is more dangerous than an explicit "refer to a specialist." We present a method for
uncertainty-aware selective decision support that propagates heterogeneous clinical-input
uncertainty — a machine-learned large-vessel-occlusion probability, imprecise symptom-onset time,
and inter-rater variability in ASPECTS and NIHSS scores — through a hybrid stroke-treatment engine
coupling machine-learned perception to guideline-based decision-theoretic reasoning over modified
Rankin Scale outcome utilities. Monte Carlo forward sampling yields a recommendation-stability
score that drives three-tier human-in-the-loop routing (routine confirmation, clinician review,
specialist referral). On 163 synthetic decision cases and single-parameter sweeps, instability
concentrates precisely at clinical decision boundaries: stability falls to 0.41 at the 4.5-hour
thrombolysis window edge, 0.58 at the 24-hour thrombectomy window edge, and 0.52 near the large-
vessel-occlusion decision threshold, while clear-cut contraindication and wake-up scenarios remain
at 0.99--1.00. Two results qualify the method as much as they support it. Stability measures
robustness, not correctness: on the cases carrying an a priori expected recommendation, both
engine errors occurred at high stability (1.00 and 0.95), so the score did not flag them. And
although stability estimates are precise (standard deviation 0.005 across five seeds), 32% of
cases change tier because they cluster in a 0.004-wide band just below the 0.95 cutoff, so
threshold placement rather than estimator variance governs routing reliability. A marginal
confidence-interval criterion also over-defers (62.6% of cases) relative to a paired analysis of
the same samples (42.3%). We frame deferral as a mechanism for accountable AI deployment in the
Global South, and report this as internal validation on synthetic and trial-derived data, not a
clinical validation.

## Originality / overlap statement (for our records)
SACAIR requires work that "has yet to be published and has not been submitted for publication or
consideration elsewhere. No overlapping submissions are permitted."

- **The contribution** (uncertainty propagation → recommendation stability → tiered routing, plus the
  boundary-concentration, abstention-decomposition and noise-robustness experiments) is **not
  published or under review anywhere**. Experiments were generated 5 Aug 2026
  (`experiments/run_selective_deferral.py`; results in `experiments/results/deferral/`).
- **ICH detector** appears only as a *cited black-box input* (one sentence + footnote to the public
  code repo). No architecture, training, metrics, domain adaptation, federated learning or DP —
  that is the AFRICAI 2026 paper's contribution and is deliberately excluded.
- **IST outcome model** appears only as one perception component with a single-line result. The
  outcome-prediction contribution belongs to the SWITCH+ draft.
- **MIRASOL** systems paper was desk-rejected (out of scope); the platform description here is
  limited to a brief scope note, not a contribution.

## Reproducibility
| Paper claim | Regenerate with |
|---|---|
| Stability, tiers, abstention decomposition | `python experiments/run_selective_deferral.py` |
| Noise-scale robustness (0.5×/1×/2×) | `noise_scale` arg of `monte_carlo_benefit_propagation` → `experiments/results/deferral/noise_robustness.json` |
| Multi-seed variability, convergence, paired comparator, risk-coverage, correlated errors, BP sweep | `python experiments/run_deferral_analyses.py` → `experiments/results/deferral/supplementary.json` |
| ML/LVO ablation (79.1%, 129/163) | `python experiments/run_ablations.py --full --csv experiments/results/ablation_163.csv` |
| Threshold policies, cheaper baselines, structural uncertainty | `python experiments/run_deferral_analyses2.py` → `experiments/results/deferral/supplementary2.json` |
| Figures | `python experiments/figure_scripts/generate_deferral_figures.py` |

## Pre-submission checklist
- [x] Body 12–15 pp excl. refs; refs ≤ 2 pp
- [x] All 23 references verified against DOI/PubMed/DBLP (no fabrications)
- [x] Every paper number cross-checked against experiment output files (28 claims verified)
- [x] Ablation numbers reproducible from committed code + CSV
- [x] Synthetic-evaluation limitation stated in abstract, intro, setup, limitations
- [ ] Register abstract by 10 Aug
- [ ] Submit full paper by 17 Aug
