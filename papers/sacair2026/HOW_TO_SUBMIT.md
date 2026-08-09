# SACAIR 2026 — how to submit

**Portal:** https://easychair.org/conferences/?conf=sacair2026
**Abstract registration:** 10 August 2026 · **Full paper:** 17 August 2026 (SAST, strict)
**Track:** Traditional/Data-Driven AI (Computer Science). Secondary fit: Responsible and Ethical AI.

> **The review is DOUBLE-BLIND.** Upload `SACAIR_2026_submission_ANONYMOUS.pdf` — *not*
> `SACAIR_2026_Knowing_When_to_Defer.pdf`, which carries your names, your institution, your email,
> and a GitHub URL containing your username. Uploading the named version is a desk-reject risk.

**Useful:** the CFP states that a full paper submitted before the deadline is accepted even without a
prior abstract submission. So the 10 August step is worth doing, but missing it is not fatal.

## Title
Knowing When to Defer: Uncertainty-Aware Selective Decision Support for Stroke Treatment in
Low-Resource Telestroke Networks

## Authors (EasyChair author fields — real names go here, not in the PDF)
Jaime L. Kruger — Stellenbosch University — 24814415@sun.ac.za (corresponding)
Mkhuseli Ngxande — Stellenbosch University — mngxande@sun.ac.za

EasyChair keeps author metadata away from reviewers; the anonymity requirement applies to the
uploaded PDF, not the form.

## Keywords
Selective prediction
Uncertainty quantification
Clinical decision support
Human-in-the-loop
Stroke
Global South

## Abstract (294 words — paste as plain text)

Time-critical stroke reperfusion decisions in low-resource settings are increasingly supported by clinical decision-support systems operated by non-specialist clinicians, yet such systems typically emit a single point recommendation that conceals how sensitive that recommendation is to noisy, incomplete inputs. In a district hospital without a neurologist, a confidently wrong recommendation is more dangerous than an explicit "refer to a specialist." We present a method for uncertainty-aware selective decision support that propagates heterogeneous clinical-input uncertainty — a machine-learned large-vessel-occlusion probability, imprecise onset time, and inter-rater variability in ASPECTS and NIHSS — through a hybrid stroke-treatment engine coupling machine-learned perception to guideline-based decision-theoretic reasoning. Monte Carlo forward sampling yields a recommendation-stability score that drives three-tier human-in-the-loop routing (routine confirmation, clinician review, specialist referral). On 163 synthetic decision cases and single-parameter sweeps, instability concentrates precisely at clinical decision boundaries: stability falls to 0.41 at the 4.5-hour thrombolysis window edge, 0.58 at the 24-hour thrombectomy window edge, and 0.52 near the large-vessel-occlusion decision threshold, while clear-cut scenarios remain at 0.99--1.00. Two results qualify the method as much as they support it. Stability measures robustness, not correctness: on the cases carrying an a priori expected recommendation, both engine errors occurred at high stability (1.00 and 0.95), so the score did not flag them. And although stability estimates are precise (standard deviation 0.005 across five seeds), 32% of cases change tier because they cluster in a 0.004-wide band just below the 0.95 cutoff, so threshold placement rather than estimator variance governs routing reliability. A marginal confidence-interval criterion also over-defers (62.6% of cases) relative to a paired analysis of the same samples (42.3%). We frame deferral as a mechanism for accountable AI deployment in the Global South, and report this as internal validation on synthetic and trial-derived data, not a clinical validation.

## Files
| File | Use |
|---|---|
| `SACAIR_2026_submission_ANONYMOUS.pdf` | **upload this** — 17 pp, anonymised, verified |
| `main_anon.tex`, `references_anon.bib` | anonymised source, if they ask for it |
| `SACAIR_2026_Knowing_When_to_Defer.pdf` | named version — for the camera-ready if accepted, NOT now |

## What was anonymised
1. Author block → "Anonymous Author(s)"; affiliation and emails withheld
2. Running head "Kruger and Ngxande" → "Anonymous"
3. The upstream-detector footnote pointed at `github.com/jaimel4/...` — the username identifies you.
   Replaced with an anonymous citation; the code-release claim is preserved.
4. Acknowledgements named the CHPC → "Withheld for double-blind review"
5. PDF metadata checked — Title and Author fields are empty

Restore all five for the camera-ready if it's accepted (notification 28 September, camera-ready
5 October).

## Before you click submit
- [ ] Uploaded the **ANONYMOUS** PDF
- [ ] Track selected: Traditional/Data-Driven AI
- [ ] Both authors entered on the form, you marked corresponding
- [ ] Abstract pasted as plain text (check the em-dashes survived)
- [ ] Keywords one per line
