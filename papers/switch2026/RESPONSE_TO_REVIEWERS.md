# SWITCH+ 2026 — response to reviewers (submission #3)

We thank the reviewers and the chairs. Every point raised has been addressed; the two that could not
be answered with the available data are stated as limitations rather than left implicit. The paper is
8.5 pages of content plus 2 pages of references, within the camera-ready allowance.

Two changes were substantive enough to alter reported results, and we flag them first.

---

## 1. Feature importance was computed incorrectly, and the ranking has changed

*Reviewer WyeK: "because of the one-hot encoding, the various stroke types appear as a separate
variable in the listing. I think it would make more sense to see this as one variable."*

Acting on this uncovered a genuine methodological error rather than a presentational one. Permuting
one-hot columns independently, as `sklearn.inspection.permutation_importance` does by default,
generates patients who are simultaneously drowsy and unconscious, or neither — combinations absent
from training. In our data this gave the `unconscious` indicator an importance of **−0.017**,
implying that destroying the variable improved discrimination. Summing per-column importances back
together inherits the same artefact.

We now permute each categorical's columns **as a block** under a shared row permutation, so every
perturbed patient retains a valid category. The corrected ranking is:

| | Previously reported | Corrected (block permutation) |
|---|---|---|
| 1 | Deficit severity | Deficit severity (0.108) |
| 2 | Conscious level | **Age (0.098)** |
| 3 | TACS subtype | Conscious level (0.053) |
| 4 | Age | Stroke subtype (0.023) |

All importances are now positive and standard deviations fall roughly threefold. **Age moves from
fourth to second.** Section 4.2 and Figure 2 have been rewritten accordingly, and we note the general
lesson for practitioners. The model was refitted to produce this and reproduces the published test
AUROC exactly (0.7856).

## 2. The score comparison is now stated as an upper bound, in the abstract

*Reviewer CV4p: "this cannot be taken with confidence, as both clinical scores are not completely
calculated." Reviewer WyeK: "in the conclusion (and abstract), clearly state that PLAN and iScore are
not the original scores."*

Both reviewers are right, and this was previously confined to the limitations. The abstract and
conclusion now state plainly that these are reimplementations constrained by IST's variable set, with
iScore substituting a deficit-count proxy for baseline NIHSS. We also make the direction of the bias
explicit: an approximated score can only match or underperform the full instrument, so **our reported
margins are upper bounds**, and the defensible claim is that ML outperforms these reimplementations on
this feature set — not the published scores as validated.

---

## Reviewer WyeK

| # | Comment | Response |
|---|---|---|
| 1 | Drop "potentially" from "potentially limiting" | Done, and strengthened. The limitation now separates absolute risk estimates (severely affected, since IST predates routine thrombolysis and thrombectomy) from relative ordering (more likely to transfer) |
| 2 | Explain the stroke type classification | Added: the Oxfordshire (Bamford) scheme, assigned at the bedside from deficit pattern, with the prognostic ordering TACS worst, LACS best |
| 3 | More related work; contextualise against modern studies | Added. Modern AUROCs cluster around 0.85–0.89, above ours, but use richer feature sets including NIHSS and in some cases post-decision variables — so the gap reflects feature availability more than model capability |
| 4 | State the purpose; note association not causation | Added to the introduction (prognostic model for the point of admission, not treatment selection) and as a discussion paragraph on why no counterfactual reading is licensed |
| 5 | How were hyperparameter ranges determined? | Stated: set a priori to bracket the sklearn defaults by about an order of magnitude either side, so no test-set information influenced them |
| 6 | Which model was applied to the test set? Report final hyperparameters and sensitivity | All three answered in Section 3.3: the selected configuration was refitted on the full training set and applied once to the test set, the five CV fits being used only for selection. Selected values are reported inline, and CV and test AUROC agree within 0.7 pp for every model |
| 7 | Bold values in Table 1 are inappropriate if differences are not significant | Agreed. AUROC bolding removed, since all pairwise DeLong comparisons between ML models give p > 0.05. ECE remains bolded, and the caption explains why: that difference does survive a bootstrap test |
| 8 | Group the one-hot stroke types | See item 1 above |
| 9 | How much would PLAN/iScore improve with full data? | Cannot be computed — IST does not record baseline NIHSS. Stated explicitly, together with the direction of the bias |
| 10 | GBM is called XGBoost in Fig. 3 | Fixed, and the underlying cause corrected: the model is sklearn's `GradientBoostingClassifier`, not XGBoost. The figure has been regenerated and the naming is now consistent throughout |
| 11 | Is the ECE difference relevant, significant, clinically meaningful? | Bootstrapped over 2,000 resamples. GBM 0.014 [0.013, 0.035] and SVM 0.018 [0.012, 0.034] separate from logistic regression 0.098 [0.084, 0.114] and random forest 0.086 [0.071, 0.102]; the paired difference is 0.076 [0.054, 0.094], excluding zero. Clinically we answer more narrowly: it matters when the probability itself drives a threshold, not for ranking or triage. We also note that post-hoc recalibration would likely close most of the gap |
| 12 | State in abstract and conclusion that the scores are adapted | See item 2 above |

## Reviewer ugzV

| # | Comment | Response |
|---|---|---|
| 1 | Analyse input feature correlation; the model may compensate for a missing column | Added to Section 4.1. Five pairs exceed \|r\| = 0.7 (deficit count with severity r = 0.95; severity with the age×severity interaction r = 0.91; systolic BP with its dichotomised form r = 0.80), several redundant by construction, giving an effective dimensionality nearer eight or nine than seventeen. This supports both of the reviewer's points and our own ceiling argument: a model can compensate for a degraded column, and little interaction structure remains for a more expressive model to exploit |
| 2 | Analyse performance by region, country and time | Not possible. IST's public release lacks sufficiently granular site and date metadata. Stated as a question for a modern multi-site cohort rather than one this dataset can answer |

## Chairs

> *"its clinical applicability is somewhat limited by changes in the current standard of care"*

Agreed, and now stated more forcefully at the reviewers' urging. The limitation distinguishes absolute
risk estimates, which are severely affected, from the relative ordering of patients by risk, which is
more likely to hold under current care. We present the model as a benchmark for what this feature set
supports, not as a deployable instrument.

## Reviewer CV4p

The chairs judged the paper to fall within the workshop's broader scope, so we have not argued that
point. The substantive objection — that the score comparison cannot be taken with confidence because
the scores are not fully computed — is addressed in item 2 above, and we have adopted the reviewer's
framing rather than defended the original claim.

---

## Changes affecting the reported numbers

- Feature importance ranking (age now second rather than fourth), Figure 2 regenerated
- ECE now reported with bootstrap confidence intervals
- Figure 3 regenerated with correct model labelling
- Figure 1 removed: it duplicated the AUROC column of Table 1, and the space was needed
- AUROC bolding removed from Table 1

No model was retrained and no result was altered other than by correcting the importance computation;
the refit performed for the corrected analysis reproduces the published test AUROC to four decimal
places.

## Corrections found while preparing the camera-ready

Auditing the bibliography and the related-work claims surfaced three errors, all now fixed:

- **The PLAN score reference carried the wrong author list.** The DOI was correct but the entry named
  a different paper's authors; the PLAN score is by O'Donnell et al., and the issue number was also
  wrong (19, should be 20).
- **The Sandercock 2008 reference** had a wrong title, one fabricated co-author, one missing author
  and a misspelled given name.
- **ASTRAL's reported validation figure was mislabelled.** The paper stated AUROC 0.85 "in external
  validation"; 0.85 is the *internal* figure, with external validation ranging 0.77--0.94 across
  cohorts. The corrected text uses that spread to make a point about case-mix dependence.

Code is now public at <https://github.com/jaimel4/switch2026-outcome-prediction>, including the
grouped-importance implementation and a reproduction check that asserts the published test AUROC
before computing anything.
