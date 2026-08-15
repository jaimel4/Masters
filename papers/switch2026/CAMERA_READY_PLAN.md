# SWITCH+ 2026 — camera-ready response plan

**Decision:** Accept. Chairs: *"We encourage the authors to address the reviewers' suggestions in the
camera-ready version."*

Ratings: ugzV **7**, WyeK **7** (confidence 5), CV4p **3**. The chairs explicitly overruled CV4p's
scope objection — *"we consider it to fall within the broader scope of the workshop"* — so that one
needs no defence, only the parts of it that are substantive.

**Camera-ready instructions have not arrived yet.** Chase them (the SWITCH+ email draft does this).

---

## A. New analysis needed (data is available)

| # | Reviewer | Item | Plan |
|---|---|---|---|
| A1 | ugzV | Input-feature correlation — overlapping information (e.g. age and prior stroke) means the model may compensate for a missing column | Compute the feature correlation matrix and variance-inflation factors; add a short paragraph and, if space allows, a compact figure. Directly supports the paper's own "model is not the limiting factor" conclusion |
| A2 | WyeK 6 | Which model was applied to the test set, was it retrained, and what were the final hyperparameters? | `best_params` is stored for all four models. Add a table, and state plainly that the final model was refitted on the full training set using the CV-selected parameters |
| A3 | WyeK 6 | Sensitivity to hyperparameter choice | Report the spread of CV AUROC across the grid — shows the result does not hinge on exact values |
| A4 | WyeK 8 | One-hot stroke-type features appear separately in the importance ranking; should be grouped | Regroup permutation importance so all stroke-type dummies sum to a single variable. Genuinely changes the ranking, so the figure needs regenerating |
| A5 | WyeK 11 | Is GBM's ~7× better ECE meaningful, statistically or clinically? Would LR still be preferred? | `y_prob` is saved, so bootstrap a CI on ECE for each model and answer directly. Likely conclusion: both are well calibrated in absolute terms and the difference does not change model choice |
| A6 | WyeK 7 | What do the bold values in Table 1 mean? Bolding only the top value is inappropriate when differences are not significant | The DeLong results already show the models are statistically indistinguishable. Either drop the bolding or bold all values not significantly different from the best, and say so in the caption |

## B. Text-only changes

| # | Reviewer | Item | Plan |
|---|---|---|---|
| B1 | WyeK 1 | "potentially limiting the applicability" understates it | Change to "severely limiting". Reviewer asked directly; agreeing costs nothing and is honest |
| B2 | WyeK 12, CV4p 1 | State clearly in **both abstract and conclusion** that PLAN and iScore are *adapted*, not the original scores | This is CV4p's main substantive objection too. Fixing it in the abstract addresses both reviewers at once — the single highest-value edit in this list |
| B3 | WyeK 4 | The purpose of the model is never concretely stated | Add one explicit sentence on intended use |
| B4 | WyeK 4 | Models show association, not causation; "what if" questions are not answerable | Add a sentence to the discussion. Cheap and strengthens credibility |
| B5 | WyeK 2 | Explain the stroke-type classification | Add a short explanation of the Bamford/OCSP categories |
| B6 | WyeK 10 | Fig. 3 says XGBoost; text says GBM | **Naming is wrong throughout the codebase, not just the figure** — the model is sklearn's `GradientBoostingClassifier`, not XGBoost. Files are named `xgboost_*`. Fix the figure label and use one name consistently |
| B7 | WyeK 3 | Thin related work; no modern comparison | Add recent stroke outcome-prediction studies and a review, and situate the AUROCs against what modern studies report |
| B8 | Chairs, WyeK | Standard of care has changed since IST | Strengthen this in the discussion rather than defending it — it is the honest position and both accepting reviewers raised it |
| B9 | ugzV 2 | Analyse performance by region/country/time | IST is a single trial with limited metadata; state as future work rather than attempting it (see D2) |

## C. Answer without new experiments

| # | Reviewer | Item | Plan |
|---|---|---|---|
| C1 | WyeK 9, CV4p 1-2 | How much would PLAN/iScore improve if all their variables were available? | Cannot be computed — IST does not contain baseline NIHSS. Say so explicitly, and frame the comparison as being against *approximations* rather than the published scores. Also state the direction of the bias: the approximation can only *understate* the scores, so the reported margin over them is an upper bound |

## D. Cannot be done — say so plainly

| # | Item | Why |
|---|---|---|
| D1 | External validation on a recent cohort (WyeK) | No modern cohort available. Acknowledge as the primary limitation and the obvious next step |
| D2 | Region / country / time-stratified performance (ugzV) | IST metadata does not support meaningful stratification |

---

## Order of work

1. **B2 first** — it answers both the strongest critic and the confidence-5 reviewer.
2. Then the analyses A1–A6, since they change figures and tables.
3. Then remaining text (B1, B3–B8) and the honest limitations (C1, D1, D2).
4. Rebuild, check the page limit, and write a response letter listing each point and what changed.

## Note on the naming bug

WyeK's Fig. 3 observation exposes something real: the third model is described as "XGBoost" in the
code and result filenames but is `sklearn.ensemble.GradientBoostingClassifier`. The thesis docstring
was already corrected (commit `7c55bdc`). The paper and figures need the same treatment, and the
result files are misleadingly named. Worth fixing at the source rather than only relabelling the figure.
