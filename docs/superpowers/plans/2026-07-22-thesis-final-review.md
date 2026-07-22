# Thesis Final Review — Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to work task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This is a **thesis-editing** plan, not software: each task's "test" is *(a) the thesis still compiles, (b) the changed fact matches ground truth in code/results, (c) no other passage now contradicts it*.

**Goal:** Resolve every issue in the author's per-chapter notes and the external examiner report, so the thesis is factually consistent and ready for the advisor.

**Approach:** Verify facts against code/results **before** rewording (Phase 0). Then fix examiner-blocking factual/consistency errors (Phase 1), resolve framing/scope decisions (Phase 2), polish wording (Phase 3), and do layout/figures/assets last (Phase 4) because text edits reflow tables. Final full-compile verification (Phase 5).

**Files in scope:** `thesis/chapters/01`–`11-*.tex`, `thesis/appendices/*.tex`, `thesis/main.tex`; ground-truth sources in `experiments/ml_training/` and `experiments/results/`.

## Global Constraints (from CLAUDE.md — apply to every task)

- **Never** remove clinical disclaimers or "research only" labels.
- **Never** change a clinical threshold without an evidence citation.
- **Every** reported number must match code/results — no fabrication, ever.
- **Never** invent a bibliography entry; every `\cite` must resolve to a verifiable `references.bib` key.
- After any edit, the thesis must still compile (`latexmk -pdf main.tex`).
- Legitimate NIHSS references (decision engine, StrokeCase model) must be preserved — only the *IST-outcome-model* NIHSS claims were wrong (already fixed).

**Legend:** `[FIX]` = mechanical, I can do it · `[VERIFY]` = establish a fact first · `[DECISION]` = needs author's call · `[BLOCKED]` = needs external input · `[DONE]` = complete.

> **PROGRESS LOG (2026-07-22):** Completed — F0 (outcome model), F1 (FedAvg CI ×5), F2 (cross-dataset reframe ×6 + Ch6 direction fix), Phase 0 V1–V8 (all verified), **F3** (temp scaling: Ch5:380 + Ch11:486), **S7** (18-month + TRL removed), **W1** (Ch4 ischaemic sentence split + haemorrhage added), **W2** (Ch4 wake-up wording), **W3** (Ch4 "6-hour window"), **W4** (Ch6 multiple-comparisons clarity). **F6** (PLAN/iScore comparison scoped to reimplementations on this study's endpoint). **F5** assessed as already-satisfied (synthetic-only / not-clinical-validation framing is robust throughout Ch8 §8.6 and Ch11 §11.5). Thesis compiles at 332 pp throughout. **Author decisions applied:** **F4** (own results removed from Ch5 lit review, literature comparisons kept, pointer to Ch6), **S1** (Ch7 "Failed Approach N" subsections + "Resolution:" tags reframed to conventional prose; "Practical Lessons" → "Methodological Implications"), **S2** (Ch7 haemorrhagic-pipeline comparison compressed from 4 bullets to one paragraph), **S8** (Ch11 PhD-extension trimmed from grant-proposal detail to one future-work paragraph). Author kept Ch8 "Why Not End-to-End DL" (S3) and did not flag S4. **S6/L7 (offline PWA simulation): author chose to run a real simulation — delegated to a background webapp-developer agent; Ch11 write-up pending its measured results.** **Not yet committed to git.** Remaining no-decision fixes: F7 (minor), S5 (Ch3 NCCT note), S9 (Ch8 paragraphing), S10 (Table 8.3 legend). Blocked: L4 (needs Stellenbosch repo URL). Layout pass (L1–L3) deferred to last.

---

## Phase 0 — Verification (establish ground truth before any wording change)

> **RESULTS (completed 2026-07-22):**
> - **V1** `[RESOLVED]` Temperature scaling **was** done for DenseNet-121 (ECE 0.031→0.012 on RSNA, [06:535]); **not** for ResNet-50 (Kaggle run, [06:359]); **not** on CQ500. → [05:380] ("uncalibrated/future work") and [11:486] (lists it as future work) are **stale/wrong**; [11:329] is fine. Feeds **F3**.
> - **V2** `[RESOLVED]` Selective prediction **was** evaluated ([06:524]). Mondrian *conformal* specifically: infrastructure only, not evaluated → [01:71] correct; [11:405] says "implemented" (accurate). Minor clarify only. Feeds **F7**.
> - **V3** `[RESOLVED]` Secure agg + Top-k compression: no results → **not evaluated**, [01:73] claim **correct**. No fix.
> - **V4** `[RESOLVED]` No stale "DP not completed" text remains; [01:73] correctly states DP was evaluated. **No fix.**
> - **V5** `[RESOLVED]` No DenseNet-121 study-level RSNA number exists; the 0.9779 patient-level figure is **ResNet-50**. Feeds **F2** (reframe-vs-recompute decision).
> - **V6** `[RESOLVED]` ISLES done at **both** levels: slice 0.776, patient 0.811 (mean-pooling); confirmed in `ischemic_results.json`. **No fix**; Ch5 "single slices" phrasing for ICH is accurate.
> - **V7** `[RESOLVED]` SA stats: 78.9% penetration + 124M connections **confirmed** vs DataReportal 2025; 97.5% broadband plausible/consistent (not independently confirmed). **No contradiction.** Wording items W1–W3 remain.
> - **V8** `[RESOLVED]` Table (rendered 6.7 = `tab:5.12`) Kuo "N/A" is a **justified not-applicable** (different dataset; DeLong can't cross datasets), already footnoted; value 0.958 present. Keep row; real issue is layout overflow → **L1**.


### V1 `[VERIFY]` Temperature scaling — was it actually done? (contradiction)
- **Conflict:** [05-related-work.tex:380](../../thesis/chapters/05-related-work.tex#L380) says temperature scaling is "future work… the current evaluation reports uncalibrated model outputs." But [11-conclusion.tex:329] says "Model calibration was quantified using Expected Calibration Error **before and after temperature scaling**." Both cannot be true.
- **Ground truth:** grep `experiments/` for `TemperatureScal`, `temperature`, `calibrat`, and inspect ECE fields in `experiments/results/` (the outcome JSONs carry `ece`; check ICH/DenseNet results too).
- **Output:** one sentence — was temperature scaling applied to the DenseNet-121 ICH model, yes/no, with the file that proves it. Feeds **F3**.

### V2 `[VERIFY]` Conformal prediction — evaluated in the thesis or not?
- **Claim:** [01-introduction.tex:71](../../thesis/chapters/01-introduction.tex#L71) "Mondrian conformal prediction infrastructure is implemented but not experimentally evaluated in this thesis." Author flagged "check this."
- **Ground truth:** check §6.14 UQ section and tables `tab:uq-auroc`, `tab:uq-correct-incorrect` in ch06 for any conformal-coverage results; grep code for `conformal`/`mondrian` result outputs.
- **Output:** is the Ch1 claim correct? Feeds **F7**.

### V3 `[VERIFY]` Secure aggregation + Top-k gradient compression — evaluated?
- **Claim:** [01-introduction.tex:73](../../thesis/chapters/01-introduction.tex#L73) "implemented and unit-tested but not experimentally evaluated." Author flagged "check this."
- **Ground truth:** grep `experiments/results/` for any secure-agg / gradient-compression metrics.
- **Output:** confirm the claim (expected: correct). Feeds **F7**.

### V4 `[VERIFY]` Locate any stale "DP experiments not completed" text
- **Context:** Author note "Not true update." [01-introduction.tex:73] already correctly states DP *was* evaluated at σ∈{0.5,1.0,2.0}. So the stale "not completed" sentence the author saw is elsewhere.
- **Ground truth:** `grep -rn "not.*complet\|not.*finish\|before submission\|not.*conduct" thesis/chapters thesis/appendices` and inspect each hit re: DP.
- **Output:** list of stale locations (or "none remain"). Feeds **F7**.

### V5 `[VERIFY]` Cross-dataset — does a DenseNet-121 *study-level* RSNA AUROC exist?
- **Problem (examiner R6):** headline "RSNA 0.975 → CQ500 0.832, drop 0.143" compares RSNA **slice-level** (0.975) vs CQ500 **study-level** max-pooled (0.832) — different units. Study-level exists for CQ500 and for **ResNet-50** RSNA ([06:131](../../thesis/chapters/06-haemorrhagic-detection.tex#L131), tab:5.8 = 0.9779) but not obviously for **DenseNet-121** RSNA.
- **Ground truth:** search `experiments/results/` for DenseNet-121 patient/study-level RSNA AUROC. Max-pooling aggregation is already implemented (used for ResNet-50 + CQ500), so recomputation is feasible if per-slice predictions are stored.
- **Output:** either (a) the DenseNet-121 study-level RSNA number, or (b) "must recompute" / "cannot recompute." Determines **F2** approach.

### V6 `[VERIFY]` ISLES — slice-level or patient-level (or both)?
- **Context:** Author notes on Ch5 & Ch7 ("did we do slice level?"). Ch1:69 says ISLES trained "at both slice and patient level."
- **Ground truth:** confirm from ch07 results tables + `experiments/results/` what ISLES evaluation units exist.
- **Output:** the true evaluation unit(s), to fix any imprecise statements in Ch5/Ch7. Feeds **F4/S-Ch7**.

### V7 `[VERIFY]` South Africa internet-penetration statistics (Ch4)
- **Claim:** [04-stroke-sa-context.tex] "78.9% internet penetration and 124 million active mobile connections in early 2025, with 97.5%…". Author: "check for contradictory information."
- **Ground truth:** verify against the cited source (DataReportal / ICASA); check the 124M-connections vs ~60M-population plausibility and internal consistency of the three figures.
- **Output:** confirmed/corrected figures + citation. Feeds **W-Ch4**.

### V8 `[VERIFY]` Ch6 comparison table with empty cells (Kuo et al. row)
- **Claim:** author note on Table 6.7 — "Kuo et al." row and some sections have no numbers; "if there's nothing there we shouldn't include it."
- **Ground truth:** locate the rendered "Table 6.7" (published-ICH-comparison table) in ch06; confirm which cells are genuinely unavailable.
- **Output:** decision input for whether to drop the row or mark "not reported." Feeds **F-Ch6 / L-tables**.

---

## Phase 1 — Examiner-blocking factual & consistency fixes

### F0 `[DONE]` IST outcome-model reconciliation
Chapter 8 + Appendix C now agree: 17 features, 70/15/15 split, death-or-dependence at 6 months, four classifiers, NIHSS removed. Committed ground truth verified against `train_outcome.py` + `experiments/results/outcome/*.json`.

### F1 `[DONE]` FedAvg confidence-interval error (5 locations — fixed 2026-07-22)
All five sites now read "practically equivalent to the centralised baseline (0.975), +0.3 pp within single-run variance" instead of the false "within the CI [0.974, 0.976]." Grep clean; thesis recompiles (332 pp). Closes examiner R3. *(Original task below for reference.)*

### F1-orig `[REF]` FedAvg confidence-interval error (4 locations)
- **Problem (examiner R3):** FedAvg 0.9776 is claimed "within the centralised CI [0.974, 0.976]", but 0.9776 > 0.976. Also α=0.1 → 0.9739 is stated "within" but 0.9739 < 0.974.
- **Locations:** [06:710](../../thesis/chapters/06-haemorrhagic-detection.tex#L710), [06:758](../../thesis/chapters/06-haemorrhagic-detection.tex#L758), [06:763](../../thesis/chapters/06-haemorrhagic-detection.tex#L763), [11:420](../../thesis/chapters/11-conclusion.tex#L420). ([01:77] is vague — "within the centralised CI" with no numbers — leave or soften.)
- **Fix (matches the wording already used in the DeCaF/AfricAI papers):** replace "within the centralised CI [0.974, 0.976]" with "practically equivalent to the centralised baseline (0.975)"; where 0.9776 is called out, say it "marginally exceeds the centralised point estimate (+0.3 pp), attributable to single-run variance." For α=0.1 (0.9739), say "marginally below the centralised point estimate." Keep the existing honest caveat (single-run, no FL CIs, no formal equivalence test) that is already present at [06:710].
- **Verify:** `grep -rn "within the centralised.*\[0.974" thesis/chapters` returns nothing; compile.

### F2 `[DONE]` Cross-dataset aggregation unit mismatch (reframed 2026-07-22)
Author chose reframe (V5 confirmed no DenseNet study-level RSNA number exists; no stored per-slice predictions, so recompute would need a full GPU inference run). Ch6 already had a caveat at §6.5.6 but with the **direction backwards** ("upper bound") — corrected to explain that max-pooling favourably inflates the CQ500 target score, so 0.143 **understates** the true same-granularity shift (lower bound). Propagated a consistent, correct caveat + `sec:6.5.6` cross-ref to the uncaveated pure-shift claims at [11:17], [11:114], [11:310], the Ch6 summary [06:763], and the Ch1 contribution [01:77]. Grep clean; compiles (332 pp). Closes examiner R6. *(Original task below for reference.)*

### F2-orig `[REF]` Cross-dataset aggregation unit mismatch
- **Problem (examiner R6):** the 0.143 drop mixes slice-level RSNA and study-level CQ500.
- **Depends on V5.** If DenseNet-121 study-level RSNA exists (or is recomputed): re-base the drop on same-unit study-level numbers and report both. If not recomputable: explicitly state the units differ, that the 0.143 gap conflates aggregation change with domain shift, and quote the same-unit comparison that *is* available (ResNet-50 slice 0.900 → study 0.9779) as context.
- **Locations:** [06:763], [11:114], [11:329], and the headline in [05:333] (see F4). Any figure/caption quoting the 0.143 drop.
- **Verify:** every statement of the drop names the aggregation unit; no same-number-different-unit comparison remains.

### F3 `[FIX]` Temperature-scaling contradiction (depends V1)
- Align [05:380] and [11:329] to whichever V1 establishes as true. If not applied to the ICH model: make Ch11 stop claiming ECE "after temperature scaling" for that model. If applied: update Ch5 to report it rather than call it future work.
- **Verify:** the two passages state the same thing; grep for other "temperature scal" mentions (e.g. [05:392]) and align.

### F4 `[FIX]` Remove own results from the literature-review chapter
- **Problem:** [05:333](../../thesis/chapters/05-related-work.tex#L333) reports this thesis's own DenseNet-121 / CQ500 results inside the Related Work chapter. Author flagged; results belong in Ch6.
- **Fix:** cut the results sentences; keep at most a one-line forward pointer ("Chapter 6 reports the empirical comparison"). Do not duplicate numbers here.
- **Verify:** Ch5 contains no own-experiment AUROC values; Ch6 still holds them.

### F5 `[FIX]` Synthetic-case framing (examiner R1, R2)
- **Problem:** 208 synthetic cases were authored by the same researcher who wrote the logic; triage sensitivity/specificity/accuracy must not read as real-world diagnostic performance, and the absence of independent clinical validation must be prominent.
- **Fix:** at each place triage metrics appear (ch08 evaluation, ch11), add/keep an explicit "on the synthetic case set; not clinical performance" qualifier; ensure the clinical-validation limitation is stated where the numbers are first presented, not only in Ch11. Ch11:278 already frames this well — mirror that language upstream.
- **Verify:** no triage metric is stated without a synthetic-set qualifier nearby.

### F6 `[FIX]` PLAN/iScore comparison scope (examiner R5)
- **Fix:** in ch08 outcome section, limit the claim to "outperformed the PLAN and iScore *implementations used in this study*," and state that these scores were derived for different endpoints/horizons and that variable availability in IST constrains a like-for-like comparison.
- **Verify:** no unqualified "outperforms PLAN/iScore" remains.

### F7 `[FIX]` Separate validated contributions from prototypes (examiner R8) + stale-claim cleanup
- Using V2/V3/V4 outputs: ensure conformal prediction, secure aggregation, and Top-k compression are described consistently as *implemented but not experimentally evaluated* everywhere, and fix any remaining stale "not completed" DP text. Consider a one-paragraph statement in Ch1 or Ch11 distinguishing validated empirical contributions from supporting prototype infrastructure.
- **Verify:** grep the three feature names across all chapters — every mention agrees on evaluation status.

---

## Phase 2 — Framing / scope / structure (most need author decision)

### S1 `[DECISION]` Ch7 "failed approaches" / "Practical Lessons for Small Datasets" framing
- Author unsure this belongs as-is. Options: (a) keep as a candid methods subsection, (b) move into Discussion, (c) reframe as "Design decisions and negative results." Recommend (c). Needs author's call before rewrite.

### S2 `[DECISION]` Ch7 "Comparison with Haemorrhagic Pipeline" — necessary?
- Author asked whether it's needed. Recommend keep only if it earns space (contrasts CT-vs-MRI difficulty); otherwise compress to a paragraph. Author decides.

### S3 `[DECISION]` Ch8 §8.13.5 "Why Not End-to-End Deep Learning?" — necessary?
- Author unsure. It answers a likely examiner question and is well-argued ([08:989]). Recommend keep but tighten. Author decides.

### S4 `[DECISION]` Ch2 placement of focal-loss + AdamW paragraphs
- Author: "not sure this should be in this section." These read as empirical lessons, not background. Options: keep as background exemplars, or move to Ch6/Ch7 methods. Author decides.

### S5 `[DECISION]` Ch3 "why aren't we doing NCCT on ischaemia?"
- Author question. Add a 2–3 sentence justification (NCCT is insensitive to hyperacute ischaemia; DWI is the modality) — or confirm it's already covered in Ch7. Low effort once confirmed.

### S6 `[DECISION]` Ch11 PWA "pending deliverable" phrasing ([11:194])
- Author: don't say "results not yet available"; either do it or scope it out. Two paths: (a) I run an **offline simulation** (service-worker + IndexedDB + client-JS triage under simulated offline) and report real results; (b) reframe as an explicit out-of-scope limitation. Author picks. (See L7 for the simulation task.)

### S7 `[FIX]` Ch11 remove "18-month thesis period" ([11:263]) and TRL 3–4/6–7 language ([11:265])
- Author asked to remove both. Straightforward deletions/rewrites once approved (grouped here as author already requested).

### S8 `[DECISION]` Ch11 PhD-extension section appropriateness ([11:448], [11:481]–[11:492])
- Author unsure it belongs in an MSc thesis. Options: keep as "Future Work" (common and acceptable), trim to a paragraph, or cut. Author decides.

### S9 `[FIX]` Ch8 structure: §8.1.1 paragraphing; §8.2.7/§8.2.8 subsection ordering
- Break the dense §8.1.1 Design Overview into paragraphs; check whether §8.2.7/§8.2.8 headings are mis-ordered or missing their promised subsections. Verify the compiled ToC.

### S10 `[FIX]` Ch8 Table 8.3 "not indicated" meaning
- Author confused whether "not indicated" = "no answer" or "do not transfer." Add a caption/legend note defining it (it means the engine recommends *against* transfer, not missing data — confirm against transfer-engine code first).

### S11 `[FIX]` Ch11 cross-ref "Chapter 8 (Section 9.7)" mismatch ([11:194])
- `\ref{ch:decision-engines}` renders "Chapter 8" but `\ref{sec:9.7}` points into Ch9 — verify the label resolves to the intended section; fix the ref.

---

## Phase 3 — Wording polish

### W1 `[FIX]` Ch4 over-long ischaemic-stroke sentence, add haemorrhage
- [07:6]-style sentence also appears in Ch4. Split it; note haemorrhagic stroke alongside ischaemic so the definition isn't one-sided.

### W2 `[FIX]` Ch4 wake-up / unknown-onset wording
- Rephrase "What about patients who wake up with symptoms or arrive with unknown onset time?" into declarative academic prose.

### W3 `[FIX]` Ch4 "The 6-hour window was not the end of the story"
- Replace colloquialism with formal phrasing (e.g., "Trial evidence subsequently extended the treatment window beyond 6 hours").

### W4 `[FIX]` Ch6 multiple-comparisons / Bonferroni sentence clarity ([06:67])
- Author: "what are we actually saying." Rewrite to state plainly: comparisons are exploratory, not multiplicity-corrected, so no single comparison is a confirmatory test — and that CIs overlap.

### W5 `[FIX]` Ch10 general "messy writing" pass
- Tighten prose flagged by author across Ch10 (esp. around the PWA/Lighthouse paragraph and model-field descriptions).

### W6 `[FIX]` de-AI language pass on all Phase 1–3 changes
- Run the `de-ai-editor` agent over every paragraph touched to keep tone consistent with the rest of the thesis.

---

## Phase 4 — Layout, figures, assets (LAST — text edits reflow tables)

### L1 `[FIX]` Table overflow: rendered Tables 5.2, 6.7, 8.3, 10.1
- Locate each by rendered number (label ≠ number here; e.g. Ch5 uses `tab:2.2`/`tab:5.5.16.scores`). Fix with `\resizebox`, `p{}` column widths, `\small`, or landscape as needed.
- **Verify:** each table sits within text block in the compiled PDF.

### L2 `[FIX]` Full-document overflow sweep
- Compile with `\overfullrule=5pt` (or scan the log for `Overfull \hbox`) and fix each flagged box.

### L3 `[FIX]` Figure quality: Fig 10.1 + Ch9 diagrams
- Regenerate/replace Fig 10.1 (author called it "poor"); consider redrawing Ch9 architecture/UI diagrams for consistency (visualizer agent).

### L4 `[BLOCKED]` Source-code location → Stellenbosch
- [01:106] points to `github.com/jaimel4/Masters`. Author wants a Stellenbosch location. **Needs the target URL** (university GitLab / institutional archive) from the author before editing.

### L5 `[DECISION]` Lighthouse PWA audit (Ch10)
- [10:*] says no Lighthouse audit was performed. Option: I run Lighthouse against the app and report Performance/Accessibility/Best-Practices/PWA scores, then update the text from "not benchmarked" to real numbers. Author decides whether to run.

### L6 `[DECISION]` Load real demo data for a live prediction (Ch9)
- Author wants a real demo (trained/test data) runnable in the system. Scope/decision: feasible with existing checkpoints; confirm the author wants screenshots/results folded into Ch9.

### L7 `[DECISION]` Offline simulation test (ties to S6)
- Implement a simulated-offline test (service worker + IndexedDB + client-JS triage under forced offline) so Ch11's "pending" becomes a reported result. Author decides (this converts a limitation into a contribution).

---

## Phase 6 — Overall independent review (author-requested)

Beyond the fix-list, the author requested a holistic independent review of the whole thesis. Launched 2026-07-22 as four parallel `reviewer` agents (Ch1–3, Ch4–6, Ch7–9, Ch10–11+appendices), each reporting prioritised findings on argumentation, consistency, warranted conclusions, and examiner-flag risks. Synthesis + triage of their findings into new tasks pending their completion. Also add S5 (done), S10 (done) here.

## Phase 5 — Final verification

### Z1 `[FIX]` Resolve `rsfs10` font + clean compile
- Install the missing math-script font (`tlmgr install rsfs` / `mathrsfs`) or replace the `\mathscr` usage; then `latexmk -pdf main.tex` with zero errors.

### Z2 `[VERIFY]` Reference audit
- Run `reference-auditor` — every `\cite` resolves, no fabricated entries, DOIs valid.

### Z3 `[VERIFY]` Consistency + read-through
- Cross-chapter consistency sweep (numbers, terminology, cross-refs); confirm no Phase 1 fix was contradicted by an untouched passage.

---

## Self-review (spec coverage)

Author-note coverage: Ch1 (V2,V3,V4,L4,F7) · Ch2 (S4) · Ch3 (S5) · Ch4 (V7,W1,W2,W3) · Ch5 (V1→F3, F4, L1) · Ch6 (W4, V8, L1, F1, F2) · Ch7 (V6, S1, S2) · Ch8 (S3, S9, S10, L1) · Ch9 (L3, L6) · Ch10 (W5, L1, L5) · Ch11 (S6, S7, S8, S11, L7). Examiner report: R1/R2→F5 · R3→F1 · R4→F0(done) · R5→F6 · R6→F2 · R7→S6/L7 · R8→F7. No item left unmapped.
