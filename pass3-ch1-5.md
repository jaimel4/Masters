# Pass 3: Chapters 1–5 Review

## Chapter 1: Introduction (pp. 1–7)

### Purpose
To establish the problem (South African stroke patients lacking time-critical reperfusion therapy due to systemic failures), define five research questions, enumerate nine contributions, and delimit scope.

### Does it deliver?
**Yes.** The chapter does what an introduction must: it makes a specific, falsifiable claim ("South African stroke patients die or live with avoidable disability because the health system cannot deliver time-critical reperfusion therapy, not because those therapies are unknown"), derives research questions from that claim, and maps contributions to later chapters. The scope section (1.5) is unusually honest, explicitly flagging two areas as incomplete (DP noise experiments and absence of real user testing). The reproducibility section (1.7) is a mature inclusion that most MSc theses omit. The chapter reads quickly and does not overreach.

### Strengths
1. **Problem statement is sharp and falsifiable.** "Not because those therapies are unknown" eliminates the alternative explanation immediately. This is examiner-proof framing: you cannot accuse it of being vague or aspirational.
2. **Scope honesty.** Section 1.5 explicitly states what is incomplete rather than pretending full coverage. This pre-empts examiner attack on the two weakest experimental areas (DP noise and user evaluation).
3. **Contribution taxonomy.** Labelling each contribution as [Artefact], [Empirical study], or [Methodology] clarifies what kind of evidence the examiner should expect for each claim. Not all theses do this.

### Weaknesses

| # | Page | Quote/Paraphrase | Why it matters | Required fix |
|---|------|-----------------|----------------|--------------|
| 1 | p. 3 | RQ5: "How accurately can deep learning models detect intracranial haemorrhage on non-contrast CT, how effectively can domain adaptation methods reduce cross-scanner performance degradation, and how should prediction uncertainty be quantified and communicated to clinicians?" | This is three questions joined with commas. An examiner can challenge whether one RQ is actually three, each requiring its own methodology and evaluation. Compound RQs signal scope creep or that the student could not decide what the real question was. | Split into RQ5a (ICH detection accuracy), RQ5b (DA effectiveness), RQ5c (UQ communication). Alternatively, reframe as a single question about the end-to-end imaging pipeline with sub-questions. The current form invites the "is this actually answerable in one study?" challenge. |
| 2 | p. 4–5 | Nine contributions listed (C1–C9) | Nine is a large number for an MSc. Some items (e.g., the regulatory documentation, the model card) feel like artefacts that arise naturally from doing the work rather than contributions to knowledge. An examiner may ask "which three are the real contributions?" The list risks diluting the genuinely novel items (the integrated system, the DA comparison, the FL feasibility study). | Consider grouping into primary contributions (3–4 that advance knowledge) and secondary contributions (supporting artefacts). Alternatively, keep the list but add one sentence after the enumeration that ranks them: "Of these, C2, C4, and C7 represent the primary novel contributions; the remainder are supporting engineering artefacts." |
| 3 | p. 5 | Section 1.6 "Thesis Organisation" maps chapters to a narrative | The mapping is mechanical ("Chapter 6 presents...Chapter 7 presents..."). It does not explain WHY this ordering was chosen or how the chapters build on each other. For a multi-component system thesis, the reader needs to understand the dependency graph: why imaging comes before decision engines, why the platform chapter comes after both. | Add 2–3 sentences explaining the structural logic. Something like: "The ordering follows the clinical pathway: imaging assessment (Ch. 6–7) precedes treatment decisions (Ch. 8), which require the platform infrastructure (Ch. 9–10) for delivery." This costs two lines and pre-empts the "why this order?" viva question. |

### Padding and proportion
Minimal padding. At 7 pages for an 11-chapter thesis introduction, the ratio is appropriate. The reproducibility section (1.7) could be seen as slightly defensive but is well-placed for a computational thesis.

### Viva questions
1. "You list nine contributions. If you had to defend only three as genuine advances in knowledge, which three would you pick and why?"
2. "RQ5 contains three distinct questions. Could you have answered any one of them without the other two? If so, why are they one research question?"
3. "Your problem statement says the issue is systemic, not clinical ignorance. What evidence would falsify that framing — what would have to be true for the problem to actually be clinical ignorance?"
4. "Section 1.5 acknowledges incomplete DP noise experiments. How does this affect your ability to answer the privacy component of RQ4?"
5. "If the 2026 AHA/ASA guidelines had not been published during your study, how would your problem statement have been different?"

---

## Chapter 2: Foundations of Deep Learning (pp. 8–16)

### Purpose
To provide the technical foundations (CNNs, architectures, training methodology, evaluation metrics, uncertainty quantification, interpretability) necessary to understand the experimental chapters.

### Does it deliver?
**Yes.** The chapter covers exactly what a reader needs before encountering Chapter 6: convolution operations, the three architectures used (ResNet-50, DenseNet-121, EfficientNet-B3), transfer learning, evaluation metrics (AUROC, sensitivity, specificity, calibration), uncertainty quantification (MC Dropout, deep ensembles, temperature scaling, conformal prediction), and Grad-CAM. It stays at the right level for a CS thesis — not elementary (no "a neural network has layers" padding), not a textbook reproduction (no proofs of backpropagation). It assumes the reader has undergraduate ML knowledge and builds from there.

### Strengths
1. **Architecture descriptions are deployment-relevant.** Each architecture (ResNet, DenseNet, EfficientNet) is described not just structurally but in terms of properties that matter for the experiments: parameter count, memory footprint, dense connectivity for preserving spatial detail. This directly sets up the Chapter 6 comparison.
2. **UQ section (2.5) is substantive.** It covers the epistemic/aleatoric decomposition, MC Dropout, deep ensembles, temperature scaling, AND conformal prediction. This is deeper than most MSc foundations chapters and necessary because the thesis later claims clinically robust uncertainty communication.
3. **Evaluation metrics section distinguishes discrimination from calibration.** This is a subtle but important distinction that many theses conflate. By separating AUROC (discrimination) from ECE (calibration) in the foundations, the author can later report both without needing to justify why one metric is insufficient.

### Weaknesses

| # | Page | Quote/Paraphrase | Why it matters | Required fix |
|---|------|-----------------|----------------|--------------|
| 1 | p. 8–9 | Basic CNN operations (convolution, pooling, activation) covered in ~1.5 pages | For an examiner who is a CS academic, this material is undergraduate-level. It does not add anything that a reader capable of understanding the rest of the thesis would not already know. Every page spent on basics is a page not spent on depth in areas the thesis actually contributes to. | Either cut to a single paragraph with a textbook citation ("For a complete treatment of CNN fundamentals, see Goodfellow et al. 2016, Ch. 9") or explicitly state "this section is included for clinical readers who may not have CS training" to justify its presence. The latter is honest and pre-empts the "why is this here?" challenge. |
| 2 | p. 14–15 | Grad-CAM explanation | The section explains what Grad-CAM does but does not discuss its limitations for the specific task (multi-label ICH classification where multiple subtypes may co-occur). Grad-CAM produces class-specific heatmaps, but when applied to a 6-output sigmoid head, the relationship between the composite "any ICH" attribution and subtype-specific attributions is non-trivial. | Add 2–3 sentences noting that Grad-CAM attributions for multi-label outputs require care in interpretation, and that the thesis uses the "any ICH" composite activation. This prevents an examiner from asking "which output did you compute Grad-CAM with respect to?" and receiving a confused answer. |
| 3 | p. 12–13 | Evaluation metrics section covers AUROC, sensitivity, specificity, Youden's J, bootstrap CIs, DeLong test, McNemar's test | The section is thorough but does not mention the threshold-dependence problem explicitly: AUROC is threshold-free, but clinical deployment requires a specific operating point. The gap between "model achieves 0.975 AUROC" and "model is useful in a clinic" depends entirely on which threshold is chosen and what the false positive rate is at that threshold. This is central to the Chapter 8 decision engine. | Add a paragraph bridging from AUROC to threshold selection, noting that Chapter 8's decision engine must select an operating point and that the choice involves a cost-benefit analysis (false positive: unnecessary specialist referral; false negative: missed haemorrhage). |

### Padding and proportion
At 9 pages, the chapter is lean. The CNN fundamentals section (1.5 pages) is the only candidate for cutting, but given that clinical committee members may read the thesis, its inclusion is defensible. Proportion is appropriate.

### Viva questions
1. "Why did you not include Vision Transformers in your architecture comparison, given that ViT and its medical variants (e.g., Swin-UNETR) were state-of-the-art by 2023?"
2. "You describe MC Dropout as approximate Bayesian inference. What assumptions does this approximation make, and under what conditions would it produce misleading uncertainty estimates?"
3. "If you had to choose between a model with AUROC 0.98 and ECE 0.15 versus a model with AUROC 0.95 and ECE 0.02, which would you deploy in your decision support system and why?"
4. "DenseNet-121 has 7.98M parameters and EfficientNet-B3 has 12M. You claim DenseNet is preferred for resource-constrained deployment. At what resource constraint does this difference actually matter?"

---

## Chapter 3: Brain Imaging and Preprocessing (pp. 17–23)

### Purpose
To explain CT and MRI physics, Hounsfield units, the windowing technique, and the specific multi-window preprocessing pipeline used in Chapter 6, providing domain knowledge necessary for a CS reader to understand why the imaging choices matter.

### Does it deliver?
**Yes.** The chapter covers CT physics without condescending (no "CT machines rotate around the patient" padding), provides the specific windowing formula, explains the clinical rationale for each window (brain for parenchymal ICH, subdural for extra-axial collections, bone for skull-base detail), and culminates in the explicit RGB channel assignment (Red=brain W80/L40, Green=subdural W200/L80, Blue=bone W2800/L600) that Chapter 6 uses. Table 3.1 (HU ranges for stroke-relevant tissues) is an efficient reference. The MRI coverage is appropriately brief given the thesis focuses on NCCT.

### Strengths
1. **The windowing formula is given explicitly with worked values.** This is reproducibility in action: another researcher can replicate the preprocessing without reading the code. The formula and the three specific (centre, width) pairs are all stated.
2. **Clinical justification for each window.** It is not just "we used three windows" but "brain window for grey-white differentiation relevant to parenchymal ICH, subdural window for extra-axial collections, bone window for skull-base pathology." This prevents the examiner challenge "why these three and not others?"
3. **Section 3.4.3 explicitly addresses why NCCT dominates for SA deployment.** The thesis does not pretend MRI is available at district hospitals. This is context-aware scope limitation.

### Weaknesses

| # | Page | Quote/Paraphrase | Why it matters | Required fix |
|---|------|-----------------|----------------|--------------|
| 1 | p. 17–18 | CT physics section (~1.5 pages on X-ray generation, attenuation, reconstruction) | For a CS thesis, this is medical physics that the student did not contribute to and that is available in any radiology textbook. An external examiner in CS might ask "is this padding?" A clinical examiner already knows it. Neither audience benefits proportionally from 1.5 pages on CT physics fundamentals. | Either compress to one paragraph with citations to a standard reference (e.g., Bushberg et al. 2012) or explicitly justify: "This section provides context for readers without radiology training; readers familiar with CT physics may proceed to Section 3.3." |
| 2 | p. 22 | MRI section covers sequences (T1, T2, FLAIR, DWI, SWI) in approximately 1 page | MRI is not used in any experiment in this thesis. The only connection is ISLES 2022 (Chapter 7), which uses DWI/ADC, but the preprocessing for ISLES is NIfTI-based and described separately in Chapter 7. The MRI section serves no structural purpose for the experimental chapters. | Either cut entirely with a one-sentence note ("MRI sequences relevant to ISLES 2022 are described in Section 7.1") or reduce to 2–3 sentences acknowledging MRI exists but is not the focus. The current page is dead weight for an examiner evaluating proportion. |
| 3 | p. 21 | Multi-window RGB assignment described but no ablation preview | The chapter states the RGB assignment but does not mention that the choice is empirically validated via ablation in Chapter 6. A reader might wonder "why not brain+bone instead of brain+subdural+bone?" without knowing the answer comes later. | Add a forward reference: "The contribution of each window to detection performance is quantified via ablation in Section 6.5." One sentence prevents the premature scepticism. |

### Padding and proportion
At 7 pages, the chapter is short. However, given that ~2.5 pages (CT physics + MRI) serve no experimental purpose, the effective content is ~4.5 pages. This is fine for a transitional chapter, but the MRI section is the clearest candidate for cutting in the entire thesis front matter.

### Viva questions
1. "You use brain, subdural, and bone windows. If you could only use two, which would you drop and what performance loss would you expect? Do your ablation results confirm this?"
2. "The bone window (W2800/L600) captures skull and calcification. How does this help detect soft-tissue haemorrhage, which is the clinical task?"
3. "Why RGB channel ordering (brain=R, subdural=G, bone=B) and not, say, early fusion with separate convolutional streams? Does the ImageNet RGB bias of pretrained weights affect which channel assignment is optimal?"
4. "Your preprocessing normalises to [0,1]. What happens to slices where HU values fall entirely outside a given window range — do they become all-zero channels? How often does this occur in RSNA?"

---

## Chapter 4: Stroke Pathophysiology and South African Context (pp. 24–33)

### Purpose
To establish the clinical evidence base (stroke pathophysiology, reperfusion therapy, treatment windows) and the South African epidemiological context (disease burden, healthcare infrastructure, barriers to treatment) that motivate the system design.

### Does it deliver?
**Yes, convincingly.** This is the strongest motivational chapter in the thesis. It grounds every design decision in clinical evidence: the penumbra concept explains time-dependence, EVT RCTs justify extended windows, tenecteplase eliminates the infusion-pump barrier. The SA context section is not merely asserted but densely cited: 75,000 strokes/year (van Niekerk et al. 2021), 0% alteplase rate (Khalema et al. 2018), 81.3% late presentation (O'Meara 2024), 200 neurologists for 62M people. The late-presentation rebuttal (Section 4.2.8) is particularly strong — it systematically dismantles the "patients arrive too late anyway" objection with four evidence-based arguments.

### Strengths
1. **The late-presentation rebuttal (Section 4.2.8).** This pre-empts the single most dangerous examiner objection: "if 81% arrive late, why build this system?" The four counter-arguments (10–14k patients within window annually, expanding windows, mis-triage harm, infrastructure must precede awareness) are each cited and logically distinct. This is examiner-proofing at its best.
2. **Currency of evidence.** The 2026 AHA/ASA guideline update (Prabhakaran et al. 2026), 2024 tenecteplase trials (AcT, TASTE, ATTEST-2), and 2024 O'Meara data on late presentation demonstrate that the chapter was revised up to the point of submission. No examiner can challenge staleness.
3. **Table 4.1 (Landmark EVT RCTs).** Provides the evidence base for extended-window treatment in a format that is immediately scannable. The progression from MR CLEAN (2015) through DAWN/DEFUSE-3 (2018) tells a clear story of expanding eligibility.

### Weaknesses

| # | Page | Quote/Paraphrase | Why it matters | Required fix |
|---|------|-----------------|----------------|--------------|
| 1 | p. 26 | Section 4.1.8: "The most recent South African stroke guideline dates from 2010 (Bryer et al. 2011), predating all EVT evidence" | The claim is strong and well-cited, but the chapter does not mention whether any update is in progress. If a 2025/2026 South African guideline exists or is in draft, an examiner may challenge the framing. The 2010 date is 16 years old — is there truly no update in any form (even regional protocols)? | Add one sentence confirming you searched for updates: "As of [submission date], no updated national guideline has been published, and no draft is publicly available." This closes the door on the "but what about...?" challenge. Alternatively, if regional protocols exist (e.g., Western Cape), mention them to show awareness. |
| 2 | p. 28–29 | SA infrastructure section covers neurologist distribution, hospital capabilities, transfer distances | The 200-neurologist figure is stated but its source and year should be verified as recent. If this figure comes from an older source (e.g., HPCSA register from 2018), an examiner may note that the 62M population denominator is 2024 StatsSA but the 200 numerator may be outdated. | Ensure the neurologist count and population figure use consistent, recent sources. If the neurologist figure is older, acknowledge: "While exact current numbers may differ, the order of magnitude (approximately 200) has not materially changed." |
| 3 | p. 30–31 | Sections 4.2.5–4.2.7 on geographic distribution, transfer distances, and EMS | The content is appropriate but several subsections are quite short (half a page each). They read slightly like a bulleted list of facts rather than an analytical narrative. Compare with Section 4.2.8 which synthesises multiple data points into an argument. | This is minor and may not warrant revision. If revising, connect the three subsections more explicitly: "The geographic concentration of specialists (4.2.5) combined with transfer distances (4.2.6) and EMS capabilities (4.2.7) produces a specific failure mode: patients within the treatment window at symptom onset fall outside it by the time they reach a capable facility." |

### Padding and proportion
At 10 pages, the chapter is proportionate to its importance. It serves as the clinical warrant for the entire thesis. No significant padding detected — every subsection supports a later design decision. The pathophysiology content (penumbra, ischaemic cascade) is necessary for understanding time-dependent benefit modelling in Chapter 8.

### Viva questions
1. "You cite 0% alteplase rate from Khalema et al. 2018. That is 8 years old. Has anything changed since then, and if so, does it undermine your motivation?"
2. "Your rebuttal to late presentation estimates 10,000–14,000 patients annually within the treatment window. Show me the calculation."
3. "Tenecteplase eliminates the infusion-pump barrier, but it still requires a diagnosis of ischaemic stroke and exclusion of ICH. Without CT, how would your system operate in settings without any imaging?"
4. "The SA guideline is from 2010. If a clinician at a district hospital follows your system's recommendations that contradict the national guideline, who bears the liability?"
5. "You argue infrastructure must precede awareness campaigns. What evidence exists that building infrastructure actually increases presentation rates, as opposed to both needing to happen simultaneously?"

---

## Chapter 5: Related Work (pp. 34–67)

### Purpose
To survey the six technical and clinical domains the thesis integrates (telestroke networks, prehospital scales, transfer decision-making, PWA architecture, ML for stroke imaging, regulatory landscape), identify critical gaps, and establish how the thesis addresses them.

### Does it deliver?
**Yes, with qualification.** At 34 pages, this is the longest chapter in the front matter and it covers an unusually broad range of domains — a consequence of the thesis itself being a multi-component integration project. The chapter is predominantly critical rather than descriptive: it evaluates (not just summarises) commercial systems (Section 5.1.4), identifies validation gaps in LMIC settings (Section 5.2.5), engages with failure modes of domain adaptation (Section 5.5.13), and explicitly identifies where no published work exists (FL for ICH detection, Section 5.5.14). The synthesis section (5.7) genuinely synthesises rather than listing: it identifies three categories of gaps (infrastructure/guideline, validation, system integration) and maps thesis contributions to each. However, the breadth comes at the cost of depth in a few subsections.

### Strengths
1. **Critical engagement, not description.** The chapter repeatedly evaluates rather than merely reports. Examples: "the floor in resource-limited settings is unknown" (p. 35 on telestroke); "No prehospital stroke scale has been prospectively validated in an African or LMIC setting" (p. 39); the explicit acknowledgement that CQ500 external validation provides only "a single-corpus reference value" not a definitive SA performance estimate (p. 50). These are the statements of a researcher who understands limitations, not one who cherry-picks supportive evidence.
2. **Gap identification is specific and verifiable.** Section 5.7.2 identifies three gap categories with precise claims: "South Africa has no telestroke network" (verifiable), "No prehospital stroke scale has been prospectively validated in an African or LMIC setting" (verifiable), "no published study has systematically compared classical machine learning baselines against deep learning on the same benchmark dataset" (verifiable). An examiner cannot dismiss these as manufactured.
3. **Currency.** The chapter cites 2024–2026 work throughout: Prabhakaran et al. 2026 (AHA/ASA guidelines), Mallon et al. 2024 (Brainomix), Gamble et al. 2024 (Mondrian conformal prediction for ICH), SAHPRA 2025 (device classification), FDA 2026 (CDS guidance), Tunkl et al. 2025 (telestroke networks globally). No subarea has its latest citation older than 2023.

### Weaknesses

| # | Page | Quote/Paraphrase | Why it matters | Required fix |
|---|------|-----------------|----------------|--------------|
| 1 | p. 50 | Section 5.5.9 (MONAI Framework): "MONAI provides the inference framework used in this thesis for running pre-trained ICH models on CT data" | This 8-line section adds almost nothing to the literature review. MONAI is a software tool, not a research contribution. Describing it at the same depth as domain adaptation methods or federated learning is a proportion error. An examiner may question why a PyTorch wrapper gets its own subsection in a 34-page literature review. | Either move to Chapter 6 as part of the implementation description ("The inference pipeline uses MONAI...") or reduce to a single citation within Section 5.5.12 where the thesis's approach is described. A standalone subsection is not warranted. |
| 2 | p. 43 | First-person voice: "I therefore focus the ML experiments on ICH detection" | First-person voice appears abruptly in what is otherwise a third-person literature review. While Stellenbosch allows first-person, the switch is jarring here because it appears mid-section without transition. It reads as the author breaking out of the review to explain a decision, which belongs in the methodology or the introduction. | Either make the entire chapter consistently first-person (viable but unusual for a lit review) or rephrase this sentence to third-person: "This thesis therefore focuses the ML experiments on ICH detection." The latter requires less upheaval. |
| 3 | p. 38 | Table 5.1 (Prehospital scale comparison) lists RACE, LAMS, G-FAST, FAST with AUROC values | The table is useful but does not include confidence intervals, sample sizes, or the specific validation populations. An examiner may ask "are these AUROCs comparable if they come from different populations and sample sizes?" Without CIs, the ranking (RACE > LAMS > G-FAST > FAST) appears more definitive than the evidence supports. | Add a "Validation cohort" or "n" column to Table 5.1. Even if CIs are not available in all source papers, noting the sample size contextualises the estimates. |
| 4 | pp. 56–58 | Section 5.5.15 (Calibration and UQ) is comprehensive (~3 pages) but does not mention decision curve analysis (DCA) or net benefit | The thesis later uses (or claims to use) decision-theoretic evaluation. DCA (Vickers & Elkin 2006) is the standard clinical method for assessing whether a model's predictions improve decisions at various threshold probabilities. Its absence from the foundations is a gap that an examiner familiar with clinical ML evaluation will notice. | Add a paragraph on DCA and net benefit as the bridge between model calibration (statistical property) and clinical utility (decision property). This supports the Chapter 8 decision engine framing. |
| 5 | pp. 61–62 | Section 5.6 (Clinical Decision Support Software Regulation) covers IEC 62304, IMDRF, FDA, SAHPRA in ~4 pages | The regulatory content is important but sits oddly within Chapter 5 (Related Work). Regulation is not "related work" in the academic sense (it does not present competing approaches to the same problem). It is context that constrains the design. An examiner might argue it belongs in Chapter 4 (context) or Chapter 10 (architecture, where regulatory compliance is demonstrated). | This is a structural issue that may not be worth fixing at this stage. If revising, consider whether Section 5.6 would be more natural as Section 4.3 (extending the SA context chapter to include regulatory context) or as a subsection of Chapter 10. Alternatively, add a sentence justifying its placement: "Regulatory requirements shape not only the deployment pathway but also the design choices reviewed in subsequent chapters; they are therefore presented as part of the related work." |

### Three weakest subsections
1. **Section 5.5.9 (MONAI Framework)** — 8 lines describing a software tool, not research. Adds no critical analysis.
2. **Section 5.5.10 (Commercial AI Systems as Comparators)** — 10 lines that name three systems and make a generic open-source vs. commercial observation without analysing what specifically makes commercial systems perform better (proprietary data volume? Clinical integration? Regulatory investment?).
3. **Section 5.4 (Progressive Web Applications)** — While the PWA content is necessary, the subsection on offline ML (Mohammed et al. 2022) is brief and does not critically assess whether WebAssembly-based inference is feasible for a 28 MB DenseNet model within PWA constraints (memory limits, startup time).

### Are the "critical gaps" (5.7) real or manufactured?
**Real.** Each gap is stated as a verifiable factual claim:
- "South Africa has no telestroke network" — this is either true or false, and it is cited to Tunkl et al. 2025.
- "No prehospital stroke scale has been prospectively validated in an African or LMIC setting" — verifiable via literature search.
- "No published study has systematically compared classical ML baselines against deep learning on the same benchmark dataset and measured downstream impact on a clinical decision engine" — verifiable via literature search, and the Westwood et al. (2024) meta-analysis is cited as independently identifying this evidence gap.

The gaps are not manufactured. They are specific, falsifiable, and externally corroborated.

### Is the synthesis genuinely synthesising?
**Yes.** Section 5.7.1 identifies three converging "lines" (clinical evidence, technical tools, SA context) and articulates the tension between them: "clinical evidence demands imaging-guided selection and rapid specialist assessment; South African reality offers limited imaging, no specialist access, and multi-hour transport times." This is genuine synthesis — it produces an insight (the system must degrade gracefully) that does not appear in any individual source paper. Section 5.7.3 then maps thesis contributions to each gap category, completing the argumentative arc.

### Padding and proportion
At 34 pages, Chapter 5 is the longest front-matter chapter. Given that the thesis integrates six distinct domains, this length is defensible — but some subsections (5.5.9, 5.5.10) could be merged or cut without loss. The proportion problem is mild: the chapter's breadth is a consequence of the thesis's ambition, not laziness.

### Viva questions
1. "Section 5.5.14 claims no published study applies federated learning to ICH detection. You found this gap in 2025. Has anything been published since? How confident are you this gap still exists?"
2. "You review five domain adaptation methods but implement all five plus fine-tuning. At what point does a related work chapter become a methodology preview? Should CORAL, DANN, SHOT, TENT, and CoTTA each have been described here, or should only the taxonomy (source-dependent, source-free, TTA) appear, with method details in Chapter 6?"
3. "Section 5.6.2 notes the FDA CDS guidance excludes systems that process medical images. Your system processes CT scans. Does this mean your system can never qualify for the CDS exclusion, and if so, what is the minimum regulatory pathway?"
4. "You cite Oakden-Rayner et al. (2020) on hidden stratification and failure modes of domain adaptation. Did you test for hidden stratification in your own CQ500 results? If not, how do you know your domain adaptation is not hiding subgroup failures?"
5. "The synthesis section (5.7.3) lists six things the thesis provides. This maps very closely to the nine contributions in Chapter 1. Are contributions C5–C9 actually motivated by the gaps identified here, or were the gaps reverse-engineered to justify work already done?"

---

## Cross-Chapter Assessment

### Single most important issue across Chapters 1–5
**RQ5 is compound and structurally overloaded.** It asks three distinct questions (ICH detection accuracy, domain adaptation effectiveness, uncertainty quantification) that require different methodologies, different datasets, and different evaluation criteria. The thesis delivers on all three, but the framing as a single research question creates a structural weakness that permeates the entire front matter: the foundations chapter (Ch. 2) must cover all three areas, the related work chapter must survey all three literatures, and an examiner can legitimately ask whether any one of the three received sufficient depth. Splitting RQ5 into sub-questions (even just RQ5a/b/c) would cost nothing and eliminate this line of attack entirely.

### Top 3 fixes required
1. **Split RQ5 into sub-questions (RQ5a/b/c).** This is a 2-minute edit with outsized defensive value. It transforms "is this one question or three?" from a legitimate challenge into a non-issue.
2. **Remove or relocate Section 5.5.9 (MONAI).** An 8-line tool description does not belong in a literature review. Move it to Chapter 6's implementation section. This is a 30-second cut-paste that removes a proportion objection.
3. **Add threshold-selection bridge paragraph to Chapter 2.** The gap between discrimination metrics (AUROC) and clinical utility (operating point selection, net benefit) is not addressed in the foundations. Adding 4–5 sentences connecting AUROC to the decision engine's threshold requirements in Chapter 8 would strengthen the argumentative throughline.

### Top 3 strengths to preserve
1. **The late-presentation rebuttal (Section 4.2.8).** This is the single most examiner-proof piece of writing in the front matter. It systematically dismantles the strongest objection to the thesis's existence. Do not weaken it.
2. **Critical gap specificity (Section 5.7.2).** The gaps are stated as verifiable factual claims, not vague "more research is needed" hand-waving. Each gap maps to a thesis contribution. This structural integrity is the backbone of the entire argument.
3. **Scope honesty throughout.** The thesis repeatedly acknowledges what it does not do (Section 1.5: incomplete DP, no real users; Section 3.4.3: NCCT focus because MRI is unavailable; Section 5.5.12: "sits below competition winners but exceeds classical baselines"). This honesty builds examiner trust and pre-empts attacks. Never replace honest limitation acknowledgement with defensive hedging.
