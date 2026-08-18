# Supervisor comments on the 7-chapter draft (Dr Mkhuseli Ngxande)

Source: `~/Downloads/Thesis_Kruger_restructured_7ch_2026-08-15.pdf` — annotated 17 Aug 2026, 71 annotations (65 highlights, 6 sticky notes). Page numbers are PDF page numbers of that file.

Where the highlight is the section heading itself, only the comment is shown; otherwise the highlighted passage is quoted in italics first.


## Status (17 Aug 2026)

All 71 annotations have been actioned in the LaTeX source; the resulting build is `thesis/Thesis_Kruger_condensed_2026-08-17.pdf` (245 pages, down from 327). Judgement calls worth knowing about:

- **Ch1** — problem statement now carries the SA access statistics with citations and ends in an explicit list of six gaps (G1–G6); each objective names the gap it addresses; contributions regrouped into three themes (ML imaging benchmarking / context-aware systems architecture / evaluation methodology); Code & Data Availability is one paragraph; internal cross-references are rendered in dark blue (TOC kept black) so chapter/section links are visible.
- **Ch2** — bridging paragraph before §2.1; CNN introduction with a short history and a new TikZ schematic (Fig 2.1; two references added: LeCun et al. 1998, Krizhevsky et al. 2012) before the convolution maths; all per-section summaries removed, one chapter summary at the end; §2.2 CT/MRI cut to a paragraph each, pipelines rewritten as prose; §2.3.1 ≈1.3 pages (the per-subsection asks — 1 para extended window, 2 paras haemorrhagic, 1 para guideline — are honoured, which is why it is not exactly 1 page); §2.3.2 one page; related-work subsections at the requested lengths; §2.4.5 cut from 19 to 8 pages; §2.4.6 regulation one page plus a short paragraph on CDS evaluation methodology (kept because it grounds Theme 3); gaps section tied to G1–G6.
- **Ch3** — clinical motivation and §3.2.7 shortened; §3.9.3 folded into "Results and Analysis"; FL intro/methods as prose. Figures: 3.6 reduced (and a duplicate CQ500 ROC figure removed); the blurry Fig 3.9 (window ablation) was a 3×2 vector grid squeezed to text width — re-laid as 2×3 with panels ~50% larger, and the identical-layout architecture-comparison ROC was treated the same way; Fig 3.13 reduced.
- **Ch4** — motivation shortened; ISLES described at high level; Figs 4.1/4.2/4.4 reduced.
- **Ch5** — §5.4.1/5.4.3/5.4.4, §5.14.1/5.14.3/5.14.5 and §5.12.4 removed; §5.4.5, §5.7.5, §5.14.2/6/7, §5.15, §5.16 condensed; §5.10 is two paragraphs (+ table and one figure); §5.13 rewritten to state the architecture up front, then three compact subsections; a stale cross-reference from Ch2 to the IST outcome model was fixed.
- **Ch6** — all screenshots retaken with Playwright at 2–3× device scale on a local demo instance; demo-account names in the app were replaced by role labels (Spoke Clinician A…, Hub Specialist A…) in `api/routes/auth.py` and the two login templates so the thesis and the app match; hub session shot now shows a CT slice loaded and the specialist decision panel; the PWA figure shows the filled form and the engine's disposition side by side; captions updated to match what is shown.
- **Ch7** — former §7.6 summary is now the chapter opening; §7.2 (2.5 pp), §7.3 (1 p), §7.4 (1 p), §7.5 (2 pp); contributions restated under the three themes; RQs answered briefly with the objective each maps to; Future Work and Closing Remarks unchanged.

## Cross-cutting themes

- **Cut clinical / medical content hard** — keep only what a CS reader needs to follow the ML and systems work (Ch.2 §2.2–2.4, Ch.5 §5.4, §5.14, §5.15).
- **Remove all per-section summaries**; one summary per chapter, at the end (Ch.2). Ch.7's summary moves to the chapter opening.
- **Regroup the contributions into three themes** — (1) ML imaging benchmarking, (2) context-aware systems architecture, (3) evaluation methodology — and make Ch.1 §1.6, Ch.7 §7.7 and the RQ revisit follow that grouping.
- **Problem statement must be evidenced** (stats/citations) and the objectives must map explicitly onto the gaps it lists.
- **Figures**: shrink the oversized ones (pp.109, 121, 141, 143), rescale the blurry one (p.114), replace the Ch.6 screenshots and anonymise names.
- **Ch.7 is far too long and repetitive**; target ~1–3 pages per section.

## Introduction

### Problem Statement

- (p.30) *“South African stroke patients die or live with avoidable disability because the health system cannot deliver time-critical reperfusion therapy, not because those therapies are unknown.”*  
  → Such claims need to be cited, and your problem statement must show that this is a known problem by providing stats or citations. Also, how are these currently done that makes this a problem? this is already in chapter 2 but needs to be moved to the problem statement so the reader understands the urgency and the gap from the very beginning.

### Aim and Objectives

- (p.30) the aim and objective section should be based on the gaps you mentioned in the problem statement, the objectives must directly address them.  make sure there is that linkage. What you can do is to list all the gaps in the problem statement, then on this section rewrite the objectives to explicitly reference those gaps.

### Research Questions

- (p.31) *“4 Research Questions”*  
  → I am scaptical about this section, as now it means on the conclusion chapter, you must answer both aims and objectives and research questions. this is why it leads to a longer conclusion. I suggest you keep them here but re-think how these sould be addressed on the conclusion chapter to shrink some points.

### 1.6 Contributions

- (p.32) Your contributions are too many, and I would group them by thematic themes such as (1) ML Imaging Benchmarking, (2) Context-Aware Systems Architecture, and (3) Evaluation Methodology. This will shorten both this section and the Conclusion chapter, as you won't have to revisit and defend all 10 items in Chapter 7.

### Thesis Structure

- (p.34) *“Chapter 2 establishes the technical, clinical, and contextual background. Three contribution streams then follow: the machine-learning stack (Chapters 3–4), the clinical decision engines (Chapter 5), and the telestroke platform and its deployment (Chapter 6). Chapter 7 evaluates the work end to end.”*  
  → Can you have hyperlinks on these chapters so it will make it easy for the reader to navigate the thesis?

### Code and Data Availability

- (p.34) Summarize this part; you do not have to explain it. 1 paragraph is enough.

## Fundamentals and Related Work

### 2.1 Foundations of Deep Learning

- (p.37) The chapter opens too unexpectedly. Start by briefly motivating why deep learning is relevant to the stroke care problem—e.g., specialist scarcity and the need for automated image interpretation—before diving into the technical primitives. Currently, the opening does not establish for the reader why this foundational material is necessary for the thesis. Add a short paragraph that bridges the clinical problem (Chapter 1) to the technical solution (Chapters 3–4).

### 2.1.1 Convolutional Neural Networks

- (p.37) The section jumps straight into the mathematical formulation of convolution (Equation 2.1) without first introducing what CNNs are, why they were developed, or how they relate to the broader field of deep learning. This assumes the reader already has prior knowledge of CNNs, which is not appropriate for a foundational chapter. I would recommend you introduce CNN, a brief history. This can be done using a figure, then you explain the core operations with their math.

### 2.1.7 Summary

- (p.44) No need to have a summary of every section, but have a summary at the end of the chapter. This means removing all those sectional summaries and having one at the end of the chapter.
- (p.51) remove
- (p.60) remove

### 2.2 Brain Imaging and Preprocessing

- (p.45) *“…this chapter…”*  
  → Now this is a section

### 2.2.1 Computed Tomography for Stroke Imaging

- (p.45) Try to condense this section to about 1 paragraph, as it is more medical

### 2.2.2 CT Window Settings

- (p.46) Keep but condense as it is essential for understanding multi-window preprocessing

### 2.2.4 MRI for Ischaemic Stroke

- (p.48) Cut to 1 paragraph  ,DWI-FLAIR mismatch is clinical; keep only mention of DWI/ADC channels

### 2.2.6 Preprocessing Pipelines

- (p.50) I would recommend not to use numbering on the pipeline but having a paragraph would be better.
- (p.51) *“ISLES 2022 Pipeline”*  
  → also goes to this one

### 2.3.1 Stroke Pathophysiology and Acute Treatment

- (p.52) Cut to 1 page, as this is clinical content. We do not need that much information.
- (p.54) Cut entirely	Clinical trial details—not CS
- (p.54) *“Extended-Window Thrombectomy”*  
  → Cut to 1 paragraph, keeping the 24-hour window exists; cut DAWN/DEFUSE-3 details
- (p.55) *“Haemorrhagic Stroke”*  
  → Cut to 2 paragraphs, keeping the following: ICH contraindicates tPA; detection is the ML task
- (p.56) *“International and South African Guideline Context”*  
  → Keep 1 paragraph: SA guideline outdated (2011)

### 2.3.2 Stroke Care in South Africa

- (p.56) Cut to 1 page	This is contextual motivation, not CS

### 2.4.1 Telestroke Systems and Remote Consultation

- (p.61) Cut to 2 pages and keep hub-and-spoke architecture; cut clinical trial evidence

### 2.4.2 Prehospital Stroke Scales

- (p.64) Cut to 1.5 pages and keep scale descriptions (inputs to system); cut validation study details

### 2.4.3 Transfer Decision-Making in Stroke Networks

- (p.66) Cut to 1 page,	keep time-benefit modelling concept, and cut clinical trial discussion

### 2.4.4 Mobile Health and Offline-First Technology

- (p.67) Cut to 1.5 pages; keep PWA architecture (service workers, IndexedDB)—this is CS

### 2.4.5 Machine Learning for Stroke Imaging

- (p.69) Keep 6-8 pages as this is the core CS literature review of your work.

### 2.4.6 Clinical Decision Support Software Regulation

- (p.88) Cut to 1 page; keep SAHPRA/POPIA mention

### 2.4.7 Summary of Findings and Research Gaps

- (p.91) Cut to 2 pages

## Haemorrhagic Stroke Detection

### Haemorrhagic Stroke Detection

- (p.94) *“Clinical motivation”*  
  → Cut a bit on this section, as some of the details are already on chapter 2

### 3.2.7 Classical ML Failure Analysis

- (p.102) Try to condense this section

### Feature Importance Analysis

- (p.109) Can this figure be reduced a bit as it takes up much space?

### Architecture Comparison: ResNet-50, DenseNet-121, and EfficientNet-B3

- (p.114) The figure is blurry; try to rescale it

### Deep Ensemble Evaluation

- (p.121) *“[figure]”*  
  → try to reduce this figure

### 3.9.3 Results (Domain Adaptation)

- (p.123) This does not qualify as a section with this limited information.

### 3.10 Federated Learning / 3.10.1 Methods

- (p.126) *“Domain adaptation addresses cross-scanner generalisation … [FL intro paragraph + numbered list of FedAvg / FedProx / FedBN]”*  
  → You can combine this part and reduce it by just making a paragraph without the list.

## Ischaemic Stroke Detection

### Ischaemic Stroke Detection

- (p.134) *“Clinical motivation”*  
  → shorten thos section

### 4.1 The ISLES 2022 Dataset

- (p.135) You can give a high-level summary of the dataset here

### Overfitting Dynamics

- (p.141) Reduce the figure, but it should be visible.
- (p.143) reduce the figure

## Clinical Decision Engines and System Design

### Mothership vs Drip-and-Ship Route Comparison

- (p.161) *“South African Context”*  
  → Cut this to be 1 paragraph

### 5.4.1 Clinical Scoring Tools

- (p.162) I would cut entirely this section
- (p.164) *“Summary of Clinical Scoring Tools”*  
  → Cut also this

### 5.4.3 Clinical Scores versus Machine Learning Comparison

- (p.166) I would cut this section entirely

### 5.4.4 South African Context: WHO/ISH CVD Risk Charts

- (p.169) Cut also this one entirely

### 5.4.5 Implementation

- (p.171) Try to condense this section

### 5.7.5 Statistical Power Analysis

- (p.176) Can you condense this section

### 5.10 Triage Accuracy

- (p.186) Can you condense this section to 2 paragraphs?

### 5.12.4 Limitations Relative to Commercial Systems

- (p.191) Revisit this to see if it fits, but one can remove it.

### 5.13 Design Rationale and Alternatives

- (p.192) Revisit this and see if it can be clarified on the architecture used

### 5.13.4 AI as Core vs AI as Advisory

- (p.195) Revisit this also

### 5.13.5 Why Not End-to-End Deep Learning?

- (p.196) Also revisit this and maybe condense all these ideas to 2 paragraphs

### 5.14.1 Clinical Foundation

- (p.197) Cut this one entirely as its clinical information

### 5.14.2 Engine Design

- (p.197) Condense this section

### 5.14.3 Clinical Outcome Prediction Scores

- (p.198) I would cut out this one entirely.

### 5.14.5 Recovery Trajectory Modeling

- (p.203) I would cut this section entirely

### 5.14.6 Evaluation

- (p.204) Condense this section

### 5.14.7 South African Context

- (p.205) Condense this section

### 5.15 Community Health Worker Screening Engine

- (p.206) Revisit this section and do major cuts because some are more clinical.

### 5.16 Formal Decision-Theoretic Framework

- (p.207) can you condense this section

### 5.17 Uncertainty-Aware Decision Support

- (p.217) can you condense this to 1 page??

## Platform Implementation and Deployment

### Spoke Interface

- (p.221) Can you find better screenshots, aslo the names must be anonymized

## Conclusion

### (whole chapter)

- (p.259) This chapter is way too long, and there are parts that are repeating.

### 7.2 Interpretation of Results

- (p.260) Condense this section, as you have elaborated on previous chapters. It can be about 2-3 pages.

### 7.3 Clinical Implications for South Africa

- (p.264) Condense this section to 1 page, as most of these are clinically focused.

### 7.4 Relationship to Existing Literature

- (p.269) Not entirely sure you need this one but condense it to 1 page

### 7.5 Limitations

- (p.272) This is long try to condense it to about 2 or 1 page if possible.

### 7.6 Summary

- (p.284) This should be removed, and be on the opening of this chapter

### 7.7 Summary of Contributions

- (p.285) Make sure this aligns with newly formed contributions, which are based on the thematic topics.

### 7.8 Research Questions Revisited

- (p.288) also this one revise it.
