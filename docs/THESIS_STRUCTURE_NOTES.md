# Thesis Structure Notes

Source of truth for what each chapter should cover and the parallel template component chapters must follow. Pair with §6.10.1 in `MASTER_STATUS.md` for the prioritised gap list.

## Parallel template for component chapters

Ch6 (haemorrhagic), Ch7 (ischaemic), Ch8 (decision engines), Ch9 (platform) should follow the same section order so readers can compare components side by side:

1. Clinical motivation — why this component matters, who it affects
2. Data / inputs — dataset or input sources, preprocessing
3. Methods — architecture, algorithm, or design
4. Training / implementation
5. Evaluation setup — metrics, splits, baselines
6. Results — headline numbers, per-subtype breakdown, CIs
7. External validation / robustness
8. Interpretability / qualitative analysis
9. Limitations specific to this component
10. Summary

Not every slot applies to every chapter (Ch8 has no external imaging validation, Ch9 has no AUROC), but the order stays consistent.

## What each chapter must cover

### Ch1 Introduction
- Problem, research questions, contributions, thesis outline
- Scope / completeness note (what is fully implemented vs design + in-progress experiments)
- *Still to do: add scope note*

### Ch2 Deep Learning Background
Must cover enough background for every component used downstream:
- CNN architectures (ResNet, DenseNet, EfficientNet)
- Training fundamentals (AdamW, scheduling, regularisation)
- Calibration and uncertainty theory (temperature scaling, MC dropout, conformal)
- Decision theory (EU, MDP, VOI, DCA)
- Distributed systems primitives used by Ch9 (WebSocket, PWA service worker, WebRTC/Jitsi)
- *Still to do: distributed systems subsection*

### Ch3 Brain Imaging
- CT physics, Hounsfield units, windowing, multi-window preprocessing
- MRI sequences (DWI, FLAIR), DWI-FLAIR mismatch
- DICOM / NIfTI formats
- Preprocessing pipelines (RSNA, ISLES)

### Ch4 Stroke Pathophysiology and SA Context
Must give clinical background for every component:
- Ischaemic stroke pathophysiology and reperfusion (tPA/EVT trials, guidelines)
- Haemorrhagic stroke pathophysiology — mechanism, six ICH subtypes, severity, acute BP management
- SA disease burden, imaging/specialist disparities, absence of telestroke
- SA community health worker programme (WBOT policy, training levels, digital literacy)
- *Still to do: haemorrhagic subsection; CHW subsection*

### Ch5 Related Work
- Hub-and-spoke telestroke models, prehospital stroke scales
- ICH detection literature (RSNA top-5, CQ500)
- ISLES 2022 challenge and lesion detection literature
- ML outcome prediction (IST, mRS, PLAN/iScore, Abedi 2020)
- UQ in clinical ML, domain adaptation, federated learning
- mHealth / PWA precedents for CHW tools
- *Still to do: outcome prediction subsection*

### Ch6 Haemorrhagic Stroke Detection
Follows parallel template. Currently has methods/results; needs clinical motivation and structural cleanup.
- RSNA + CQ500 datasets, three architectures (ResNet-50, DenseNet-121, EfficientNet-B3)
- Multi-window ablation, calibration, Grad-CAM, external validation, domain-shift analysis
- *Still to do: clinical motivation intro; move hyperparameters and metric definitions to appendix; add MC dropout and conformal results once GPU quota resets*

### Ch7 Ischaemic Stroke Detection
Must mirror Ch6 structure.
- ISLES 2022 DWI lesion detection, patient-level AUROC, leaderboard comparison, Grad-CAM
- *Still to do: clinical motivation intro; align section structure with Ch6; add UQ results*

### Ch8 Decision Engines
- Six engines (tPA/EVT eligibility, triage, transfer, CHW screening, follow-up, formal decision theory)
- Formal decision theory (EU, VOI, DCA, MDP)
- IST-based 90-day outcome prediction
- Sensitivity analyses, design rationale

### Ch9 Telestroke Platform
- FastAPI backend, spoke/hub UIs, WebSocket + Jitsi, PWA offline support
- CHW mobile tool with 4-language i18n
- Audit logging, platform evaluation
- *Still to do: CHW usability / pilot results (deferred as future work)*

### Ch10 Architecture and Deployment
- System architecture, database, migrations
- Authentication and security (JWT, CSRF)
- SA deployment (SAHPRA, NHI, POPIA, infrastructure, workforce)

### Ch11 Conclusion
- Contributions, limitations (data, validation, methodological, deployment, generalisability)
- Future work
- *Still to do: add DA trained-model results and FL cross-site results once GPU-blocked experiments complete*

## Restructure actions (supervisor feedback, 2026-04-28)

- Move reproducibility detail (hyperparameters, feature lists, metric definitions) from Ch6 main body to an appendix; keep a one-sentence pointer in the main text
- Keep main body of each component chapter clinical-first, implementation-second

## Why some chapters are background-heavy and results-light

Tracked explicitly so the examiner sees the gap is intentional, not an oversight:

- UQ (Ch6/Ch7): module built (`ml/uncertainty.py`, 87 tests). MC dropout and conformal results blocked on §6.5 Phase C+D+E Kaggle GPU quota.
- DA (Ch6): shift measured on CQ500, adaptation training blocked on §6.6 Phases C–F.
- FL: module built (`federated.py`, 51 tests). Cross-site runs blocked on §6.7 Phases E–F and partner dataset access.
- CHW field evaluation: deferred to future work per §6.9 Phase F and §11.9.3.

## Related docs
- `docs/MASTER_STATUS.md` §6.10.1 — prioritised remediation list with checkboxes
- `CLAUDE.md` — project-wide instructions
