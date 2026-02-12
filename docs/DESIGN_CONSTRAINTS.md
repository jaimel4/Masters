# Design Constraints — Derived from Literature Review

> Compiled from Phase 1 research. Every constraint traces back to a finding in Chapter 2.

---

## 1. Clinical Logic Constraints

### 1.1 Treatment Eligibility
| Constraint | Source | Impact |
|-----------|--------|--------|
| tPA window: 4.5 h standard, 4.5–9 h extended (DWI-FLAIR/perfusion mismatch) | AHA/ASA 2026 | Engine must support extended window with imaging gate |
| Tenecteplase 0.25 mg/kg single bolus as alternative to alteplase | AHA/ASA 2026; AcT, TASTE, ATTEST-2 | Engine must offer TNK dosing alongside alteplase |
| EVT: ASPECTS 3–10 within 6 h (previously 6–10) | AHA/ASA 2026 | Lower `aspects_min` from 6 → 3 for standard window |
| EVT: ASPECTS 0–2 "reasonable" within 6 h if no mass effect | AHA/ASA 2026 | Advisory flag, not automatic recommendation |
| EVT: ASPECTS 3–5 eligible in 6–24 h extended window | AHA/ASA 2026 | New extended-window ASPECTS logic |
| Basilar artery EVT within 24 h, NIHSS ≥ 10 | AHA/ASA 2026 | Engine must handle posterior circulation LVO |
| Non-disabling stroke: DAPT preferred over tPA within 4.5 h | AHA/ASA 2026 | New pathway for low-NIHSS presentations |

### 1.2 Transfer Logic
| Constraint | Source | Impact |
|-----------|--------|--------|
| EVT benefit decays with time; NNT 2.6 at optimal, diminishes to 7.3 h | HERMES (Goyal et al., 2016); Saver et al., 2016 | Transfer benefit curve must model time decay |
| Drip-and-ship preferred when PSC is close, CSC is distant | Holodinsky et al., 2018 | Distance-dependent routing logic |
| SA transfer times 2–8+ hours by road ambulance | Global Health Now, 2022; Joubert et al., 2023 | Must model very long transfers; may recommend against transfer |
| Transfer threshold: ~3 h beyond which EVT benefit may be negligible | HERMES time analysis | Configurable cutoff parameter |

### 1.3 Prehospital Triage
| Constraint | Source | Impact |
|-----------|--------|--------|
| RACE: AUROC 0.81, cutoff ≥ 5 for LVO (sens 0.85, spec 0.68) | Perez de la Ossa et al., 2014; Kerkhoff & Daems, 2024 | Primary triage scale, 0–9 range |
| LAMS: AUROC 0.80, cutoff ≥ 4 (sens 0.65–0.81, spec 0.83–0.89) | Nazliel et al., 2008; Gheshlaghi et al., 2023 | Secondary scale, 0–5 range |
| FAST: high sensitivity for any stroke, poor LVO discrimination | Literature consensus | Screening tool only, not for routing decisions |
| No scale validated in African/LMIC settings | Literature gap | Must acknowledge; treat scores as advisory |
| Scales underperform for mild/moderate deficits | Duvekot et al., 2023 | Engine should flag low-confidence triage for moderate scores |

---

## 2. Technology Constraints

### 2.1 Mobile / PWA
| Constraint | Source | Impact |
|-----------|--------|--------|
| Must work offline (intermittent connectivity in rural SA) | GSMA, 2024; literature review | Service worker + cache-first for app assets |
| Target devices: mid-range Android (Samsung A-series, Huawei Y-series) | DataReportal, 2025; GSMA, 2024 | No iOS-specific features; test on Android Chrome |
| 82.5% smartphone penetration, 99.5% 3G, 78% 4G | DataReportal, 2025 | Design for 3G speeds; minimise data transfer |
| Data cost is a barrier | GSMA, 2024 | Cache all assets locally; sync only JSON case data |
| Erratic electricity | SA context | App must handle unexpected shutdowns; persist state to IndexedDB |
| Variable digital literacy | Osei et al., 2023; Brinkel et al., 2024 | Simple UI, large touch targets, minimal text input |

### 2.2 PWA Architecture
| Component | Implementation | Source |
|-----------|---------------|--------|
| Service Worker | Cache-first for static assets, network-first for case sync | MDN Web Docs, 2025 |
| Local Storage | IndexedDB for triage cases; survives app restart | MDN Web Docs, 2025 |
| Sync | Background Sync API; queue cases offline, submit on reconnect | MDN Web Docs, 2025 |
| Manifest | Standalone display mode, home-screen install | MDN Web Docs, 2025 |
| Triage Engine | Client-side JavaScript mirror of Python logic | Design decision |

### 2.3 Telestroke
| Constraint | Source | Impact |
|-----------|--------|--------|
| Hub-and-spoke model | Schwamm et al., 2009; Ringleb et al., 2023 | Session-based architecture with spoke → hub flow |
| Remote NIHSS is Class I, Level A evidence | AHA/ASA, 2019 | Structured NIHSS in telestroke assessment |
| Hub specialist can override engine recommendation | Clinical workflow requirement | Override field with rationale in session model |
| AI imaging results are advisory, not determinative | Regulatory constraint (IEC 62304) | Always require human verification |
| No existing SA telestroke network | Bladin et al., 2024 | Designing from scratch, not integrating with existing |

---

## 3. Pre-Trained Model Constraints

| Constraint | Source | Impact |
|-----------|--------|--------|
| DeepBleed: 3D U-Net, NCCT input, DSC 0.84 | Sharrock et al., 2020; Cao et al., 2023 | Inference-only integration; NIfTI/DICOM input |
| Infratentorial ICH performance weaker | Cao et al., 2023 | Flag posterior fossa results as lower confidence |
| No open-source LVO detection model available | Literature survey | Cannot offer automated LVO detection in open-source mode |
| Not validated on SA populations | Literature gap | All outputs advisory; confidence indicators required |
| MONAI as inference framework | MONAI Consortium, 2025 | Use MONAI transforms for DICOM preprocessing |

---

## 4. Regulatory Constraints

| Constraint | Source | Impact |
|-----------|--------|--------|
| System is research-only, not for clinical use | Thesis scope | Prominent disclaimers on all outputs |
| Architecture must demonstrate IEC 62304 readiness | IEC 62304:2006+A1:2015 | SRS, risk analysis, traceability, audit trail |
| CDS with imaging analysis is regulated (not excluded) | FDA CDS guidance, 2022 | Cannot claim exemption from device regulation |
| SAHPRA classifies by risk (A–D); SaMD guidance limited | SAHPRA, 2025 | Document classification rationale; note regulatory uncertainty |
| Full audit trail required | IEC 62304; clinical best practice | Every decision: inputs, outputs, reasoning, timestamps |

---

## 5. Derived System Requirements

### 5.1 Three Operating Modes

| Mode | Context | Inputs | Output | Connectivity |
|------|---------|--------|--------|-------------|
| **Mobile Triage** | EMS / PHC / Community | FAST, RACE, LAMS, vitals, onset time | Severity + destination recommendation | Offline-capable |
| **Telestroke** | District hospital + remote hub | Full clinical + CT + AI analysis | Treatment recommendation + transfer decision | Online required |
| **Standard** | Tertiary / academic hospital | Full clinical + labs + imaging | Full decision with benefits + steps | Online |

### 5.2 Key Design Decisions

1. **Triage engine runs in both Python (server) and JavaScript (client)** — identical logic ensures offline and online parity
2. **Transfer benefit curve is configurable** — different SA regions have different transport realities
3. **All AI outputs are advisory** — human override always available, always logged
4. **Degraded input handling** — system must produce useful output even with missing data (common in SA district hospitals)
5. **2026 AHA/ASA as primary guideline** — with SA context adjustments for resource constraints
6. **Tenecteplase as default thrombolytic recommendation** in resource-constrained modes (single bolus advantage)
