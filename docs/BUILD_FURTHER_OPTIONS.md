# Build Something Further — Feature Directions

**Purpose:** You want to **build something further** (new features, new pathways, new capabilities) rather than evaluation/ablation studies. This doc lists concrete "build further" directions that are thesis-worthy, cool, and feasible.

**See also:** [THESIS_EXPANSION_PLAN.md](THESIS_EXPANSION_PLAN.md) (evaluation/ablations), [MASTERS_DIRECTIONS.md](MASTERS_DIRECTIONS.md) (algorithm ablations).

---

## 1. Extended clinical pathways

**What you build:** New treatment options and pathways *inside* the decision engine.

| Feature | What it is | Why it's cool | Effort |
|--------|------------|----------------|--------|
| **Tenecteplase (TNK)** | Add TNK as an alternative thrombolytic: different time window, single-bolus dosing, evidence (EXTEND-IA TNK, etc.). Engine outputs "tPA vs TNK vs EVT vs bridging (TNK+EVT)". | Modern guideline option; shows engine can support multiple thrombolytics. | 1–2 weeks |
| **CT perfusion (CTP) selection** | Add inputs: core volume (mL), penumbra/mismatch ratio (or "favorable CTP: Y/N"). Use DAWN/DEFUSE-style logic for extended-window EVT (6–24 h). You already have `favorable_perfusion_imaging`; extend with optional core/penumbra numbers. | Directly ties imaging to eligibility; DAWN/DEFUSE is central to current practice. | 1–2 weeks |
| **Hemorrhagic stroke pathway** | If imaging suggests ICH (or ICH probability from ML): branch to hemorrhage pathway — BP targets, reversal, no thrombolysis. Input: `stroke_type: ischemic \| hemorrhagic \| uncertain`. | One system for both major stroke types; shows extensible architecture. | 2–3 weeks |
| **Stroke mimic caution** | Optional "mimic probability" (e.g. from ML or user input). If high: recommendation stays but add "Caution: possible mimic (seizure, migraine, etc.); confirm diagnosis." | Safety and realism; addresses a real clinical worry. | ~1 week |

**Thesis angle:** "We extended the CDSS to support TNK, CTP-based selection, and hemorrhagic pathway, demonstrating an extensible, guideline-pluggable architecture."

---

## 2. Outcome and risk prediction

**What you build:** Numeric risk/benefit estimates shown *alongside* the recommendation.

| Feature | What it is | Why it's cool | Effort |
|--------|------------|----------------|--------|
| **Good outcome probability** | Estimate P(mRS 0–2 at 90 days) using a simple model: published nomogram (e.g. age, NIHSS, time, treatment) or small logistic model on synthetic outcomes. Display in UI and PDF. | Clinicians think in outcomes; "30% chance of good outcome with tPA, 45% with bridging." | 2–3 weeks |
| **SICH risk** | Symptomatic ICH risk score (e.g. SITS-SICH or simplified: age, NIHSS, SBP, glucose, early infarct signs). Show "Estimated SICH risk: X%" next to tPA recommendation. | Balances benefit vs harm; standard in stroke research. | 1–2 weeks |
| **Mortality risk** | Simple mortality risk (e.g. age + NIHSS + treatment); optional. | Completes the "risk panel" for discussion. | ~1 week |

**Thesis angle:** "We integrated outcome and risk prediction (good outcome, SICH risk) into the recommendation, supporting shared decision-making."

---

## 3. Imaging and ML extensions

**What you build:** More imaging-derived inputs and/or new ML outputs that feed the engine.

| Feature | What it is | Why it's cool | Effort |
|--------|------------|----------------|--------|
| **Automated ASPECTS** | ML model (or heuristic from CT) that outputs ASPECTS or "ASPECTS ≥6: Y/N". Feed into EVT eligibility. You have manual ASPECTS; this adds "ASPECTS from AI" as optional. | Reduces reliance on manual scoring; hot topic in stroke AI. | 3–5 weeks (if training); 1–2 weeks (heuristic/rule-based). |
| **Core/penumbra from CTP** | If you add CTP inputs (see §1), optional "automated core volume" from ML (e.g. public CTP dataset). | End-to-end imaging → decision. | 4–6 weeks (data + model). |
| **Prehospital triage** | "Field mode": inputs = LAMS (or NIHSS proxy), time, suspected LVO. Output: "Recommend: direct to comprehensive stroke center" / "closest primary OK." | Connects to EMS and drip-and-ship; different user story. | 2–3 weeks |

**Thesis angle:** "We extended the system with automated ASPECTS (or prehospital triage), closing the loop from imaging/triage to recommendation."

---

## 4. Guidelines and what-if

**What you build:** Compare recommendations across protocols; let users explore what-if.

| Feature | What it is | Why it's cool | Effort |
|--------|------------|----------------|--------|
| **Versioned guidelines** | Support two (or more) guideline "profiles" (e.g. AHA 2019 vs AHA 2021, or AHA vs ESO). Same case → "Under AHA 2019: bridging; under ESO: EVT only." Config-driven (different YAML or profile id). | Shows architecture supports multiple guidelines; good for discussion. | 2–3 weeks |
| **What-if sliders** | In the UI: sliders for time, NIHSS, SBP. "What if onset was 30 min earlier?" → re-run engine, show new recommendation in real time. | Great demo; teaches sensitivity without running experiments. | 1–2 weeks |
| **Protocol customization** | Per-site settings (e.g. tPA window 4.5 h vs 3 h). One case → "At your site (3 h): conservative; at 4.5 h: tPA eligible." | Real-world need; shows configurability. | ~1 week |

**Thesis angle:** "We implemented versioned guidelines and what-if exploration, supporting protocol comparison and sensitivity exploration at the point of use."

---

## 5. Explainability and evidence

**What you build:** Clear "why" and "on what evidence" for each recommendation.

| Feature | What it is | Why it's cool | Effort |
|--------|------------|----------------|--------|
| **Key drivers** | Per recommendation: short list. "tPA eligible: time &lt; 4.5 h, BP OK, no ICH. Chosen: bridging because benefit(bridging) &gt; benefit(evt_only)." Expose in API and UI. | Directly addresses "why this recommendation"; good for trust and defense. | 1–2 weeks |
| **Guideline citation per criterion** | Each eligibility line links to a source (AHA Table 6, ECASS III, DAWN). You have citations in YAML; surface them in the decision output and PDF. | Evidence-based narrative; strengthens thesis. | ~1 week |
| **Evidence summary page** | One page/section: "Evidence behind this recommendation" — key trials, thresholds used, links. | Fits "FDA-ready documentation" and education. | ~1 week |

**Thesis angle:** "We added explainability (key drivers) and evidence traceability (citation per criterion), supporting interpretability and audit."

---

## 6. New technology — no model training, no large cohorts

**Constraint:** You want to use **new tech** but **avoid training models** (no need for large, curated clinical/imaging cohorts). All options below use off-the-shelf or rule-based components; no training on your own data.

| Direction | What you build | Tech | Why it's cool | Effort |
|-----------|----------------|------|----------------|--------|
| **LLM explanations** | Feed the engine’s structured output (eligibility, recommendation, confidence) to an LLM (OpenAI/Anthropic API or local Llama) with a prompt; get a short natural-language summary (“In 2–3 sentences, why bridging?”) and optional “what if” answers. Optional: structured JSON output for “key drivers” so you don’t parse prose. | LLM APIs, prompt engineering, optional structured output | Modern, high-impact; no training; works with your existing engine. | 1–2 weeks |
| **RAG over guidelines** | Ingest AHA/ASA PDFs or key guideline sections; chunk and embed (e.g. OpenAI embeddings or sentence-transformers **without** fine-tuning). At decision time, retrieve relevant chunks for the case (e.g. by “tPA eligibility”, “EVT time window”) and show “Relevant guideline text” in the UI or PDF. | RAG, vector DB (Chroma, FAISS, or in-memory), embeddings | Evidence at the point of use; no training; just documents + off-the-shelf embed. | 2–3 weeks |
| **FHIR interoperability** | Model the case as FHIR (Observation, Condition, Procedure) and the recommendation as ServiceRequest or CarePlan. Expose a “FHIR view” of the case and decision so the system could plug into a FHIR-based EHR later. | FHIR R4, fhir.resources or similar | Aligns with “FDA-ready” / interoperable architecture; no training. | 2–3 weeks |
| **Small Bayesian network (no data)** | Encode a minimal BN: nodes = key criteria (time_ok, bp_ok, lvo, …) and outcome (e.g. “recommendation” or “good_outcome”). Use **literature-based** probabilities (e.g. from trial summaries). Run inference (e.g. pgmpy, or a simple lib) to get P(recommendation \| case). | Bayesian networks, pgmpy or similar | Formal uncertainty; “new tech” for CDSS; parameters from papers, not cohorts. | 2–3 weeks |
| **Formal verification of rules** | Encode eligibility and selection as logical properties (e.g. “if tPA_eligible and EVT_eligible and time &lt; 4.5h then recommendation ≠ conservative”). Use a property-based tester (Hypothesis) or a small formal checker to verify the engine never violates these on generated cases. | Property-based testing (Hypothesis), optional TLA+ or Alloy | Rigorous “algorithm correctness”; novel in medical CDSS context. | 1–2 weeks |
| **Real-time UI (streaming)** | As the user fills the form, stream partial decisions (e.g. “tPA eligibility so far: OK”) via WebSockets or Server-Sent Events. Optional: “live” what-if (sliders send updates, server re-evaluates, UI updates without full reload). | WebSockets / SSE, modern front-end | Better UX; demonstrates real-time architecture. | ~1 week |
| **Explainability via SHAP/LIME on engine** | Treat the **decision engine** as a black box (inputs → recommendation or benefit score). Use SHAP or LIME (e.g. shap.LinearExplainer or KernelExplainer on a small sample) to get “which inputs mattered most” per case. No training of the engine. | SHAP or LIME (e.g. shap, lime) | Publishable “interpretability” angle; no model training. | 1–2 weeks |

**Thesis angles (pick one):**
- “We integrated an LLM to generate natural-language explanations and what-if answers from the engine output, without training on clinical data.”
- “We implemented RAG over stroke guidelines so that evidence is retrieved and displayed at the point of decision.”
- “We represented the CDSS input and output in FHIR, demonstrating interoperability-ready architecture.”
- “We verified critical decision properties using property-based testing and formal invariants.”
- “We used SHAP to explain the engine’s recommendations per case, supporting interpretability without training.”

---

## Suggested combinations (pick one or two)

- **Clinical depth:** **§1 TNK + §1 CTP** — extend the clinical model (TNK, CTP numbers); thesis = "extensible, guideline-complete pathway."
- **Risk/outcome:** **§2 Good outcome + §2 SICH** — outcome and risk next to the recommendation; thesis = "supporting shared decision-making with quantified risk."
- **Imaging:** **§3 Automated ASPECTS** (or **§3 Prehospital triage**) — one big new capability; thesis = "from imaging/triage to recommendation."
- **Usability and evidence:** **§4 What-if + §5 Key drivers** — great demo and clear "why"; thesis = "interpretable, explorable CDSS."
- **Guidelines:** **§4 Versioned guidelines + §5 Citation per criterion** — multi-guideline, evidence-transparent; thesis = "configurable, evidence-based CDSS."
- **New tech, no training:** **§6 LLM explanations** or **§6 RAG over guidelines** or **§6 FHIR** — modern stack, no model training or large cohorts.

---

## One-paragraph summary for your advisor

> "I'd like to **build something further** rather than only evaluation studies. Options I'm considering: **(1)** extending clinical pathways — e.g. Tenecteplase (TNK), CT perfusion–based selection, or a hemorrhagic stroke pathway; **(2)** adding outcome and risk prediction — good outcome probability, SICH risk — alongside the recommendation; **(3)** imaging/ML extensions — e.g. automated ASPECTS or prehospital triage; **(4)** versioned guidelines and what-if exploration in the UI; **(5)** explainability (key drivers) and evidence traceability (citation per criterion); **(6)** new technology without model training — e.g. LLM-generated explanations, RAG over guidelines, FHIR interoperability, or SHAP explainability on the engine. I want to avoid training models (no large cohorts). I'm leaning toward [your pick] because [reason]. Does that fit the Masters scope?"

---

## Next step

Pick one direction (or a combo), then we can break it into tasks and implement. If you say e.g. "TNK + key drivers" or "good outcome + SICH risk," the next step is to sketch the data model and engine changes and add it to PROGRESS.md.
