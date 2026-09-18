# Master Status — Stroke Decision Support System

**Last updated**: 2026-05-26 (session 43)

---

## 1. Project Identity

| Field | Value |
|---|---|
| **Title** | A Telestroke Decision Support System for South Africa |
| **Degree** | MSc Computer Science, Stellenbosch University |
| **Student** | Jaime Kruger (jaimelkruger@outlook.com) |
| **Supervisor** | Dr Mkhuseli Ngxande |
| **Repo** | `git@github.com:jaimel4/Masters.git` (branch: `main`) |
| **Stack** | Python 3.11+, FastAPI, SQLAlchemy, PostgreSQL (Supabase), Jinja2, PyTorch, Docker, Vercel |
| **Tests** | 2019 passing, ~90% coverage |
| **Source** | ~19,200 lines Python across `src/stroke_engine/` |
| **Thesis** | 11 chapters, ~5,500 lines LaTeX, 230 bib entries, 46 figures |

---

## 2. What's Done (everything completed across 39 sessions)

### Application
- 5 decision engines: standard tPA/EVT, triage, transfer, screening, follow-up + CHW screening (6th)
- Telestroke platform: spoke (mobile) + hub (desktop), WebSocket real-time, Jitsi video, CT viewer
- Offline PWA triage: service worker + IndexedDB + background sync + DLQ
- CHW mobile tool: 4-language i18n, PIN auth, FAST-based 4-tier referral, mimic detection
- Auth: Supabase JWT + CSRF double-submit cookie + API key fallback
- Analytics: KPIs, benchmarking, SPC, Plotly.js dashboard, 7 endpoints
- Database: PostgreSQL on Supabase, Alembic at head (3 migrations)
- Deployment: Vercel + Docker (Dockerfile + docker-compose)
- Formal decision theory: EU maximisation, VOI, DCA, MDP (1200 states), cost-effectiveness (ZAR)

### ML Experiments (all complete)
| Pipeline | Best Model | AUROC | External |
|---|---|---|---|
| ICH detection (RSNA 752K) | DenseNet-121 | 0.975 [0.974, 0.976] | CQ500: 0.832 |
| ICH detection | EfficientNet-B3 | 0.974 [0.973, 0.975] | CQ500: 0.833 |
| ICH detection | ResNet-50 | 0.973 [0.972, 0.974] | CQ500: 0.856 |
| ICH deep ensemble (4-seed) | DenseNet-121 | 0.973 | CQ500: 0.839 |
| Ischaemic (ISLES 250) | ResNet-50 | 0.776 slice / 0.811 patient | — |
| Outcome (IST 19,435) | Logistic Regression | 0.786 [0.769, 0.803] | — |

### Domain Adaptation (DenseNet-121 → CQ500, study-level)
| Method | CQ500 AUROC | vs Baseline |
|---|---|---|
| Baseline (no adaptation) | 0.832 | — |
| **CORAL** | **0.842** | **+1.0 pp** |
| DANN | 0.822 | -1.0 pp |
| TENT / CoTTA | 0.832 | 0.0 pp |
| SHOT | 0.795 | -3.7 pp |
| Finetune N=100 | 0.795 | -3.7 pp |

### Federated Learning
| Config | Rounds | Best AUROC | Notes |
|---|---|---|---|
| FedAvg α=0.5 (baseline) | 5/10 | **0.9776** | Within centralised CI [0.974, 0.976] |
| FedAvg α=1.0 (near-IID) | 5/10 | **0.9779** | Minimal heterogeneity penalty |
| FedAvg α=10.0 (near-IID) | 4/10 | **0.9779** | Matches α=1.0; near-IID ceiling |
| FedAvg α=0.1 (extreme) | 5/10 | 0.9739 | -3.7 pp from baseline; client 1 zero-sample |
| FedProx α=0.5 | 5/10 | 0.9773 | Proximal term adds marginal stability |
| FedBN α=0.5 | 5/10 | 0.9741 | BN divergence hurts; final round drops to 0.9645 |
| FedAvg DP nm=0 (clip only, BN) | 4/10 | 0.9776 | Clipping alone costs nothing |
| DP-SGD σ=0.5 (GN) | 5/5 | 0.7813 | ε≈4.6, full data |
| DP-SGD σ=1.0 (GN) | 5/5 | 0.7736 | ε≈4.6, full data |
| DP-SGD σ=2.0 (GN) | 5/5 | 0.7666 | ε≈4.6, full data |

- All non-DP configs: 5 clients, Dirichlet non-IID, walltime-killed at 4-5/10 rounds
- DP configs: 5 clients, 5 rounds, full data, GroupNorm + gradient clipping + Opacus noise
- Privacy cost: ~20 pp (0.978→0.78), dominated by BN→GN conversion, not noise level

### Deep Ensemble (4-seed DenseNet-121)
- RSNA test: ensemble AUROC **0.9730**, per-seed range [0.9635, 0.9704]
- CQ500 study-level: ensemble AUROC **0.8387**, per-seed range [0.8145, 0.8470]
- Mean inter-seed disagreement: 0.096, max: 0.372

### Uncertainty Quantification
- Dual-head DenseNet-121: aleatoric + epistemic decomposition (T=20 MC Dropout)
- Aleatoric dominance: 99.4% of total variance; 6× higher on incorrect predictions
- Selective prediction: 80% coverage → 99.1% accuracy, sensitivity 98.9%
- Mondrian conformal prediction: per-subtype coverage guarantees
- MC propagation through decision engine: confidence tiers, abstention, specialist flagging

### Conference Papers (session 39)
- AfricAI 2026 — FL + DA for African deployment (13pp LNCS)
- DeCaF 2026 — Federated ICH detection, MICCAI FL workshop (12pp)
- SACAIR 2026 — **replaced**: the DA-comparison draft duplicated the accepted AfricAI paper and was archived (`papers/sacair2026/_da_draft_archived/`). Current submission is "Knowing When to Defer": uncertainty propagation → recommendation stability → three-tier deferral (15pp body + 2pp refs, LNCS). **With advisor as of 6 Aug 2026.**
- UNSURE 2026 — UQ selective prediction, MICCAI UQ workshop (12pp)
- SWITCH+ 2026 — **ACCEPTED** (9 Aug 2026), submission #3, "Machine Learning for Stroke Outcome
  Prediction: Comparing Tabular Models to Clinical Scores on IST". OpenReview:
  https://openreview.net/forum?id=kC4wxd5a5z · contact miccai.switch@gmail.com. MICCAI 2026 workshop,
  so second accepted paper at Strasbourg alongside AfricAI.

### Thesis
- All 11 chapters written (Ch1–Ch11)
- §6.14 UQ, §6.15 DA, §6.16 FL results sections written with full CHPC results
- §8.16 Formal Decision Theory (EU/VOI/DCA/MDP/cost-effectiveness)
- 230 bib entries, all verified (no fabrications)
- Systematic reviewer audit: 16 MAJOR + 8 MEDIUM issues fixed (session 38)
- De-AI language pass complete on all new content

---

## 3. What's Left

### Thesis Writing (no blockers)

| # | Task | Effort |
|---|---|---|
| 0 | Round-one condensing (71 items, 17 Aug) and round-two revisions (55 items, 8 Sep) — **both done**; see `docs/SUPERVISOR_COMMENTS_2026-09-08.md` and `docs/REVISION_PLAN_2026-09-08.md` | — |
| 1 | **Phase 6: external critical reader.** Ngxande asked for a third party to proofread and criticise before he does his final run. Needs a reader lined up and the current PDF sent | Jaime |
| 2 | Fix whatever the external reader raises, then return to Ngxande for his final pass and the discussion he asked for | TBD |
| 3 | Sentence-length and de-AI passes — **done 17 Sep** (no sentence of 45+ words remains) | — |

### Production Testing (optional, blocked: Supabase paused)

| # | Task | Effort |
|---|---|---|
| 2 | Phone-as-spoke + laptop-as-hub latency test — WebSocket latency, offline sync delay, door-to-decision time | ~1h |
| 3 | Document results for Ch9 §9.9 and Ch10 | 30 min |

### CHPC-Dependent (needs SSH to lengau)

All CHPC experiments complete. No outstanding jobs.

### Optional Experimental Extensions (not required for submission)

These would strengthen the thesis but are not blocking submission:

- Phase D/E UQ experiments: MC pass ablation (10/20/50), per-subtype uncertainty, failure mode grid, computational cost benchmarks
- DA extensions: per-subtype before/after, ECE analysis, data efficiency curves, simulated SA scanner shift, clinical impact (208 cases through decision engine)
- FL extensions: privacy-accuracy tradeoff plots, per-hospital fairness, convergence curves for FedProx/FedBN, POPIA mapping table

---

## 4. Chapter Status

| Ch | Title | Status |
|---|---|---|
| 1 | Introduction | Done |
| 2 | Foundations of Deep Learning | Done |
| 3 | Brain Imaging and Preprocessing | Done |
| 4 | Stroke Pathophysiology and SA Context | Done |
| 5 | Related Work | Done |
| 6 | Haemorrhagic Stroke Detection | Done (§6.14 UQ + §6.15 DA + §6.16 FL) |
| 7 | Ischaemic Stroke Detection | Done |
| 8 | Clinical Decision Support Engines | Done (§8.17 UQ-aware decisions) |
| 9 | The Telestroke Platform | Done (screenshots captured) |
| 10 | Architecture and Deployment | Done (screenshots captured, schema diagram generated) |
| 11 | Conclusion | Done |

---

## 5. Key Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Database | PostgreSQL on Supabase | Free tier, managed, real-time subscriptions |
| Deployment | Vercel (free plan) | Serverless, HTTPS, no infra management |
| Real-time | WebSockets (custom) | Full control over session lifecycle |
| Video | Jitsi Meet (iframe) | No server needed, open source |
| ML framework | PyTorch + torchvision | ResNet-50/DenseNet-121 pretrained models |
| Thesis structure | 11 chapters (Faure model) | One chapter one job, theory before building |
| Offline | Service worker + IndexedDB | PWA works on mid-range Android with intermittent 3G |
| Training platform | CHPC Lengau (V100/A100) | Only platform with reliable GPU access |
| DA target | CQ500 (322 studies) | Only freely available external ICH dataset |
| FL simulation | Dirichlet α=0.5, 5 clients | Standard non-IID simulation from literature |

---

## 6. Key Commands

```bash
source .venv/bin/activate
pytest tests/ -v                                        # All 2019 tests
pytest tests/ -v --cov=src/stroke_engine                # With coverage
ruff check src/ tests/                                  # Lint
black src/ tests/                                       # Format
uvicorn src.stroke_engine.api.main:app --reload          # Start server
docker-compose up --build                               # Full stack
export PATH="/Library/TeX/texbin:$PATH" && latexmk -pdf thesis/main.tex  # Thesis PDF
```

---

## 7. Dropped Paths (do not revisit)

- **GCS as training platform** — GCP free-tier blocks all GPU VMs
- **Kaggle for DA/FL training** — every attempt ERRORed on integration seams; eval-only is reliable
- **Deep ensemble seed 456** — Kaggle 500 errors on all slug variants; 4-seed plan of record
- **DANN v4/v5 on Kaggle** — dropped, CHPC job 7262288 is the DANN run of record

---

## 8. Session History (condensed)

| Session | Date | Summary |
|---|---|---|
| 1–9 | Mar 19–Apr 2 | Infrastructure, telestroke platform, thesis restructure, 5-agent audit, PhD roadmap |
| 10–15 | Apr 8–10 | Screening ML, decision engine hardening, sensitivity analysis, security fixes, 1083 tests |
| 16–22 | Apr 13–21 | UQ implementation (MC Dropout/TTA/conformal/propagation), DA literature + CORAL, FL module + tests, CHW tool, formal decision theory. 1545 tests. |
| 23–28 | Apr 21–28 | Kaggle runs (aleatoric, seeds, CQ500 eval), CHPC onboarding, supervisor feedback, thesis background gaps filled. |
| 29–30 | Apr 29–May 5 | Five DA methods implemented (CORAL/DANN/SHOT/TENT/CoTTA) + 251 tests. GCP/GCS setup. Aleatoric eval complete. §6.14 UQ written. |
| 31–35 | May 6–11 | CHPC training: DA + FL jobs queued, per-epoch checkpoint fix, Kaggle DA dropped, all DA jobs submitted. |
| 36 | May 13 | CORAL 0.842, DANN 0.822 — first results pulled from CHPC. |
| 37 | May 14 | All DA complete (10 jobs). FL FedAvg failed on code bug. |
| 38 | May 18 | FL FedAvg fixed + COMPLETE (0.9776). Thesis audit (24 fixes). §6.15 DA + §6.16 FL written. |
| 39 | May 19 | 4 conference papers drafted + review-hardened. MASTER_STATUS rewritten. §8.17 UQ-aware decisions written. Ch1 scope paragraph added. 4 thesis figures generated. Screenshots blocked (Supabase paused). CHPC: ensemble eval pulled (0.9730/0.8387), FL sweep 6/9 configs. Examiner critique response: guideline consistency, 7 overclaiming fixes, Afrikaans abstract written, contribution hierarchy clarified, inline limitations added, ensemble + FL sweep results incorporated into Ch6/Ch11, reproducibility params added, de-AI pass. |
| 40 | May 20 | Supervisor PDF annotations extracted (PyMuPDF) — 9 comments on Ch1-Ch2 (3 fixed: sentence split, age range, "both figures" clarified; abbreviations page already exists). Dual-model examiner review (Opus 4.7 + o3): both say Pass with Major Corrections, corrections are mechanical. Consolidated action document created: `docs/EXAMINER_REVIEW_CONSOLIDATED.md` (3A + 12B + 10C + 13D + 6E items + 14 viva questions). CHPC: FL α=10.0 complete (4/10 rounds, 0.9779) — 7/9 sweep done, 3 DP noise jobs still queued. |
| 41 | May 20–21 | Second-round examiner corrections (Δ-sign, opsomming, captions, terminology). FL DP-SGD: fixed Opacus inplace ReLU bug (nn.ReLU + F.relu monkey-patch), fixed NaN eval crash, fixed walltime (limit_per_client), identified root cause (BN/GN state dict mismatch on global model). |
| 42 | May 26 | FL DP-SGD results complete: σ=0.5→0.7813, σ=1.0→0.7736, σ=2.0→0.7666 (full data, 5 rounds). Root cause of all failures: global model kept BatchNorm while local models were converted to GroupNorm — stale running stats produced NaN at eval. Fix: convert global model to GN at init. Thesis Ch6 updated with DP table + analysis. Ch11 updated (no longer future work). All CHPC experiments now complete. |
| 43 | May 26 | Webapp screenshots captured via Playwright (spoke login/dashboard/session, hub dashboard/session/analytics, CHW screening, Swagger). Database schema ER diagram generated programmatically. Removed 3 unnecessary figure placeholders (docker/vercel/jitsi). Thesis figures added (FL convergence, DA t-SNE, reliability, tornado, cost-effectiveness). Repo cleanup: deleted stale LaTeX artifacts, organised figure-gen scripts, updated .gitignore. README/SETUP rewritten for reproducibility, .env.example added, pyproject.toml author fixed. All 2019 tests pass. |
| 45 | Jun 2–3 | UNSURE review written + paper fixed (W1-W6: decomposition qualified, baseline ratio added, per-subtype coverage, calibration data flow, routing downgraded). AfricAI paper fixed per advisor feedback (12 comments: abstract restructured, related work expanded, Grad-CAM added, CHPC ack, abbreviations expanded). SACAIR paper fixed per self-review (W2-W8: claims scoped, paired bootstrap, hyperparameter provenance, figure caption, DANN reframed). Thesis Phase 1 (8 MAJOR examiner fixes: contribution count, DP ε reported, DA claims downgraded, FL language qualified, RQ partial answer, hyperparameter provenance, stale DP text removed). Phase 2 (22 MODERATE: cross-cutting caveats, Ch6-Ch11 one-liners). Phase 3 (14/16 MINOR: all trivial fixes done, literature search pending). All 3 papers + thesis pushed. |
| 46 | Jul 16 | MIRASOL 2026 **desk-rejected** the telestroke DSS paper (`mirasol2026`, "A Telestroke Decision Support System for Resource-Constrained Settings") as out of scope — it is the only paper of the six with no ML/imaging contribution (systems/PWA paper). Chairs invited resubmission to the upcoming "Africa in AI" NeurIPS Affinity event (CFP not yet released). Other 5 papers unaffected — each is an ML/imaging paper aimed at a scope-matched venue. Action deferred until the Affinity CFP is published. |
| 47 | Aug 5–6 | **AfricAI camera-ready**: 4 meta-review items addressed, de-anonymised, disclosure added, greyscale-safe t-SNE, public code repo created + pushed (`github.com/jaimel4/africai2026-ich-detection`), URL cited in paper, deliverables packaged. Grad-CAM kept colour (colour-online). Outstanding: wet-ink licence + email to africai.org by 15 Aug. **SACAIR**: found the existing `sacair2026` draft duplicated the accepted AfricAI results — SACAIR forbids overlapping submissions, so it was archived, not submitted. Wrote a new paper on selective deferral, built on new experiments (`run_selective_deferral.py`, `run_deferral_analyses.py`, `run_deferral_analyses2.py`). Two review rounds addressed with experiments rather than hedging: stability ≠ correctness (both labelled errors sit at high stability; structural-uncertainty propagation also misses them), tier assignment is threshold-sensitive (52/163 cases change tier across seeds, all in a 0.004 band below the 0.95 cutoff; relocating the cutoff to 0.90 fixes it, a narrow hysteresis band does not), cheaper baselines recover only 55–64% of referrals but N=50 recovers all (N=500 unnecessary), BP noise model added (its absence had hidden the 185 mmHg boundary), correlated-error mode added (negligible effect). Corrected a seed-specific tier split I had reported as a headline. All 22→23 references verified against DOI/PubMed/DBLP (3 real errors fixed). Paper given to advisor 6 Aug. |
| 48 | Aug 9 | **SWITCH+ 2026 accepted** (submission #3, IST outcome-prediction paper) — second MICCAI 2026 acceptance alongside AfricAI. AfricAI License to Publish signed 6 Aug (so that paper is now committed to AfricAI; the "submit elsewhere" option the advisor raised is closed). SACAIR submission prepared: caught that SACAIR review is **double-blind** (required by DHET research-output policy) and built an anonymised version — the named build leaked identity four ways (author block, running head, CHPC acknowledgement, and a footnote URL containing the author's GitHub username). Repo cleanup: 15 superseded review/audit docs removed (recoverable; the two untracked ones were committed first). |
| 49 | Aug 9 | SACAIR submitted via EasyChair (anonymised PDF + source zip; track: Traditional/Data-Driven AI; topics: AI Applications, ML Theory & Methods, KR&R/Symbolic AI). Advisor returned **structural feedback on the thesis**: consolidate 11 chapters to ~7 — Ch3 into implementation, Ch4 into Ch1, Ch6+Ch7 merged as stroke detection, Ch8+9+10 merged. Agreed on the first three; **pushed back on merging 8+9+10** (Ch8 is already 1,433 lines and 18 sections, so the merge is ~2,100 lines ≈ 40% of the thesis, and Ch8 already interleaves design with evaluation). Counter-proposed a three-way split — Decision Engines / Implementation & Deployment / Evaluation — which still reaches 7 chapters. Awaiting his reply, plus confirmation of whether this precedes or follows the settled examiner corrections. |
| 50 | Aug 12 | **AfricAI 2026 camera-ready SENT** to africai.org@gmail.com — bundle contained the camera-ready PDF, LaTeX source, changes summary, and the signed Licence to Publish (pages 1–5; p6 of the form is blank). Corresponding-author field on p1 was initially left blank and was filled before sending. Asked the chairs about remote presentation in the same email. AfricAI is now complete. Outstanding: SWITCH+ camera-ready (logistics not yet received), thesis restructure (awaiting Ngxande's clarification on where old Ch9 lands), and MICCAI early-bird registration closes 17 Aug. |
| 51 | Aug 15 | **Thesis combined 11 → 7 chapters** (`b87b957`), per the agreed plan: old 2+3+4+5 → Fundamentals and Related Work; old 9+10 → Platform Implementation and Deployment; old 6,7,8,11 renumbered to 3,4,5,7. Absorbed chapters demoted one heading level and kept their labels, so all 398 cross-references still resolve; "Chapter~\\ref" rewritten to "Section~\\ref" for demoted labels, including two mixed plural refs. Ch1's *Thesis Structure* section had hard-coded prose listing all eleven old chapters — rewritten against labels so it self-updates. Removed 2 orphaned scratch files and 10 stale `.aux` files from the old filenames. Clean rebuild: 327 pages, 0 errors, 0 undefined refs/citations. Reusable script at `thesis/restructure.py`; PDF for advisor at `thesis/Thesis_Kruger_restructured_7ch_2026-08-15.pdf`. **Condensing is the next pass** — Ngxande reading chapter by chapter to mark cuts for a theoretical-ML internal examiner. |
| 52 | Aug 17 | **SWITCH+ camera-ready completed and sent by email** (the OpenReview revision stage was never opened). Package `papers/switch2026/SWITCH_3/`: paper, source zip (test-compiled in isolation, matches the PDF), signed licence. Addressed all 14 reviewer points. Two changes altered results: grouped permutation importance corrected the feature ranking (age moves 4th→2nd; the old per-column permutation gave `conscious_u` an importance of −0.017, an artefact of shuffling one-hot columns independently), and the abstract/conclusion now state that PLAN and iScore are reimplementations, so the margins are upper bounds. Reference audit found the PLAN entry carried a different paper's authors (it is O'Donnell, not O'Brien), Sandercock2008 had a fabricated co-author, and ASTRAL's 0.85 was mislabelled as external validation when it is internal. **Reverted to single author** after OpenReview showed the submission listed Jaime alone; supervisor credited in acknowledgements. Code released at `github.com/jaimel4/switch2026-outcome-prediction`. SWITCH+ confirmed **online attendance is possible**; MICCAI registration queried on whether one 27 Sept workshop day covers both accepted papers (~EUR230 rather than a trip). |
| 53 | Aug 17 | Advisor returned the 7-chapter PDF with 71 annotations (65 highlights, 6 notes). Extracted with PyMuPDF and grouped per chapter/heading in `docs/SUPERVISOR_COMMENTS_2026-08-17.md`, with a cross-cutting summary at the top. Condensing pass is now the top thesis item in §3. |
| 54 | Aug 17 | **Condensing pass done — all 71 supervisor annotations actioned.** Thesis 327→245 pages, clean build. Ch1: cited problem statement with explicit gaps G1–G6, objectives mapped to gaps, contributions regrouped into 3 themes, visible hyperlinks, 1-para code/data. Ch2: bridge paragraph, CNN intro+history+TikZ figure (2 refs added), per-section summaries removed, clinical sections cut to CS minimum, ML lit review 19→8 pp, gaps tied to G1–G6. Ch3/4: motivations trimmed, thin sections merged, FL list→prose, figures resized; blurry 6-panel ROC figures re-laid 2×3 from the vector PDFs (no raw predictions stored). Ch5: six clinical subsections removed, others condensed, design rationale rewritten around the actual architecture. Ch6: screenshots retaken with Playwright at 2–3× DPR on a local demo instance (scratch venv pinned to frozen fastapi/starlette — the project venv has starlette 1.3 and no torch, so `pytest` there fails at collection); demo-account names anonymised in the app to role labels; auth tests pass. Ch7: summary moved to opening, sections cut to 1–2.5 pp, contributions by theme, RQs brief. PDF for advisor: `thesis/Thesis_Kruger_condensed_2026-08-17.pdf`. Committed and pushed (`aaa7bce`; `24f9168` re-encoded screenshots after the first push shipped a 96 MB PDF — that blob remains in history). |
| 55 | Sep 8 | **Round-two supervisor revisions — all 55 annotations actioned**, in six phases (`docs/REVISION_PLAN_2026-09-08.md`). Ch7, Ch5, appendices and bibliography drew zero comments; verified from the raw /Annots arrays that 45 of 55 fall in the first 39 pages, so his themes were self-applied to the chapters he did not reach rather than treated as approved. Phase 1 structural (15): §2.4 telestroke/scales/transfer/mHealth merged into one subsection, 1801→1039 words; §6.2.10 SA deployment 1784→432; three subsections deleted. Phase 2 content (22): new §2.1.3 "How a Network Is Trained" with the SGD update, purpose paragraphs for optimisers/scheduling/augmentation/regularisation; Ch1 gains how incidence is actually captured and its multi-year turnaround; G2/G5/G6 restated, G6 now conceding that replacing the national guideline needs a specialist panel; RQ5 split into RQ5+RQ6 and propagated; acknowledgements page with CHPC; Ch3 TikZ pipeline diagram plus the architecture modifications and classical training grids (read off `train_baselines.py`, not reconstructed); Ch4 DWI×ADC channel justified on the radiological criterion it encodes, with the missing ablation stated as a limitation. Phase 3 horizontal: 5 citations, `\firstuse` macro expanding acronyms and hyperlinking them to the abbreviations list, AI-vs-machine-learning convention fixed and swept, and **every sentence of 60+ words split — 67 of them**; 45+ word sentences 223→125. Phase 4: 8 section intros, 2 pointer-only subsections folded away, CHW cost/training detail condensed. Phase 5 proofread: 16 straight quotes, URL line-breaking, abbreviations table overflow, 3 wide tables, ICER as a display equation — **zero margin intrusions document-wide**; 2 orphan pages fixed; 6 more subsection intros so no heading is followed directly by a heading. Found and fixed two real errors along the way: the registry section cited a non-existent "International Stroke Trial Registry", and Ch5's label names are not in document order, which had my first draft of a section intro pointing at the wrong subsections. 245→242 pages, clean build throughout. |
| 56 | Sep 17 | **Final sentence-length and de-AI pass; round two merged into main.** Seven parallel editors, one per chapter, split every remaining 45+ word sentence (113) and removed AI-sounding prose; an integrity snapshot confirmed no number, ref, label, formula or code identifier was lost. Reviewing their reports turned up real errors, all fixed: my own Phase 2 RQ5 answer put the classical baselines at chance on RSNA (it was CQ500); Ch1's RQ-to-objective mapping disagreed with Ch7, which still said "five questions"; the abstract and Opsomming said 208 cases and 60 million people (body: 223, 62 million) and omitted the risk-screening engine; Ch2 attributed ASPECTS kappa to Wei 2025 instead of Gupta 2012; Ch6 was checked against the code (six tables incl. `audit_logs`, not `users`; SQLite only in dev; JWT dependency's API-key and header-role fallbacks now disclosed); Ch7's future-work groupings pointed at the wrong subsections and its fine-tuning projection contradicted its own 30–50% assumption. `CLAUDE.md` is stale on two points the code contradicts: there are 6 Alembic migrations, not 3, and the Supabase JWT *is* wired into `get_current_user`. 242 pages, clean build. |
| 57 | Sep 17 | **Reference and claim audit.** All 193 cited entries checked mechanically: 143 DOIs against Crossref/DataCite (title, venue, pages, full author lists incl. given names), the rest against PubMed/OpenAlex; every URL opened. Three references did not exist (Duvekot2023, Wang2025, Holodinsky2022) and were replaced with verified sources (Heldner2013, Ng2017, McTaggart2018); 42 author lists had invented co-authors or given names and were rebuilt from the registry; Bryer is SAMJ 2010 not 2011; Wang2022 is really Guan & Liu; 4 duplicate works merged. Then 183 cited numeric claims checked against abstracts/full text by five checkers and fixed: tPA odds ratios are Hacke 2004 not Emberson; 6.2% sICH is in neither cited source; the chapter's k=0.004/0.002 matched no code; Ch7's EVT 0.46 should be 0.38; Kuo 2019 does not describe window stacking (Chilamkurthy 2018 does, and uses random-forest not max aggregation); RSNA is 3 institutions in US+Brazil; ISLES 3 centres. **Tunkl 2025's supplement lists South Africa among countries WITH telestroke services** (no network named) — thesis now claims only that no public-sector network is documented. Unverifiable 200-neurologist, 82.5% smartphone and ITU 3G/4G figures replaced. Code comments carrying the same misattributions corrected (no values changed). Open for Jaime: repo is PRIVATE though §1.8 says public; confirm public-sector telestroke status; engine values 0.062 sICH and the decay half-lives are author assumptions that clinical_parameters.yaml still attributes to papers. 242 pp, clean build. |
| 58 | Sep 17 | **Second, independent verification.** Fresh registry pass on all cited entries (clean apart from registry-side gaps); eight new checkers re-read the sources for all 277 cited sentences changed today or never checked. Fixed ~150 findings, reading every new source first. Biggest: Ch5 eligibility table vs AHA/ASA 2019 full text (Table 8 not 6; DOAC >48 h is Class III: Harm; glucose >50 is Class I/A; 16-24 h EVT is IIa; NIHSS >=6 is Class I/A); mRS utilities are Chaisinanunkul 2015 not Hong & Saver; ISLES'22 'top team Dice 0.58-0.62' was unsourced (real: DeepISLES median 0.82, de la Rosa 2025); power table recomputed (script's MDE search was broken; 0.13-0.36, pooled 0.82, ~390/group); outcome-model table corrected from abstracts; Tunkl wording made consistent everywhere. Also corrected evidence strings in clinical_parameters.yaml and core/config.py (no value changes; tests unchanged: 730 pass, 8 pre-existing login failures, 20 torch/pydicom collection errors) and rewrote experiments/power_analysis.py to reproduce the table. **For Jaime:** EVT decay settings are internally inconsistent (120-min half-life vs 0.005/min) and both decay faster than HERMES; RACE/LAMS probability bands are uncalibrated; yaml 'BEST Trial (Liu, NEJM 2024)' for basilar EVT is unverifiable; repo still private; public-sector telestroke status to confirm. 245 pp, clean build. |
| 59 | Sep 18 | **EVT decay constants reconciled.** The two decay settings disagreed: `ExpectedUtilityCalculator.EVT_DECAY_HALF_LIFE_MINUTES` 120 min vs the transfer engine's 0.005/min (138.6 min). Standardised on 138.6 min, changing only `decision_theory.py`, so the transfer engine's published results and Figure 8.5 are untouched. Ch5 updated in three places (139-min half-life stated in §8.1.3 and §8.16; residual benefit at 6 h 12.5%->16.5%; the "independent calibration" claim dropped, since the two now agree by construction) and the 4.5-hour transfer cliff is now recorded as a limitation with recalibration against the HERMES curve (~207 min half-life) named as future work. yaml note cross-references the two constants; no values changed. **Also found and fixed:** §8.16 claimed the EU-optimal action satisfies stochastic dominance in 73% of cases; `verify_dominance` actually returns ~19% over 2000 samples (the function is unseeded, so the old figure is not reproducible). Full suite identical before and after (1212 passed, 23 pre-existing failures, 21 torch/pydicom collection errors); 246 pp, 0 overfull boxes, 0 undefined refs. **Still open for Jaime:** decay is still steeper than HERMES by choice; sICH 0.062, RACE/LAMS bands and the yaml's unverifiable BEST-trial citation unchanged; repo still private. |
