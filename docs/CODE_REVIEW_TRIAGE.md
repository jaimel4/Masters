# Code Review Triage — 2026-04-22

Sources: parallel read-only audits (webapp-developer, ml-engineer) + inline cross-cutting inspection.
Baseline: `pytest tests/ -q` → **1545 passed**, **89% coverage**; `black --check` clean; `ruff` → 4 auto-fixable C420 in tests only.

Scope this pass: `src/stroke_engine/` + `experiments/ml_training/`. Thesis + notebooks deferred.

## P0 — correctness / safety (fix before anything ships)

| # | File:line | Finding | Owner |
|---|-----------|---------|-------|
| P0-1 | `experiments/ml_training/datasets.py:291,317` | `PatientID = SOPInstanceUID[:6]` is **not** a valid patient ID — RSNA SOPs are per-slice UIDs whose first 6 hex chars do not correspond to patient. `create_splits()` therefore groups by a prefix that conflates distinct patients. Kaggle training used the authoritative `rsna_patient_splits.csv` (built from real `dcm.PatientID` in `split-cache/build_notebook.py`) so reported AUROCs are fine, but local `train_deep.py:599` + `train_baselines.py:322` silently inherit the bug and produce inflated CIs. Fix: require the canonical split CSV as input; remove the `[:6]` fallback. | ml-engineer |
| P0-2 | `src/stroke_engine/api/dependencies.py:183` | CSRF cookie sets `secure=False` unconditionally; token transmitted over plain HTTP in any deployment. | webapp-developer |
| P0-3 | `src/stroke_engine/api/routes/auth.py:154-157,185-188` | Session cookies (`user_role`, `user_name`, …) set with `httponly=True` but no `secure=` or `samesite=` flags. | webapp-developer |
| P0-4 | `src/stroke_engine/ui/middleware.py:82-129` + `api/main.py` | `RoleAccessMiddleware` defined but **never registered** via `app.add_middleware(...)`. All /spoke/ /hub/ role gating falls to per-handler cookie checks. | webapp-developer |

## P1 — clear bugs / drift

| # | File:line | Finding | Owner |
|---|-----------|---------|-------|
| P1-1 | `src/stroke_engine/api/routes/telestroke.py:44-45,96-105` | WS router has no `get_current_user` router-level dep; `authenticate_websocket()` falls through to no-auth when `api_key_enabled=False` (default), and API-key branch trusts caller-supplied `?role=` query string (any role claimable). | webapp-developer |
| P1-2 | `src/stroke_engine/api/routes/telestroke.py:1038-1065` | `POST /sessions/cleanup/abandoned` is any-authenticated-user — a paramedic role could trigger bulk state mutation. Needs `require_role("specialist")` or an internal token. | webapp-developer |
| P1-3 | `src/stroke_engine/db/repository.py:554-633` | `update_with_lock()` omits all 9 outcome fields (`outcome_90day_mrs`, `outcome_mortality`, `outcome_sich`, …) that `update()` writes. Calling it after `report_outcomes` silently clobbers outcome data. | webapp-developer |
| P1-4 | `src/stroke_engine/api/routes/telestroke.py:623-630` | `run_engine_on_session` builds `StrokeCase` with only `nihss` + `ich_detected` — onset time, ASPECTS, BP, labs, anticoagulation all ignored. Fix: load full case from `CaseRepository` via `session.case_id`. | webapp-developer |
| P1-5 | `src/stroke_engine/ui/static/js/notifications.js:281-293` | `banner.innerHTML = ...${content.title}...${content.body}` on WebSocket-sourced payload — stored XSS vector if server ever echoes attacker content. Use `textContent` / `createElement`. | webapp-developer |
| P1-6 | `src/stroke_engine/ui/static/js/chw-app.js:17` + `api/routes/chw.py` | Hardcoded `CHW_PIN = '1234'` in shipped JS; server `/api/v1/chw/screen` has no PIN check and no auth. Any client can POST CHW patient data. | webapp-developer |
| P1-7 | `experiments/ml_training/train_deep.py:92,314,651` | `FocalLoss` / `train()` / CLI all default `label_smoothing=0.0` — contradicts §6.2 "label smoothing 0.1" entry. Either make 0.1 the default for focal, or at minimum warn when focal is used with 0. | ml-engineer |
| P1-8 | `experiments/ml_training/train_deep.py:214` | `train_one_epoch(grad_clip_max_norm=0.0)` differs from wrapper default `1.0`. Direct callers (notebooks) silently get no clipping. | ml-engineer |
| P1-9 | `src/stroke_engine/ml/federated.py:425` | `DPSGDWrapper.step` applies `clip_grad_norm_` to aggregated gradient, not per-sample. Formal DP-SGD (Abadi 2016) requires per-sample clipping for the reported ε bound to hold. Document as approximation or implement per-sample clipping (Opacus / `torch.func.grad`). | ml-engineer |
| P1-10 | `src/stroke_engine/ml/federated.py:343-348` | `aggregate_fedbn` aggregates BN params across clients — FedBN's design is to leave BN local per client. Current behaviour is FedAvg-with-BN, not FedBN. | ml-engineer |
| P1-11 | `src/stroke_engine/ml/uncertainty.py:89-103` | `mc_dropout_predict` restores `was_training` state only on the happy path. If a forward pass raises, dropout stays enabled on the caller's model. Wrap forward loop in `try/finally`. | ml-engineer |
| P1-12 | `experiments/ml_training/evaluate.py:92-95` | `compute_auroc_with_ci(patient_ids=None)` silently falls back to slice-level bootstrap without `warnings.warn`. | ml-engineer |
| P1-13 | `src/stroke_engine/ui/routes.py:337,421,747,1013,1073` | 5 × `except Exception: ...` blocks swallow errors silently in UI routes. | webapp-developer |

## P2 — polish / lower priority

| # | File:line | Finding | Owner |
|---|-----------|---------|-------|
| P2-1 | `src/stroke_engine/ml/models.py:103,148` + `ml/ich_model.py:203,220` | `torch.load(..., weights_only=False)` (default) — pickle RCE risk if checkpoint ever sourced from untrusted URL. | ml-engineer |
| P2-2 | `src/stroke_engine/api/main.py:84-90` | CORS `allow_origins=["*"]` + `allow_credentials=True` in debug mode. Browser will reject, but intent is unsafe. | webapp-developer |
| P2-3 | `src/stroke_engine/api/main.py:183-196` | Debug-mode global exception handler leaks `str(exc)` to clients. | webapp-developer |
| P2-4 | `src/stroke_engine/api/routes/auth.py:23-90` | `DEMO_ACCOUNTS` with password `"demo"` always active when Supabase env vars absent. Gate behind `settings.demo_mode`. | webapp-developer |
| P2-5 | `src/stroke_engine/db/models.py` | No composite indexes declared (`(status, initiated_at)` on sessions, `(case_id, created_at)` on decisions). Memory claims 7 composite indexes — likely only at Alembic migration level, not ORM. Verify. | webapp-developer |
| P2-6 | `src/stroke_engine/ui/static/js/chw-app.js:471-487` | `submitScreening()` → `/api/v1/chw/screen` without auth or CSRF (endpoint is under `/api/`, CSRF-exempt). | webapp-developer |
| P2-7 | `src/stroke_engine/ui/static/sw.js:33` | Install log says `v1`, `CACHE_NAME='stroke-triage-v2'`. Cosmetic. | webapp-developer |
| P2-8 | `src/stroke_engine/api/routes/telestroke.py:880-881` | `complete_session` divides with `session.initiated_at` without `None` guard. | webapp-developer |
| P2-9 | `src/stroke_engine/ui/static/js/toast.js:171` | Uses innerHTML-based string escape (fragile). | webapp-developer |
| P2-10 | `experiments/ml_training/datasets.py:375-379,525-529` | Corrupt-DICOM try/except returns silent zero image / empty slice list. Log + count instead. | ml-engineer |
| P2-11 | `experiments/ml_training/evaluate.py:302-319` | `delong_test` uses O(n_pos × n_neg) nested loop + possibly-wrong SE formula. Vectorise with numpy outer. | ml-engineer |
| P2-12 | `src/stroke_engine/ml/uncertainty.py:405-408` | Mondrian conformal: when per-class positives are very small, threshold clamps to max score → always positive. Add min-n guard. | ml-engineer |
| P2-13 | `src/stroke_engine/ml/ich_inference.py:239` | `is_ready()` always True regardless of weights loaded (demo-mode). Misleading for `/ml/status`. | ml-engineer |
| P2-14 | `src/stroke_engine/ml/inference.py:54` | Stray `print(f"LVO probability: ...")`. | ml-engineer |
| P2-15 | `src/stroke_engine/ui/static/js/telestroke-hub.js:317` | `facilityName: 'Spoke Hospital' // TODO`. | webapp-developer |
| P2-16 | `src/stroke_engine/ui/static/js/notifications.js:190` | Placeholder icon URL. | webapp-developer |
| P2-17 | `src/stroke_engine/api/main.py:58` | `# TODO: Load ML models` — stale comment, lazy loading in services supersedes. | webapp-developer |
| P2-18 | Ruff | 4 × C420 dict-comprehension → `dict.fromkeys` in `tests/decision/test_decision_theory.py:114,191,193,197`. Auto-fixable. | code-quality |

## Verified clean (no action)

- Pydantic v2 throughout (`field_validator`, `model_validator`)
- Transfer engine ICH safety at `transfer.py:111-125`
- WS route order: `hub-feed` declared before `{session_id}` at `telestroke.py:178-216`
- All hub/spoke templates extend `base.html` (disclaimer at line 324)
- All decision engine thresholds read from `clinical_parameters.yaml` via `get_threshold()`
- No `thrombolysis_only` enum leakage
- All production `.py` parse without syntax errors
- Jitsi password uses `secrets.choice` over 36-char alphabet
- Service worker DLQ max-3-retries correctly implemented
- Jinja2 autoescape on; DB layer parameterised (no f-string SQL)

## Counts

- **4 P0** (2 auth/CSRF, 1 middleware registration, 1 ML split integrity)
- **13 P1** (5 auth/WS/outcome data, 4 ML training defaults + DP-SGD, 4 silent error swallow / XSS / CHW PIN)
- **18 P2**
- **35 findings total**

## Suggested next step

Fix P0s as a single focused session (ml-engineer for P0-1, webapp-developer batched P0-2/3/4). Re-run `pytest` + `ruff` + Playwright e2e smoke after. Defer P1/P2 to follow-up sessions.
