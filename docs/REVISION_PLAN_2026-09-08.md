# Revision plan — supervisor round 2 (8 September 2026)

Comments: `docs/SUPERVISOR_COMMENTS_2026-09-08.md` (55 annotations).
Annotated source: `Thesis_Kruger_condensed_2026-08-17.pdf`.

Ngxande's instruction, in order:
1. Attend to the comments and make the changes.
2. Do a final run — proofread everything, fix flow of ideas where unclear.
3. Have a critical reader proofread; fix what they find.
4. He does a final run, then discussion.

## Decisions taken

| Decision | Choice |
|---|---|
| Deadline | None fixed. Sequence for quality. |
| Scope | Self-apply his eight themes to Ch 5 and Ch 7, which drew zero comments. |
| Contested cuts (#35, #41, #43) | Comply, but retain the minimum grounding each RQ and theme needs. Record reasoning for the discussion. |
| RQ5 (#17) | Split into RQ5 (detection accuracy + external generalisation) and RQ6 (domain adaptation + uncertainty). |
| Acronym links (#10) | Targeted `\hyperref` anchors into `front/abbreviations.tex`. Not the `glossaries` package — too invasive at 245 pages with a working CI build. |

## Why this order

Roughly a fifth of Chapter 2 is deleted or merged in Phase 1. Polishing sentences before
that is wasted work. Demolish and rebuild, then run mechanical passes over what survives,
then read for flow.

---

## Phase 1 — Structural (15 comments)

Deletions, merges and moves. Changes what text exists.

### Chapter 2 — collapse §2.4 (#41, #37, #38, #39, #40)

`chapters/02-fundamentals.tex`, §2.4 Related Work spans lines 358–581.

Merge §2.4.1–§2.4.4 (lines 363–464, 102 lines) into **one** subsection,
*Delivering Stroke Care at a Distance*, ~1.5 pages, framed as he asked in #38–39:
what work was done, by which method, with what result.

| Source | Retain (grounds) | Cut |
|---|---|---|
| §2.4.1 Telestroke (363–421) | Hub-and-spoke; drip-and-ship vs mothership (Ch 5 transfer engine, Ch 6); the three commercial systems (§5.12) | Consultation walk-through; TAM/UTAUT/RE-AIM paragraph |
| §2.4.2 Prehospital scales (422–446) | Table 2.1; the three properties shaping the triage engine (RQ4) | Per-scale narrative |
| §2.4.3 Transfer (447–455) | Holodinsky time-benefit model; SA transfer times (RQ2) | — |
| §2.4.4 Mobile health (456–464) | PWA rationale; the three browser APIs; device landscape (RQ3) | — |

§2.4.5 Machine Learning for Stroke Imaging (465–554) is kept as written — he approved it
as the model — and renumbers to §2.4.2.

### Remaining Phase 1 items

- **#35** §2.3.2 Stroke Care in South Africa (346–357) → one short paragraph.
  *Note for the discussion: this reads as repetition because round one moved that material
  into the Ch 1 problem statement at his request.*
- **#34** §2.3.1 Reperfusion Therapy (324–328) → condense; currently trial-by-trial.
- **#43, #44** §2.4.6 Regulation (555–563) → trim; cut the FDA paragraph (US-specific).
  Retain the IEC 62304 and SAHPRA sentences that Theme 3 rests on.
- **#33** §2.2.1 CT for Stroke Imaging (256–260) → fold into §2.2 as one sentence.
- **#45** §2.4.7 "How This Thesis Addresses the Gaps" (577–581) → **merge into Ch 7 §7.6
  Summary of Contributions**, which already covers the same three themes. Not a new section.
- **#49** Ch 3 §3.1.1 Dataset Loading (`03-*.tex` 16–20) → absorb into §3.2.1; drop subsection.
- **#52** Ch 4 §4.4.4 "Figures" (`04-*.tex` 183–222) → retitle or absorb into §4.4.
- **#54** Near-blank p.92 → remove.
- **#55** Ch 6 §6.2.10 SA Deployment Considerations → reduce; not core CS content.

Net: ~90 lines out of Chapter 2 before Phase 2 adds back.

---

## Phase 2 — New material (22 comments)

### Chapter 2 — ML fundamentals (#25, #26, #27, #28, #29, #30)

The largest write. §2.1.3 Training Deep Networks (96–156) opens straight into transfer
learning, which is why he says *"it's not connecting"*.

- **#25** New opening: what training is — forward pass, loss, backpropagation, gradient
  descent, epochs and batching, how data is loaded — so transfer learning arrives as a
  consequence. He notes explicitly: models are trained from scratch on large datasets,
  then fine-tuned.
- **#26** Optimisers (125–129): definition, purpose, SGD update rule, before Adam/AdamW.
- **#27** Learning-Rate Scheduling (130–139): purpose sentence.
- **#28** Data Augmentation (140–151): importance, and when it should be applied.
- **#29** Regularisation and Early Stopping (152–156): why regularisation is needed; what
  early stopping is.
- **#30** §2.1.4: disambiguate "classifiers" — say which kind.

This subsection roughly doubles. It is the one place he wants more, not less.

### Chapter 1 (#2, #4, #5, #12, #13, #14, #17)

- **#2** How stroke incidence is currently captured and reported, and the turnaround time.
- **#4** Then reframe the pivot as "mobile technology offers an opportunity…".
- **#5** Acknowledgements page, including CHPC.
- **#12** G2 "Transfer-blind treatment logic" — unclear; state what it means and how the
  work addresses it.
- **#13** G5 "Tools that assume infrastructure the setting lacks" — rephrase.
- **#14** G6 — address whether specialists must be involved in setting guideline logic.
- **#17** Split RQ5 → RQ5 + RQ6. See *Tracked consequences* below.

### Chapter 2 clarity (#20, #24, #32)

- **#20** "the background for both" — name both.
- **#24** EfficientNet: define α, β, γ as φ is defined.
- **#32** "In neuroradiology three window settings are standard: brain, subdural and bone."

### Chapter 3 (#46, #47, #48)

- **#46** Pipeline diagram for §3.1, with the text discussing it.
- **#47** How ResNet-50 / DenseNet-121 / EfficientNet-B3 were modified from their original
  designs for this task.
- **#48** How the classical classifiers were trained.

### Chapter 4 (#50, #51, #53)

- **#50** Justify the DWI × ADC third channel. He highlighted the exact sentence conceding
  no prior work validates it and no ablation was run. Either make a real argument or run
  the ablation.
- **#51** Opening paragraph for §4.4 Results.
- **#53** Opening paragraph for §4.5 Analysis and Lessons Learned.

---

## Phase 3 — Horizontal passes (18 comments)

Run over the whole thesis, Ch 5 and Ch 7 included, so Phase 4 is absorbed here.

### Citations (#3, #9, #11, #22, #23, #36)

- #3 "are unknown" (Ch 1) — cite.
- #9 "The reason lies in how acute stroke care is currently delivered" — cite.
- #11 Brainomix and Viz.ai — footnote.
- #22 "Networks pretrained on ImageNet transfer well to radiology…" — cite.
- #23 Fig 2.1 and #36 Fig 2.2 are **both TikZ, drawn by the author**. Fix is a provenance
  line in each caption; Fig 2.2 notes the hub-and-spoke model is after Schwamm et al.

### Sentence length (#1, #8, #15, #16, #18, #19, #21, #31)

223 sentences run to 45+ words. Triage by length: split everything over ~60 words,
review the 45–60 band, leave the rest.

| Chapter | 45+ word sentences | Rate |
|---|---|---|
| 2 — Fundamentals | 87 | 24% |
| 5 — Decision Engines | 53 | 10% |
| 7 — Conclusion | 34 | 20% |
| 6 — Platform | 23 | 5% |
| 3 — Haemorrhagic | 13 | 4% |
| 1 — Introduction | 7 | 7% |
| 4 — Ischaemic | 6 | 5% |

Worst: 174 words (§2.4 domain adaptation). Second: 166 words, the Theme 1 contributions
paragraph in Ch 7.

### Abbreviations (#6, #7, #10, #42)

- Add `\label` anchors to each entry in `front/abbreviations.tex`.
- At first use of each acronym: full name, then `\hyperref` the abbreviation to its anchor.
- #6 CT, #7 MRI, #10 AI specifically named; apply to all ~40.
- **#42** Terminology rule: use *machine learning* for the methods; reserve *AI* for quoting
  others, commercial products, and regulatory categories (SaMD, "AI-assisted"). Then sweep.

---

## Phase 4 — Self-applied to Ch 5 and Ch 7

He commented on neither. That reflects where his reading thinned, not approval:
45 of 55 comments fall in the first 39 pages.

- Sentence-length pass (in Phase 3): Ch 5 has 53, Ch 7 has 34.
- Clinical density: Ch 7 §7.3 Clinical Implications, and §7.8 Future Work's cost models and
  DHIS2 integration — the same "not core CS" objection as #55.
- §7.4 Relationship to Existing Literature partly restates Ch 2; recheck after §2.4 collapses.
- Section intros where missing, per #51 and #53.

## Phase 5 — Proofread and flow

His second instruction. Full read for flow of ideas, chapter transitions, and consistency
after everything above. Rebuild and check the PDF.

## Phase 6 — External reader

His third instruction. Brief them to be critical, not kind. Fix what they find, then hand
back to him.

---

## Tracked consequences

- **RQ5 split** propagates to: Ch 1 §1.3 objective mapping (objective (ii) now maps to RQ5
  and RQ6), §1.4 ("five research questions" → six, and the closing mapping paragraph),
  Ch 7 §7.7 Research Questions Revisited, and the abstract if it enumerates them.
- **Moving §2.4.7 to Ch 7** will break `\ref`s — chase them after the move.
- **§2.4 renumbering** (2.4.5 → 2.4.2 etc.) breaks cross-references from Ch 3–7.
- **Page budget**: Ch 2 cuts (~90 lines) roughly offset by the ML fundamentals expansion.
  Expect 245 pages ± 5.
- **Build**: CI builds the thesis PDF on `thesis/**` changes. Keep it green.

## Risks

- The §2.4 collapse is the single largest change and touches three RQs. If the merged
  section under-grounds RQ2/3/4, the fix is sentences, not sections — resist regrowing it.
- #50 (DWI × ADC) may need an actual ablation run, not just prose. That is the only
  comment requiring new experimental work.
