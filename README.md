# UniShield: An Adaptive Multi-Agent Framework for Unified Forgery Image Detection and Localization

Final-year research project — Abdul Wali Khan University Mardan (AWKUM)

## Team
- **Sohaib Khattak** — BS Computer Science, AWKUM
- **Asma Zeb** — BS Computer Science, AWKUM
- Supervisor: Dr Hashim Ali

## Current focus: IMDL Tool Scheduling
Following the supervisor's strategy, this repository now focuses on the IMDL (Image Manipulation Detection and Localization) track of UniShield.

For each image, a Tool Scheduler based on **Qwen2.5-VL-3B** decides which **one** detector should run:
- **IML-ViT** — the cheap, non-LLM detector (pixel-level signs)
- **FakeShield** — the expensive, LLM-based detector (semantic/logic errors)

Only one detector runs per image in the final system, to save compute. During experiments, each detector is run exactly once per image and its output is cached, so all comparisons afterwards are done on cached outputs.

Plan:
1. Prompt-only scheduler first.
2. Then QLoRA fine-tuning of Qwen2.5-VL-3B on scheduler labels.
3. Scheduler training pool: Columbia (363), Coverage (200), NIST16 (564) — 1,127 images total. Labels come from comparing IML-ViT vs FakeShield outputs against ground-truth masks (ties go to IML-ViT).
4. Final test sets (never reduced): CASIA1+ (1,720) and IMD2020 (2,424). A 300-image pilot is only the Week 2 Gate 1 check.
5. IML-ViT is retrained with CASIA2 authentic images; FakeShield is used pretrained.

## Week 0 — Kick-off and Reading
- Read: UniShield paper + supplement, FakeShield paper, IML-ViT paper, Student Research Guide.
- Each student presents one paper/model in 10 minutes: problem, method, datasets, main result.
- Shared repository with folders `data/ cache/ scripts/ results/ paper/`.
- Each student: Kaggle account phone-verified (needed for free GPU/Internet).
- Lab notebook from day one: date, command/notebook version, GPU, time, outcome.
- Hand in: three presentations, repository link, verified Kaggle accounts.

Check questions we must be able to answer:
- What does the tool scheduler do, and why only one detector run per image?
- Why must the test sets not be reduced?

## Repository structure
```
data/      datasets / dataset notes (large data stays on Kaggle)
cache/     cached IML-ViT and FakeShield outputs
scripts/   notebooks and scripts
results/   metrics, graphs, comparisons
paper/     paper drafts and presentations
```

## Files in this repository
- Base paper: `paper/Huang_UniShield_An_Adaptive_Multi-Agent_Framework_for_Unified_Forgery_Image_Detection_CVPRF_2026_paper.pdf`
- Supplement: `paper/Huang_UniShield_An_Adaptive_CVPRF_2026_supplemental.pdf`
- Presentation notes: `presentation/README.md` (Sohaib Week 0 IML-ViT + FakeShield 2-page workflow)
- Supervisor notebooks: to be added later.
