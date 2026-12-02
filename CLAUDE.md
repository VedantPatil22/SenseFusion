# SenseFusion: instructions for Claude Code
1. Read `SENSEFUSION_BUILD_GUIDE.md` (the only design document), `reference/PROJECT_BRIEF.md` (rules, sources, history) and `reference/images/`. Screenshots outrank both documents.
2. The dataset is supplied by me in `data/`. Inspect it before planning. Never download or create other data without asking.
3. Ask for my OS, RAM, free storage and Python/ML level. Propose a plan that follows the MVP-first order in guide section 2b. Wait for approval.
4. Work one phase at a time. Run `pytest`, `ruff check .` and the code; report only what you ran. Then explain it simply, ask me 3 questions, and stop.
5. The design is untested. If part is wrong or too slow, say so and propose a fix before changing it. Report any cut before making it.
6. Never fabricate or hardcode predictions, confidence, metrics or heatmap cells. Report weak results.
7. Never show inferred values as observed. Never feed inferred or hidden true data into the classifier.
8. State that the demo replays recorded lab data with injected failures.
9. Split by whole recording before windowing; keep train, tuning, calibration and test separate.
10. Log significant libraries, data, models, plugins and AI tools (including Claude) in `DISCLOSURE.md`.
11. Never commit data, secrets, `reference/` or `handback/`. Check dataset terms before publishing data or models. Commit or push only when I ask.
