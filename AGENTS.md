# AnimalLens working instructions

Read `docs/PROJECT_STATE.md`, `docs/TASKS.md`, and the latest worklog before changing the project.

## Persistent records requested by the user

- Track each material task with a stable ID, owner, status, actual start/end timestamps where observed, and verified evidence paths.
- Use `scripts/worklog.py` to append events to `logs/worklog.jsonl`. Generate daily/weekly summaries from these events, not invented totals.
- Do not fabricate durations for prior chat work. Record imported prior deliverables with unknown original times.
- Elapsed Codex task windows and machine runtimes are not human team effort. Overlapping task windows must not be added as distinct elapsed session time.
- Update `docs/PROJECT_STATE.md` and `docs/TASKS.md` before ending a work session. Record checks and limitations explicitly.
- No scheduled reminders or reports are requested; maintain records in the current work and produce local summaries.

## Scope and implementation

- User authorized preparing the shared scaffold after clarifying no common CNN starter had been handed over. Main app.py is now a minimal CNN-era starter; legacy/app_hog_pilot.py preserves the old HOG demo. contracts.py/INTERFACES.md are shared; preprocessing.py/texture.py are Đại's TODOs, cnn.py and real inference are Phát's TODOs, app.py completion/ablation are Tín's TODOs. Stub functions fail explicitly. No training or student contribution is implied by scaffold preparation.
- PyTorch/torchvision are optional project dependencies only; they have not been installed or benchmarked. UI and smoke checks run without them. Fixture predictions are labeled and prohibited from scientific result tables.
- Primary goal, explicitly reconfirmed by the user: Animals-10 single-label classification. The instructor suggested transfer learning. Do not redefine the main task as denoising/restoration or force traditional features to prove that it is DIP.
- HOG/LinearSVC is the existing Day-1 pilot. The latest bounded proposal is `docs/EXECUTION_PLAN_V3.json` / `reports/word/AnimalLens_Ke_hoach_va_Phan_cong.docx`: MobileNetV2 frozen CNN with optional added LBP features, four T0-T3 configurations for preprocessing/baseline/ablation. This is a proposal awaiting user selection, not implemented or approved. Do not accumulate fine-tuning/augmentation branches from the older v2 proposal into its mandatory scope. No DL framework/backbone has yet been installed or trained.
- The v3 A/B/C allocation covers all 15 grading criteria with one primary student per criterion, including technical and report duties for each. Planned ownership is not personal contribution or readiness. Require real artifact evidence, explanation, reproduction/source tracing and peer oral checks before formal names are confirmed. The old small HOG pilot cannot be compared directly with full-data CNN results as an algorithm improvement.
- Explain frozen extraction versus fine-tuning honestly: using a pretrained backbone does not mean the student designed/learned its filters; partial fine-tuning may change high-level features while leaving early edge-related filters fixed.
- Use an isolated `.venv` inside this project. Do not change the workspace's existing environment or hand-tracking dependencies.
- Keep preprocessing and feature extraction shared by train, evaluation, and Streamlit inference. Fit learned transforms only on train.
- Split originals before augmentation and preserve duplicate groups. Validation selects configurations; test does not drive tuning.
- Record genuine model/configuration/manifest metadata for every experiment. Synthetic smoke checks are not dataset performance results.
- For LinearSVC, decision scores are not probabilities or per-image accuracy.
- Evidence and experiment reports must identify pilot subsets and actual measurement conditions.
- Do not force segmentation, morphology, FFT, deep learning, or cloud features into the core scope.

## People and deadlines

- Members supplied: A = Trần Phước Đại, B = Nguyễn Đức Phát (the user), C = Lê Cao Việt Tín. Use names in assignments, short role IDs where useful. Phát reports basic CNN knowledge; Đại and Tín have comparable ability, no distinct specialism confirmed. Do not infer they lack all CNN knowledge or make Phát do their work.
- Defense is approximately January 10-12, exact date unconfirmed. The working year is inferred as the upcoming January, not explicitly supplied by the user.
- User requests task/deadline planning without asking about daily availability or estimating personal-hour budgets. Keep explicit deadlines, dependencies, evidence and actual observed/self-reported times for daily/weekly reporting. Dropping hour budgets does not remove the worklog requirement.
- Keep the implementation window at seven project days, then reserve time for oral preparation and fixes.
