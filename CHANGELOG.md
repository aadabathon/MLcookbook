# Changelog

## 2.0.0 - 2026-12-09

This is the final planned ML Cookbook release before a development pause. It
consolidates the Data-first desktop workflows and closes the active [roadmaps](ROADMAP.md).

- Movement Study moved to the standalone app in the [PSoC6 analysis repository](https://github.com/aadabathon/PSoC6-logging-ML). Open its saved Movement Study `.mlcb` files there.
- Data can load the bundled Diabetes, Wisconsin Breast Cancer, and Wine Cultivars sample datasets offline.
- Data playground adds four live query presets and support for World Bank Indicators and NYC Street Trees. Select a preset and click **Fetch preview** to run its query.
- The [tutorial](TUTORIAL.md#two-release-walkthroughs) follows a regression run through Python reproduction and a classification run through offline review of held-out errors.
- Ordinary recipe experiments, Kitchen graphs and Local LLM Research labs retain their `.mlcb`, `.mlck` and `.mlcl` save formats. Movement Study's former Python API and launch actions live in the companion project.

Extract the full Windows x64 ZIP and keep `_internal` beside `MLcookbook.exe`.
The release includes a SHA-256 checksum. Optional Programming uses a separate
Python environment with ML Cookbook 2.0.0 installed.

## 1.1.0 - 2026-11-08

This release brings the implemented desktop, data, local-inference and research
work since v1.0 together. Later roadmap stages remain deferred.

- Research timeline: an offline curated chronology across statistics, computing, AI, machine learning, data science and deep learning, with six literature lanes, pan/zoom, an overview, search/era/field filters, keyboard selection, original-source actions and explicitly selected local PDFs. Navigation state is independent of analytical data; opening Research never initializes the scientific or inference runtime.

- Data playground: explicit bounded queries to USGS earthquakes, Open Food Facts, NASA Exoplanet Archive, Census ACS and Open-Meteo weather. Preview warnings, roles, units and provenance before accepting a snapshot into Data. Completed captures export as CSV or typed Parquet with a redacted source sidecar; downloads do not refetch. NASA discovery-method/completeness filtering occurs before the row cap.

- Local LLM Research lab: bounded GGUF inventory/file comparison, actual pinned llama.cpp CPU prefill/decode graph capture and exploration, phase comparison, and serial server performance trials. Requested/applied settings and client/backend measurement scopes remain explicit. Independent checked `.mlcl` archives reopen offline, and JSON export retains evidence. Kernel/device profiling, numerical weight/activation samples, token tools, evaluation sweeps, embeddings and Kitchen LLM nodes remain later stages.

- Dataset-first workbench: read-only SQLite query preview/import, schema-driven handoffs to existing analyses, persistent Activity/error details, and portable Python reproduction of completed linear-regression runs. Optional Programming adds a script editor, Jupyter QtConsole and real embedded JupyterLab notebooks using a selected Python environment, with explicit dataset snapshot exchange, preview/acceptance and kernel recovery. See WORKBENCH.md for setup and supported boundaries.

- Kitchen vector composition: named dataset/vector/analysis ports; column and missing-mask outputs; row-local arithmetic/comparisons, dataset assembly/filtering, summaries, correlation and linear regression beside model comparison. Exact positional lineage preserves duplicate indices. Full completed outputs and stale input provenance use version-2 `.mlck` checked Parquet artifacts, with version-1 preview loading retained. Completed outputs can be exported or explicitly reused as active data. Final completion-pass validation is recorded in ADAM.md.

- Kitchen graph milestone 1: native typed dataset/select/comparison/report nodes, branching, editable canvas/inspector, run-to-selected, per-node state/cancellation, undo/redo and independent atomic `.mlck` snapshot/result persistence. Pure report rendering is shared with existing recipes. Existing experiments, startup and statistical fitting boundaries are preserved.

- Restore the ink-black/violet palette and serif display headings while retaining Segoe controls/plots and the Data-first workflow. Remove generic subtitles and duplicate setup text; consolidate recipe input identity and Open into one row. Show stale-result warnings when settings change and keep the footer quiet after valid edits. Existing experiment keys, warning access and startup fixes are preserved.

- Restore Greek/math recipe marks and richer violet navigation/action/focus accents while retaining the simple Data-first layout. Interface accents are separate from chart colors; recipe symbols preserve mouse/keyboard access and unavailable-card status.

- Startup defers the scientific stack until first use while preserving all 44 root API exports as their original objects. Runtime initialization and first CSV/experiment imports run in background jobs with recovery and ordered offline study handoffs. Windows packaging explicitly includes lazily resolved core modules.

- Recipe forms separate model settings from accessible preprocessing/evaluation, display split/seed/CV context, and consolidate stale-result status. Reports offer a collapsed run-details disclosure; every ready recipe has applicability/assumptions/interpretation reference with a secondary Python API section. Local LLM controls are grouped, empty output is concise, and Movement Study shows its sealed-test controls. Existing experiment state keys and analytical behavior are preserved.

- Recipe navigation is setup-only. Classical examples run only on **Run example**, preserve the user's active dataset and per-source settings/results, and provide **Use my data**. Saved examples reopen independently; typed LLM prompts use empty storage and row workflows require imported data.

- Data-first sidebar with direct Recipes/Local LLMs/Movement Study navigation. Import/inspect CSV or Parquet before choosing an analysis, retain source-role and input identity boundaries, preserve recipe state through navigation, and lock routes during jobs. Imported/restored recipes skip preset-data construction. Saved Movement Studies retain an existing active ordinary dataset.

- First UI roadmap stage: shared sans-serif typography and spacing, neutral surfaces, sentence-case headings, quieter recipe cards, readable plot/tree labels, and preserved report values/warnings. `build_windows.ps1 -Preview` creates a separate review bundle without replacing the shortcut's app.

- Direct offline desktop handoff through `--movement-study`, `--study EXPORT_JSON` and `--experiment FILE_MLCB`; imports and snapshot opens never auto-train or evaluate holdouts. The PSoC companion assembles/verifies relocatable offline studies and propagates synthetic-data provenance.


- Native **Movement Study** recipe and `load_wearable_study` / `evaluate_wearable` APIs: verified fixed-group wearable imports, training-only grouped CV, validation-selected baselines, explicit final test, saved offline snapshots and probability/source-window exports. The PSoC companion CLI shares the native evaluator; no new MLcookbook dependencies.

- Repeatable Local LLM data workflows: bound prompt templates, extraction/summarization/rewriting/classification presets, independent structured JSON validation, per-row outcomes/retries/cancellation, explicit typed derived datasets with row lineage, saved-run comparisons, reference agreement and JSON export. Source data, unrun settings and recent runs reopen offline; no new dependencies.
- llama.cpp server engine in **Local LLMs**: health/loaded-model checks, chat SSE streaming and reasoning, bounded rows, idle cancellation/deadlines, usage/timing and optional explicit GGUF-file provenance, offline saved outputs, and migration of older Ollama/PyTorch experiments. Shared standard-library HTTP; no new dependencies or managed server processes.
- Ollama engine in **Local LLMs**: local connection/model discovery, quantized model support through Ollama, streamed previews, cancellation/deadlines, bounded text rows, server/model provenance, and offline experiment reopening. No new Python dependencies; existing PyTorch experiments remain compatible.
- Local LLM · PyTorch recipe with offline Hugging Face GPT-2/Llama/Qwen2/Qwen3 generation, prompt/chat controls, bounded row generation, cancellation, model/runtime provenance, and saved outputs.
- Optional `llm` dependencies, offline checkpoint tests/CI, and `build_windows.ps1` for the Windows bundle with the CPU LLM runtime.

## 1.0.0 - 2026-10-19

First tagged release of ML Cookbook, with a Python library and a portable Windows desktop app.

- Ten desktop recipes: linear regression, logistic regression, decision trees, random forests, SVM, neural networks, k-means, PCA, association scan, and regression model comparison. Trees, forests, SVM, and neural networks support both classification and regression.
- CSV/Parquet import, statistical column roles, data checks, configurable preprocessing, and training-only cross-validation. Results carry metrics, visual data, preprocessing details, and warnings as JSON-serializable data.
- Save/Open experiment: versioned `.mlcb` files embed the full typed dataset, settings, last report, and provenance. Reopening restores unrun edits and report state without retraining or needing the original source file.
- Model comparison: ridge and random forest share recorded splits and training folds. Mean cross-validation RMSE selects the model before its evaluation on the test holdout.
- Desktop usability: background demo runs, persistent Run/status controls, warning summaries, clearer result explanations, keyboard-accessible recipe cards, and per-recipe session restoration.
- Windows packaging uses an isolated build path to avoid the foreign ICU DLL collision that previously prevented QtCore from loading.

### Windows download

Extract the whole `MLcookbook-v1.0.0-windows-x64.zip` archive and run `MLcookbook/MLcookbook.exe`. Keep `_internal` beside the executable. Python and runtime dependencies are included. The release includes a SHA-256 checksum file.

### Scope

Experiments save one recipe at a time and contain data, settings, and reports, not fitted estimators. Comparison currently covers ridge versus random forest regression. Neural networks use scikit-learn's MLP. PyTorch recipes, graph composition, standalone result export, and classification comparison remain future work.
