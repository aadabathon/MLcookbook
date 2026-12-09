# v2.0 product consolidation proposal

**Closed for v2.0.0 on 2026-12-09.** The original November proposal follows
the closeout below. v1.1.0 was the baseline for the consolidation.

| Stage | Closeout |
| --- | --- |
| 0–1. Baseline and primary route | Data opens first, with explicit file/SQLite intake and three bundled datasets. The two [release walkthroughs](TUTORIAL.md#two-release-walkthroughs) use the existing schema-driven handoff and recipe controls. |
| 2. Understand the result | The walkthroughs read the saved input, settings, training CV, held-out result and warnings. Regression uses residual diagnostics and classification uses the held-out confusion matrix. |
| 3. Portable evidence | Both journeys reopen from embedded `.mlcb` snapshots. Completed linear-regression runs can export runnable Python and typed data. |
| 4. Usability | The previously delivered [UI roadmap](UI_ROADMAP.md) provides the visual and accessibility baseline. The proposed three-person study and wider interface pass are closed without a new study. |
| 5. Distribution | The tutorial supplies the two cases and a short run-and-reopen demo. The README explains architecture and installation, and the changelog records release scope. |
| Movement Study | The [PSoC6 analysis companion](https://github.com/aadabathon/PSoC6-logging-ML) owns wearable imports, evaluation and legacy Movement Study `.mlcb` files. |

The [main closeout](ROADMAP.md) records the rest of the curriculum and
research proposals. Distribution status and assets are on [GitHub Releases](https://github.com/aadabathon/MLcookbook/releases).

## The product

ML Cookbook helps students and early researchers turn tabular data into
experiments they can inspect, explain and reproduce.

The recurring job is concrete: open data, ask a question, establish a fair
evaluation, run a baseline, inspect its failures, and retain the evidence.
The product should make the answers to these questions easy to find:

- What data and settings produced this result?
- Which rows or people were used for training, selection and final evaluation?
- What does the result support, and where does it fail?
- Can another person reopen it and reproduce the supported analysis?

The application remains a graduate-level analytical tool. Technical controls
stay accessible; reference material and examples are optional. Preserve the
purple/math identity and the existing analytical widgets.

Adam clarified on 2026-11-17 that Movement Study belongs in the wearable project
as separate software. Its domain implementation should be absent from the
public ML Cookbook default source tree and future packages after a verified
migration. It is not a v2.0 showcase or a general experiment type.

## Two release journeys

| Journey | Question and finished deliverable |
| --- | --- |
| Ordinary tabular analysis | Import CSV/Parquet or a read-only SQLite query, inspect roles and quality, run regression, inspect errors/assumptions, save/reopen offline, and reproduce a completed linear-regression run with Python and its data. Use the existing ridge/forest comparison when a fair baseline comparison is needed. |
| Ordinary classification | Import a shareable tabular dataset, configure one existing classifier, inspect training-CV and held-out metrics plus available confusion/error evidence, and save/reopen the result offline. This uses the existing row-wise evaluation; it does not require classification comparison or a new grouped evaluator. |

Use shareable ordinary datasets with a concrete regression/classification
question. Explain source, intended use and evaluation limitations. Keep any
synthetic demonstrations explicitly labelled.

## Give existing features clear jobs

| Area | Role in v2.0 |
| --- | --- |
| Data, analysis recipes, evaluation, reports and experiment Save/Open | The primary route through the product. |
| Kitchen | Advanced, inspectable feature/data composition supporting an experiment. |
| Python reproduction and Programming | Explain or extend the same work; a kernel is optional for ordinary use. |
| Data playground | An explicit way to acquire a dataset before entering the primary route. |
| Local LLM generation and Research lab | Existing specialist tools, documented as a separate research route. No forced connection to classical experiments. |
| Literature timeline and recipe reference | Supporting reference, with optional examples and explicit source actions. |

These are proposed roles, not a final navigation design or a request to remove
features. Audit the actual journeys before changing the shell. Keep the recipe
catalog and preserve independent ordinary/example/research sessions. Preserve
study documents and isolation while their separate companion is being migrated.

### Movement Study separation

The wearable project should own its study importer/evaluator, dedicated UI,
report formatting, launch actions, domain tests and documentation. Reuse generic
ML Cookbook data/preprocessing/metrics APIs only through a deliberate one-way
package dependency; the companion must not import the main app's coordinator
or GUI internals. Avoid a permanent fork of the entire application or a new
plugin framework.

Preserve the v1.1 implementation and legacy `.mlcb` fixtures first. Verify that
the companion opens existing studies offline with their reports, unrun settings,
source lineage, fixed split assignments and sealed-test state intact. Verify
reruns, then update the wearable project's launch/handoff commands. Only after
that migration should the default ML Cookbook tree lose the domain module,
root exports, screen, catalog/sidebar entry, startup flags, coordinator special
cases and active integration documentation/tests. Keep generic checks that
still apply. Rebuild both products and verify the public bundle's contents.

The separate companion handles legacy wearable documents; preserve strict
existing archives and provide a clear destination for opening them. Published
v1.1 tags/releases remain historical artifacts. Removing the integration from
the current default branch does not require rewriting Git history.

## Delivery order

Each stage ends with a reviewable outcome. Finish the current stage before
opening the next; repair an observed problem before expanding the feature set.

### 0. Establish the question and observe the baseline

Adam writes a short brief: intended user, recurring question, input data,
finished output, and why the existing workflow is inconvenient. Then complete
both release journeys using v1.1, recording friction and missing evidence.
Include one person close to the intended audience if available.

**Done when:** both journeys have a usable dataset, a completed result or a
specific recorded blocker, screenshots, and a short ranked list of problems.
Distinguish task failures, scientific misunderstandings and visual preferences.
Adam can explain the important data/evaluation decisions in his own words.

### 1. Make the main route obvious

Use the baseline findings to clarify Data -> question -> setup -> run -> inspect
-> save/reopen. Improve labels, action placement, effective-input identity and
navigation only where they help that route. Advanced tools remain reachable.
Avoid a mandatory wizard or a new permanent teaching layer.

**Done when:** a new user can identify their input, intended analysis, next
action and whether the displayed result matches current settings. Failed
imports, cancelled work and navigation retain the established recovery behavior.

### 2. Make completed experiments understandable

Present the completed run's data identity, effective settings, preprocessing,
evaluation boundary, metrics, warnings and available prediction lineage as one
readable account. Distinguish the recorded run from later unrun edits. Lead with
the analytical question and main visual; retain technical details on demand.

Use existing result data and core methods. Compare the supported candidates
within their existing evaluation contracts; show why results are incompatible
instead of implying that unrelated scores can be ranked. Inspect development
errors while selecting a model; keep final-test evidence clearly identified.

**Done when:** someone can explain what was tested, how the candidate was chosen,
an important failure, and a limitation from the reopened report alone. No model
fit or source refresh occurs while reopening or inspecting it.

### 3. Make the evidence portable

Finish the two journeys' save/export experience: existing offline experiment
snapshots, a readable methods/results/limitations account, and available
machine-readable evidence. The ordinary linear-regression journey includes its
existing executable Python reproduction with the exact recorded settings and
typed data. Classification retains its supported offline report and evidence;
do not promise executable reproduction beyond the verified support.

Prefer small extensions to existing reports and exports. A casefile means a
coherent evidence record; it does not require a new file format or a general
whole-workspace project system. Preserve strict `.mlcb`, `.mlck` and `.mlcl`
compatibility and their independent meanings.

**Done when:** source files/database can be unavailable, the experiment still
opens with its original evidence, and exported regression Python reproduces the
recorded run in the declared compatible environment. Saved evidence remains
distinct from unrun edits and stale results.

### 4. Test usefulness and finish the interface

Ask three people close to the intended audience to complete an assigned release
journey without coaching. Record where they stop or misunderstand the evidence.
Fix completion and interpretation blockers, then polish spacing, hierarchy,
charts, empty/loading/stale/error states, keyboard behavior and resizing.
Retest material fixes with the affected journey.

**Done when:** participants can finish, describe the evaluation boundary, find
an important error or limitation, and reopen their work. At least one tries a
second analysis with their own question or data; record whether it was useful
and what prevented reuse. Verify the supported Windows minimum size and
100%/125%/150% scaling for the changed screens.

### 5. Publish the product and the engineering evidence

Create two concise case studies using the release journeys, a short demo, clear
download/source instructions, and an architecture/tradeoff explanation. Use
existing optional research tools for a separate appendix if they help explain
Adam's studies; they are not additional v2.0 implementation milestones.

**Done when:** the promised journeys pass relevant source and exact frozen-build
acceptance, CI is green, and no unresolved data-loss, leakage or task-blocking
defect remains. Verify the archive, fresh extraction, normal launch/close and
documented environment requirements before publishing the release. Preserve the
previous complete installed bundle before any explicitly requested promotion.

## Show what Adam has studied through evidence

This mapping comes from the implemented project, not a claim about Adam's full
curriculum. Adjust it to reflect work he can personally explain.

| Study area | Evidence to show |
| --- | --- |
| Statistics and inference | Explain assumptions, effect sizes, uncertainty and limitations in an actual analysis. |
| Supervised learning | Compare supported baselines fairly and investigate errors; explain the choice of model and metric. |
| Preprocessing and validation | Trace training-only fitting and show the difference between development selection and final evaluation. |
| Experimental design | Explain split assumptions, candidate selection, development/final evaluation boundaries and the limits of row-wise generalization claims. Subject/session-specific study evidence belongs in the separate wearable portfolio project. |
| Unsupervised methods | An optional existing PCA/clustering example with a clear interpretation and limitations. |
| Data/software engineering | Demonstrate typed intake, source-row lineage, independent snapshots, failure recovery and offline reopening. |
| Scientific programming | Explain the generated Python and selected-environment boundary; reproduce a supported run. |
| Local LLMs and systems | An optional existing structured-output or graph/performance case study, separating returned evidence, local measurements and unknowns. |

Each public case study should explain the question, dataset, method, evaluation,
result, limitations and implementation tradeoffs. Identify what Adam designed,
what libraries supply, and how AI assistance was reviewed and verified.

## Scope boundary and working method

The older [main roadmap](ROADMAP.md) and [LLM roadmap](LOCAL_LLMS_ROADMAP.md)
remain curriculum/backlog. v2.0 does not require more algorithms, general
grouped/time evaluators, Kitchen LLM/Fit-Predict nodes, managed model runtimes,
new database drivers, training/fine-tuning or deeper tensor profiling.

Do not add a project framework, universal result abstraction or blanket
`app.py` rewrite to achieve consolidation. Refactor only where an accepted task
needs it. Preserve the core/GUI boundary, lazy startup, explicit execution,
source/study isolation, strict persistence and existing dependency decisions.

For each implementation slice: record the observed problem and acceptance
condition, make the smallest complete change, review the critical logic with
Adam, verify the affected journey, and update its documentation. Core, GUI,
persistence and tests are included when that slice touches them. A tool, library
or feature enters scope only when it resolves a demonstrated problem in these
journeys; a new dependency still needs Adam's approval.

v2.0 is ready when the two promised journeys are understandable, useful and
portable, and the release evidence supports those promises. Completing the
personal curriculum is independent of that release.
