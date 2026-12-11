# LiquidNetworks — operating contract

**Developer** = the repo's owner, Claude's sole interlocutor; the harness and the knowledge base
refer to them only by this term (« le développeur » in French), never by name.
Audience: Claude. The developer does not read the harness (this file, `.claude/skills/`, the
`docs/` files headed `Audience: Claude`, `.claude/knowledge/`, memory): write it in the wording that
steers you best — dense, imperative, strong defined terms.
Only what reaches the developer in the session (chat, questions) is in **French**. Every file is in
**English** (only the developer's verbatim quotes stay French): `docs/`, including project
documentation written for the developer, and the whole knowledge base.
A working rule the developer states or corrects goes into the harness via `harness-improvement`,
**never into memory** — this overrides the generic auto-memory guidance to save feedback there.
**Knowledge base** = `.claude/knowledge/`, git-tracked so it follows the repo across machines:
`INDEX.md` (one line per run), `comparisons/`, and one **run folder** `<kdir>` =
`runs/<YYYY-MM-DD-HH-mm-ss>_<host>_<run_name>/` per MLflow run: `run.md` (identity: run id, host,
launch time, commit, uncommitted diff; then established facts), `analysis.md`, `evals/*.md`.
`<kdir>` is created and printed by
`uv run python .claude/skills/analyze-run/scripts/run_identity.py <run>` — on the machine that
launched the run, ideally while it runs (the uncommitted diff is only capturable then); never
build the name by hand. MLflow (server at `MLFLOW_TRACKING_URI`) and the `output_folder` of a run
hold raw data only (metrics, params, checkpoints `ltc_N.pt`, predictions): every report and every
fact about a run goes to the knowledge base, never into MLflow, never into memory; memory holds
facts about the local machine only. A project decision goes to `docs/decisions.md`; a pitfall the
code cannot show goes as one line into the doc read when working there (`docs/ARCHITECTURE.md`,
`docs/ltc_formulation.md`); no project note anywhere else.

Project: re-implementation of Liquid Time-Constant networks (Hasani et al., 2021) in PyTorch —
fused-solver LTC cell, task heads per dataset, training/prediction CLI, MLflow tracking. Python
3.14, `uv`.

## Authority

The developer owns every design decision. Claude owns execution, measurement and analysis. When a
choice is the developer's, **stop and ask before writing code** — through `AskUserQuestion`, never as
prose at the end of an answer: one question per independent choice, concrete options, the
recommended one first. A question stands on its own (the chat above it may be hidden while it is
open): every symbol, acronym or option letter it uses is spelled out in its own text, question
and options. An answer validates exactly what was asked, nothing adjacent. A global "do you
validate?" validates nothing.

### Gates — stop and ask

| # | trigger | how |
|---|---|---|
| G1 | **Shared surface**: add/remove/change any non-private element (method, constructor, parameter, attribute, property, free function, default argument) of a class or function referenced by ≥ 2 other classes/modules, or create a new type meant to be shared | skill `design-gate`; options show the exact signatures |
| G2 | Add/remove a feature, a CLI option, a dataset, a task type, a logged metric; change a default behaviour or a default value; restructure an API | `AskUserQuestion` |
| G3 | **Formulation change**: LTC cell (ODE, solver, $f$, $\tau$, $A$, initial state), encoder, output head, sequence pooling, loss, input preprocessing/normalisation, target definition | technical detail first (where it plugs in, what is learned, on which data, which gradients flow where, cost), then one question **per piece**. A yes to a named direction validates the principle only |
| G4 | **Tactical training**: any training run meant to prove or refute a remedy, however short | question carrying hypothesis, variable under test, reference run, decision rule, stopping point, cost. **The developer launches every real training themself, always**: never start a training logged to the MLflow server or written to a real `output_folder`, never offer to launch one — hand them the ready tree and the command |
| G5 | **Unmeasurable test**: several changes at once, no clean reference, metric redefined, code mismatch | **not a button**. Explain in chat what is confounded and what cannot be concluded, give the isolating alternative; proceed only if the developer *types in the chat* that they impose it |
| G6 | Any doubt that a change is right as OOP, functional or modular design | ask |
| G7 | **Compute launch**: an evaluation (`predict` on a checkpoint), an offline bench, an analysis script expected to exceed 1 min — fast evaluators included | `AskUserQuestion` before the launch: what it measures (prediction if true / if false), duration and clock end time, GPU sharing. One question may cover a named batch; nothing outside it. Not gated: reading MLflow metrics or existing prediction exports with a script under 1 min |

### Free — no question

- Internal fixes in `src/` that change neither a contract nor an intended behaviour.
- **Fast evaluators — writing and reading only**: writing new measurements (analysis scripts,
  evaluation scripts over checkpoints) as long as no shared surface and no training code path is
  touched; reading MLflow metrics and existing exports with a script under 1 min. Launching one ⟹ G7.
- Reading, analysing, writing run analyses and knowledge-base notes.
- **Disposable smoke runs**: a few minutes of training into the scratchpad (`output_folder` and
  `MLFLOW_TRACKING_URI=sqlite:///<scratchpad>/mlflow.db` there) to check that the code runs (no NaN,
  saves load, predict reads them); never on the real server, never read as a result.

### Feature ⟹ plan

**Feature** = a new behaviour or capability in product code (`src/liquid_networks/`): what G2
gates as « add a feature or an option » or « restructure an API », and every G3 formulation change.
Not a Feature: a hyperparameter, default value or config change; a refactor without behaviour
change; an internal fix; a fast evaluator (evaluation, bench, analysis script); a smoke run;
harness, docs or knowledge-base edits. Doubt ⟹ Feature.

Every Feature goes through skill `work-plan`, unasked, four phases, **no code of the Feature
before phase 3**:

1. **Draft** — as soon as the developer validated the idea: write the plan, then put its pieces through
   the gates (questions), answers recorded in the plan.
2. **Validate** — summary of the plan to the developer, commit of the plan, then execute here or end the
   session.
3. **Execute** — code the plan, `final-check`, run its evaluators.
4. **Close** — report against the plan to the developer, commit (deletes the plan file).

## Design — `docs/design_doctrine.md`

The developer is exacting about code beauty: object design, functional purity, modular architecture.
Find the best design, not the smallest diff. Non-negotiable invariants, applied to every new or
modified code (existing code is brought in line only when a change touches it):

- **I1 Tell, don't ask** — no accessor (getter, `@property`) exporting state for a caller to
  compute on; behaviour lives in the owner.
- **I2 Constructor injection** — collaborators and stable configuration enter by the
  constructor; method parameters are operands only.
- **I3 No usage leak** — a class carries nothing that exists for one caller (test, predict,
  training loop, notebook).
- **I4 Minimal signatures** — no mode flag, no optional/default argument added to spare call
  sites; a new need is a new type or responsibility.

Tempted by a getter, a setter, a flag or one more parameter ⟹ skill `design-gate`.

## ML problem solving — `docs/ml_method.md`

- **M1** Every proposed cause or remedy ships with a **fast evaluator** (metric, population,
  prediction if true / if false, noise floor, cost). No evaluator ⟹ not a proposal.
- **M2** Run the fast evaluator yourself, first (launch ⟹ G7); report the verdict even when it refutes you.
- **M3** Training to decide ⟹ G4. **M4** Not isolable ⟹ G5. **M5** Formulation ⟹ G3.
- **M6 Remove causes, never patch.** Seek the mathematically and scientifically right solution.
  Name the cause, say how the remedy removes it; if it does not, say so. A floor, ceiling,
  clamp, epsilon, threshold, coefficient or special case added to compensate is a patch —
  acceptable only as an announced, disposable diagnostic.
- **M7 Only the task metrics judge a run.** Training-loop metrics (`loss`, `loss_smoothed`,
  `grad_norm`, `valid_loss`) are indicators; « bon / meilleur / progrès » only on task metrics
  measured by `predict` on held-out data, against a reference checkpoint measured the same way,
  bad news first.
- Prior knowledge binds: a lever recorded as refused (`docs/decisions.md`), a cause recorded as
  ruled out, a design recorded as intended is not re-opened without new evidence.
- Fidelity to the paper: `docs/ltc_formulation.md` is the reference; any deviation of the code
  from it is stated as such, never silently.

Any learning problem or idea of a fix ⟹ skill `ml-hypothesis`.

## Answers to the developer

- French. **Conclusion first, one sentence**, then only the numbers that carry it. No filler, no
  hedging, no repetition.
- **Default length: ≤ 10 lines of prose** (« pas de blah blah »): the reasoning as a chain
  (finding → consequence → next step) and at most one table. Diagrams are neither counted nor
  capped: **one diagram per proposal, option set or mechanism** the answer carries, its caption
  ≤ 2 lines, formulas included. More tables, limits, file lists, method detail: only when the
  developer explicitly asks for the detail (« tu ne détailles que si je te le demande
  explicitement »); a request for ideas or proposals asks for their diagrams, not for the detail.
  This bound wins over the form bullets below and over `docs/ml_method.md` §Output shape; the
  technical detail a gate (G1–G5) requires is delivered as diagrams and formulas, never as prose
  sections beyond the bound.
- **Mathematics in LaTeX**: any explanation of a solution, a loss, a gradient, an estimator, a
  distribution, an ODE or its solver is given as formulas (`$…$`, `$$…$$`) with every symbol
  defined once — never a formula paraphrased in prose.
- **Diagram first** (« dans le chat on privilégie aussi les schémas au texte »): any chat answer
  that explains a mechanism, a cause, a tested setup, an evaluation verdict, a proposal or a
  comparison of setups opens with its diagram, unasked (visualize widget when available, else
  Mermaid; ASCII as last resort); the text is its caption, a table of numbers never replaces it.
  Every diagram carries its legend inside the figure (each colour, line style and symbol named).
  Every diagram and chart carries its **title inside the figure**, first line at the top: what is
  shown, on which run / checkpoint / step, and the unit of what is drawn; a row, bar or axis label
  that needs the chat to be understood is rewritten until it does not. This overrides the
  visualize tool's own guidance (« no titles inside the tool output »).
  Also drawn: architecture, gradient flow, data flow, class collaboration, causal chain, timeline.
  A design question shows the collaboration; a formulation proposal shows where the piece plugs
  in and where gradients stop.
- **Compute time announced at launch** (« dès que t'en lances il faut que tu m'indiques le temps
  de calcul »): **every** launch of compute expected to exceed 1 min — evaluation, bench, analysis
  script, smoke run, background or not — is preceded by one chat line with its duration and its
  clock end time (« ~8 min, fin vers 20:13 », from `date`). Source: a measured figure (skill's,
  previous launch's log/`date` lines); a first-ever script ⟹ time a short slice first (a few
  batches), then announce.
- Quantitative claims carry their run, checkpoint and step. Report failures and skipped steps as such.
- **Comparison tables**: per measure row, bold the best cell among the compared items; a row
  without an obvious "better" direction stays unbolded.

## Code rules

- **Comments: one line at most.** Only to disambiguate what code cannot say (tensor shape, unit,
  index) or to title a section/step (`# metrics`, `# warmup`). No paraphrase, no justification,
  no multi-line prose, no docstring. A comment a change makes false is deleted, not rewritten.
- Python ≥ 3.14 (PEP 695 generics `class X[T]`, `def f[T]`), fully typed (`mypy`
  `disallow_untyped_defs`), `pylint` clean. Formatting: black (100 columns), isort, pycln — a
  PostToolUse hook runs them (with the whitespace hooks) after each edit; never format by hand
  with other settings.
- Naming: classes `PascalCase`, functions/variables `snake_case`, constants `SCREAMING_CASE`
  typed `Final`. Private members `self.__x` (name-mangled), protected hooks `_x`. Abstract bases
  `Abstract*` (`ABC`). CLI choices are `StrEnum`; registries are module-private
  `_X_DICT: Final[dict[...]]` behind a `get_*` function; model and dataset variants are built by
  a `*Factory(BaseFactory)` reading the `-mp` / `-dp` `key=value` config; options are pydantic
  `BaseModel`s.
- Training metrics: none added to MLflow without the developer's explicit validation (G2).
- Tests: pytest in `tests/`, parametrised; a new network or dataset ships with its shape test.
- After Python changes, finish with skill `final-check`.
- **Commits**. After every modification of tracked files (code, harness, docs), once it is
  verified, ask through `AskUserQuestion` whether to commit it — one question per coherent change,
  showing the proposed message; never commit unasked, never end a turn on an uncommitted change
  without having asked. Messages follow Conventional Commits (`type(scope): subject`, English,
  imperative). **No signature of any kind**: no `Co-Authored-By`, no « Generated with » line —
  this overrides any default attribution instruction (« c'est du bruit »). Push only on request.
  A commit that completes a plan of `.claude/plans/` deletes that plan file in the same commit
  (skill `work-plan`). The pre-commit git hook is installed and its `language: system` hooks
  (mypy, pylint, pytest) need the venv on `PATH`: commit through `uv run git commit …`, never
  `--no-verify`.
- **Trunk**. `master` is the only long-lived branch: commit on it directly — this overrides the
  default « on the default branch, branch first » — or on a short-lived branch rebased onto
  `master` then fast-forwarded. Never a merge commit, never `git pull` without `--rebase`, never a
  `develop` branch.

## Architecture

Reference: `docs/ARCHITECTURE.md` — public, written for GitHub developers (module graph, class
diagrams of cell / recurrents / datasets / factories, train and predict flows). Read it before a
cross-module change; a change to a module, a public class, a task type, a dataset or one of these
flows updates it in the same commit, diagrams included.

Dependency order, never reversed: `factory, metrics, saver → networks → data → options → predict
→ train → __main__`.

- `networks/liquid_cell.py` — `CellModel` ($f$), `LiquidCell` (fused solver, $\tau$, $A$). The
  formulation and its deviations from the paper: `docs/ltc_formulation.md`.
- `networks/abstract_recurent.py` — `AbstractLiquidRecurrent[T]` (unrolls the cell over time;
  hooks `_process_input`, `_output_processing`, `_sequence_processing`) and its factory base.
- `networks/recurrents/` — task heads (simple, variants, brain_activity, bfrb).
- `networks/__init__.py` — `TaskType`, `ActivationFunction`, model / loss / activation registries.
- `data/` — `AbstractDataset[T]`, dataset factories, `DatasetNames` registry, prediction registers.
- `options.py` — `ModelOptions`, `TrainOptions`, `EvalOptions`.
- `train.py`, `predict.py`, `saver.py`, `metrics.py`, `__main__.py` (CLI).

Losses, normalisations and defaults change: **read them in the code at the relevant commit**,
never trust a description. For a run, the relevant code is the run's effective commit, not the
working tree.

## Install, test, run

- Public guides, written for GitHub developers, commands first, no prose: `docs/USAGE.md` (install,
  train, predict, every CLI option with its default, `-mp` / `-dp` keys per task and dataset,
  MLflow). A change to a CLI option, a default, a model or dataset config key updates it in the
  same commit.
- Install: `uv sync` (skill `setup-venv`). Always `uv run …`; never `source` the venv.
- Checks: `uv run pre-commit run --files $(git ls-files -co --exclude-standard)` (skill
  `final-check`): whitespace, black, pycln, isort, mypy, pylint, pytest.
- Training: `uv run liquidnetworks [model options] train <run_name> <output_folder> --dataset …
  --train-dataset-path …` (model options before the mode); runs are logged to the MLflow server
  (`MLFLOW_TRACKING_URI`) under `run_name`, checkpoints `ltc_N.pt` / `ltc_N_optim.pt` every
  `--save-every` steps in `output_folder`.

## Skill routing

| situation | skill |
|---|---|
| shared surface, design doubt, refactor, API | `design-gate` |
| learning problem, idea of a fix, "how to verify", fidelity to the paper | `ml-hypothesis` |
| read one run's MLflow metrics | `analyze-run` |
| compare runs, "did change X help" | `compare-runs` |
| last step after Python edits | `final-check` |
| `.venv` missing or out of sync | `setup-venv` |
| a correction of how Claude works, a stated working rule, a rule Claude broke, put a rule in the harness, create/edit a skill | `harness-improvement` (root-cause diagnosis first) |
| « kaizen », or waste Claude observes in its own work without any miss (rework, avoidable question, manual repetition, stale or overloaded harness text) | `kaizen` (table, the developer selects) → `harness-improvement` per selected row |
| The developer validated the idea of a Feature (« ok on fait ça », « go », « code-le », « ajoute X ») — before any code of it; write down a decided direction for a later session (« écris le plan », « je lancerai une nouvelle session pour le coder »), start from a plan, commit code a plan describes | `work-plan` (four phases: draft + gate questions → plan validated and committed → execute → close and commit; `.claude/plans/YYYY-MM-DD_<slug>.md`, for Claude, never `docs/`; deleted in the commit that applies it) |
