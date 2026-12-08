# Zero-shot Drawing2CAD

The staged pipeline reconstructs editable 3D CAD from engineering drawings with
a coder and an auditor. This guide covers the staged pipeline, the Native
baselines, and their shared inputs and evaluation.

## Pipelines

| Method | Python entry point and options | Structured interpretation | Automatic build and rendering during coding | Drawing comparison | Auditor |
| --- | --- | --- | --- | --- | --- |
| [Staged (ours)](#pipeline) | `python -m zeroshot.run_pipeline` | Yes | Yes | Yes | Structured report |
| [Native](#pipeline_native) | `python -m zeroshot.pipeline_native` | — | — | — | — |
| [Native′](#native) | `python -m zeroshot.pipeline_native --config-name native_prime` | — | Yes | — | — |
| [Native 2](#pipeline_native2) | `python -m zeroshot.pipeline_native2` | — | — | — | Free-text report and verdict |
| [Native 2′](#native-2) | `python -m zeroshot.pipeline_native2 --config-name native2_prime` | — | Yes | — | Free-text report and verdict |

## Setup and model access

Follow the [environment setup](../README.md#environments) and run all commands
from the root, where `zeroshot/` and `data/` are siblings.
Currently, this codebase only works with Linux OS due to the use of `bubblewrap` for sandboxing.

Use `model=<preset>` to choose a model from [configs/model/](configs/model/).
The staged entry point requires an explicit model preset.

| Preset suffix | Authentication |
| --- | --- |
| `_codex` | Log in with `python -c 'from langchain_openai.chatgpt_oauth import login_chatgpt; login_chatgpt()'`. Use an account with access to the selected model. |
| `_openrouter` | Set `OPENROUTER_API_KEY` in the shell. |
| `_claude` | Run `claude auth login` or set `CLAUDE_CODE_OAUTH_TOKEN`. |

Each request carries at most `image_history_limit` images, always including the
input drawing. Past that limit, older images are dropped in batches so the
provider's prompt cache keeps each request's beginning. The paper's runs dropped
the oldest image on every request instead; `+model.image_history_batch=false`
restores that.

## Inputs

Each input preset selects a drawing and a ground-truth STEP by sample ID.

| Input preset | Drawing relative to `data/<preset>/` | Ground truth relative to `data/<preset>/` | Projection |
| --- | --- | --- | --- |
| `test_eccv` | `techdraw/<id>_dim.png` | `target_step/<id>.step` | Third-angle |
| `test_itercad` | `techdraw/<id>.png` | `target_step/<id>.step` | Third-angle, hidden lines omitted |
| `test_ortho2cad_f360_mdim` | `techdraw/<id>.png` | `target_step/<id>.step` | First-angle |

Use the provided `test_eccv/target_step/` for scoring against the
dimension-annotated drawings.

For a single sample, use the command in the corresponding pipeline section.
To switch datasets, change both `input` and `sample.sample_id`. For a custom
PNG, override `sample.drawing.sheets.0.file` and set
`sample.drawing.projection_method` to match the drawing. Supply the matching
STEP with `sample.target_step_path`, or set it to `null` to run inference on
a drawing with no reference.

## Run a benchmark

`run_parallel.sh` discovers samples from each input preset's STEP directory.
It writes sample runs to `<out>/<dataset>/<sample_id>/` and console logs to
`<out>/_logs/`.

Example:
```bash
zeroshot/run_parallel.sh --pipeline default --model deepseek4.1_flash_1017_openrouter \
    --datasets test_eccv,test_itercad,test_ortho2cad_f360_mdim \
    --out outputs/staged_deepseek --jobs 4
```

Use `--pipeline native` or `--pipeline native2` for the baselines. For Native′
and Native 2′, use `--pipeline native` or `--pipeline native2` and append
`-- --config-name native_prime` or `-- --config-name native2_prime`. Add
`--dry-run` before any trailing overrides to list the generated commands, or
`--samples` with comma-separated IDs to run a subset. The launcher uses
`on_existing=retry`, which skips completed samples and retries interrupted runs.

For direct commands, `on_existing=fail` rejects an existing run.
`on_existing=skip` skips completed runs and refuses interrupted ones.
`on_existing=retry` skips completed runs and retries interrupted ones.
Use a distinct `artifact_root` for each method and model.

Under the hood, `run_parallel.sh` runs each sample in parallel via the corresponding Python entry point:

| `--pipeline` | Command |
| --- | --- |
| `default` | `python -m zeroshot.run_pipeline` |
| `native` | `python -m zeroshot.pipeline_native` |
| `native2` | `python -m zeroshot.pipeline_native2` |

## pipeline

The proposed method runs through `zeroshot.run_pipeline` with the
[`coder_auditor` workflow](configs/workflow/coder_auditor.yaml).

Example:
```bash
python -m zeroshot.run_pipeline \
    model=gpt6_luna_codex input=test_eccv sample.sample_id=000364 \
    artifact_root=outputs/staged_luna_eccv
```

### Interpretation, coding, and audit

1. The coder writes `interpretation.json` with the orthographic view crops,
   dimensions, and 3D features, then implements `model.py` in CadQuery.
2. Once the interpretation validates, edits to `model.py` trigger a STEP build
   and rendering. Directional Chamfer matching aligns the projected views to
   the drawing crops and highlights clusters of mismatched strokes.
3. The auditor checks the interpretation, renders, and difference images. Its
   structured report attributes each defect to interpretation or coding.
   A rejection turns the findings into tickets for the next coder round.

Both agents can use `fit_edge` to measure line segments, circles, and circular
arcs in the drawing, `calculate_drawing_scale` to estimate millimetres per pixel,
and `evaluate_cad_hypothesis` to test a candidate CAD program.

### Workflow settings and ablations

The default budget is 30 turns per coder round and 20 per audit. Up to two
rejections can open a new round. The workflow can compact the coder's
conversation into notes before an audit that may lead to another round.
Final selection compares verified round submissions and records the chosen
round.

| Override | Effect |
| --- | --- |
| `workflow=ablation_interpretation` | Keeps structured interpretation, automatic builds, and structured audit. Disables `fit_edge`, drawing skeletons, and drawing comparison. |
| `workflow=ablation_measurement` | Restores `fit_edge` and the drawing skeletons while drawing comparison stays disabled. |
| `workflow.review_drawing_diff_clusters=false` | Makes cluster-by-cluster audit responses optional. |
| `workflow.coding_draft_check_after_n_turns=null` | Disables reminders about outstanding coder work. The default threshold is 20 turns. |
| `workflow.fresh_coder=true` | Drops coder history older than the latest verified build. |

### Artifacts

- `workspace/interpretation.json`, `workspace/model.py`, and
  `workspace/audit.json` hold the working files for the sample.
- `workspace/attempts/round_*/coding/*/` contains build attempts. Successful
  builds save `output.step`, projected views, and available overlay and
  unmatched-stroke images. Separate trial builds can be inspected under
  `workspace/trials/`.
- `workspace/reconstruction.json` records the round history and final selection.
  Use it to identify the chosen build. The `resume_from` option can continue
  an interrupted staged run from this history with the same input drawing.
- `events.jsonl` records model calls, tools, and stage outcomes, and
  `checkpoints.sqlite` stores graph checkpoints.

## pipeline_native

Native is the single-coder baseline. It uses the same drawing and projection
convention as the staged method. Its two tools are `run_shell` and `load_image`.
The coder writes a self-contained CadQuery script in `workspace/model.py` and
assigns the final solid in millimetres to `result`. The evaluator executes the
submitted script when scoring.

Example:
```bash
python -m zeroshot.pipeline_native \
    model=gpt6_luna_codex input=test_eccv sample.sample_id=000364 \
    artifact_root=outputs/native_luna_eccv
```

[The Native config](configs/native.yaml) defaults to GPT-6 Luna and a
150-turn cap. An ordinary final answer ends generation. A missing, empty, or
symlinked program is recorded as a submission failure. The default
`model_retries=5` covers transport failures and output-limit retries. An
output-limit retry asks the coder to finish its current program. A turn-limit
failure is recorded as `turn_limit_exceeded`.

### Run records and retrospective

| File | Contents |
| --- | --- |
| `run.json` | Redacted resolved settings, input hashes, dependency versions, and run type. |
| `events.jsonl` | Streamed model and tool events, including partial output when generation is interrupted. |
| `messages.json` | Saved generation transcript. |
| `reasoning_traj.md` | Post-generation retrospective written by the model from the saved conversation and program. |
| `retrospective_events.jsonl`, `retrospective_messages.json` | Events, request, and response for the retrospective call. |

The runner records `run_completed` when it saves generation. The retrospective
runs afterward and has its own success or failure status. If it fails, the
saved generation remains available for scoring. Use `console=false` for a
quiet run with logs still recorded.

### Native′

[Native′](configs/native_prime.yaml) is Native with
[Native 2′](#native-2)'s `auto_build` and no auditor. After each tool turn that
changes `model.py`, the same verifier builds the program and renders the six
standard orthographic views and perspective views under
`workspace/attempts/round_000/coding/*/`, and the report goes to the
generator before its next turn. Its system prompt adds Native 2′'s
`automatic_build.md` and `model_frame.md`.

Example:
```bash
python -m zeroshot.pipeline_native --config-name native_prime \
    model=gpt6_luna_codex input=test_eccv sample.sample_id=000364 \
    artifact_root=outputs/native_prime_luna_eccv
```

## pipeline_native2

[Native 2](configs/native2.yaml) adds an auditor to Native. The auditor receives
the drawing and the coder's final message, can inspect and test the program
with the same two tools, and ends its free-text report with `VERDICT: ACCEPT`
or `VERDICT: REJECT`. Rejection sends the audit report back to the coder for
revision. Any changes the auditor makes to the submitted program are reverted
before the next stage.

Example:
```bash
python -m zeroshot.pipeline_native2 \
    model=gpt6_luna_codex input=test_eccv sample.sample_id=000364 \
    artifact_root=outputs/native2_luna_eccv
```

### Rounds, retries, and final selection

- The default budgets are 30 turns per coder round and 20 per audit.
  `max_audits=2` permits up to three coder rounds.
- Before an audit that can lead to another coder round, the model summarizes
  the coder's transcript into notes. The next coder request includes the notes,
  audit report, and input drawing. Set `compaction_model=null` to keep the
  full conversation in context.
- When a stage ends without a valid submission, it retries in the same
  conversation with at least `retry_turns=10` turns available, up to
  `max_stage_validation_retries=3` times. Exhaustion records
  `turn_limit_exceeded` or `stage_validation_failed`.
- With `final_selection=true`, completed programs are saved under
  `workspace/submissions/round_NNN/`. A final selector compares those
  programs with the drawing and chooses an existing round. A single candidate
  is selected directly. The chosen program becomes `workspace/model.py`.
  `final_selection.json` records the choice, and
  `selection_messages.json` records the comparison when the selector was called.

The run records follow Native's layout. `audit_messages.json` holds the
auditor's transcript. In `events.jsonl`, look for `audit_verdict`,
`stage_validation_retry`, and `final_selection` to trace round transitions.
The retrospective covers the coder's conversation.

### Native 2′

[Native 2′](configs/native2_prime.yaml) enables `auto_build`. After each coder
tool turn that changes `model.py`, it uses the staged verifier to build the
program and render six standard orthographic views and perspective views under
`workspace/attempts/round_*/coding/*/`. The auditor receives the latest build
report. This ablation provides build and render feedback with drawing
comparison disabled.

Example:
```bash
python -m zeroshot.pipeline_native2 --config-name native2_prime \
    model=gpt6_luna_codex input=test_eccv sample.sample_id=000364 \
    artifact_root=outputs/native2_prime_luna_eccv
```

## evaluation

All three entry points write `score.json` when `sample.target_step_path` is
configured. The shared [scoring config](configs/evaluation/default.yaml)
sets geometric tolerances, surface sampling, and metric thresholds.

### Which STEP is scored

- **Staged pipeline.** The scorer uses the selected round's verified STEP
  when final selection exists. Otherwise, it searches the attempts from
  newest to oldest for a verified STEP. Use `--last-only` when rescoring
  to restrict this fallback to the last attempt.
- **Native, Native 2, and Native 2′.** The scorer builds the final
  `workspace/model.py` in the recorded sandbox and saves a successful build
  at `scoring_build/output.step`. For Native 2 and 2′, this is the selected
  program when final selection succeeds. Use `--build-timeout-s` to
  override the native build time limit when rescoring.

`score.json` records the prediction and target paths, build status, metrics,
and errors. A completed generation can have `NO_PREDICTION` if it produced no
scorable STEP. Check `skipped_attempts` and `errors` for the cause.

### Rescore and aggregate

Rescoring runs locally and makes no model calls. Pass the sample directories
to `run_scoring` and the parent directory for one dataset to `aggregate_run`.
For runs launched with `run_parallel.sh`, the dataset directory is
`<out>/<dataset>/`.

Examples:
```bash
python -m zeroshot.evaluation.run_scoring \
    --run-dir outputs/staged_luna_eccv/*/ \
    --target-dir data/test_eccv/target_step

python -m zeroshot.evaluation.aggregate_run \
    --run-dir outputs/staged_luna_eccv
```

The rescoring command matches each sample directory name to
`<target-dir>/<sample_id>.step`. It skips directories with a missing
`events.jsonl` or reference STEP. For IterCAD or Ortho2CAD runs, pass the
corresponding STEP directory from the input table.

To evaluate a single STEP pair directly, use `score_pair`. For a completed run,
`score.json` records the verified prediction path as `pred_step`.

```bash
python -m zeroshot.evaluation.score_pair \
    --pred /path/to/prediction.step \
    --gt data/test_eccv/target_step/000364.step
```

### Metrics and aggregation

Mesh IoU, squared Chamfer and Hausdorff distances, and ECCV F1 share
ground-truth-based normalization (`reference_extent=1.8`). The scorer aligns
bounding-box centres and chooses the pose with greatest IoU among 24 cube
rotations. It takes the best ECCV F1 among poses within 0.001 IoU of the best
to account for symmetric parts. ECCV mean F1 averages surface, edge, vertex,
and topology F1.

`aggregate_run` writes `summary.json` with per-sample records and aggregate
metrics. The `summary.itercad` fields report AUC-TR and the valid-only mean and
median squared Chamfer distance with the ground-truth bounding-box diagonal
normalized to one. Generation failures count in the AUC-TR denominator. If an
evaluator error leaves a valid build without a Chamfer distance, the
Chamfer-based aggregates are undefined. Use a consistent metric protocol
across runs before comparing or pooling their scores.


## Interactive debugging

`interactive_debug` reopens a finished staged run's coder or auditor
conversation at a chosen round, so you can ask the agent why it built or
judged something. It works on a copy: the original `checkpoints.sqlite` and
workspace stay read-only, and no pipeline stage is resumed.

```bash
python -m zeroshot.interactive_debug \
    --run outputs/staged_luna_eccv/000364/checkpoints.sqlite \
    --stage coder --round 0
```

Enter one question per line; `/reset` starts a fresh branch from the same
checkpoint and `/quit` exits. Sessions are written to
`<run>/dialogues/<stage>_<round>_<time>/` unless `--output-dir` is given.
`--checkpoint-id` selects a specific checkpoint, including an unsuccessful
submission, and `--prepare-only` checks the restoration without calling the
model.