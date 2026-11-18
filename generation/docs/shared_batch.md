# Shared-stage batch (`dramachain-agent shared`)

`dramachain-agent shared` runs a batch of scripts through several model combinations while generating the upstream stages only once per script, so every candidate of the stage you are comparing starts from byte-identical inputs.

Implementation: `dramachain_agent/shared_batch.py`. For the plain Cartesian-product runner see [`shared` vs `batch`](#shared-vs-batch).

## Why

A batch is the product LLM × Image × Video × Script. With `dramachain-agent batch` every combination runs the whole pipeline, so two combinations that differ only in the video model still get two different storyboards, portrait sets and keyframes. That costs API calls, and it means the video models are not compared on the same input.

`shared` runs the components that are fixed once per script in a shared directory, copies the results into one branch directory per combination, and lets each branch run only the stages that depend on the variable components. DramaChain Bench ([arXiv:2609.00646](https://arxiv.org/abs/2609.00646)) uses this to produce candidate items for one stage at a time.

## How it works

### 1. Checkpoint skipping

Every pipeline stage first looks for its output in the run directory and loads it instead of calling a model. `shared` therefore needs no branch-specific pipeline code: it pre-populates a branch directory and the normal pipeline skips what is already there.

| Artifact already present | Stage that is skipped |
|---|---|
| `characters.json` | character extraction |
| `character_portraits_registry.json` listing every visible character | portrait generation (otherwise only missing `<view>_candidates/candidate_<k>.png` are generated) |
| `key_elements_registry.json` with all images on disk | key-element extraction and reference images (a text-only registry skips the extraction only) |
| `storyboard.json` | storyboard design |
| `shots/<i>/shot_description.json` | per-shot decomposition |
| `scene_anchors.json` | global scene anchoring (grid paradigms) |
| `camera_tree.json` | camera grouping / camera-tree inference |
| `shot_durations.json` | adaptive duration estimation |
| `shots/<i>/<frame>_candidates/candidate_<k>.png`, `<frame>_selector_output.json` | frame generation, reference selection |
| `shots/<i>/composite_grid.png` + `grid_panels/` | composite-grid generation |
| `shots/<i>/video_candidates/video_<k>.mp4` | clip generation, unless the input frames or `shot_description.json` are newer than the clip |
| `*_judge_result.json` | AutoJudger scoring |

All files are described in [run_layout.md](run_layout.md).

### 2. Shared stage → copy → branch run

For each script:

1. **Shared stage.** If the split point (next section) is `llm` or `llm_image`, the fixed prefix runs once in `<batch_dir>/_shared__<script_id>/`. The pipeline there is built from the LLM and the *first* image and video YAML of the lists.
2. **Copy.** The shared artifacts are copied into every branch directory `<batch_dir>/<llm>-<image>-<video>__<script_id>/` (the names are the YAML file stems).
3. **Branch run.** Each branch runs the complete pipeline with its own components. Stages whose outputs were copied are skipped.
4. **Metrics.** The shared stage's timings and token usage are merged into each branch's `_metrics.json`; merged entries carry `from_shared: true`.
5. **Cleanup.** When all branches of the script have finished (successfully or not), the shared directory is deleted unless `keep_shared` is set. If the shared stage itself failed, its directory is kept so that `--resume` can continue it.

`parallel` is a single limit shared by shared stages and branch tasks. Scripts are processed concurrently; the branches of a script start only after its shared stage has finished.

## Fork rules

A component given as a string (or as a one-element list) is **fixed**; a list with two or more entries is **variable**. The order is LLM → Image → Video, and only a fixed prefix is shared:

| LLM | Image | Video | Split point | The shared stage produces | Each branch runs |
|---|---|---|---|---|---|
| list | any | any | `none` | nothing (no shared directory) | the whole pipeline, as `batch` would |
| fixed | list | any | `llm` | `characters.json`, `storyboard.json`, `shots/*/shot_description.json`, `camera_tree.json` | portraits, key-element images, frames, clips, final video |
| fixed | fixed | list | `llm_image` | everything up to and including frames: LLM text, portraits, key-element images, duration estimates, frames (in grid/multiref paradigms also the prepared clip prompts) | clips and the final video |
| fixed | fixed | fixed | `all` | nothing (a single task) | the whole pipeline |

- A fixed component after a variable one is not shared: several image models with one video model gives `llm`, and every branch renders its own clips.
- In the `llm_image` split the shared stage stops after the frames, also when `stop_after_stage` is `videos` (it stops earlier when `stop_after_stage` is `llm_text` or `characters`). A run that stops at frames never renders the camera-change *transition assist* clip of the standard paradigm, so the shared frames do not depend on any video model, and every branch renders its clips with its own video model.
- Because the shared stage uses the first video YAML, that model's `supported_durations` sets the planned maximum shot length when `duration_aware_storyboard` is on, and its `max_reference_images` caps the references in grid/multiref paradigms. Put the most constrained model first, or pin the values with `max_shot_duration_override` / `max_reference_images_override`.
- With `reuse_source_dir` / `reuse_stage` the split point is forced to `none` (each combination copies from the source run by itself). The only exception is an image-fixed, video-variable batch with `multiref` or `composite_grid` explicitly enabled, which stays `llm_image` and copies the source once into the shared directory.

## What is copied into a branch

`llm` split:

- `characters.json`, `storyboard.json`, `camera_tree.json`, and `shot_durations.json` if present
- `shots/<i>/shot_description.json`, with the image-dependent prompt caches `_anchored_motion_desc`, `_anchored_visual_descs` and `_resolved_ref_bundle` removed
- `key_elements_registry.json` reduced to the element text (image paths removed, so the branch renders the element images with its own image model)
- `script_reference_images/` and `script_reference_images.json`

Files already present in the branch are not overwritten.

`llm_image` split: the whole shared directory except `.temp_config.yaml`, `.pipeline_run_state.json`, `script.txt`, `style.txt`, `language.txt`, `user_requirement.txt` and `_metrics.json` (the branch writes its own), and except any video-stage artifacts, which belong to the video model that made them: `final_video.mp4`, `final_video_report.json`, `selection.json`, and in each shot `video.mp4`, `video_candidates/`, `video_FAILED.txt`, `video_judge_result.json`, `video_selector_output.json`, `video_edits/` and `inherit_candidates/`. Afterwards every JSON file in the branch is rewritten so that paths pointing into the shared directory point into the branch.

Both strategies make real copies (no hard links), so a branch can change its files (Web edits, AutoJudger rewrites) without affecting other branches.

## Configuration

A minimal config comparing two video models on shared frames:

```yaml
task_name: video_compare
output_dir: .working_dir/batch_runs
parallel: 2

llm: gpt_5_5.yaml            # fixed
image: nano_banana_2.yaml    # fixed
video:                       # variable: one branch per entry
  - veo_3_1.yaml
  - seedance_2_5.yaml

composite_grid:
  enabled: false             # standard first/last-frame paradigm (see Caveats)

script_dataset: examples/script_dataset.json
script_ids: [sample_001]
style: "cinematic, photorealistic"
language: ""
requirement: ""
```

A complete example ships as [`examples/shared_batch.yaml`](../examples/shared_batch.yaml). It sets the paradigm explicitly with the switches `composite_grid`, `multiref`, `smartref` and `ff_lf_mode`, of which at most one takes effect (the first of `smartref`, `multiref`, `composite_grid`, `ff_lf_mode` that is enabled); its comments list the allowed values. As shipped, all four are off (the standard paradigm), `gpt_5_5` and `nano_banana_2` are fixed, and `veo_3_1` and `seedance_2_5` are the video branches. Component names are file names under `configs/components/{llm,image,video,judger}/` or paths to YAML files.

### Keys

These are all keys `shared` reads from the config file.

| Key | Type | Default | Flag | Meaning |
|---|---|---|---|---|
| `task_name` | string | required | `--task-name` | Batch name; the batch directory is `<output_dir>/<task_name>_<8 hex chars>`. |
| `llm`, `image`, `video` | string or list | required | `--llm`, `--image`, `--video` | Component YAMLs. String = fixed, list = variable. |
| `script_dataset` | path | required | `--script-dataset` | JSON array of `{"id", "script", "reference_images"?}`. A `script_reference_images/` folder next to it is copied into the batch directory. |
| `script_ids` | list | all scripts | `--script-ids` | Run only these ids. Cannot be combined with `script_sample`. |
| `script_sample` | int | — | `--script-sample` | Run a random sample of N scripts. |
| `script_seed` | int | — | `--script-seed` | Seed for `script_sample`. |
| `style` | string | `"动漫风格"` ("anime style") | `--style` | Free-text visual style used in the prompts. It is also matched by keyword against the presets in [`configs/styles/`](../configs/styles/); the matching preset's `allow_photoreal` flag decides whether grid-paradigm prompts get anti-photorealism constraints. |
| `language` | string | `""` | `--language` | Language of spoken lines (e.g. `English`); empty keeps the script's language. |
| `requirement` | string | `""` | `--requirement` | Extra instructions for the storyboard stages. |
| `output_dir` | path | `.working_dir/batch_runs` | `--output-dir` | Parent of the batch directory. |
| `parallel` | int | `1` | `--parallel` | Maximum number of concurrently running shared stages and branch tasks. |
| `export` | bool | `false` | `--export` | After each task, build `final_report.json` and upload it with its media to S3-compatible object storage (`configs/global.yaml` or the `S3_*` variables); without storage it warns and keeps the report local. Unrelated to `dramachain-agent export`. |
| `stop_after_stage` | string | full run | `--stop-after-stage` | `llm_text`, `characters`, `frames` or `videos` (see below). |
| `keep_shared` | bool | `false` | `--keep-shared` | Keep `_shared__*` directories after the batch. |
| `adaptive_duration` | bool | `true` | — | Estimate a duration per shot with the LLM (`shot_durations.json`); each video model snaps it to its `supported_durations`. |
| `duration_aware_storyboard` | bool | `false` | — | Plan shots for the video model's maximum clip length. Always on when the video class is Seedance, Wan or MiniMax. |
| `max_shot_duration_override` | int | — | — | Maximum shot length (s) for the duration-aware storyboard instead of the value derived from the first video model. |
| `max_reference_images_override` | int | — | — | Cap reference images at `min(model max_reference_images, value)` so that all video models of a batch get the same reference set. |
| `force_ff2v_only` | bool | `false` | — | No last frames; every clip is first-frame-to-video. Switched on automatically when the video YAML declares `flf2v_supported: false`, has no `init_args.refimg2v_model` and no grid/multiref paradigm is active. |
| `composite_grid` | mapping | *absent = enabled* | — | Grid paradigms: `enabled`, `strategy` (`grid2v` or `keyframe2v`, default `grid2v`), `visual_refine_with_vlm` (default `true`). `max_cuts_per_shot` and `fallback_to_standard` are accepted but have no effect. |
| `multiref` | mapping | disabled | — | `enabled: true`: skip frames, generate each clip from portraits plus scene/prop reference images. |
| `smartref` | mapping | disabled | — | `enabled: true`: multiref plus a continuation frame picked from the parent shot's clip. Optional `vlm` (an `init_args` block, or `provider`/`model`) overrides the model that picks the frame. |
| `ff_lf_mode` | mapping | disabled | — | `enabled: true`: standard paradigm, but a camera change uses the parent shot's frame as an image reference instead of a transition assist clip. Needs `composite_grid: {enabled: false}`, since any other active paradigm switch turns it off. |
| `selection_mode` | string | `manual` | — | `manual`, `random`, `auto_fixed` or `auto_adaptive`; see [auto_judger.md](auto_judger.md) and [selection.md](selection.md). |
| `judger` | string or mapping | — | — | Judger YAML (file name under `configs/components/judger/` or a path), or an inline mapping with the same fields. Needed by the `auto_*` modes. |
| `judger_score_threshold` | int | `7` | — | Pass mark (1–10) for `auto_adaptive`. |
| `max_judger_iterations` | int | `3` | — | Iterations per stage for `auto_adaptive`. |
| `max_portrait_iterations`, `max_frame_iterations`, `max_video_iterations` | int | `max_judger_iterations` | — | Per-stage overrides. |
| `judger_retry_candidates` | int | `3` | — | Candidates generated by an `auto_adaptive` retry. |
| `character_candidate_count`, `frame_candidate_count`, `video_candidate_count` | int | from the component YAML (`1` in the shipped files) | — | Candidates per portrait view, per frame and per clip. |
| `reuse_source_dir`, `reuse_stage` | path, string | — | — | Before running, copy the artifacts of an existing run directory up to `llm_text`, `characters`, `frames` or `videos`. |

`stop_after_stage` values:

| Value | The run stops after |
|---|---|
| `llm_text` | characters, key-element text (grid/multiref), storyboard, shot descriptions, camera tree, duration estimates; no images |
| `characters` | characters and portraits, plus key-element images in grid/multiref paradigms; the storyboard is not designed |
| `frames` | everything up to the frames (multiref/smartref have no frames; multiref prepares the clip prompts instead) |
| `videos` | the per-shot clips, without `final_video.mp4` (ignored in `auto_adaptive`) |

## Command line

```bash
dramachain-agent shared --config examples/shared_batch.yaml
dramachain-agent shared --config examples/shared_batch.yaml --parallel 4 --keep-shared

# no config file: task name, components and dataset on the command line
dramachain-agent shared --task-name video_compare \
  --llm gpt_5_5.yaml --image gpt_image_2.yaml \
  --video seedance_2_5.yaml wan_3_0.yaml minimax_h3.yaml \
  --script-dataset examples/script_dataset.json

dramachain-agent shared --resume .working_dir/batch_runs/video_compare_1a2b3c4d
```

| Flag | Config key | Notes |
|---|---|---|
| `--config FILE` | — | Config file. There is no implicit default. |
| `--llm/--image/--video FILE [FILE ...]` | `llm`, `image`, `video` | One value = fixed, several = variable. |
| `--script-dataset`, `--script-ids`, `--script-sample`, `--script-seed` | same names | |
| `--task-name`, `--style`, `--language`, `--requirement` | same names | |
| `--output-dir`, `--parallel`, `--stop-after-stage` | same names | |
| `--export`, `--keep-shared` | `export`, `keep_shared` | Can only switch the feature on. |
| `--batch-dir DIR` | — | Use `DIR` as the batch directory instead of `<output_dir>/<task_name>_<id>`. |
| `--no-report` | — | Do not write `final_report.json` (it is still written with `--export`). |
| `--resume BATCH_DIR` | — | Repair an existing batch; see [Resuming](#resuming). |

Precedence: a flag that is given overrides the config key, the config key overrides the built-in default. `generate_report: false` in the config file turns the report off like `--no-report`; a `no_report` key is ignored. Keys without a flag (AutoJudger, candidate counts, paradigm blocks, duration options, reuse) can only be set in the config file. Without `--config`, the task name, all three components and the dataset must be given as flags.

Relative paths on the command line are resolved against the current directory first and then against `generation/` (or `$DRAMACHAIN_AGENT_HOME`); a path that exists in neither place, such as a new `--output-dir`, is taken relative to the current directory. A bare component file name is looked up in `configs/components/<type>/`. The command then changes into `generation/`, so relative paths inside the config file, and the default `output_dir`, are resolved against `generation/`.

The exit status is 0 once the batch has finished, even if tasks failed; check `batch_summary.json`. Argument errors, including a missing config file, script dataset or `--resume` directory, exit with 2; a missing component YAML exits with 1.

## Output layout

```
<output_dir>/<task_name>_<8 hex chars>/     # or the directory given by --batch-dir
├── _batch_meta.json                       # batch parameters and script texts; read by --resume and by dramachain-agent export
├── script_reference_images/               # copied from next to the dataset, if present
├── _shared__<script_id>/                  # shared stage (llm / llm_image); removed unless keep_shared
├── <llm>-<image>-<video>__<script_id>/    # one run directory per combination and script
├── batch_summary.json                     # results of the tasks run by this invocation
└── config.yaml                            # only for jobs submitted from the Web UI
```

Each run directory is laid out as in [run_layout.md](run_layout.md). Turn run directories into evaluation samples with `dramachain-agent export` ([export.md](export.md)).

`batch_summary.json` is a list with one entry per task: `task` (`"<llm> × <image> × <video> × <script_id>"`), `status` (`ok` or `error`), `result` (ok) or `error`, `elapsed` (seconds), `completed_stage`, `stopped_early`, `report_path`, `requested_stop_stage`. A failed shared stage yields one `error` entry per combination of that script.

`_batch_meta.json` holds `llm_list`, `image_list`, `video_list`, `split_point`, `style`, `language`, `requirement`, `keep_shared`, `scripts` (a list of `[id, script, reference_images]`), the AutoJudger keys (`selection_mode`, `judger_file`, `judger_dict`, `judger_score_threshold`, `max_judger_iterations`, `judger_retry_candidates`, `max_*_iterations`), `adaptive_duration`, `duration_aware_storyboard`, `max_shot_duration_override`, `max_reference_images_override`, `force_ff2v_only`, the paradigm blocks (`composite_grid`, `multiref`, `smartref`, `ff_lf_mode`), `reuse_source_dir`, `reuse_stage` and `candidate_overrides`.

## Resuming

`dramachain-agent shared --resume <batch_dir>` repairs a batch in place:

1. **Failed shared stages.** Scripts with a shared-stage error in `batch_summary.json`, or a `_shared__<id>/` without a successful `.pipeline_run_state.json`, get the shared stage and all their branches re-run. The partial shared directory is reused, so finished stages are skipped.
2. **Missing branches.** For a successful shared directory whose branch directories are missing, the branches are rebuilt from it. This needs the shared directory to still exist (`keep_shared`, or a run interrupted before cleanup).
3. **Incomplete branches.** A branch is resumed when it has no run state; its state is `error`, `running`, `cancelled`, `interrupted` or `partial_success`; it has shot failure markers; clips or the final video are missing after a success; or it stopped early at a stage other than the current `--stop-after-stage`.

Resumed branches keep their successful frames and clips and only regenerate failed or missing shots.

Only `--parallel` (default 1), `--stop-after-stage`, `--export` and `--no-report` are read on resume. Everything else comes from `_batch_meta.json` (reconstructed from `batch_summary.json` and the shared directories if it is missing) and from each branch's `.temp_config.yaml`.

To continue a batch that was stopped on purpose, resume it with the next stage (`--stop-after-stage videos`) or without `--stop-after-stage` to run to `final_video.mp4`. Pass the original stop stage again to only repair failures.

`batch_summary.json` is rewritten with the tasks re-run by this invocation only.

## `shared` vs `batch`

| | `batch` | `shared` |
|---|---|---|
| Components in the config | lists only | string (fixed) or list (variable) |
| Config file and component flags | `--batch-config` and `--llm/--image/--video` are mutually exclusive | flags override the config |
| Upstream stages | re-run for every combination | run once per script and copied |
| Frames and the video model | in the standard paradigm, camera-change frames of a full run use each combination's video model (transition assist clip) | `llm_image`: frames are made once, without any video model |
| Config keys only honoured by `shared` | — | `keep_shared` |
| `reuse_source_dir` / `reuse_stage` | every combination copies from the source run | usually forces the split point to `none`, so every branch copies from the source run (one exception, see [Fork rules](#fork-rules)) |
| Batch directory | `_batch_meta.json`, `batch_summary.json` | the same, plus `_shared__*` |
| Resume | incomplete tasks | failed shared stages, missing branches, incomplete branches |

Both commands write the same run directories (`<llm>-<image>-<video>__<script_id>/`), `_batch_meta.json` and `batch_summary.json`. The Web UI submits jobs through the same code: it writes `config.yaml` into the batch directory and starts `shared --config <batch_dir>/config.yaml --batch-dir <batch_dir>` (or `batch` for Cartesian jobs).

## Choosing the fork stage for benchmark items

Vary only the component of the stage under comparison and fix everything upstream of it:

| Stage compared | Fix | Vary | Split point | `stop_after_stage` | Candidates share |
|---|---|---|---|---|---|
| Storyboard (LLM) | one image, one video model | LLM | `none` | `llm_text` | the script (nothing upstream) |
| Portraits and keyframes (image model) | LLM | image | `llm` | `frames` | characters, storyboard, shot descriptions, camera tree |
| Shot clips (video model) | LLM, image | video | `llm_image` | leave empty | all LLM text, portraits, reference images, frames |

- Episode-level items (`final_video.mp4`) come out of the same runs when the stop stage is left empty.
- Set the paradigm explicitly (`composite_grid: {enabled: false}` for the standard first/last-frame paradigm, or enable a grid or multiref mode) and keep it the same for the whole batch.
- Leave `selection_mode: manual` and the candidate counts at 1 to keep each model's first output; the AutoJudger modes change which candidate becomes the canonical file.
- Stopping image-model batches at `frames` also keeps the video model out of frame generation in the standard paradigm.
- Only upstream artifacts are identical. Inside a branch the clip prompt is still adapted to the model (durations snapped to `supported_durations`, spoken lines only for audio-capable models).
- `dramachain-agent export` picks the stage of the first variable component by itself ([export.md](export.md#which-stages-are-exported)).

## Caveats

These follow from the current code:

1. **No `composite_grid` block means grid2v.** The pipeline treats a missing block as enabled: every shot is split into internal cuts, rendered as a 2×2 or 3×3 composite grid, and animated from the cropped panels; camera-tree inference is skipped. A video model with fewer than 4 reference-image slots (Veo 3.1 accepts 3) cannot run grid2v. Keep an explicit paradigm in your own configs, as the shipped examples do; add `composite_grid: {enabled: false}` for the standard paradigm. The Web UI always writes the block.
2. **`llm` split, per-branch LLM work.** The shared stage runs only character extraction, storyboard, decomposition and camera tree. Key-element extraction and global scene anchoring (grid/multiref paradigms) and adaptive duration estimation (on by default) therefore run once per branch, as separate LLM calls. Set `adaptive_duration: false` when durations must match across branches.
3. **`auto_adaptive` in a shared batch.** Each branch starts a fresh adaptive loop on the copied judge results; portraits or frames that stayed below the threshold in the shared stage are retried again inside every branch, and branches can diverge. Use `manual` or `auto_fixed` for benchmark items.
4. **Name collisions.** Branch directories use YAML file stems, so two component files with the same stem in different directories map to the same branch.
