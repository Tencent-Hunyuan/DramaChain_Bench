# Run directory layout

This page lists the files a single pipeline run (one script with one LLM / image / video combination) writes into its run directory, grouped by stage.

## Where run directories are

| Launched by | Run directory |
|---|---|
| `dramachain-agent batch` / `shared` | `<batch_dir>/<llm>-<image>-<video>__<script_id>/` (YAML file stems) |
| shared stage of `shared` | `<batch_dir>/_shared__<script_id>/` (same layout, up to the stage it stops at) |
| Web UI | one directory per subtask inside the task's batch directory under `$DRAMACHAIN_AGENT_WORK_DIR` (default `generation/.working_dir/`) |

Paths below are relative to the run directory. `<i>` is a shot index, `<k>` a candidate index, `<c>` an internal-cut index, `<view>` is `front`, `side` or `back`, and `<frame>` is `first_frame` or `last_frame`. Every stage loads existing outputs instead of regenerating them, which is what makes resuming and the [shared-stage batch](shared_batch.md) work. [`dramachain-agent export`](export.md) reads these files to build evaluation samples.

## Paradigms

Which frame and clip files appear depends on the video paradigm of the run:

| Paradigm | Enabled by | Frames stage | Clip input (`video_mode`) |
|---|---|---|---|
| standard | all paradigm blocks disabled, including `composite_grid: {enabled: false}` | first frame, plus last frame for shots with `variation_type` `medium`/`large` | `ff2v` (1 frame) or `flf2v` (2 frames) |
| ff_lf | `ff_lf_mode: {enabled: true}` with `composite_grid: {enabled: false}` | as standard, but a camera change uses the parent shot's frame as image reference | as standard |
| grid2v | `composite_grid: {enabled: true}`, or no `composite_grid` block at all | one 2×2 or 3×3 composite grid per shot, cropped into panels | `refimg2v` from the panels |
| keyframe2v | `composite_grid: {enabled: true, strategy: keyframe2v}` | 2–9 independent keyframes per shot | `refimg2v` from the keyframes |
| multiref | `multiref: {enabled: true}` | skipped | `refimg2v` from portraits and scene/prop images (`t2v` if there are none) |
| smartref | `smartref: {enabled: true}` | skipped | as multiref, plus a continuation frame from the parent shot's clip |

At most one paradigm is active: when several switches are on, the first of `smartref`, `multiref`, `composite_grid`, `ff_lf_mode` wins and the others are turned off with a warning.

`force_ff2v_only: true` removes all last frames. A video model without first/last-frame support but with a reference-to-video model gets `refimg2v` with `[first, last]` instead of `flf2v`.

## Overview

```
<run>/
├── .temp_config.yaml  .pipeline_run_state.json
├── script.txt  style.txt  user_requirement.txt  language.txt
├── script_canonical.txt  script_reference_images.json  script_reference_images/
├── run.log  api_call.log  _metrics.json
├── characters.json
├── key_elements_registry.json  key_elements/
├── storyboard.json  scene_anchors.json  camera_tree.json  shot_durations.json
├── llm_moderation_rewrites.json
├── character_portraits_registry.json
├── character_portraits/<idx>_<name>/
├── shots/<i>/
│   ├── shot_description.json
│   ├── first_frame.png  last_frame.png  <frame>_candidates/  <frame>_selector_output.json
│   ├── composite_grid.png  composite_grid_prompt.json  grid_panels/
│   ├── video_candidates/  video.mp4
│   └── *_judge_result.json  *_FAILED.txt
├── character_portrait_selection.json  frame_selection.json  selection.json
├── final_video.mp4  final_video_report.json  final_report.json
└── adaptive_iteration_log.json  _judge_progress.json  _adaptive_snapshots/
```

Only the files that apply to the run's paradigm and options are created.

## Run inputs and bookkeeping

Written by `batch` / `shared` when the task starts.

| File | Content |
|---|---|
| `.temp_config.yaml` | Full configuration of the run: the three component YAMLs under `chat_model`, `image_generator`, `video_generator`, an optional `judger` block, the run-level keys and `working_dir`. Read again on resume. |
| `.pipeline_run_state.json` | `state` (`running`, `success`, `partial_success`, `error`, …), `completed_stage`, `stopped_early`, `requested_stop_stage`, `shot_failures`, `error`, `report_path`, `started_at`, `ended_at`, `updated_at`. |
| `script.txt` | Script text from the dataset. |
| `style.txt` | Visual style text. |
| `user_requirement.txt` | Requirement given to the storyboard stages; a first-frame-only instruction is prepended when `force_ff2v_only` is in effect. |
| `language.txt` | Language for spoken lines; empty keeps the script's language. |
| `script_reference_images.json` | Only for dataset entries with `reference_images`: the image manifest (`id`, `filename`, `local_path`, …). |
| `script_reference_images/` | Local copies of those reference images. |
| `script_canonical.txt` | With reference images: the script after mentions of the images were normalised to `script_reference_image_<n>`. |
| `run.log` | Console output of this run. |
| `api_call.log` | One JSON line per LLM, image or video API call: stage, model, truncated input and output, status, duration, token usage. |
| `_metrics.json` | Per-stage wall time, token usage and API calls. Entries taken over from a shared stage carry `from_shared: true`. |

## Stage 1: LLM text

| File | Content |
|---|---|
| `characters.json` | Characters: `idx`, `identifier_in_scene`, `is_visible`, `static_features`, `dynamic_features`, `speaker_alias`, `voice_style`. Duplicate names are renamed `<name>_v2`, `<name>_v3`, …. |
| `key_elements_registry.json` | grid, multiref and smartref only, extracted before the storyboard. Scene elements (grid) or scenes and props (multiref): `element_id`, `type`, `name`, `slugline`, `description`, `views`, `variant_of`; after rendering also `image_paths` (view → path), `image_path` (front) and `image_prompts`. |
| `storyboard.json` | Shot briefs: `idx`, `is_last`, `cam_idx`, `visual_desc`, `audio_desc`. |
| `shots/<i>/shot_description.json` | The full shot: `variation_type` (`small`/`medium`/`large`), `ff_desc`, `ff_vis_char_idxs`, `lf_desc`, `lf_vis_char_idxs`, `motion_desc`, `audio_desc`, `internal_cuts` (grid), `key_element_ids` (grid, multiref). Later stages add `composite_grid_config` or `grid_config` and cached prompt rewrites (`_anchored_visual_descs`, `_anchored_motion_desc`, `_resolved_ref_bundle`). |
| `scene_anchors.json` | grid only: one global LLM pass that assigns a scene element (and its view) to every shot. |
| `camera_tree.json` | Cameras with `idx` and `active_shot_idxs`. In standard, ff_lf and smartref runs an LLM also infers `parent_cam_idx`, `parent_shot_idx`, `reason`, `is_parent_fully_covers_child`, `missing_info`; grid and multiref runs only group the shots. |
| `shot_durations.json` | With `adaptive_duration`: estimated seconds per shot (`{"<i>": seconds}`). Each video model snaps the value to its `supported_durations`. |
| `llm_moderation_rewrites.json` | Written when an LLM input had to be rewritten after repeated content-moderation blocks: stage, original and final text, rounds, whether it passed, rewrite models. |

## Stage 2: Characters and reference elements

| File | Content |
|---|---|
| `character_portraits/<idx>_<name>/<view>.png` | Canonical front, side and back portraits. Characters with `is_visible: false` get none. |
| `character_portraits/<idx>_<name>/<view>_candidates/candidate_<k>.png` | Portrait candidates. Candidate group *k* is the three views with index *k*; side and back candidates are generated from the canonical `front.png`. Candidate 0 is copied to `<view>.png` unless the file already exists. |
| `character_portraits/<idx>_<name>/portrait_prompt.json` | Prompt of the front portrait and the script reference images it used. |
| `character_portraits/<idx>_<name>/portrait_errors.txt` | Errors of failed candidates. |
| `character_portraits_registry.json` | `{name: {view: {path, description}}}` for the views `front`, `side`, `back`; later stages look portraits up here. |
| `key_elements/scenes/<element_id>/<view>.png`, `key_elements/props/<element_id>/<view>.png` | grid, multiref and smartref: reference images of the key elements (`front`, plus `back`, `left`, `right`, `top` or `bottom` where requested; other views are generated from the front). |

## Stage 3: Frames

Standard and ff_lf:

| File | Content |
|---|---|
| `shots/<i>/first_frame.png`, `shots/<i>/last_frame.png` | Canonical keyframes used as clip input. `last_frame.png` exists only for shots that need it. |
| `shots/<i>/<frame>_candidates/candidate_<k>.png` | Frame candidates; `candidate_<k>_FAILED.txt` records a failed one. Last-frame candidate *k* is generated from first-frame candidate *k*. |
| `shots/<i>/<frame>_selector_output.json` | Reference images chosen for this frame and the image prompt (`reference_image_path_and_text_pairs`, `text_prompt`). |
| `shots/<i>/last_frame_candidates/candidate_<k>_selector_output.json` | Selector output per last-frame candidate; the selected one is copied to `last_frame_selector_output.json`. |
| `shots/<i>/transition_video_from_shot_<p>.mp4`, `shots/<i>/new_camera_<cam>.png` | Standard paradigm only, for the first shot of a camera whose parent is shot *p*: a helper clip rendered with the video model and the frame taken from it, used as the main reference for the new camera angle. Not produced in ff_lf runs or when the run stops at `frames`. |

grid2v:

| File | Content |
|---|---|
| `shots/<i>/composite_grid.png` | The shot's internal cuts drawn as one 2×2 or 3×3 contact sheet (never 3×3 when the video YAML declares `max_reference_images` below 9). |
| `shots/<i>/composite_grid_prompt.json` | Prompt, reference images, grid size and aspect ratio of the sheet. |
| `shots/<i>/grid_panels/panel_<c>.png` | Cells cropped from the sheet; these are the clip's reference images. |
| `shots/<i>/first_frame.png` | Copy of the sheet. |

keyframe2v:

| File | Content |
|---|---|
| `shots/<i>/grid_panels/panel_<c>.png` | One independently generated keyframe per internal cut; these are the clip's reference images. |
| `shots/<i>/grid_panels/panel_<c>_prompt.json` | Prompt and reference images of that keyframe. |
| `shots/<i>/first_frame.png` | Copy of `panel_0.png`. |

multiref and smartref write no frame files.

## Stage 4: Clips

| File | Content |
|---|---|
| `shots/<i>/video_candidates/video_<k>.mp4` | Clip candidates; `video_<k>_FAILED.txt` records a failed one. With an integer `seed` in the video `inference_params`, candidate *k* uses `seed + k`. |
| `shots/<i>/video_candidates/index.json` | `shot_idx`, `mode`, `reference_frames`, `video_params`, and `candidates` (`index`, `path`, `mode`, `seed`, `cached`, `ok`, `error`, `moderation_rewrite`); optionally `moderation_rewrite`, `grid_config` (grid), `reference_labels` and `key_element_ids` (multiref), `estimated_duration` and `actual_duration` (adaptive duration). |
| `shots/<i>/video.mp4` | Canonical clip of the shot; see [selection.md](selection.md) for how it is chosen. |
| `shots/<i>/_visual_refined_motion_descs.json` | grid only: cache of the per-cut motion text rewritten by a VLM from the panels (`composite_grid.visual_refine_with_vlm`). |
| `shots/<i>/inherit_candidates/` | smartref only: end frames cut from the parent shot's clip, plus `_continuation_choice.json` with the VLM's decision. |

## Stage 5: Final video and reports

| File | Content |
|---|---|
| `final_video.mp4` | One clip per shot, concatenated in shot order. Clips are scaled to the first clip's resolution and frame rate and encoded as H.264/AAC. Shots without a usable clip are left out. |
| `final_video_report.json` | `used` (`shot_idx`, `path`), `missing` shot indices, `open_failed` (clips that could not be opened), `generated_at`. |
| `final_report.json` | Structured summary of the run (inputs, characters, shots, selections, metrics, judge logs) with run-relative paths. Written unless `--no-report`; `--export` also uploads the media and adds their URLs. `dramachain-agent export` reads the clip prompts actually sent to the video model from it. |
| `.upload_cache.json` | `--export` only: files already uploaded. |

## AutoJudger outputs

Present only with `selection_mode: auto_fixed` or `auto_adaptive`; see [auto_judger.md](auto_judger.md).

| File | Content |
|---|---|
| `character_portraits/<idx>_<name>/portrait_group_judge_result.json` | Scores of the portrait candidate groups. |
| `shots/<i>/first_frame_judge_result.json` | Scores of the first-frame candidates of a shot without a last frame. |
| `shots/<i>/frame_pair_judge_result.json` | Scores of the first/last-frame candidate pairs of a shot with a last frame. |
| `shots/<i>/video_judge_result.json` | Scores of the clip candidates, including six per-dimension scores. |
| `adaptive_iteration_log.json` | `auto_adaptive`: one record per iteration (scores, suggestions, applied edits, strategy). |
| `_judge_progress.json` | `auto_adaptive`: live progress for the Web UI. |
| `_adaptive_snapshots/iter_<n>/` | `auto_adaptive`: copies of the artifacts taken before each regeneration, with `manifest.json`. |

## Selection files

Optional; see [selection.md](selection.md).

| File | Content |
|---|---|
| `selection.json` | Chosen clip candidate per shot, used for `final_video.mp4`. |
| `frame_selection.json` | Chosen first/last-frame candidate per shot. |
| `character_portrait_selection.json` | Chosen portrait candidate group per character. |

## Failure markers

| File | Meaning |
|---|---|
| `shots/<i>/frame_FAILED.txt` | The shot's frames could not be produced (timestamp, exception, traceback). |
| `shots/<i>/video_FAILED.txt` | No clip could be produced for the shot. |
| `*_candidates/candidate_<k>_FAILED.txt`, `video_candidates/video_<k>_FAILED.txt` | A single candidate failed. |

A run in which some shots failed ends as `partial_success` and still concatenates the available clips. If every shot fails a stage, the run fails, except when every clip failure is a content-moderation block. When the stage runs again (for example on resume), the markers and zero-byte candidates of failed shots are cleared and those shots are regenerated.

## Files written by the Web UI

| File | Content |
|---|---|
| `edit_history.json`, `<frame>_edits/`, `video_edits/` | Versions from free-form editing. An active edited version is never overwritten by candidate selection or the AutoJudger. |
| `upstream_invalidated.txt` | The shot's frames and clip were cleared because an upstream artifact changed. |
| `_subtask_config.json` | Settings of a subtask added after the task was created. |
| `_manual_judge_runs/<run_id>/meta.json`, `results.json` | On-demand AutoJudger scoring of an existing run. |
| `inherited_assets.json`, `inherit_report.json`, `episode_recap.txt`, `episode_recap.meta.json`, `episode_recap.FAILED.txt` | Multi-episode series: inherited-asset manifest and report, recap of previous episodes. |
