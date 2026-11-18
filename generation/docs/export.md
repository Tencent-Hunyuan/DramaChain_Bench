# Exporting evaluation samples (`dramachain-agent export`)

`dramachain-agent export` turns DramaChain Agent run directories into a JSONL file of evaluation samples in the input format of the evaluation framework ([`../../evaluation/README.md`](../../evaluation/README.md#input-format)). It only reads the run directories: it calls no model, decodes no image or video, and changes nothing in the runs.

Implementation: `dramachain_agent/export/` (`cli.py`, `layout.py`, `rules.py`, `samples.py`). `python -m dramachain_agent.export` runs the same command.

## Quick start

```bash
cd generation
dramachain-agent export --runs .working_dir/batch_runs/demo_shared_1a2b3c4d --out outputs/samples.jsonl

cd ../evaluation
python -m dramachain run --input ../generation/outputs/samples.jsonl --mode mock --out outputs/export_mock
```

The export prints a report to stderr:

```text
batch /path/to/generation/.working_dir/batch_runs/demo_shared_1a2b3c4d: 2 run(s), stages video,episode [video model varies (_batch_meta.json)]
samples: 10
  video/single: 6
  video/cross: 2
  episode/single: 2
skipped:
  shared_stage_dir: 1
wrote 10 sample(s) to /path/to/generation/samples.jsonl
```

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--runs PATH [PATH ...]` | required | Batch directories, run directories, or directories that contain them (searched recursively). |
| `--out FILE` | required | Output JSONL file. |
| `--stage STAGE` | inferred per batch | `storyboard`, `image`, `video`, `episode` or `all`. |
| `--paradigm P` | inferred | `fflf2v`, `grid2v`, `keyframe2v` or `multiref2v`, written into every sample. |
| `--content-type T` | from the style text | `anime` or `live_action` for every sample. |
| `--drama-id ID` | script id | Only for runs of a single script. |
| `--episode N` | `_ep<N>` suffix of the script id, else 1 | Only for runs of a single script. |
| `--relative` | off | Write media paths relative to the directory of `--out`. |
| `--limit N` | all | Write at most N samples; the report shows how many were dropped. |
| `--overwrite` | off | Replace `--out` if it exists. |

Exit status:

| Code | Meaning |
|---|---|
| 0 | Samples were written. |
| 1 | Nothing to export. No file is written, and an existing `--out` file is left unchanged. |
| 2 | Argument or path error: a `--runs` path is not a directory; `--out` exists without `--overwrite`, is a directory or cannot be written; `--drama-id` / `--episode` given for runs of several scripts. |

The output is first written to a temporary file next to `--out` and then renamed, so a failed export never leaves a partial file.

## Finding runs

Each `--runs` path is expanded as follows:

- A **run directory** contains `shots/` or `storyboard.json`. If its parent directory has `_batch_meta.json`, the run is treated as part of that batch.
- A **batch directory** contains `_batch_meta.json` or has run directories as direct children. Its run directories are named `<llm>-<image>-<video>__<script_id>` (component YAML file stems, as written by `batch` and `shared`). Children whose names start with `_` or `.` are skipped; shared-stage directories `_shared__<script_id>` are counted as `shared_stage_dir`.
- **Any other directory** is searched downwards for batch and run directories. Hidden directories are not entered.

A run reached through several paths is exported once. The output order is fixed: batches by path, runs by path, then storyboard → image → video → episode, and shots by index.

**Model under evaluation.** It is the component of the exported stage: the LLM for `storyboard`, the image model for `image`, the video model for `video` and `episode`. Its name is written to `video_model` and `meta_info.gen_model`. Names are the component YAML file stems in the run directory name, matched against the component lists in `_batch_meta.json` (both `batch` and `shared` write this file). For a batch directory without `_batch_meta.json`, the run directory names of the whole batch are split at `-` into one consistent LLM × image × video set. If that split is not unique (file stems that contain `-` can cause this), the names are taken from `init_args.model` in each run's `.temp_config.yaml` (note `model_names_from_config`) and the stage of that batch cannot be inferred.

## Which stages are exported

Without `--stage`, each batch exports the stage of its first variable component, in pipeline order:

| First variable component | Exported stages |
|---|---|
| LLM | `storyboard` |
| image model | `image` |
| video model | `video` and `episode` |
| none, or runs given without a batch directory | all four |

A component is variable when the batch uses more than one value for it (according to `_batch_meta.json`, or else the run directory names). In a [shared-stage batch](shared_batch.md) this is the only stage whose candidates differ in the model under test alone: the stages upstream of it are identical copies, and the stages downstream of it also carry the effect of the variable component.

When the stage cannot be decided, the batch is skipped with a warning (reason `stage_not_inferred`, counted per run); pass `--stage`. A given `--stage` applies to every batch; `--stage all` exports all four stages.

## Samples

| `stage` / `shot_scope` | One sample per | Media |
|---|---|---|
| `storyboard` / `single` | run | none; `prompt` is the storyboard text |
| `image` / `single` | character, scene and prop | reference sheets in `reference_urls` |
| `image` / `single` | keyframe (see below) | generated images in `meta_info.output_frames` |
| `image` / `cross` | run with at least two keyframes | `meta_info.cross_frames` |
| `video` / `single` | shot with a usable clip | `video_res_url` is `shots/<i>/video.mp4` |
| `video` / `cross` | complete episode with 2 to 10 shots | `meta_info.cross_shot_videos` |
| `episode` / `single` | complete episode | `video_res_url` is `final_video.mp4` |

Each run directory is one episode; episodes are not concatenated.

**Storyboard.** `prompt` renders `storyboard.json` as one block per shot: `【镜头 N】` followed by `画面：<visual_desc>` (camera and audio fields are left out). `meta_info.script` is the script from `script.txt` (if that is empty, the script with the same id in `_batch_meta.json`), with the generation-side scene ids `[Element_SD_…]` removed. A missing `storyboard.json` is skipped as `no_storyboard`, a missing script as `no_script` (`undecodable_script` when `script.txt` is not UTF-8).

**Characters, scenes and props** (`meta_info.elem_kind` is `char`, `scene` or `element`). A character sample holds the portraits that exist (`front`, `side`, `back`); its `prompt` is the character's `static_features` from `characters.json`. A scene or prop sample holds the element's front view; its `prompt` is the description from `key_elements_registry.json` (without the registry, `key_elements/` is scanned and the elements are named `场景N` / `元素N`). Characters without portraits are left out.

**Keyframes** (`elem_kind` is `frame`):

- First/last-frame shots: one sample per frame that has both the image and its `<frame>_selector_output.json`, so a shot with a last frame gives two samples. `prompt` is the image prompt recorded by the selector (fallback `ff_desc` / `lf_desc`). The condition images are the selector's reference list: in order in `ref_inputs_ordered` (labels in `ref_input_labels`) and grouped by kind in `kf_inputs` (`char`, `scene`, `element`, `other`).
- Grid and keyframe shots: one sample per shot with `composite_grid.png` (grid2v, plus `grid_rows` / `grid_cols`) or all `grid_panels/panel_<c>` images (keyframe2v). `prompt` joins the visual descriptions of the internal cuts, with a `【宫格 Panel #i / 共N】` or `【关键帧 #i / 共N】` header per cut when there are several. The condition images are one portrait per character (front view preferred), then scenes, then props. A shot with missing panels is skipped (`keyframe_panels_incomplete`).
- Shots with `frame_FAILED.txt` are skipped (`frame_failed_marker`). Shots without keyframes count as `frame_missing`, or once per run as `frames_not_generated` when no shot has any (for example a run stopped before `frames`). Multiref and smartref runs have no keyframes; they export only character, scene and prop samples.

**Episode keyframes** (`image` / `cross`): all exported keyframes of the run in shot order, in `meta_info.cross_frames` and `reference_urls`. A run with a single keyframe is skipped (`image_cross_too_few_frames`).

**Shot videos** (`video` / `single`): `prompt` and `reference_urls` are what the video model actually received.

- A reference-to-video shot whose prompt uses `<<<image_N>>>` anchors (taken from `final_report.json`, else from `_anchored_motion_desc` in `shot_description.json`) gets that prompt with the anchors rewritten to `[Image N]`, where image N is `ref_inputs_ordered[N-1]`. The boilerplate the pipeline appends (voice style, audio section, style requirements, fixed negative constraints) is cut off.
- Otherwise the prompt is the shot's `motion_desc`. For grid and keyframe shots it is each internal cut's motion description followed by its sound and dialogue lines, with a `Cut N：` header per cut when there are several. Image anchors and whole-line audio tags are removed.
- The input images are `reference_frames` from `video_candidates/index.json`, in order. If that file is missing or lists images that cannot be found, the inputs are inferred from the files (panels, else first/last frame, else the multiref reference bundle) and the note `video_inputs_from_files` is counted.
- `meta_info.duration_s` is the requested clip length: `actual_duration` from `index.json`, else the `duration` / `duration_seconds` video parameter.

**Episode videos** (`video` / `cross`): the shot videos of a complete episode in order, as `[{"shot_id": ..., "url": ...}]`; `video_res_url` is the first shot's video. The sample is skipped when the episode is incomplete (`video_cross_incomplete_episode`), has fewer than two shots (`video_cross_too_few_shots`) or has more than 10 shots (`video_cross_over_10_shots`). The evaluation judges that watch videos directly accept at most 10 clips per request, so longer episodes are left out instead of truncated.

**Finished episode** (`episode` / `single`): `final_video.mp4` of a complete episode, with the script as `prompt` and `meta_info.script`. The sample is skipped when the file is missing (`episode_video_missing`) or smaller than 1 KB (`episode_video_broken`), when the episode is incomplete (`episode_incomplete`), or when there is no script.

### Missing and failed shots

A shot's clip is usable when the shot directory has no `*_FAILED.txt` marker and `video.mp4` exists with at least 1 KB. An unusable shot is never replaced by another candidate or file; it is skipped with the reason `shot_failed_marker`, `shot_video_missing` or `shot_video_broken`. If no shot of a run has `video.mp4` (a run stopped before `videos`), the run is counted once as `videos_not_generated`. The usable shots of an incomplete episode still get their single-shot samples.

An episode is incomplete when any of these holds:

1. `final_video_report.json` lists missing or unreadable shots;
2. a shot's clip is unusable;
3. shots listed in `shot_durations.json` (or `storyboard.json`) have no shot directory;
4. the shot numbers have a gap.

Incomplete episodes get no `video` / `cross` and no `episode` sample.

## Paradigm

The evaluation framework gates dimensions by `paradigm`. The export determines it as follows.

- **Per shot, from the files:** `video_candidates/index.json` marks the shot as multiref → `multiref2v`, or names a grid strategy → that strategy; otherwise `composite_grid.png` → `grid2v`; `grid_panels/panel_*` → `keyframe2v`; a first or last frame → `fflf2v`; a multiref reference bundle in `shot_description.json` → `multiref2v`.
- **Per run, from the configuration** (`.temp_config.yaml`, or `_batch_meta.json` when the run has none), with the pipeline's own rules: `smartref` or `multiref` enabled → `multiref2v`; otherwise `composite_grid` enabled → `keyframe2v` with `strategy: keyframe2v`, else `grid2v` (a missing `composite_grid` block, or one without `enabled`, counts as enabled, as in the pipeline); otherwise (standard or `ff_lf_mode`) → `fflf2v`. Without any configuration, the most common shot paradigm is used.

Keyframe and shot-video samples carry their shot's paradigm (in a grid run, a shot with fewer than two internal cuts falls back to first/last frames); all other samples carry the run's paradigm. `--paradigm` replaces only this label; prompts and inputs still follow each shot's files. A run whose paradigm cannot be determined is skipped with a warning (`paradigm_unknown`) unless `--paradigm` is given.

| Generation paradigm | `paradigm` |
|---|---|
| standard, ff_lf | `fflf2v` |
| grid2v | `grid2v` |
| keyframe2v | `keyframe2v` |
| multiref, smartref | `multiref2v` |

## Sample fields

Top level: `prompt_id`, `stage`, `paradigm`, `shot_scope`, `prompt`, `reference_urls`, `video_res_url`, `video_model`, `meta_info`.

`prompt_id` is `<drama_id>__<stage>__ep<episode>__shot<token>__<model>`. The token is `all` (storyboard, finished episode), `cross`, `char_<name>` / `scene_<name>` / `element_<name>` (the name without non-word characters, at most 24 characters), `frame_<i>_ff` / `frame_<i>_lf` (first / last frame), `frame_<i>` (grid and keyframe shots), or the shot index (shot videos). When runs in different directories produce the same id, an 8-character hash of the run directory (batch directory name plus run directory name) is appended; an id repeated within one run gets `__2`, `__3`, and so on. `--limit` is applied afterwards and does not change the ids.

`meta_info`:

| Field | Written for | Content |
|---|---|---|
| `drama_id`, `episode` | all | script id without an `_ep<N>` suffix, and N (default 1); `--drama-id` / `--episode` override them |
| `shot_id` | all | the token of `prompt_id` |
| `has_dialogue` | all | shot videos: the shot's `audio_desc` (or an internal cut's) contains a `[Speaker]` tag; storyboard, episode videos, finished episode: any shot does; image samples: `false` |
| `content_type` | all | `anime` or `live_action` from keywords in the style text (anime keywords first, negated mentions ignored), default `anime`; `--content-type` overrides it |
| `lang` | runs with a script | `zh` when the script contains CJK characters, else `en` |
| `gen_model` | all | same as `video_model` |
| `script` | storyboard, finished episode | the script without scene ids |
| `character_bios` | image, video | the script's `【人物小传】` section, extracted the same way the evaluator does; only when present |
| `elem_kind`, `elem_name` | image | `char`, `scene`, `element`, `frame` or `cross_frames`, and the item's name |
| `output_frames` | keyframes | the generated image(s) |
| `kf_inputs` | keyframes | condition images by kind |
| `ref_inputs_ordered`, `ref_input_labels` | keyframes, shot videos | condition images in input order, with labels such as `<Name>正面`, `<首帧>`, `<宫格图>` |
| `grid_rows`, `grid_cols` | grid2v keyframes | grid layout |
| `cross_frames` | episode keyframes | keyframes of the episode |
| `cross_shot_videos` | episode videos | shot videos in order |
| `duration_s` | shot videos | requested clip length in seconds |

`character_bios` gives the evaluator's character-consistency dimensions the character bios even when a file holds only image or video samples; otherwise the evaluator takes them from the script of a storyboard or episode sample of the same drama and episode. `content_type`, `lang`, `gen_model`, `duration_s` and `elem_*` are descriptive; the judges do not read them.

## Media paths

Media are written as absolute paths of existing local files. With `--relative` they are written relative to the directory of `--out`. The evaluator resolves relative paths against the directory of the JSONL file, so the file keeps working as long as it keeps its position relative to the run directories.

The media references recorded in a run's JSON files may be absolute paths from another location, paths relative to the directory the pipeline was started from, or Windows paths. The export re-anchors them into the run directory at their `character_portraits/`, `key_elements/`, `shots/` or `script_reference_images/` component. References that still cannot be found are left out and counted in the note `ref_unresolved`. Remote URLs are not used.

## Skip reasons and notes

The report counts each skip reason and note.

Skip reasons (the item is not exported):

| Reason | Meaning |
|---|---|
| `shared_stage_dir` | a `_shared__<script_id>` directory was skipped |
| `stage_not_inferred` | the stage of the batch could not be inferred (counted per run); pass `--stage` |
| `paradigm_unknown` | the paradigm of the run could not be determined; pass `--paradigm` |
| `no_storyboard` | `storyboard.json` is missing or empty |
| `no_script` | no script for a storyboard or finished-episode sample |
| `undecodable_script` | `script.txt` is not UTF-8 and no other script is available |
| `frame_failed_marker` | the shot has `frame_FAILED.txt` |
| `frame_missing` | a shot has no keyframe (counted per shot) |
| `frames_not_generated` | no shot of the run has a keyframe (counted per run) |
| `keyframe_panels_incomplete` | a grid or keyframe shot is missing panels |
| `image_cross_too_few_frames` | the run has a single keyframe |
| `videos_not_generated` | no shot of the run has `video.mp4` (counted per run) |
| `shot_failed_marker` | the shot directory has a `*_FAILED.txt` marker |
| `shot_video_missing` | the shot has no `video.mp4` |
| `shot_video_broken` | `video.mp4` is smaller than 1 KB |
| `video_cross_incomplete_episode` | the episode is incomplete |
| `video_cross_too_few_shots` | fewer than two shots |
| `video_cross_over_10_shots` | more than 10 shots |
| `episode_video_missing` | `final_video.mp4` is missing |
| `episode_video_broken` | `final_video.mp4` is smaller than 1 KB |
| `episode_incomplete` | the episode is incomplete |

Notes (the samples are still written):

| Note | Meaning |
|---|---|
| `model_names_from_config` | runs whose model names come from `.temp_config.yaml` |
| `ref_unresolved` | media references that could not be found and were left out |
| `video_inputs_from_files` | shot videos whose input images were inferred from the files |
| `anchored_prompt_input_missing` | shot videos that fell back to the prompt without image anchors because an input image is missing |
| `undecodable_style` | runs whose `style.txt` is not UTF-8 |

Warnings name the batch or run and the flag that resolves them (`--stage`, `--paradigm`).

## Recipes

```bash
# video models compared on shared frames: video and episode samples
dramachain-agent export --runs .working_dir/batch_runs/video_compare_1a2b3c4d --out video.jsonl

# every batch under a directory, each with its own inferred stage
dramachain-agent export --runs .working_dir/batch_runs --out all.jsonl

# all stages of one run
dramachain-agent export --runs .working_dir/batch_runs/demo_1a2b3c4d/gpt_5_5-nano_banana_2-veo_3_1__sample_001 --stage all --out run.jsonl

# media paths relative to the output file
dramachain-agent export --runs .working_dir/batch_runs/video_compare_1a2b3c4d --out bench/samples.jsonl --relative
```
