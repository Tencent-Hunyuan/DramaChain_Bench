# AutoJudger

AutoJudger lets a vision-language model (VLM) score the candidate portraits, frames and clips while the pipeline runs, keep the best candidate, and optionally regenerate low-scoring items.

AutoJudger is quality control inside generation; it is not the DramaChain Bench evaluator (see [the last section](#autojudger-is-not-the-benchmark-evaluator)).

Implementation: `dramachain_agent/auto_judger/` (`portrait_judger.py`, `frame_judger.py`, `video_judger.py`, `adaptive_controller.py`, `vlm_client.py`, `models.py`); it is wired into `dramachain_agent/pipelines/script2video_pipeline.py`.

## What it judges

| Judger | Unit | What the VLM sees | Criteria, most important first | Result file | Canonical file set to the best |
|---|---|---|---|---|---|
| Portrait | a candidate group: front, side and back with the same index (at least two views) | all groups of one character in one call; character description; style; script reference images | consistency of the three views; match with the description; distinctiveness across shots; image quality, style and correct viewing angle | `character_portraits/<idx>_<name>/portrait_group_judge_result.json` | `front.png`, `side.png`, `back.png`; entry in `character_portrait_selection.json` |
| Frame | a first-frame candidate, or a first/last-frame pair with the same index for shots that need a last frame | all candidates in one call; `ff_desc` (pairs: also `lf_desc`, `motion_desc`); the reference images listed in `<frame>_selector_output.json`; style; script; script reference images | character consistency with the portraits; background consistency; narrative composition; description accuracy; image quality; for pairs also first/last coherence | `shots/<i>/first_frame_judge_result.json` or `frame_pair_judge_result.json` | `first_frame.png` (and `last_frame.png`) |
| Video | one clip candidate | one call per candidate; `motion_desc`, `audio_desc`, `first_frame.png`/`last_frame.png` as reference; style; script; in `auto_adaptive` also the neighbouring shots' `motion_desc` | six dimensions scored 1–10: `character_consistency`, `first_frame_match`, `background_stability`, `motion_accuracy`, `dialogue_sync` (10 when there is no dialogue), `visual_smoothness`; the overall score weights them in this order | `shots/<i>/video_judge_result.json` | `video.mp4` |

Scores are integers from 1 to 10. The best candidate is the one with the highest score; the index the VLM names itself is only a fallback. Candidates the VLM leaves out of a multi-candidate answer are scored in extra single-candidate calls. The judging prompts are written in Chinese and ask for Chinese reasoning text.

Result files share one format:

```json
{
  "stage": "video",
  "scores": [
    {
      "candidate_index": 0,
      "score": 7,
      "reasoning": "...",
      "strengths": ["..."],
      "weaknesses": ["..."],
      "character_consistency": 8,
      "first_frame_match": 7,
      "background_stability": 7,
      "motion_accuracy": 6,
      "dialogue_sync": 10,
      "visual_smoothness": 7
    }
  ],
  "best_candidate_index": 0,
  "overall_analysis": "..."
}
```

The six dimension fields are `null` for portraits and frames.

## Modes

The mode is the run's `selection_mode`:

| `selection_mode` | Candidates | Behaviour |
|---|---|---|
| `manual` (default) | as configured | No VLM. Candidate 0 becomes the canonical file unless a [selection file](selection.md) says otherwise. Frames and clips are generated concurrently. |
| `random` | as configured | No VLM. A random candidate becomes the canonical frame or clip. |
| `auto_fixed` | 2 or more, otherwise nothing is compared | Each stage is scored once when it has finished; the best candidate becomes canonical. |
| `auto_adaptive` | 1 (the Web UI enforces this) | After each stage, low-scoring items are regenerated, first unchanged and then with rewritten descriptions, until they pass, stop improving or run out of iterations. |

The Web UI also offers `hitl` (human in the loop): `manual` plus a pause after each stage for picking candidates. It is not an AutoJudger mode and cannot be combined with the `auto_*` modes.

### When it runs

With an `auto_*` mode the pipeline runs the visual stages one after another instead of overlapping frames and clips:

1. characters, key elements, storyboard, camera tree
2. portraits (generated alongside step 1) → **portraits judged**
3. all frames → **frames judged**
4. all clips → **clips judged**
5. `final_video.mp4`

With `stop_after_stage` only the stages that ran are judged; for example `frames` judges portraits and frames.

### Coverage by paradigm

AutoJudger was built around the standard first/last-frame paradigm.

| Paradigm | Portraits | Frames | Clips |
|---|---|---|---|
| standard, ff_lf | judged | judged | judged |
| grid2v, keyframe2v | judged | `auto_fixed`: nothing to compare (no frame candidates are generated). `auto_adaptive`: frame scoring expects `ff_desc`, which grid shot descriptions leave empty, so use `auto_fixed` or `manual`. | judged (`auto_fixed`) |
| multiref, smartref | judged | no frames | not judged |

## Configuration

### Batch and shared config files

```yaml
selection_mode: auto_fixed       # manual | random | auto_fixed | auto_adaptive
judger: gemini_3_flash.yaml      # file in configs/components/judger/, a path, or an inline mapping
judger_score_threshold: 7        # auto_adaptive pass mark, 1-10
max_judger_iterations: 3         # auto_adaptive iterations per stage
max_portrait_iterations: 2       # optional per-stage overrides of max_judger_iterations
max_frame_iterations: 3
max_video_iterations: 3
judger_retry_candidates: 3       # candidates per auto_adaptive retry
character_candidate_count: 3     # candidates for auto_fixed to choose from
frame_candidate_count: 3
video_candidate_count: 2
```

| Key | Default | Used by |
|---|---|---|
| `selection_mode` | `manual` | all modes |
| `judger` | — | `auto_fixed`, `auto_adaptive` |
| `judger_score_threshold` | `7` | `auto_adaptive` |
| `max_judger_iterations` | `3` | `auto_adaptive` |
| `max_portrait_iterations`, `max_frame_iterations`, `max_video_iterations` | `max_judger_iterations` | `auto_adaptive` |
| `judger_retry_candidates` | `3` | `auto_adaptive` |
| `character_candidate_count`, `frame_candidate_count`, `video_candidate_count` | component YAML (`1` in the shipped files) | `auto_fixed` needs at least 2 |

- `dramachain-agent batch` and `dramachain-agent shared` both forward any `selection_mode` other than `manual`, so `random` works with either command; `judger` and the threshold/iteration keys only matter for `auto_fixed` and `auto_adaptive`. Both apply the candidate counts in every mode.
- A `judger` file name that cannot be found is skipped without an error; the `auto_*` mode then has no judger and the run behaves like `manual`.
- `configs/global.yaml` has no AutoJudger settings. It only configures object storage, which AutoJudger uses to pass media by URL instead of inline base64.
- `staged_adaptive` (default `true`) selects the staged loop described below. The pipeline reads it from a run's `.temp_config.yaml`, but neither command forwards it from the batch config.

### Web UI

The task form has the selection mode (`manual`, `random`, `hitl`, `auto_fixed`, `auto_adaptive`), the judger file (default `gemini_3_flash.yaml`), the score threshold (default 7), maximum iterations (default 3) with optional per-stage caps, retry candidates (default 3) and the candidate counts (1–10). `auto_adaptive` sets all candidate counts to 1.

When a task is resumed, another judger can be chosen; the task's `config.yaml`, `_batch_meta.json` and every run's `.temp_config.yaml` are updated.

The run page can also start an on-demand *manual judge*: it scores the portraits, frames and/or clips of an existing run with a chosen judger and stores the result under `_manual_judge_runs/<run_id>/` (`meta.json`, `results.json`) without changing any artifact.

## Judger component YAML

Judgers live in `configs/components/judger/`. They have no `class_path`; they always use the built-in VLM client.

```yaml
init_args:
  provider: gemini              # openai | anthropic | gemini
  model: gemini-3-flash-preview
  api_key_env: GEMINI_API_KEY   # name of the environment variable holding the key
  # base_url: https://...       # other region or an OpenAI-compatible endpoint
  api_timeout: 900
  # optional: supports_temperature, temperature, max_tokens, max_tokens_param,
  #           extra_body, extra_headers, json_mode, max_retries, retry_delay
video_frame_fallback: false     # true: send extracted frames instead of the video file
video_max_frames: 8             # frames per clip when video_frame_fallback is true
max_requests_per_minute: 60
max_requests_per_day: 10000
```

The temperature defaults to 0.4 unless `init_args` sets `temperature` or `supports_temperature: false`.

| File | Provider / model | Key | Clip input |
|---|---|---|---|
| `gemini_3_flash.yaml` | `gemini` / `gemini-3-flash-preview` | `GEMINI_API_KEY` | native video |
| `gemini_3_1_pro.yaml` | `gemini` / `gemini-3.1-pro-preview` | `GEMINI_API_KEY` | native video |
| `gpt_5_5.yaml` | `openai` / `gpt-5.5` | `OPENAI_API_KEY` | 8 extracted frames |
| `claude_opus_4_8.yaml` | `anthropic` / `claude-opus-4-8` | `ANTHROPIC_API_KEY` | 8 extracted frames |

Media handling: images are downscaled to at most 1024 px (JPEG) and sent as URLs when object storage is configured, otherwise inline as base64. Native video is sent as a URL with object storage, otherwise inline; an inline clip may be at most 18 MB after base64 encoding. With `video_frame_fallback: true`, up to `video_max_frames` evenly spaced frames are extracted with OpenCV and sent as images.

## Candidates and selection

- **Counts.** Portraits: `character_candidate_count` in the image YAML (defaults to its `candidate_count`). Frames: image YAML `candidate_count`. Clips: video YAML `candidate_count`. The batch keys above override them.
- **Seeds.** With an integer `seed` in `inference_params`, candidate *k* uses `seed + k`.
- **Files.** Candidates are always kept in `*_candidates/` (clips in `video_candidates/`); the canonical file is chosen as described in [selection.md](selection.md), and AutoJudger overwrites it with the best candidate.
- **`auto_fixed` skips the VLM** when a character has at most one complete group, a frame has at most one candidate (a single first/last pair is used directly), or a shot has at most one clip.
- **Resume.** An existing `*_judge_result.json` is reused without a new VLM call; `auto_fixed` also applies its choice again. `auto_adaptive` uses cached results as the first-round scores.

## `auto_adaptive`

The default *staged* loop runs a portrait loop after the portraits, a frame loop after all frames and a clip loop after all clips. Each loop has up to `max_<stage>_iterations` rounds:

1. **Score** every item that has not passed yet: one portrait group per character (the canonical views), one frame item per shot (first/last pair, or the first frame), one clip item per shot (all candidates in `video_candidates/`, or `video.mp4`). A missing artifact scores 1.
2. **Pass.** Items at or above `judger_score_threshold` pass and are not scored again. Each item keeps its best score so far, so a noisy lower re-score does not count against it.
3. **Stop** when everything passed, or on stagnation: neither the pass rate nor the mean score improved in two consecutive rounds, or one item crossed the threshold back and forth three times.
4. **Snapshot** the affected artifacts to `_adaptive_snapshots/iter_<n>/` (copies plus `manifest.json`).
5. **Repair** each low item, up to three at a time:
   - First time: **retry**. Regenerate `judger_retry_candidates` candidates with unchanged prompts, score them and keep the best. If the best is worse than before, the snapshot is restored.
   - Afterwards: **modify**. The VLM reviews the item together with its iteration history and proposes a rewritten description. It is written to `characters.json` (`static_features`) for a portrait, to `shot_description.json` (`ff_desc` / `lf_desc`) for a frame, or to `motion_desc` for a clip, and the item is regenerated. When a frame description changes, the shot's `motion_desc` is updated to match. If every suggestion is rejected, the item is regenerated without changes.
6. **Log** the round in `adaptive_iteration_log.json` and `_judge_progress.json`.

After the last round, items whose final score is below their best score are restored from the snapshots.

Rewrites of `ff_desc`, `lf_desc` and `motion_desc` are rejected if they drop a spoken line (`says: "…"`, `Narration: "…"`, `[Speaker] …: …`), drop a character referenced as `<name>`, or keep less than 35 % of the original words. `audio_desc` and `visual_desc` are never modified.

The alternative post-hoc loop (`staged_adaptive: false`) runs the whole pipeline first and then iterates portraits → regeneration of affected frames and clips → frames → regeneration of affected clips → clips.

Cost grows with the number of low items: every round scores all unpassed items, and every retry generates `judger_retry_candidates` new candidates.

## Relationship with manual selection

- `auto_fixed` records its portrait choice in `character_portrait_selection.json`. It writes neither `frame_selection.json` nor `selection.json`; frame and clip choices exist only in the judge results and the canonical files.
- At concatenation a `selection.json` entry wins over `video.mp4`, so a pick made in the Web UI overrides the judger for the final video.
- Whenever the frame stage runs again (resume, or a branch of a shared batch), `first_frame.png` and `last_frame.png` are rebuilt from `frame_selection.json` or candidate 0. `auto_fixed` then re-applies its stored choice; `auto_adaptive` does not.
- An active edited version from the Web UI is never overwritten by the judger.

## Failures and fallbacks

| Situation | Behaviour |
|---|---|
| `auto_*` mode but no judger configuration | No judging; the run behaves like `manual`. |
| Judger configured but its API key variable is empty | The run fails when the pipeline is set up. |
| VLM request fails | The client retries rate limits, server errors and network errors (up to `max_retries`, default 10, with backoff). On top of that, a failed call is retried twice more after 2 s and 4 s. |
| `auto_fixed`: a judging call still fails | The run stops with an error instead of inventing scores. On resume, finished judge results are reused. |
| `auto_fixed`: some clip candidates cannot be scored | The remaining candidates are compared; if none can be scored, the run fails. |
| `auto_adaptive`: scoring errors | A failed retry keeps the old score and a failed regeneration restores the snapshot. The run fails after three consecutive scoring failures in a stage, when no item of a stage could be scored, when every low item of a round fails, when errors reach twice the number of low items, or when all regenerations of a round fail. |
| Clip too large to inline | Error asking for `video_frame_fallback: true` or object storage. |
| Upload to object storage fails | The image is sent inline as base64. With `video_frame_fallback`, three failed calls with uploaded frames switch to inline frames. |
| Frame extraction fails | Error (the clip could not be decoded). |

## AutoJudger is not the benchmark evaluator

AutoJudger only steers generation: it chooses and repairs candidates with a single configurable VLM and a short 1–10 rubric, and its scores are stored next to the artifacts. DramaChain Bench scores generated items with its own dimension system, judges and aggregation, implemented in [`../../evaluation/`](../../evaluation/) (package `dramachain`). AutoJudger scores are not benchmark scores. When producing benchmark items, keep in mind that `auto_*` modes change which candidate ends up in the canonical files; `manual` keeps each model's first output.
