# Selection files

`selection.json`, `frame_selection.json` and `character_portrait_selection.json` record which candidate a run uses for each clip, frame and portrait; this page gives their format, how they are resolved and what happens without them.

## Overview

All three files sit in the run directory root ([run_layout.md](run_layout.md)) and are optional. The Web UI writes them when you pick candidates (for example in the human-in-the-loop review); you can also write them by hand before running or resuming a run.

| File | Chooses | Written by | Read by |
|---|---|---|---|
| `selection.json` | one clip candidate per shot | Web UI clip pick | final concatenation (pipeline and the Web UI's re-concatenation) |
| `frame_selection.json` | first/last-frame candidate per shot | Web UI frame pick | the frame stage of the pipeline |
| `character_portrait_selection.json` | portrait candidate group per character | Web UI portrait pick and regeneration; `auto_fixed` | Web UI; the pipeline does not read it |

Candidate files:

| Artifact | Candidates | Canonical file |
|---|---|---|
| Clip | `shots/<i>/video_candidates/video_<k>.mp4` (metadata in `video_candidates/index.json`) | `shots/<i>/video.mp4` |
| Frame | `shots/<i>/<frame>_candidates/candidate_<k>.png` (`.jpg` / `.jpeg` also accepted) | `shots/<i>/<frame>.png` |
| Portrait | `character_portraits/<idx>_<name>/<view>_candidates/candidate_<k>.png` | `character_portraits/<idx>_<name>/<view>.png` |

`<frame>` is `first_frame` or `last_frame`, `<view>` is `front`, `side` or `back`. Portrait and clip candidates exist in every paradigm; frame candidates only in the standard and ff_lf paradigms (grid runs have panels, multiref runs have no frames).

## `selection.json`

A JSON object. Keys are shot indices; each value is one of:

| Value | Resolves to |
|---|---|
| integer *k* | `shots/<i>/video_candidates/video_<k>.mp4` |
| relative path | a path relative to the run directory; if that file does not exist, relative to `shots/<i>/video_candidates/` |
| absolute path | the file itself |

```json
{
  "0": 2,
  "1": "shots/1/video_candidates/video_0.mp4",
  "2": "video_1.mp4"
}
```

Use JSON integers for candidate indices. A digit string such as `"2"` is read as candidate 2 by the Web UI's re-concatenation, but the pipeline's own final assembly treats it as a file name and falls back.

### Resolution at final assembly

For every shot, in shot order, the first existing file wins:

1. the `selection.json` entry;
2. `shots/<i>/video.mp4`;
3. `shots/<i>/video_candidates/video_0.mp4`.

A shot with none of these is left out of `final_video.mp4` and listed under `missing` in `final_video_report.json`; a clip that exists but cannot be opened is left out and listed under `open_failed`. If no clip remains, no `final_video.mp4` is written. A missing, unparsable or non-object `selection.json` is ignored, and entries that are absent or point to missing files only produce warnings.

### How `video.mp4` is chosen

Because `video.mp4` is the fallback, the rules that fill it matter:

| Situation | `video.mp4` |
|---|---|
| standard and grid paradigms | the first successful candidate when the clip is first generated (`random` mode: a random successful candidate); an existing `video.mp4` is kept |
| multiref and smartref | replaced by the first successful candidate after each generation |
| `auto_fixed`, `auto_adaptive` | the best-scored candidate ([auto_judger.md](auto_judger.md)) |
| Web UI clip pick | the picked candidate; the pick is also stored in `selection.json`, and `final_video.mp4`, `final_video_report.json` and `final_report.json` are deleted so they get rebuilt |
| active Web edit | the edited version; the pipeline and the AutoJudger do not overwrite it |

## `frame_selection.json`

A JSON object. Keys are shot indices; each value maps `first_frame` and/or `last_frame` to a candidate index (integer or digit string).

```json
{
  "0": {"first_frame": 1},
  "3": {"first_frame": 0, "last_frame": 2}
}
```

The file is applied every time the frame stage prepares a frame: on the first run, on resume, and in each branch of a shared batch. The chosen candidate is copied to `shots/<i>/<frame>.png`, and that candidate's selector output (if it has one) to `<frame>_selector_output.json`.

Without a valid entry for a frame:

1. `random` mode: a random existing candidate, drawn again each time the frame stage runs;
2. otherwise candidate 0;
3. otherwise the lowest-numbered existing candidate.

If an edited version of the frame is active in the Web UI, nothing is copied.

A frame pick in the Web UI records the index here, copies the candidate to `<frame>.png`, and deletes the shot's clips (`video_candidates/`, `video.mp4`, `video_FAILED.txt`) and the final video and reports, so the clip is regenerated from the new frame on the next run.

## `character_portrait_selection.json`

A JSON object. Keys are portrait directory names `<idx>_<name>` (the bare character name is also accepted when reading); each value maps the three views to a candidate.

```json
{
  "0_hero": {"front": 2, "side": 2, "back": 2}
}
```

A view value may be a candidate index (integer or digit string) or a path: absolute, relative to the run directory, or relative to `<view>_candidates/`. Writers always store the same index for all three views, i.e. one candidate group.

- **Web UI pick:** copies the group's three candidates to `<view>.png`, updates `character_portraits_registry.json` and records the group here.
- **Web UI regeneration of a portrait group:** keeps the recorded group if it still exists (otherwise the new group, then group 0), applies it the same way, and clears the frames and clips of every shot that shows the character; their entries in `frame_selection.json` and `selection.json` are removed.
- **`auto_fixed`:** after judging, copies the best group to `<view>.png` and records it here.

The pipeline itself does not read this file. A run finds portraits through `character_portraits_registry.json`, which points to the canonical `<view>.png` files; when portraits are generated, candidate 0 is copied to `<view>.png` only if that file does not exist yet.

## Selection modes

| `selection_mode` | Frames without a `frame_selection.json` entry | `video.mp4` |
|---|---|---|
| `manual` (default) | candidate 0 | first successful candidate |
| `random` | a random candidate | a random successful candidate (standard and grid paradigms) |
| `auto_fixed` | best-scored candidate, re-applied after the frame stage | best-scored candidate |
| `auto_adaptive` | candidate 0, then the adaptive loop's pick; running the frame stage again resets it to candidate 0 | best-scored candidate |

`dramachain-agent batch`, `shared` and the Web UI all honour `selection_mode: random`. A `selection.json` entry always wins over `video.mp4` at concatenation.
