# Evidence-tool models

In agentic mode, the sub-agent of a dimension runs evidence tools before the judge model scores it. The perception backends are in `dramachain/agents/tools/perception.py`, routed by `dramachain/agents/tools/routing.py`; ASR, OCR, audio events and DNSMOS go through `dramachain/agents/tools/video_tools.py`. This file lists every model those tools load, what it measures, which dimensions use it, and where its weights come from. [`download.sh`](./download.sh) fetches them from the public sources below. Models under restrictive licenses (YOLO with its SAM add-on, and DINOv3) are fetched only when you pass their flag; see [Licenses of the weights](#licenses-of-the-weights).

```bash
pip install -e ".[perception]"
bash dramachain/agents/models/download.sh        # default set; --with-yolo / --with-dinov3 / --with-videophy add more
python -m dramachain.agents.tools.perception     # try to load every perception backend, print OK / FAIL
```

Run `download.sh` in the Python environment that has the `perception` extra: some weights are prefetched through their libraries (DreamSim, Hugging Face). The script is idempotent. Finished files and cloned repositories are skipped and interrupted downloads resume, so rerun it after a failure. It exits non-zero if a required item failed. The DreamSim prefetch and the optional Re-ID download only print a warning, because DreamSim is fetched again on first use and Re-ID has a fallback. The default set is roughly 8 GB (without the opt-in models and VideoPhy-2).

**Where the weights go**

- Perception models: this directory, `dramachain/agents/models/<name>/`. `perception.py` always loads from here. `DRAMACHAIN_MODELS_DIR` only changes where `download.sh` writes; if you use it, link the subdirectories back into this directory.
- Video-tool models (faster-whisper, PANNs, and the DNSMOS copy used by the judge's `video_dnsmos` tool): `dramachain/agents/.infer_models/`, or `DRAMACHAIN_INFER_MODELS_DIR`. Both the script and the tools read that variable.
- DreamSim goes to `dreamsim/` here, and the opt-in DINOv3 weights go to `dinov3/timm/`.

## Models

| Model | Directory | Evidence tool: what it measures | Dimensions | Weights (public source) |
|---|---|---|---|---|
| YOLO26n-pose; YOLOv8n-pose as fallback (opt-in: `--with-yolo` and `pip install ultralytics`) | `yolo26/`, `yolov8/` | `axis_check`: facing direction and axis crossing; `body_structure`: keypoint completeness and symmetry; `framing_check`: cut-off heads, subject at the frame edge; `copypaste_var`: pose diversity against the reference (ACP-Var) | I-B4, I-D2, I-D4, I-E1, MI-D2, MI-D4, V-B2, V-C4, V-C5, V-F1, MV-C4, MV-C5 | GitHub Releases `ultralytics/assets` v8.4.0 (YOLOv8n: v8.3.0) |
| YOLO26n + SAM2.1 hiera-L/T; YOLOv8n + MobileSAM as fallback (opt-in, as above) | `yolo26/`, `sam2/`, `mobile_sam/` | `sam_count`: object and person counts, segment counts. Only with `DRAMACHAIN_DETECT_BACKEND=yolo`; by default the judge model does open-vocabulary detection instead | I-B1, I-C3, V-B1 | `ultralytics/assets`; `dl.fbaipublicfiles.com` (SAM2.1, code `facebookresearch/sam2`); `ChaoningZhang/MobileSAM` (weights in the repo) |
| InsightFace `buffalo_l` (ArcFace) | `insightface/` | `identity_sim`: face identity within a shot and against character sheets; `syncnet`: face tracks | I-C1, I-D1, V-C1, V-E2 | GitHub Releases `deepinsight/insightface` v0.7 |
| OSNet-x1.0 Re-ID (optional) | `reid/` | `identity_sim`: body features of crops without a usable face | as `identity_sim` | `KaiyangZhou/deep-person-reid` model zoo (Google Drive, fetched with gdown) |
| DINOv3 ViT-L/16 (opt-in: `--with-dinov3`) | `dinov3/` | `identity_sim`: body features; `frame_follow`: similarity to the given frames; scene grouping when neither Qwen3-Omni nor the judge model can group | I-C1, I-D1, V-B3, V-C1, plus grouping for the scene and style tools | Hugging Face `timm/vit_large_patch16_dinov3.lvd1689m` (not gated) |
| DreamSim (`dino_vitb16`) | `dreamsim/` | `scene_consistency`: perceptual similarity of background, props and layout within a scene | I-B3, I-D3, MI-D3, V-C2, MV-C2, O-B2 | `dreamsim` package, downloaded on first use |
| CSD ViT-L + CLIP ViT-L/14 backbone | `csd/` | `style_csd`: style consistency within a scene, style against the reference | I-A2, I-B4, I-D5, MI-D5, V-A2, V-C3, MV-C3, O-B1 | Hugging Face `tomg-group-umd/CSD-ViT-L` (code `learn2phoenix/CSD`); OpenAI CLIP release CDN |
| DOVER, DOVER++ | `dover/` | `quality_metric` / `aesthetic_metric`: technical and aesthetic quality of the whole video | V-A1, V-A2, V-D1, V-D2 | GitHub Releases `VQAssessment/DOVER` v0.1.0; Hugging Face `teowu/DOVER` |
| DNSMOS P.835 | `dnsmos/`, copy in `.infer_models/dnsmos/` | `asr_wer`: speech quality; the judge's `video_dnsmos` tool | V-E1, MV-E1 | `microsoft/DNS-Challenge` |
| Resemblyzer | `resemblyzer/` | `asr_wer`: voice consistency within a shot and across shots | V-E1, MV-E1 | `resemble-ai/Resemblyzer` (weights in the repo) |
| faster-whisper large-v3 | `.infer_models/faster_whisper/` | `asr_wer`, `dialogue_align`: transcripts, CER / WER against the quoted lines; the judge's `video_asr_segment` tool | V-E1, MV-E1 (tool also V-E2) | Hugging Face `Systran/faster-whisper-large-v3` |
| SyncNet v2 | `syncnet/` | `syncnet`: lip-sync offset and confidence | V-E2 | VGG, University of Oxford (code `joonson/syncnet_python`) |
| RapidOCR | `rapidocr-onnxruntime` package | `ocr_track`: stability of on-screen text; the judge's `video_ocr_frame` tool | V-C6, MV-C6 | models bundled with the package |
| PANNs CNN14 (optional) | `.infer_models/panns/` | the judge's `video_detect_audio_events` tool: sound events | V-E3, MV-E3 | Zenodo record 3987831; needs `pip install panns-inference` |
| VideoPhy-2 AutoEval (optional) | `videophy/` | `videophy`: physical commonsense of the video | V-D3 | Hugging Face `videophysics/videophy_2_auto` (code `Hritikbansal/videophy`) |

Tools that need no weights: storyboard text analysis (`event_align`, `dialogue_align`, `shot_stats`, `emotion_beats`, `supplement_audit`, `narrative_flow_audit`) calls the judge model itself. Sharpness, brightness, frame-difference motion and shot-cut detection use OpenCV, and frame-hash duplication uses `imagehash`. The motion dimensions (V-D1, V-D2, and the motion part of V-A2) read the frame-difference motion together with the shot cuts. The judge's image tools (zoom, boxes, count markers, sharpen, super-resolution, contrast) use Pillow, and its video tools use ffmpeg.

Identity matching across shots and in finished episodes (MI-D1, MV-C1, O-B2) is off by default; those dimensions are judged from the media. `DRAMACHAIN_IDENTITY_CROSS=1` turns it on.

## Licenses of the weights

The weights are not part of this repository and are not covered by its Apache-2.0 license. Each model has its own license: several allow only non-commercial or research use, and some require accepting the provider's terms before download. Check the upstream license before you use a model, especially for commercial work. The table gives the license published upstream where it could be confirmed; "see upstream" means it could not.

**Opt-in models.** `download.sh` skips YOLO26 / YOLOv8 (AGPL-3.0, together with SAM2.1 and MobileSAM, which are only used with them) and DINOv3 (DINOv3 License) unless you pass `--with-yolo` or `--with-dinov3`, and prints the license before it downloads them. The `ultralytics` package (AGPL-3.0) is not part of the `perception` extra, so the YOLO tools stay off until you install it yourself; once it is installed, it downloads YOLOv8n by itself if the weights are missing. DINOv3 is read only from the local files under `dinov3/`, so nothing downloads it behind your back. While either is missing, the evidence that needs it is left out instead of being computed with another model, and the run logs a reminder once. Enable these only after checking that the license fits your use.

**Not included.** Three groups of models were dropped from this release because of their licenses: MUSIQ, NIMA and TOPIQ-NR together with the pyiqa package (non-commercial), ImageBind (CC BY-NC-SA 4.0 code, CC BY-NC 4.0 weights), and the torchvision RAFT optical-flow weights (no license published for the weights). Their tools and metrics are gone too. Technical and aesthetic quality now come from DOVER and the judge model, motion from OpenCV frame differences and shot cuts, and audio-visual sync from SyncNet and the judge model.

| Model | License |
|---|---|
| YOLO26n, YOLO26n-pose, YOLOv8n, YOLOv8n-pose (Ultralytics), opt-in | AGPL-3.0 (Ultralytics also offers an enterprise license) |
| SAM2.1 | Apache-2.0 |
| MobileSAM | Apache-2.0 |
| InsightFace `buffalo_l` | non-commercial research use only (the InsightFace code is MIT) |
| OSNet-x1.0 Re-ID | see upstream (the deep-person-reid code is MIT) |
| DINOv3 ViT-L/16 (timm), official DINOv3 weights, opt-in | DINOv3 License |
| DreamSim | MIT |
| CSD ViT-L | MIT |
| CLIP ViT-L/14 | MIT |
| DOVER, DOVER++ | S-Lab License 1.0 (non-commercial) |
| DNSMOS P.835 | see upstream |
| Resemblyzer | Apache-2.0 |
| faster-whisper `large-v3`, `large-v3-turbo`, `small` | MIT |
| SyncNet v2 | see upstream (the syncnet_python code is MIT) |
| RapidOCR models | Apache-2.0 |
| PANNs CNN14 | CC BY 4.0 (the code is MIT) |
| VideoPhy-2 AutoEval | see upstream (the model card says MIT, but the model is built on LLaMA-7B) |
| PaddleOCR (optional) | Apache-2.0 |

## Graceful degradation

A missing model never fails the evaluation, and no proxy metric is made up in its place. The only substitutes are the deliberate fallbacks listed below (model variants, ASR model sizes, grouping sources):

- **A tool that cannot run reports "not available".** This applies to a missing package or weights file, a model that fails to load, and an inference error. The tool is recorded in the dimension's `api_calls` as skipped, with the reason (for example `tool error: FileNotFoundError: …`). Its output never reaches the prompt, and the judge scores the dimension from the media alone. The dimension is not counted as failed. The first failure of each tool is logged once as a warning.
- **The same applies when there is nothing to measure.** Examples are a single image without a reference, a sample without video, and VideoPhy-2 when it is not installed.
- **Without the opt-in models.** Without `ultralytics`, the YOLO tools (`axis_check`, `body_structure`, `framing_check`, and `sam_count` when `DRAMACHAIN_DETECT_BACKEND=yolo`) report "not available" and their dimensions are judged from the media. `identity_sim` then has no person crops and uses its whole-frame path. Without DINOv3, `identity_sim` reports no body or whole-frame similarity, `frame_follow` reports SSIM without `dino_to_ref_mean`, `dino_ref_sim` is left out, and the last-resort scene grouping is unavailable. With neither installed (the default), `identity_sim` reports whole-frame ArcFace face similarity only. No other model stands in for a missing one; each is logged once as a warning that says how to enable it.
- **Built-in fallbacks.** With `ultralytics` installed, SAM2.1 falls back to MobileSAM and YOLO26 to YOLOv8n. Without Re-ID weights, body features come from DINOv3. `copypaste_var` keeps its frame-hash signal when pose estimation is unavailable. The ASR tool takes faster-whisper `large-v3`, then `large-v3-turbo`, then `small`, whichever weights it finds first. Scene and identity grouping uses Qwen3-Omni when `DRAMACHAIN_QWEN_OMNI_URL` is set, otherwise the judge model, with DINOv3 similarity as the last fallback.

Results are more reliable with the `perception` extra and all weights installed, because the judge then gets measured evidence and reference bands instead of only its own reading of the media. Use `python -m dramachain.agents.tools.perception` to see which backends load before a long run.

## Optional pieces

- **DINOv3.** Off by default. `download.sh --with-dinov3` downloads the timm weights (not gated) to `dinov3/timm/`, and the tools pick them up from there. If you have accepted Meta's license for `facebook/dinov3-vitl16-pretrain-lvd1689m`, you can instead put `dinov3_vitl16*.pth` under `dinov3/` and clone `facebookresearch/dinov3` into `dinov3/dinov3`; they then take precedence over the timm weights.
- **Smaller ASR model.** The ASR tool takes `large-v3`, then `large-v3-turbo`, then `small` from `.infer_models/faster_whisper/`, whichever it finds first. On a CPU-only machine, `Systran/faster-whisper-small` in `.infer_models/faster_whisper/small/` is much faster.
- **VideoPhy-2.** `download.sh --with-videophy` clones the code into `videophy/videophy`, downloads the checkpoint to `videophy/videophy_2_auto`, and creates `videophy/.venv`. The venv is separate because the model needs `transformers==4.28.1`, which conflicts with the main environment. It needs Python 3.11 or older, and running the model needs a CUDA GPU. An existing `videophy/.venv` that imports its dependencies is kept, so you can create it yourself with another Python first; a half-built one is completed on the next run, or reported as failed. The tool calls the model in a subprocess on the last GPU (`DRAMACHAIN_VIDEOPHY_CUDA` picks another). `DRAMACHAIN_VIDEOPHY_PY`, `DRAMACHAIN_VIDEOPHY_REPO` and `DRAMACHAIN_VIDEOPHY_CKPT` override the three paths. Alternatively, `DRAMACHAIN_VIDEOPHY_URL` points at an HTTP service that answers `POST /inference` with `{"video": ..., "task": "pc"}` → `{"score": ...}`.
- **PaddleOCR.** RapidOCR is the default OCR engine. For PaddleOCR, install `paddleocr` together with `paddlepaddle` (or `paddlepaddle-gpu`), and set `DRAMACHAIN_OCR_ENGINE=paddle`.
