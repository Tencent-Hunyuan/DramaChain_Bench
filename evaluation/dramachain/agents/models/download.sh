#!/usr/bin/env bash
# DramaChain Bench · 取证小模型下载脚本（只用公开来源：GitHub / GitHub Releases / Hugging Face / 官方 CDN）
# 用法：bash dramachain/agents/models/download.sh [--with-yolo] [--with-dinov3] [--with-videophy]
#   许可受限的模型默认不下载：YOLO26 / YOLOv8（AGPL-3.0，连同只配合它使用的 SAM2.1 / MobileSAM）要加
#   --with-yolo，DINOv3（DINOv3 License）要加 --with-dinov3；下载前先打印许可提示。各模型许可见 MANIFEST.md。
#   感知模型默认下载到本脚本所在目录（取证工具从这里加载）；DRAMACHAIN_MODELS_DIR 可改下载位置，
#   改了之后要把各子目录链接回本目录，取证工具才找得到。
#   视频工具（ASR / 音频事件 / DNSMOS）的权重放 DRAMACHAIN_INFER_MODELS_DIR（默认 dramachain/agents/.infer_models）。
# 幂等：已下完的文件、已 clone 的仓库都跳过，中断后重跑即可续上；单项失败记 [FAIL]，不影响其余各项。
# 需要 git、wget 或 curl、unzip；Hugging Face 下载与权重预取要在装了 perception extra 的 Python 环境里运行。
set -u
export GIT_TERMINAL_PROMPT=0            # git 失败时不要交互式卡住

usage() {
  cat <<'EOF'
usage: bash dramachain/agents/models/download.sh [--with-yolo] [--with-dinov3] [--with-videophy]
  Downloads the evidence-tool weights from public sources. Safe to rerun: finished
  files and cloned repositories are skipped, interrupted downloads resume.
  Exits non-zero if a required item failed; library prefetches and the optional
  Re-ID weights only warn.
  Models under restrictive licenses are skipped unless you ask for them. Check the
  license first (see MANIFEST.md); the script prints it again before downloading.
  --with-yolo                  YOLO26 / YOLOv8 detection and pose (AGPL-3.0), plus SAM2.1 and
                               MobileSAM, which are only used together with them. The YOLO tools
                               also need `pip install ultralytics`, which is not in the extra.
  --with-dinov3                DINOv3 ViT-L/16, timm weights (DINOv3 License). Without it, the
                               evidence that needs DINOv3 is missing and the run reminds you once.
  --with-videophy              also install the optional VideoPhy-2 auto-rater (separate venv;
                               Python <= 3.11 and a CUDA GPU)
  DRAMACHAIN_MODELS_DIR        download location (default: this script's directory).
                               The tools always load weights from this script's directory,
                               so link the downloaded subdirectories back if you change it.
  DRAMACHAIN_INFER_MODELS_DIR  weights of the video tools (default: dramachain/agents/.infer_models)
EOF
}

HERE="$(cd "$(dirname "$0")" && pwd)"
MODELS_DIR=${DRAMACHAIN_MODELS_DIR:-$(cd "$(dirname "$0")" && pwd)}
INFER_DIR=${DRAMACHAIN_INFER_MODELS_DIR:-$(dirname "$HERE")/.infer_models}
WITH_YOLO=0
WITH_DINOV3=0
WITH_VIDEOPHY=0
for arg in "$@"; do
  case "$arg" in
    --with-yolo) WITH_YOLO=1 ;;
    --with-dinov3) WITH_DINOV3=1 ;;
    --with-videophy) WITH_VIDEOPHY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done
mkdir -p "$MODELS_DIR" "$INFER_DIR" || exit 1
MODELS_DIR="$(cd "$MODELS_DIR" && pwd)"
INFER_DIR="$(cd "$INFER_DIR" && pwd)"
PY="$(command -v python || command -v python3 || echo python)"
cd "$MODELS_DIR" || exit 1
echo "[models-dir] $MODELS_DIR"
echo "[infer-dir ] $INFER_DIR"
FAILED=0

# ---- 工具函数 ---------------------------------------------------------------
fail() { echo "[FAIL] $1"; FAILED=$((FAILED + 1)); }

fetch() {  # fetch <url> <out>：接着已有的 <out> 续传
  if command -v wget >/dev/null 2>&1; then
    wget -nv --tries=3 --timeout=60 --continue -O "$2" "$1"
  else
    curl -fL --retry 3 --connect-timeout 60 -C - -o "$2" "$1"
  fi
}

dl() {  # dl <url> <dest>：先写 <dest>.part，下完才改名，所以 <dest> 存在即完整
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then echo "[skip] $dest"; return 0; fi
  mkdir -p "$(dirname "$dest")"
  echo "[get ] $dest  <=  $url"
  if fetch "$url" "$dest.part" && [ -s "$dest.part" ]; then
    mv -f "$dest.part" "$dest" && echo "[ok  ] $dest"
  else
    fail "$dest"
  fi
}

clone() {  # clone <repo_url> <dir>
  local url="$1" dir="$2"
  if [ -d "$dir/.git" ]; then echo "[skip] $dir"; return 0; fi
  echo "[git ] $url -> $dir"
  if git clone -q --depth 1 "$url" "$dir"; then echo "[ok  ] $dir"; else fail "clone $dir"; fi
}

hf_snapshot() {  # hf_snapshot <repo_id> <dir>：整仓下完才写 .download_complete
  local repo="$1" dir="$2"
  if [ -f "$dir/.download_complete" ]; then echo "[skip] $dir"; return 0; fi
  echo "[hf  ] $repo -> $dir"
  if "$PY" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])" \
      "$repo" "$dir"; then
    touch "$dir/.download_complete" && echo "[ok  ] $dir"
  else
    fail "$dir (needs the huggingface_hub package)"
  fi
}

prefetch() {  # prefetch <名称> <python 代码>：权重进各库自己的缓存，失败只告警（首次使用时会再下）
  if "$PY" -c "$2" >/dev/null 2>&1; then echo "[ok  ] $1"; else echo "[warn] $1: prefetch failed, will retry on first use"; fi
}

license_notice() {  # license_notice <模型> <许可> <许可原文链接>：受限模型下载前打印
  echo "[license] $1: $2 ($3)"
  echo "[license] Not covered by this repository's license. You asked for it with a --with-* flag,"
  echo "[license] so make sure your use complies with these terms."
}

# ---- 1) YOLO26n / YOLO26n-pose（检测、姿态）+ SAM2.1 分割：AGPL-3.0，需 --with-yolo -----
#   YOLOv8n 为缺 YOLO26 权重时的回退；SAM2.1（MobileSAM 为回退，权重随仓库自带）只和 YOLO 检测一起
#   用于 sam_count，所以一并放在这个开关下。
if [ "$WITH_YOLO" = 1 ]; then
  echo "=== [1] YOLO26 / YOLOv8 + SAM2.1 / MobileSAM ==="
  license_notice "YOLO26 / YOLOv8 (Ultralytics)" "AGPL-3.0" "https://github.com/ultralytics/ultralytics/blob/main/LICENSE"
  echo "[note] the YOLO tools also need: pip install ultralytics (AGPL-3.0)"
  dl "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"      "yolo26/yolo26n.pt"
  dl "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt" "yolo26/yolo26n-pose.pt"
  dl "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"      "yolov8/yolov8n.pt"
  dl "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt" "yolov8/yolov8n-pose.pt"
  clone "https://github.com/facebookresearch/sam2.git" "sam2/segment-anything-2"
  dl "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt" "sam2/checkpoints/sam2.1_hiera_large.pt"
  dl "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"  "sam2/checkpoints/sam2.1_hiera_tiny.pt"
  clone "https://github.com/ChaoningZhang/MobileSAM.git" "mobile_sam/MobileSAM"
else
  echo "=== [1] YOLO26 / YOLOv8 + SAM2.1 / MobileSAM: skipped (AGPL-3.0; rerun with --with-yolo after checking the license) ==="
fi

# ---- 2) DINOv3 ViT-L/16（身份 / 帧图遵循）：DINOv3 License，需 --with-dinov3 ------------------
#   timm 转换权重下到 dinov3/timm/，取证工具只读这个本地文件，不会自己联网下载；没有就缺失并提醒。
if [ "$WITH_DINOV3" = 1 ]; then
  echo "=== [2] DINOv3 ViT-L/16 (timm) ==="
  license_notice "DINOv3 ViT-L/16" "DINOv3 License" "https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md"
  dl "https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/resolve/main/model.safetensors" \
     "dinov3/timm/model.safetensors"
else
  echo "=== [2] DINOv3: skipped (DINOv3 License; rerun with --with-dinov3 after checking the license) ==="
fi

# ---- 3) InsightFace buffalo_l（人脸检测 + ArcFace 身份）----------------------------
echo "=== [3] InsightFace buffalo_l ==="
if [ -s "insightface/buffalo_l/w600k_r50.onnx" ]; then
  echo "[skip] insightface/buffalo_l"
else
  dl "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip" "insightface/buffalo_l.zip"
  if [ -s "insightface/buffalo_l.zip" ]; then
    if (cd insightface && unzip -q -o buffalo_l.zip -d buffalo_l); then
      rm -f insightface/buffalo_l.zip; echo "[ok  ] insightface/buffalo_l"
    else
      fail "unzip insightface/buffalo_l.zip"
    fi
  fi
fi

# ---- 4) OSNet-x1.0 Re-ID（无脸人物的体态特征）：可选，缺了身份工具改用 DINO 体态 ----
echo "=== [4] OSNet Re-ID (optional) ==="
if [ -s "reid/osnet_x1_0_msmt17.pth" ]; then
  echo "[skip] reid/osnet_x1_0_msmt17.pth"
else
  mkdir -p reid
  if "$PY" -m gdown "1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x" -O reid/osnet_x1_0_msmt17.pth >/dev/null 2>&1 \
      && [ -s "reid/osnet_x1_0_msmt17.pth" ]; then
    echo "[ok  ] reid/osnet_x1_0_msmt17.pth"
  else
    rm -f reid/osnet_x1_0_msmt17.pth
    echo "[warn] reid/osnet_x1_0_msmt17.pth: download failed (optional; identity falls back to DINO body features)"
  fi
fi

# ---- 5) DreamSim（场景一致），权重进 dreamsim/ ------------------------------------
echo "=== [5] DreamSim ==="
prefetch "DreamSim (dino_vitb16)" \
  "from dreamsim import dreamsim; dreamsim(pretrained=True, dreamsim_type='dino_vitb16', cache_dir='dreamsim', device='cpu')"

# ---- 6) DOVER + DOVER++（视频技术 / 美学质量）--------------------------------------
echo "=== [6] DOVER / DOVER++ ==="
clone "https://github.com/VQAssessment/DOVER.git" "dover/DOVER"
dl "https://github.com/VQAssessment/DOVER/releases/download/v0.1.0/DOVER.pth" "dover/DOVER/pretrained_weights/DOVER.pth"
dl "https://huggingface.co/teowu/DOVER/resolve/main/DOVER_plus_plus.pth"   "dover/DOVER/pretrained_weights/DOVER_plus_plus.pth"

# ---- 7) CSD ViT-L（画风）+ 其 CLIP ViT-L/14 主干 ----------------------------------
echo "=== [7] CSD ViT-L ==="
clone "https://github.com/learn2phoenix/CSD.git" "csd/CSD"
dl "https://huggingface.co/tomg-group-umd/CSD-ViT-L/resolve/main/pytorch_model.bin" "csd/CSD-ViT-L/pytorch_model.bin"
dl "https://huggingface.co/tomg-group-umd/CSD-ViT-L/resolve/main/config.json"       "csd/CSD-ViT-L/config.json"
dl "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt" \
   "csd/clip/ViT-L-14.pt"

# ---- 8) DNSMOS P.835（语音质量）；视频工具按它自己的文件名另存一份 -----------------
echo "=== [8] DNSMOS ==="
DNS="https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS"
dl "$DNS/sig_bak_ovr.onnx" "dnsmos/sig_bak_ovr.onnx"
dl "$DNS/model_v8.onnx"    "dnsmos/model_v8.onnx"
if [ -s "dnsmos/sig_bak_ovr.onnx" ] && [ -s "dnsmos/model_v8.onnx" ]; then
  mkdir -p "$INFER_DIR/dnsmos"
  [ -s "$INFER_DIR/dnsmos/sig_bak_ovrl.onnx" ] || cp "dnsmos/sig_bak_ovr.onnx" "$INFER_DIR/dnsmos/sig_bak_ovrl.onnx"
  [ -s "$INFER_DIR/dnsmos/model_v8.onnx" ] || cp "dnsmos/model_v8.onnx" "$INFER_DIR/dnsmos/model_v8.onnx"
  echo "[ok  ] $INFER_DIR/dnsmos"
fi

# ---- 9) Resemblyzer（声纹），权重随仓库自带 ---------------------------------------
echo "=== [9] Resemblyzer ==="
clone "https://github.com/resemble-ai/Resemblyzer.git" "resemblyzer/Resemblyzer"

# ---- 10) SyncNet（唇音同步）-------------------------------------------------------
echo "=== [10] SyncNet ==="
clone "https://github.com/joonson/syncnet_python.git" "syncnet/syncnet_python"
dl "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model" "syncnet/syncnet_v2.model"

# ---- 11) 视频工具：faster-whisper large-v3（ASR）+ PANNs CNN14（音频事件）------------
#   PANNs 还要另装 panns-inference 包（不在 perception extra 里）。
echo "=== [11] faster-whisper large-v3 / PANNs CNN14 ==="
hf_snapshot "Systran/faster-whisper-large-v3" "$INFER_DIR/faster_whisper/large-v3"
dl "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1" "$INFER_DIR/panns/Cnn14_mAP=0.431.pth"

# ---- 12) VideoPhy-2-AutoEval（物理常识，可选）---------------------------------------
#   它依赖 transformers==4.28.1，与主环境不兼容，所以装进 videophy/.venv 独立环境，由取证工具以子进程调用；
#   需要 Python <= 3.11 与 CUDA GPU。已有且能 import 齐依赖的 videophy/.venv 就沿用（可以先用别的 Python 自建），
#   装到一半的会在重跑时补装，补不齐就记 [FAIL]。
if [ "$WITH_VIDEOPHY" = 1 ]; then
  echo "=== [12] VideoPhy-2 (optional) ==="
  clone "https://github.com/Hritikbansal/videophy.git" "videophy/videophy"
  hf_snapshot "videophysics/videophy_2_auto" "videophy/videophy_2_auto"
  VP_PY=videophy/.venv/bin/python
  VP_CHECK="import torch, transformers, peft, decord, PIL"
  if [ -x "$VP_PY" ] && "$VP_PY" -c "$VP_CHECK" >/dev/null 2>&1; then
    echo "[skip] videophy/.venv"
  elif { [ -x "$VP_PY" ] || "$PY" -m venv videophy/.venv; } \
      && videophy/.venv/bin/pip install -q torch accelerate decord einops icecream sentencepiece pandas \
           Pillow "numpy<2" "transformers==4.28.1" "peft==0.4.0" \
      && "$VP_PY" -c "$VP_CHECK" >/dev/null 2>&1; then
    echo "[ok  ] videophy/.venv"
  else
    fail "videophy/.venv"
  fi
else
  echo "=== [12] VideoPhy-2: skipped (optional; rerun with --with-videophy) ==="
fi

echo "=== done: $FAILED failure(s) ==="
[ "$FAILED" -eq 0 ]
