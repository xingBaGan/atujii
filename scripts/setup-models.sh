#!/usr/bin/env bash
# Downloads SigLIP 2 NaFlex ONNX weights and ONNX Runtime shared library for macOS / Linux (amd64 & arm64).
#
# Usage:
#   ./scripts/setup-models.sh [--quant fp16|fp32|int8] [--skip-runtime]
#   HF_ENDPOINT=https://hf-mirror.com ./scripts/setup-models.sh

set -euo pipefail

QUANT="fp16"
MODEL_DIR="./models/siglip2-base-patch16-naflex-v1"
RUNTIME_DIR="./runtime/onnxruntime"
ORT_VERSION="${ORT_VERSION:-1.23.2}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
HF_ENDPOINT="${HF_ENDPOINT%/}"
SKIP_RUNTIME=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant) QUANT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
    --ort-version) ORT_VERSION="$2"; shift 2 ;;
    --skip-runtime) SKIP_RUNTIME=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--quant fp16|fp32|int8] [--model-dir DIR] [--runtime-dir DIR] [--ort-version VER] [--skip-runtime]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

download_file() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]]; then
    echo "[skip] already exists: $dest"
    return 0
  fi
  echo "[download] $url -> $dest"
  curl -fL --retry 3 --progress-bar -o "${dest}.part" "$url"
  mv -f "${dest}.part" "$dest"
}

VISION_REPO="onnx-community/siglip2-base-patch16-naflex-ONNX"
TEXT_REPO="listlessbird/siglip2-base-patch16-naflex-text-onnx"

case "$QUANT" in
  fp32)
    VISION_ONNX="vision_model.onnx"
    VISION_DATA="vision_model.onnx_data"
    TEXT_ONNX="text_model.onnx"
    ;;
  int8)
    VISION_ONNX="vision_model_q4.onnx"
    VISION_DATA="vision_model_q4.onnx_data"
    TEXT_ONNX="text_model_int8.onnx"
    ;;
  fp16)
    VISION_ONNX="vision_model_fp16.onnx"
    VISION_DATA="vision_model_fp16.onnx_data"
    TEXT_ONNX="text_model_fp16.onnx"
    ;;
  *)
    echo "Unsupported --quant '$QUANT' (expected fp16, fp32, or int8)" >&2
    exit 1
    ;;
esac

echo "=== Atujii SigLIP 2 NaFlex Setup ($(uname -s)/$(uname -m)) ==="
echo "  Model dir   : $MODEL_DIR"
echo "  Quantization: $QUANT"
echo "  HF endpoint : $HF_ENDPOINT"

download_file "${HF_ENDPOINT}/${TEXT_REPO}/resolve/main/tokenizer.json" "${MODEL_DIR}/tokenizer.json"
download_file "${HF_ENDPOINT}/${TEXT_REPO}/resolve/main/${TEXT_ONNX}" "${MODEL_DIR}/${TEXT_ONNX}"
download_file "${HF_ENDPOINT}/${VISION_REPO}/resolve/main/onnx/${VISION_ONNX}" "${MODEL_DIR}/onnx/${VISION_ONNX}"
download_file "${HF_ENDPOINT}/${VISION_REPO}/resolve/main/onnx/${VISION_DATA}" "${MODEL_DIR}/onnx/${VISION_DATA}"

if [[ "$SKIP_RUNTIME" -eq 0 ]]; then
  OS="$(uname -s)"
  ARCH="$(uname -m)"
  case "${OS}:${ARCH}" in
    Darwin:arm64)
      PKG="onnxruntime-osx-arm64-${ORT_VERSION}"
      LIB_NAME="libonnxruntime.dylib"
      ;;
    Darwin:x86_64)
      PKG="onnxruntime-osx-x86_64-${ORT_VERSION}"
      LIB_NAME="libonnxruntime.dylib"
      ;;
    Linux:x86_64)
      PKG="onnxruntime-linux-x64-${ORT_VERSION}"
      LIB_NAME="libonnxruntime.so"
      ;;
    Linux:aarch64|Linux:arm64)
      PKG="onnxruntime-linux-aarch64-${ORT_VERSION}"
      LIB_NAME="libonnxruntime.so"
      ;;
    *)
      echo "Unsupported OS/Arch for automatic ORT download: ${OS}/${ARCH}" >&2
      exit 1
      ;;
  esac

  mkdir -p "$RUNTIME_DIR"
  LIB_PATH="${RUNTIME_DIR}/${LIB_NAME}"
  if [[ ! -f "$LIB_PATH" ]]; then
    TGZ="${RUNTIME_DIR}/${PKG}.tgz"
    download_file "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${PKG}.tgz" "$TGZ"
    tar -xzf "$TGZ" -C "$RUNTIME_DIR"
    cp -a "${RUNTIME_DIR}/${PKG}/lib/"* "$RUNTIME_DIR/"
    rm -f "$TGZ"
  else
    echo "[skip] ONNX Runtime library already exists: $LIB_PATH"
  fi

  ABS_LIB="$(cd "$RUNTIME_DIR" && pwd)/${LIB_NAME}"
  echo ""
  echo "Setup complete! Set in config.toml [ai]:"
  echo "  onnx_model_dir = \"${MODEL_DIR}\""
  echo "  onnx_runtime_dylib_path = \"${ABS_LIB}\""
  echo "Then verify with: cargo run -p atujii-node -- doctor"
fi
