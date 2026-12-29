#!/usr/bin/env bash
set -euo pipefail

CACHE_DIR="${TINYASR_CACHE_DIR:-$HOME/.cache/tinyasr}"
MODELS_DIR="$CACHE_DIR/models"
TMP_DIR="$(mktemp -d /tmp/tinyasr-build.XXXXXX)"

cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

if ! command -v cargo >/dev/null 2>&1; then
    echo "Error: Rust/Cargo is required to build libtinyasr.so (https://rustup.rs)." >&2
    exit 1
fi

echo "==> Cloning Telegram TinyASR (dkaraush/tinyasr) into $TMP_DIR..."
git clone --depth 1 https://github.com/dkaraush/tinyasr.git "$TMP_DIR"

echo "==> Building libtinyasr.so (--release --features c-api)..."
(
    cd "$TMP_DIR"
    cargo rustc --release --features c-api --crate-type cdylib
)

echo "==> Installing runtime library and models into $CACHE_DIR..."
mkdir -p "$MODELS_DIR"
cp "$TMP_DIR/target/release/libtinyasr.so" "$CACHE_DIR/"
gzip -dc "$TMP_DIR/models/en-es-it-pt.tzf.gz" > "$MODELS_DIR/en-es-it-pt.tzf"
gzip -dc "$TMP_DIR/models/silero_vad.onnx.gz" > "$MODELS_DIR/silero_vad.onnx"

echo "==> Done! Installed files:"
ls -lh "$CACHE_DIR/libtinyasr.so" "$MODELS_DIR/en-es-it-pt.tzf" "$MODELS_DIR/silero_vad.onnx"
