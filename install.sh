#!/usr/bin/env bash
# Antigravity VFX Studio — One-Click Setup & Plugin Installer (Linux / macOS / WSL2)
# Usage:
#   ./install.sh                  # Install CLI into current Python/user env + install Antigravity plugin
#   ./install.sh --venv           # Create local .venv, install full dependencies, + install Antigravity plugin
#   ./install.sh --plugin-only    # Only install Antigravity plugin (skills + rules + plugin.json)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_NAME="antigravity-vfx-studio"
PLUGIN_DIR="${AGY_PLUGINS_DIR:-$HOME/.gemini/config/plugins}/$PLUGIN_NAME"
USE_VENV=0
PLUGIN_ONLY=0
SKIP_DEPS=0

for arg in "$@"; do
  case "$arg" in
    --venv) USE_VENV=1 ;;
    --plugin-only) PLUGIN_ONLY=1 ;;
    --no-deps) SKIP_DEPS=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--venv] [--plugin-only] [--no-deps]"
      echo "  --venv        Create isolated .venv inside the repo and install dependencies"
      echo "  --plugin-only Install only the Antigravity plugin bundle (skills/rules/manifest)"
      echo "  --no-deps     Install editable Python package without re-downloading dependencies"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "================================================================"
echo "  Antigravity VFX Studio — One-Click Setup (v1.2.0)"
echo "================================================================"
echo "Repo root  : $REPO_DIR"
echo "Plugin dir : $PLUGIN_DIR"

# 1. Hardware & System Preflight
echo ""
echo "[1/4] Checking system prerequisites..."
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: python3 not found. Install Python 3.10+ first." >&2
  exit 1
fi
PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "  ✓ Python $PY_VER ($("$PYTHON_BIN" -c 'import sys; print(sys.executable)'))"

if command -v ffmpeg >/dev/null 2>&1; then
  if ffmpeg -hide_banner -encoders 2>/dev/null | grep "h264_nvenc" >/dev/null; then
    echo "  ✓ FFmpeg with hardware h264_nvenc detected"
  else
    echo "  ! FFmpeg found (CPU codecs only — h264_nvenc not present; install NVIDIA FFmpeg build for GPU encode)"
  fi
else
  echo "  ! FFmpeg not found on PATH (install ffmpeg before running video polish pipelines)"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || true)"
  echo "  ✓ NVIDIA GPU: ${GPU_INFO:-detected}"
else
  echo "  ! nvidia-smi not found (CPU gates & MPSE/reel tools still work; NVIDIA GPU required for 60fps CUDA polish)"
fi

# 2. Install Python Package & agvfx CLI
if [ "$PLUGIN_ONLY" -eq 0 ]; then
  echo ""
  echo "[2/4] Installing antigravity-vfx-studio Python package & agvfx CLI..."
  if [ "$USE_VENV" -eq 1 ]; then
    if [ ! -d "$REPO_DIR/.venv" ]; then
      "$PYTHON_BIN" -m venv "$REPO_DIR/.venv"
    fi
    PY_RUN="$REPO_DIR/.venv/bin/python"
    PIP_BIN="$REPO_DIR/.venv/bin/pip"
    AGVFX_BIN="$REPO_DIR/.venv/bin/agvfx"
    if command -v uv >/dev/null 2>&1 && [ "$SKIP_DEPS" -eq 0 ]; then
      uv pip install --python "$PY_RUN" -e "$REPO_DIR"
    elif [ "$SKIP_DEPS" -eq 1 ]; then
      "$PIP_BIN" install --no-build-isolation --no-deps -e "$REPO_DIR"
    else
      "$PIP_BIN" install -e "$REPO_DIR"
    fi
  else
    PY_RUN="$PYTHON_BIN"
    if [ "$SKIP_DEPS" -eq 1 ]; then
      "$PYTHON_BIN" -m pip install --user --break-system-packages --no-build-isolation --no-deps -e "$REPO_DIR" 2>/dev/null \
        || "$PYTHON_BIN" -m pip install --user --no-build-isolation --no-deps -e "$REPO_DIR"
    else
      "$PYTHON_BIN" -m pip install --user --break-system-packages -e "$REPO_DIR" 2>/dev/null \
        || "$PYTHON_BIN" -m pip install --user -e "$REPO_DIR"
    fi
    export PATH="$HOME/.local/bin:$PATH"
    AGVFX_BIN="$(command -v agvfx || echo "$HOME/.local/bin/agvfx")"
  fi
  echo "  ✓ Installed CLI: $AGVFX_BIN"
else
  echo ""
  echo "[2/4] Skipping Python package install (--plugin-only)"
  PY_RUN="$PYTHON_BIN"
  AGVFX_BIN=""
fi

# 3. Install Official Antigravity Plugin Bundle (never touches config.json)
echo ""
echo "[3/4] Installing Antigravity Plugin bundle -> $PLUGIN_DIR ..."
mkdir -p "$PLUGIN_DIR/assets" "$PLUGIN_DIR/rules" "$PLUGIN_DIR/skills"
cp "$REPO_DIR/plugin.json" "$PLUGIN_DIR/plugin.json"
cp "$REPO_DIR/README.md" "$PLUGIN_DIR/README.md"
cp "$REPO_DIR/AGENT_BOOT_ABSORPTION.md" "$PLUGIN_DIR/AGENT_BOOT_ABSORPTION.md"
cp "$REPO_DIR/assets/logo.svg" "$PLUGIN_DIR/assets/logo.svg"
cp "$REPO_DIR/rules/AGENTS.md" "$PLUGIN_DIR/rules/AGENTS.md"
rm -rf "$PLUGIN_DIR/skills" "$PLUGIN_DIR/workflows"
cp -r "$REPO_DIR/skills" "$PLUGIN_DIR/skills"
cp -r "$REPO_DIR/workflows" "$PLUGIN_DIR/workflows"

SKILL_COUNT="$(find "$PLUGIN_DIR/skills" -name "SKILL.md" | wc -l | tr -d ' ')"
echo "  ✓ Installed plugin.json, AGENT_BOOT_ABSORPTION.md, rules/AGENTS.md, workflows/, assets/logo.svg, and $SKILL_COUNT skills"

# 4. Live Self-Verification
echo ""
echo "[4/4] Running live self-verification..."
"$PY_RUN" -c "import json; d=json.load(open('$PLUGIN_DIR/plugin.json')); assert d['name']=='antigravity-vfx-studio'; print('  ✓ plugin.json valid:', d['displayName'], 'v'+d['version'])"
"$PY_RUN" -c "import json; w=json.load(open('$REPO_DIR/workflows/workflow.json')); l=json.load(open('$REPO_DIR/marketing_seed/EXPERIMENT_LEDGER.json')); assert w['name']=='marketing-rsi-loop' and 'user_rounds' in l; print('  ✓ Marketing RSI workflow & open seed valid')"
SHOWCASE_COUNT="$(find "$REPO_DIR/showcase/final_ads_1080p60" -maxdepth 1 -name '*.mp4' 2>/dev/null | wc -l | tr -d ' ')"
echo "  ✓ Showcase 1080p60 videos ready locally: $SHOWCASE_COUNT / 5"

if [ "$PLUGIN_ONLY" -eq 0 ]; then
  "$AGVFX_BIN" --help >/dev/null
  echo "  ✓ agvfx CLI responds cleanly"
  "$AGVFX_BIN" mpse-validate --cards-dir "$REPO_DIR/cards" | grep -E '"card_count"|"verdict"'
  if [ -f "$REPO_DIR/showcase/final_ads_1080p60/AD1_V2_CAR_CONFESSION_1080p60.mp4" ]; then
    if "$PY_RUN" -c "import soundfile, numpy" >/dev/null 2>&1 && command -v ffmpeg >/dev/null 2>&1; then
      "$AGVFX_BIN" audit-audio "$REPO_DIR/showcase/final_ads_1080p60/AD1_V2_CAR_CONFESSION_1080p60.mp4" | grep -E '"gate"|"verdict"'
    fi
  fi
fi

echo ""
echo "================================================================"
echo "  SETUP COMPLETE!"
echo "================================================================"
echo "1. Open Antigravity and check Customizations -> Plugins -> Antigravity VFX Studio."
echo "2. Open this folder ($REPO_DIR) or any new campaign workspace."
echo "3. Paste a starter prompt from ONBOARDING_PROMPT.md to generate your first campaign."
if [ "$USE_VENV" -eq 1 ]; then
  echo "4. Activate CLI anytime with: source $REPO_DIR/.venv/bin/activate"
else
  echo "4. Ensure ~/.local/bin is in PATH so 'agvfx' works globally."
fi
