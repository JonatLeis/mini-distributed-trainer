#!/bin/bash
# Baut die Python-Umgebung auf dem Cluster ohne Modul-System.
#
# Einmalig in einem SLURM-Job (nicht auf der Login-Node) ausführen:
#   sbatch slurm/run_setup.sh
#
# Danach kann jeder SLURM-Job die Umgebung via
#   source .venv/bin/activate
# aktivieren.
#
# Optionale Umgebungsvariablen:
#   PYTHON        welches Python-Binary       (default: python3)
#   CUDA_VERSION  z.B. "12.4"                (default: aus nvidia-smi ermittelt)
#   TORCH_VERSION PyTorch-Version             (default: 2.4.0)
#   VENV_DIR      Pfad zum venv               (default: .venv)
#
# Optional zur Laufzeit (Training):
#   DIST_TRAIN_EXT_VERBOSE=1   nvcc-JIT-Buildlog beim ersten Modell-Import zeigen
#   CUDA_HOST_CXX=/pfad/g++-12 alternativen host compiler für nvcc benutzen

set -euo pipefail

PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
TORCH_VERSION="${TORCH_VERSION:-2.4.0}"

# ── CUDA-Version aus Treiber ermitteln ───────────────────────────────────────
detect_cuda_version() {
    if [ -n "${CUDA_VERSION:-}" ]; then
        echo "$CUDA_VERSION"; return
    fi

    # Kein nvidia-smi → keine GPU sichtbar → CPU-Build.
    command -v nvidia-smi &>/dev/null || { echo ""; return; }

    # Weg 1: strukturiertes Query-Feld. Auf manchen Treibern/älteren nvidia-smi
    # liefert 'cuda_version' aber "[Not Supported]" oder gar nichts.
    local ver
    ver=$(nvidia-smi --query-gpu=cuda_version --format=csv,noheader 2>/dev/null \
          | head -n1 | grep -oP '[0-9]+\.[0-9]+')
    [ -n "$ver" ] && { echo "$ver"; return; }

    # Weg 2: Fallback auf den Klartext-Header "CUDA Version: 12.x".
    ver=$(nvidia-smi 2>/dev/null | grep -oP 'CUDA Version:\s*\K[0-9]+\.[0-9]+' | head -n1)
    [ -n "$ver" ] && { echo "$ver"; return; }

    # Weg 3: GPU ist da, Version aber unlesbar. NIEMALS still auf CPU fallen —
    # das würde NCCL aus dem Build entfernen. Sicherer, breit kompatibler
    # Default (passt zur Spack-CUDA 12.1.1 dieses Clusters).
    echo "12.1"
}

# PyTorch wheel-Index aus CUDA-Version ableiten
cuda_to_wheel_tag() {
    local ver="$1"
    # Leerer String → kein CUDA gefunden
    [ -z "$ver" ] && { echo "cpu"; return; }
    case "$ver" in
        12.4*|12.5*|12.6*|12.7*|12.8*|12.9*|13.*) echo "cu124" ;;
        12.1*|12.2*|12.3*)                          echo "cu121" ;;
        11.8*)                                      echo "cu118" ;;
        *)                                          echo "cu124" ;;  # Fallback
    esac
}

CUDA_VER=$(detect_cuda_version)
WHEEL_TAG=$(cuda_to_wheel_tag "$CUDA_VER")
TORCH_INDEX="https://download.pytorch.org/whl/${WHEEL_TAG}"

# Ein CPU-Wheel hat KEIN NCCL → dist.init_process_group(backend="nccl") schlägt
# fehl ("Distributed package doesn't have NCCL built in"). Deshalb hart abbrechen
# statt still eine unbrauchbare Umgebung zu bauen. Bewusst erzwingbar via:
#   TORCH_INDEX_ALLOW_CPU=1 CUDA_VERSION=cpu bash setup_cluster.sh
if [ "$WHEEL_TAG" = "cpu" ] && [ "${TORCH_INDEX_ALLOW_CPU:-0}" != "1" ]; then
    echo "[setup] FEHLER: Wheel-Tag = cpu — kein NCCL, GPU-Training unmöglich." >&2
    echo "        Keine GPU/CUDA erkannt. Setup auf einem GPU-Node (SLURM-Job)"  >&2
    echo "        ausführen oder CUDA-Version erzwingen, z.B.:"                   >&2
    echo "            CUDA_VERSION=12.1 bash setup_cluster.sh"                     >&2
    exit 1
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup my_dist_training_framework"
echo "  Python      : $($PYTHON --version 2>&1)"
echo "  CUDA        : ${CUDA_VER:-nicht gefunden}"
echo "  Wheel-Tag   : $WHEEL_TAG"
echo "  Torch       : $TORCH_VERSION"
echo "  Venv        : $VENV_DIR"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── Virtualenv anlegen ────────────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/5] Erstelle venv in $VENV_DIR ..."
    "$PYTHON" -m venv "$VENV_DIR"
else
    echo "[1/5] Venv $VENV_DIR existiert bereits — überspringe."
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet

# ── PyTorch installieren ──────────────────────────────────────────────────────
echo "[2/5] Installiere PyTorch $TORCH_VERSION ($WHEEL_TAG) ..."
pip install \
    "torch==${TORCH_VERSION}" \
    --index-url "$TORCH_INDEX" \
    --quiet

# ── Weitere Abhängigkeiten ────────────────────────────────────────────────────
# ninja ist das Build-Backend von torch.utils.cpp_extension.load(); ohne es
# scheitert der fused_softmax-JIT mit "Ninja is required to load C++ extensions".
echo "[3/5] Installiere numpy + ninja ..."
pip install numpy ninja --quiet

# ── CUDA-Extension: JIT statt AOT ────────────────────────────────────────────
# Wir bauen die Extension NICHT mehr hier mit `setup.py build_ext`.
# Stattdessen wird sie beim ersten Modell-Import via
# torch.utils.cpp_extension.load() JIT-kompiliert und in
# ~/.cache/torch_extensions/ gecacht. Vorteile:
#   - Setup scheitert NIE an Compiler-Inkompatibilität (Debian 13's g++-14
#     ist mit CUDA 12.1 inkompatibel, kein g++-12 im PATH).
#   - Die Extension ist wirklich optional: bei Build-Fehler fällt das Modell
#     stumm auf F.softmax zurück.
#   - Erster Trainingsstart baut einmalig (~10-30 s), danach gecacht.
# Siehe core/cuda_ext.py für die JIT-Logik.
echo "[4/5] CUDA-Extension wird beim ersten Trainingsstart JIT-kompiliert."
echo "      (siehe core/cuda_ext.py — automatischer Fallback auf F.softmax bei Build-Fehler)"
echo "      Optionaler Probelauf: python -c 'from core.cuda_ext import try_load_ext; print(try_load_ext())'"

# ── Schnelltest ───────────────────────────────────────────────────────────────
echo "[5/5] Schnelltest ..."
python -c "
import torch
print(f'  torch {torch.__version__}')
print(f'  CUDA  {torch.version.cuda}')
print(f'  GPU   {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else '  GPU   (nicht verfügbar)')
print('  fused_softmax: JIT — wird beim ersten Trainingsstart gebaut.')
"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup abgeschlossen."
echo "  Aktivieren: source $VENV_DIR/bin/activate"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
