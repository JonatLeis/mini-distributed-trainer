#!/bin/bash
# Gemeinsame Umgebung für alle SLURM-Jobs.
# Wird per `source slurm/common.sh` in jedem Job-Script eingebunden.
#
# Cluster-spezifische Variablen mit Defaults — überschreiben via sbatch --export:
#   sbatch --export=ALL,CUDA_MODULE=cuda/12.4 slurm/run_stage01.sh

# ── CUDA-Pfade (Spack, kein Modul-System auf diesem Cluster) ────
# CUDA 12.1.1 aus Spack — passend zum installierten PyTorch cu121-Wheel.
# Zur Laufzeit (Training) brauchen wir nur die .so-Bibliotheken, kein nvcc.
# Aber bin/ wird gebraucht damit nsys/ncu/nvcc fürs Profiling auffindbar sind.
_CUDA_SPACK="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/cuda-12.1.1-beg6qe6p7pavx42tum5gcukp2hx52hl6"
export LD_LIBRARY_PATH="${_CUDA_SPACK}/lib64:${LD_LIBRARY_PATH:-}"
export PATH="${_CUDA_SPACK}/bin:${PATH}"

# ── Host-Compiler für nvcc (CUDA-Extension-JIT) ──────────────────
# CUDA 12.1s nvcc-Frontend kann die Header von Debian 13s Default-g++-14 nicht
# parsen (C++23-bf16-Literale, glibc _Float32-Typen). Es braucht g++ <= 12.
# Debian liefert nur gcc-12 (C-Compiler), kein g++-12 — aber Spack hat ein
# vollständiges gcc-12. Ohne diesen Override scheitert der fused_softmax-Build.
# Manuell überschreibbar: CUDA_HOST_CXX=/pfad/g++ source slurm/common.sh
if [ -z "${CUDA_HOST_CXX:-}" ]; then
    for _gxx in \
        /opt/csg/spack/opt/spack/linux-debian13-x86_64/*/gcc-12.*/bin/g++ \
        /opt/csg/spack/opt/spack/linux-debian13-x86_64/*/gcc-11.*/bin/g++; do
        if [ -x "$_gxx" ]; then
            export CUDA_HOST_CXX="$_gxx"
            break
        fi
    done
fi

VENV_DIR="${VENV_DIR:-$(pwd)/.venv}"

if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "[common.sh] WARNUNG: $VENV_DIR nicht gefunden."
    echo "            Einmalig ausführen: bash setup_cluster.sh"
    exit 1
fi

# ── NCCL-Tuning ──────────────────────────────────────────────────
# Cluster-spezifische NCCL-Fixes (VMware-Virtualisierung auf rivulet):
#
# 1. PCIe P2P deaktivieren: `can_device_access_peer` gibt True zurück,
#    aber in VMware funktioniert der P2P-Datentransfer physisch nicht —
#    NCCL hängt beim Kommunikator-Aufbau für Ranks 2+3 (getestet und bestätigt).
#    NCCL fällt auf Host-Shared-Memory zurück, was korrekt funktioniert.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

# 2. IB-RDMA deaktivieren: libvmw_pvrdma-Treiber fehlt, verursacht Timeouts.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# 3. TCP-Interface explizit auf eno1 setzen (Ethernet, 147.142.43.x).
#    Für Stage 5 (Multi-Node): ggf. auf ibp194s0 (IPoIB, 10.20.0.x) wechseln.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eno1}"

# WARN für Produktion, INFO zum Debuggen von Verbindungsproblemen
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# Fehler in eigenem Thread abfangen (neue Variable seit PyTorch 2.x)
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Verhindert Memory-Fragmentierung bei langen Trainings
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

# ── CPU-Kontrolle ────────────────────────────────────────────────
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

# ── Profiling-Defaults ───────────────────────────────────────────
# Werden in den Job-Scripts überschrieben wenn PROFILE_MODE gesetzt ist
PROFILE_MODE="${PROFILE_MODE:-none}"   # none | nsys | ncu
PROFILE_WARMUP="${PROFILE_WARMUP:-5}"
PROFILE_STEPS="${PROFILE_STEPS:-5}"
PROFILE_RANK="${PROFILE_RANK:-0}"     # welcher Rank bei ncu profiliert wird

# Ausgabe-Verzeichnis für Profile
PROFILE_DIR="${PROFILE_DIR:-profiles/${SLURM_JOB_ID:-local}}"
mkdir -p "$PROFILE_DIR"

# ── Hilfsfunktion: torchrun-Prefix bauen ─────────────────────────
# Gibt den Launch-Command zurück: "" | "nsys profile ..." | "ncu ..."
# Verwendung: CMD=$(build_launch_prefix); $CMD torchrun ...
build_launch_prefix() {
    # Volle Pfade zu nsys/ncu — robust gegen PATH-Änderungen in SLURM-Subshells.
    # Default: neuerer nsys aus nvhpc-25.11 (nsys 13.0). Die ältere Version aus
    # cuda-12.1.1 (nsys 2023.1.2) hat einen anderen Flag-Satz.
    # Override via env: NSYS_BIN=/pfad PROFILE_MODE=nsys sbatch ...
    local _NSYS_NVHPC="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/nvhpc-25.11-52yjswzgowergs5zktuskguoiqpczpmp/Linux_x86_64/25.11/profilers/13.0/Nsight_Systems/target-linux-x64/nsys"
    local _NCU_NVHPC="/opt/csg/spack/opt/spack/linux-debian13-x86_64/none-none/nvhpc-25.11-52yjswzgowergs5zktuskguoiqpczpmp/Linux_x86_64/25.11/profilers/13.0/Nsight_Compute/ncu"
    local NSYS_BIN="${NSYS_BIN:-$_NSYS_NVHPC}"
    local NCU_BIN="${NCU_BIN:-$_NCU_NVHPC}"

    case "$PROFILE_MODE" in
    nsys)
        # Hard-Fail mit klarer Meldung statt stiller Fallback.
        if [ ! -x "$NSYS_BIN" ]; then
            >&2 echo "[common.sh] ERROR: nsys nicht ausführbar unter '$NSYS_BIN'"
            >&2 echo "            Setze NSYS_BIN auf eine andere Binary, z.B.:"
            >&2 echo "            NSYS_BIN=${_CUDA_SPACK}/bin/nsys PROFILE_MODE=nsys sbatch ..."
            exit 1
        fi
        # Debug: welche Version benutzen wir tatsächlich?
        >&2 echo "[common.sh] nsys-Binary : $NSYS_BIN"
        >&2 "$NSYS_BIN" --version 2>&1 | head -n1 | sed 's/^/[common.sh]   /' >&2

        # --capture-range=cudaProfilerApi: nur den Bereich zwischen
        #   cudaProfilerStart() und cudaProfilerStop() aufzeichnen.
        # Child-Prozesse (torchrun-Worker) werden bei allen nsys-Versionen
        # standardmäßig mitprofiliert — kein --target-processes nötig.
        # %q{SLURM_NODEID}: bei srun-Verwendung pro Node eigene Datei.
        # --trace=cuda,nvtx,osrt — NCCL-Calls werden über cuda+nvtx erfasst.
        #   (Seit nsys 2024+ ist 'nccl' kein eigener Trace-Wert mehr; NCCL
        #    emittiert eigene NVTX-Ranges die hier automatisch mitkommen.)
        echo "$NSYS_BIN profile \
            --trace=cuda,nvtx,osrt \
            --capture-range=cudaProfilerApi \
            --capture-range-end=stop \
            --force-overwrite=true \
            --output=${PROFILE_DIR}/nsys_%q{SLURM_JOB_ID}_node%q{SLURM_NODEID}"
        ;;
    ncu)
        if [ ! -x "$NCU_BIN" ]; then
            >&2 echo "[common.sh] ERROR: ncu nicht ausführbar unter '$NCU_BIN'"
            exit 1
        fi
        >&2 echo "[common.sh] ncu-Binary  : $NCU_BIN"
        # ncu replayed jeden Kernel mehrfach (sehr langsam!).
        # --set full: alle Metriken (langsamer als --set default).
        echo "$NCU_BIN \
            --set full \
            --capture-range=cudaProfilerApi \
            --force-overwrite=true \
            --output=${PROFILE_DIR}/ncu_%q{SLURM_JOB_ID}"
        ;;
    *)
        echo ""
        ;;
    esac
}

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Job-ID      : ${SLURM_JOB_ID:-local}"
echo "  Node        : $(hostname)"
echo "  PROFILE_MODE: $PROFILE_MODE"
[ "$PROFILE_MODE" != "none" ] && echo "  PROFILE_DIR : $PROFILE_DIR"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
