#!/bin/bash
# SLURM-Job-Script für Multi-Node Training.
# Typisch für HPC-Cluster (Aleph Alpha, Jülich, NVIDIA DGX SuperPOD, ...).
#
# Einreichen:
#   sbatch stage_05_multi_node/slurm.sh
#
# Status überwachen:
#   squeue -u $USER
#   tail -f logs/train_%j.log

# ── SLURM-Direktiven ───────────────────────────────────────────
#SBATCH --job-name=dist_train_tp_dp
#SBATCH --nodes=2                    # Anzahl Nodes
#SBATCH --ntasks-per-node=1          # 1 torchrun-Prozess pro Node (startet N GPUs intern)
#SBATCH --gres=gpu:8                 # 8 GPUs pro Node
#SBATCH --cpus-per-task=64           # CPU-Kerne für DataLoader-Worker etc.
#SBATCH --mem=256G                   # RAM pro Node
#SBATCH --time=04:00:00              # Zeitlimit HH:MM:SS
#SBATCH --partition=gpu              # Partition (clusterabhängig)
#SBATCH --output=logs/train_%j.log   # stdout → Datei (%j = Job-ID)
#SBATCH --error=logs/train_%j.err    # stderr
#SBATCH --signal=SIGUSR1@90          # 90s vor Timeout Signal senden (für Checkpoint)

mkdir -p logs

# ── Umgebung ───────────────────────────────────────────────────
module load cuda/12.1          # ggf. anpassen
module load nccl/2.18
source .venv/bin/activate

# NCCL-Tuning
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_SOCKET_IFNAME=ib0  # InfiniBand Interface (auf Ethernet: eth0)
export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

# ── Node-Koordinaten (von SLURM gesetzt) ───────────────────────
# SLURM_NODELIST:  "node[01-02]"
# SLURM_NODEID:    0 auf Node 0, 1 auf Node 1
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_PORT=29500
NODE_RANK=$SLURM_NODEID
NNODES=$SLURM_NNODES
NPROC_PER_NODE=$(echo "$SLURM_GRES" | grep -oP 'gpu:\K[0-9]+')

echo "SLURM Job-ID   : $SLURM_JOB_ID"
echo "Node           : $NODE_RANK / $NNODES"
echo "Master         : $MASTER_ADDR:$MASTER_PORT"
echo "GPUs/Node      : $NPROC_PER_NODE"

# ── Graceful Checkpoint bei SIGUSR1 (Timeout-Warnung) ─────────
# torchrun leitet das Signal an alle Worker-Prozesse weiter.
# Das Trainings-Script speichert einen Checkpoint und beendet sich sauber.
handle_timeout() {
    echo "SIGUSR1 empfangen — Checkpoint wird gespeichert..."
    # torchrun schickt SIGTERM an Worker → Checkpoint-Logik in train.py greift
    kill -TERM "$TORCHRUN_PID"
    wait "$TORCHRUN_PID"
}
trap handle_timeout SIGUSR1

# ── Training starten ───────────────────────────────────────────
torchrun \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    --rdzv_backend=c10d \
    stage_05_multi_node/train.py \
        --tp_size 2 \
        --n_embd 1024 \
        --n_head 16 \
        --n_layer 24 \
        --batch_size 8 \
        --grad_accum 4 \
        --max_iters 50000 \
        --eval_interval 100 \
        --ckpt_interval 1000 \
        --ckpt_dir "checkpoints/stage5" \
        ${RESUME_FLAG:-} &

TORCHRUN_PID=$!
wait "$TORCHRUN_PID"
