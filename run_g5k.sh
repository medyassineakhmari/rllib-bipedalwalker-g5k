#!/bin/bash
set -euo pipefail

# ==============================================================================
# Reproducible & extensible global script - RLlib PPO Benchmark on Grid'5000
# Usage (from the Grid'5000 frontend):
#   ./run_g5k.sh                                          # Run 1, 2, and 4 nodes (16 workers/node)
#   ./run_g5k.sh --nodes 1,2,4,8 --workers-per-node 16    # Easily add 8 nodes
#   ./run_g5k.sh --configs "1:16,2:32,4:64,8:128"         # Exact nodes:workers pairs
#   ./run_g5k.sh --dry-run                                # Display oarsub commands without submitting
# ==============================================================================

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${PROJECT_DIR}/venv/bin/activate"

# --- Default parameters (configurable via CLI options) ---
MODE="submit"
NODES_LIST="1,2,4"
WORKERS_PER_NODE=16
CONFIGS_LIST=""
TOTAL_STEPS=1000000
BATCH_SIZE=4000
WALLTIME="0:45"
OAR_EXTRA_ARGS=""
DRY_RUN=false

# Internal parameters (used automatically inside the OAR job via --exec)
EXEC_WORKERS=16
EXEC_OUT="results/bench.csv"
RAY_PORT=6379

show_help() {
    cat << EOF
Usage: ./run_g5k.sh [OPTIONS]

Campaign options (submission mode from the Grid'5000 frontend):
  --nodes LIST              Comma-separated list of node counts (default: "1,2,4")
  --workers-per-node N      Number of EnvRunners per node (default: 16)
  --configs LIST            Exact "nodes:workers" pairs (e.g., "1:16,2:32,4:64,8:128")
                            (takes precedence over --nodes and --workers-per-node)
  --total-steps N           Total training steps per run (default: 1000000)
  --batch-size N            PPO batch size per iteration (default: 4000)
  --walltime HH:MM          Max walltime reserved per OAR job (default: "0:45")
  --oar-args "ARGS"         Additional OAR arguments (e.g., "-p cluster='dahu'")
  --dry-run                 Display generated oarsub commands without executing them
  -h, --help                Show this help message
EOF
}

# --- Argument parsing ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --exec)              MODE="exec"; shift ;;
        --nodes)             NODES_LIST="$2"; shift 2 ;;
        --workers-per-node)  WORKERS_PER_NODE="$2"; shift 2 ;;
        --configs)           CONFIGS_LIST="$2"; shift 2 ;;
        --total-steps)       TOTAL_STEPS="$2"; shift 2 ;;
        --batch-size)        BATCH_SIZE="$2"; shift 2 ;;
        --walltime)          WALLTIME="$2"; shift 2 ;;
        --oar-args)          OAR_EXTRA_ARGS="$2"; shift 2 ;;
        --num-workers)       EXEC_WORKERS="$2"; shift 2 ;;
        --out)               EXEC_OUT="$2"; shift 2 ;;
        --port)              RAY_PORT="$2"; shift 2 ;;
        --dry-run)           DRY_RUN=true; shift ;;
        -h|--help)           show_help; exit 0 ;;
        *)                   echo "Unknown option: $1"; show_help; exit 1 ;;
    esac
done

# ==============================================================================
# MODE 1: BENCHMARK CAMPAIGN SUBMISSION (on the Grid'5000 frontend)
# ==============================================================================
if [[ "$MODE" == "submit" ]]; then
    mkdir -p "${PROJECT_DIR}/results" "${PROJECT_DIR}/logs"

    # Build the list of (nodes:workers) pairs
    declare -a PAIRS=()
    if [[ -n "$CONFIGS_LIST" ]]; then
        IFS=',' read -ra PAIRS <<< "$CONFIGS_LIST"
    else
        IFS=',' read -ra N_ARR <<< "$NODES_LIST"
        for n in "${N_ARR[@]}"; do
            w=$((n * WORKERS_PER_NODE))
            PAIRS+=("${n}:${w}")
        done
    fi

    echo "============================================================"
    echo "Grid'5000 Campaign: ${#PAIRS[@]} experiment(s) configured"
    echo "Steps/run: ${TOTAL_STEPS} | Batch size: ${BATCH_SIZE} | Walltime: ${WALLTIME}"
    echo "============================================================"

    for pair in "${PAIRS[@]}"; do
        n="${pair%%:*}"
        w="${pair##*:}"
        suffix=$([[ "$n" -eq 1 ]] && echo "node" || echo "nodes")
        out_csv="results/${n}${suffix}_${w}w.csv"
        log_prefix="${PROJECT_DIR}/logs/oar_${n}${suffix}_${w}w"

        inner_cmd="${SCRIPT_PATH} --exec --num-workers ${w} --total-steps ${TOTAL_STEPS} --batch-size ${BATCH_SIZE} --out ${out_csv}"

        if [[ "$DRY_RUN" == true ]]; then
            echo "[DRY-RUN] oarsub -l host=${n},walltime=${WALLTIME} ${OAR_EXTRA_ARGS} -O ${log_prefix}_%jobid%.out -E ${log_prefix}_%jobid%.err \"${inner_cmd}\""
        else
            echo "-> Submitting: ${n} node(s), ${w} EnvRunners -> ${out_csv}"
            # shellcheck disable=SC2086
            oarsub -l "host=${n},walltime=${WALLTIME}" \
                ${OAR_EXTRA_ARGS} \
                -O "${log_prefix}_%jobid%.out" \
                -E "${log_prefix}_%jobid%.err" \
                "${inner_cmd}"
        fi
    done
    exit 0
fi

# ==============================================================================
# MODE 2: EXECUTION ON OAR-ALLOCATED NODES (inside the Grid'5000 job)
# ==============================================================================
if [[ -z "${OAR_NODEFILE:-}" || ! -f "$OAR_NODEFILE" ]]; then
    echo "Error: OAR_NODEFILE not found. Run ./run_g5k.sh without --exec from the frontend."
    exit 1
fi

source "$VENV_PATH"
cd "$PROJECT_DIR"

mapfile -t NODES < <(uniq "$OAR_NODEFILE")
NUM_NODES=${#NODES[@]}
HEAD_NODE=${NODES[0]}
HEAD_IP=$(getent hosts "$HEAD_NODE" | awk '{ print $1 }')

# Guaranteed Ray shutdown across all nodes upon exit (even on error)
cleanup() {
    echo "[Cleanup] Stopping Ray cluster across ${NUM_NODES} node(s)..."
    ray stop --force >/dev/null 2>&1 || true
    for (( i=1; i<NUM_NODES; i++ )); do
        ssh -o StrictHostKeyChecking=no -o BatchMode=yes "${NODES[$i]}" \
            "source \"$VENV_PATH\" && ray stop --force" >/dev/null 2>&1 || true
    done
}
trap cleanup EXIT

echo "============================================================"
echo "OAR Job ${OAR_JOB_ID:-local} | Nodes ($NUM_NODES): ${NODES[*]}"
echo "Head IP: ${HEAD_IP}:${RAY_PORT} | EnvRunners: ${EXEC_WORKERS} | Steps: ${TOTAL_STEPS}"
echo "============================================================"

ray get-auth-token --generate >/dev/null 2>&1 || true
# 1. Start the Ray Head node
ray start --head --node-ip-address="$HEAD_IP" --port="$RAY_PORT" --disable-usage-stats

# 2. Connect additional Worker nodes (if NUM_NODES > 1)
for (( i=1; i<NUM_NODES; i++ )); do
    WORKER_NODE="${NODES[$i]}"
    echo "[Ray] Connecting ${WORKER_NODE} -> ${HEAD_IP}:${RAY_PORT}"
    ssh -o StrictHostKeyChecking=no -o BatchMode=yes "$WORKER_NODE" \
        "source \"$VENV_PATH\" && ray start --address=\"${HEAD_IP}:${RAY_PORT}\" --disable-usage-stats"
done

# 3. Wait for all nodes to register in the Ray cluster
python - << EOF
import time, ray
ray.init(address="${HEAD_IP}:${RAY_PORT}")
for _ in range(30):
    alive = [n for n in ray.nodes() if n["Alive"]]
    if len(alive) >= ${NUM_NODES}:
        print(f"[Ray] Cluster ready: {len(alive)}/${NUM_NODES} active nodes.")
        break
    time.sleep(1)
else:
    raise RuntimeError(f"Timeout: only {len(alive)}/${NUM_NODES} nodes connected.")
ray.shutdown()
EOF

# 4. Launch distributed PPO training
python "${PROJECT_DIR}/train_ppo.py" \
    --address "${HEAD_IP}:${RAY_PORT}" \
    --num-nodes "$NUM_NODES" \
    --num-workers "$EXEC_WORKERS" \
    --total-steps "$TOTAL_STEPS" \
    --batch-size "$BATCH_SIZE" \
    --out "$EXEC_OUT"

echo "[Success] Benchmark completed -> ${EXEC_OUT}"