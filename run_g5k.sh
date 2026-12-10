#!/bin/bash
set -euo pipefail

# ==============================================================================
# Script global reproductible & extensible — Benchmark RLlib PPO sur Grid'5000
# Usage (depuis le frontal Grid'5000) :
#   ./run_g5k.sh                                          # Lance 1, 2 et 4 nœuds (16 workers/nœud)
#   ./run_g5k.sh --nodes 1,2,4,8 --workers-per-node 16    # Ajoute facilement 8 nœuds
#   ./run_g5k.sh --configs "1:16,2:32,4:64,8:128"         # Couples exacts noeuds:workers
#   ./run_g5k.sh --dry-run                                # Affiche les commandes oarsub sans soumettre
# ==============================================================================

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${PROJECT_DIR}/venv/bin/activate"

# --- Paramètres par défaut (modifiables via les options CLI) ---
MODE="submit"
NODES_LIST="1,2,4"
WORKERS_PER_NODE=16
CONFIGS_LIST=""
TOTAL_STEPS=1000000
BATCH_SIZE=4000
WALLTIME="0:45"
OAR_EXTRA_ARGS=""
DRY_RUN=false

# Paramètres internes (utilisés automatiquement dans le job OAR via --exec)
EXEC_WORKERS=16
EXEC_OUT="results/bench.csv"
RAY_PORT=6379

show_help() {
    cat << EOF
Usage: ./run_g5k.sh [OPTIONS]

Options de campagne (mode soumission depuis le frontal Grid'5000) :
  --nodes LISTE             Liste de nombres de nœuds séparés par des virgules (défaut: "1,2,4")
  --workers-per-node N      Nombre d'EnvRunners par nœud (défaut: 16)
  --configs LISTE           Couples exacts "noeuds:workers" (ex: "1:16,2:32,4:64,8:128")
                            (prioritaire sur --nodes et --workers-per-node)
  --total-steps N           Nombre total de steps d'entraînement par run (défaut: 1000000)
  --batch-size N            Taille du batch PPO par itération (défaut: 4000)
  --walltime HH:MM          Durée max réservée par job OAR (défaut: "0:45")
  --oar-args "ARGS"         Arguments OAR supplémentaires (ex: "-p \"cluster='dahu'\"")
  --dry-run                 Affiche les commandes oarsub générées sans les exécuter
  -h, --help                Affiche cette aide
EOF
}

# --- Parsing des arguments ---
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
        *)                   echo "Option inconnue : $1"; show_help; exit 1 ;;
    esac
done

# ==============================================================================
# MODE 1 : SOUMISSION DE LA CAMPAGNE DE BENCHMARKS (sur le frontal Grid'5000)
# ==============================================================================
if [[ "$MODE" == "submit" ]]; then
    mkdir -p "${PROJECT_DIR}/results" "${PROJECT_DIR}/logs"

    # Construction de la liste des couples (noeuds:workers)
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
    echo "Campagne Grid'5000 : ${#PAIRS[@]} expérience(s) configurée(s)"
    echo "Steps/run : ${TOTAL_STEPS} | Batch size : ${BATCH_SIZE} | Walltime : ${WALLTIME}"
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
            echo "-> Soumission : ${n} nœud(s), ${w} EnvRunners -> ${out_csv}"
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
# MODE 2 : EXÉCUTION SUR LES NŒUDS ALLOUÉS PAR OAR (dans le job Grid'5000)
# ==============================================================================
if [[ -z "${OAR_NODEFILE:-}" || ! -f "$OAR_NODEFILE" ]]; then
    echo "Erreur : OAR_NODEFILE introuvable. Utilisez ./run_g5k.sh sans --exec depuis le frontal."
    exit 1
fi

source "$VENV_PATH"
cd "$PROJECT_DIR"

mapfile -t NODES < <(uniq "$OAR_NODEFILE")
NUM_NODES=${#NODES[@]}
HEAD_NODE=${NODES[0]}
HEAD_IP=$(getent hosts "$HEAD_NODE" | awk '{ print $1 }')

# Arrêt garanti de Ray sur tous les nœuds à la fin (même en cas d'erreur)
cleanup() {
    echo "[Cleanup] Arrêt du cluster Ray sur les ${NUM_NODES} nœud(s)..."
    ray stop --force >/dev/null 2>&1 || true
    for (( i=1; i<NUM_NODES; i++ )); do
        ssh -o StrictHostKeyChecking=no -o BatchMode=yes "${NODES[$i]}" \
            "source \"$VENV_PATH\" && ray stop --force" >/dev/null 2>&1 || true
    done
}
trap cleanup EXIT

echo "============================================================"
echo "Job OAR ${OAR_JOB_ID:-local} | Nœuds ($NUM_NODES) : ${NODES[*]}"
echo "Head IP : ${HEAD_IP}:${RAY_PORT} | EnvRunners : ${EXEC_WORKERS} | Steps : ${TOTAL_STEPS}"
echo "============================================================"

ray get-auth-token --generate >/dev/null 2>&1 || true
# 1. Démarrer le nœud Head Ray
ray start --head --node-ip-address="$HEAD_IP" --port="$RAY_PORT" --disable-usage-stats

# 2. Connecter les nœuds Workers supplémentaires (si NUM_NODES > 1)
for (( i=1; i<NUM_NODES; i++ )); do
    WORKER_NODE="${NODES[$i]}"
    echo "[Ray] Connexion de ${WORKER_NODE} -> ${HEAD_IP}:${RAY_PORT}"
    ssh -o StrictHostKeyChecking=no -o BatchMode=yes "$WORKER_NODE" \
        "source \"$VENV_PATH\" && ray start --address=\"${HEAD_IP}:${RAY_PORT}\" --disable-usage-stats"
done

# 3. Attendre que tous les nœuds soient bien enregistrés dans le cluster Ray
python - << EOF
import time, ray
ray.init(address="${HEAD_IP}:${RAY_PORT}")
for _ in range(30):
    alive = [n for n in ray.nodes() if n["Alive"]]
    if len(alive) >= ${NUM_NODES}:
        print(f"[Ray] Cluster opérationnel : {len(alive)}/${NUM_NODES} nœuds actifs.")
        break
    time.sleep(1)
else:
    raise RuntimeError(f"Timeout : seulement {len(alive)}/${NUM_NODES} nœuds connectés.")
ray.shutdown()
EOF

# 4. Lancer l'entraînement PPO distribué
python "${PROJECT_DIR}/train_ppo.py" \
    --address "${HEAD_IP}:${RAY_PORT}" \
    --num-nodes "$NUM_NODES" \
    --num-workers "$EXEC_WORKERS" \
    --total-steps "$TOTAL_STEPS" \
    --batch-size "$BATCH_SIZE" \
    --out "$EXEC_OUT"

echo "[Succès] Benchmark terminé -> ${EXEC_OUT}"
