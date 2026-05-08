#!/bin/bash
# Queue the full FL sweep (11 configs) on CHPC Lengau.
#
# Usage:
#   ./queue_fl_sweep.sh algo           # 3 runs: FedAvg / FedProx / FedBN at alpha=0.5
#   ./queue_fl_sweep.sh privacy        # 4 runs: DP-SGD noise sweep
#   ./queue_fl_sweep.sh heterogeneity  # 4 runs: Dirichlet alpha sweep
#   ./queue_fl_sweep.sh all            # all 11 runs
#
# Must be run from ~/lustre/jobs/ with fl_lengau.pbs present.

set -euo pipefail

SWEEP="${1:-algo}"
PBS_SCRIPT="${PBS_SCRIPT:-$(dirname "$0")/fl_lengau.pbs}"

if [ ! -f "$PBS_SCRIPT" ]; then
    echo "ERROR: PBS script not found: $PBS_SCRIPT" >&2
    exit 1
fi

_qsub() {
    local name="$1"
    local vars="$2"
    echo ">>> qsub $name   vars=$vars"
    qsub -v "$vars,OUTPUT_NAME=$name" "$PBS_SCRIPT"
}

algo() {
    _qsub fl_fedavg_a05  "STRATEGY=fedavg,ALPHA=0.5"
    _qsub fl_fedprox_a05 "STRATEGY=fedprox,ALPHA=0.5"
    _qsub fl_fedbn_a05   "STRATEGY=fedbn,ALPHA=0.5"
}

privacy() {
    _qsub fl_fedavg_dp_nm0  "STRATEGY=fedavg,ALPHA=0.5,DP_NOISE=0.0"
    _qsub fl_fedavg_dp_nm05 "STRATEGY=fedavg,ALPHA=0.5,DP_NOISE=0.5"
    _qsub fl_fedavg_dp_nm10 "STRATEGY=fedavg,ALPHA=0.5,DP_NOISE=1.0"
    _qsub fl_fedavg_dp_nm20 "STRATEGY=fedavg,ALPHA=0.5,DP_NOISE=2.0"
}

heterogeneity() {
    _qsub fl_fedavg_a01  "STRATEGY=fedavg,ALPHA=0.1"
    _qsub fl_fedavg_a05b "STRATEGY=fedavg,ALPHA=0.5"
    _qsub fl_fedavg_a10  "STRATEGY=fedavg,ALPHA=1.0"
    _qsub fl_fedavg_a100 "STRATEGY=fedavg,ALPHA=10.0"
}

case "$SWEEP" in
    algo)          algo ;;
    privacy)       privacy ;;
    heterogeneity) heterogeneity ;;
    all)           algo; privacy; heterogeneity ;;
    *)
        echo "Unknown sweep: $SWEEP. Use algo|privacy|heterogeneity|all." >&2
        exit 1
        ;;
esac

echo ""
echo "Queue status:"
qstat -u jkruger2 2>&1 | head -25
