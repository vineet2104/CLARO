#!/bin/bash
# Quick status check for running CLARO experiments
# Usage: bash scripts/check_status.sh [rollout_dir]

ROLLOUT_DIR="${1:-$(ls -td /data/vineet/CLARO-Robot/rollouts/claro_* 2>/dev/null | head -1)}"

if [ -z "$ROLLOUT_DIR" ]; then
    echo "No rollout directory found."
    exit 1
fi

echo "=== CLARO Experiment Status ==="
echo "Rollout: $(basename $ROLLOUT_DIR)"
echo "Time: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo ""

# Check running processes
N_PROCS=$(ps aux | grep "demo.py\|demo_parallel" | grep -v grep | wc -l)
echo "Active processes: $N_PROCS"
echo ""

# Check global summary
if [ -f "$ROLLOUT_DIR/summary.json" ]; then
    echo "=== FINAL RESULTS ==="
    cat "$ROLLOUT_DIR/summary.json"
    echo ""
else
    echo "=== Per-Worker Status ==="
    for w in "$ROLLOUT_DIR"/worker_*/worker.log; do
        WID=$(basename $(dirname "$w"))
        LAST_EP=$(grep -c "ep=" "$w" 2>/dev/null || echo 0)
        SUCCESSES=$(grep -c "success=True" "$w" 2>/dev/null || echo 0)
        LAST_LINE=$(grep -E "ep=|Step [0-9]" "$w" 2>/dev/null | tail -1)
        
        if grep -q "CLARO SUMMARY" "$w" 2>/dev/null; then
            STATUS="DONE"
        else
            STATUS="RUNNING"
        fi
        echo "  $WID: $STATUS | eps_done=$LAST_EP | successes=$SUCCESSES"
        echo "    last: $LAST_LINE"
    done
fi

echo ""
echo "=== Episode Results So Far ==="
for w in "$ROLLOUT_DIR"/worker_*/worker.log; do
    grep "ep=" "$w" 2>/dev/null
done | sort

echo ""
echo "=== Blend Files ==="
find "$ROLLOUT_DIR" -name "*.blend" 2>/dev/null | wc -l
echo "blend files found"
