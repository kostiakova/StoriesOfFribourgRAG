#!/bin/bash
set -euo pipefail

# OCR Cluster Stop Script
# Stops the 3 isolated ollama serve instances on ports 11435, 11436, 11437

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"
LOG_DIR="$PROJECT_ROOT/logs"

PORTS=(11435 11436 11437)
GPU_IDS=(0 1 2)

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

main() {
    log_info "=== Stopping OCR Cluster ==="

    for port in "${PORTS[@]}"; do
        pids=$(lsof -ti tcp:"$port" 2>/dev/null || true)
        if [[ -n "$pids" ]]; then
            log_info "Found processes on port $port: $pids"
            for pid in $pids; do
                if ps -p "$pid" -o comm= 2>/dev/null | grep -q ollama; then
                    log_info "Stopping ollama process $pid on port $port"
                    kill -TERM "$pid" 2>/dev/null || true
                    sleep 1
                    if kill -0 "$pid" 2>/dev/null; then
                        log_warn "Process $pid still alive, sending SIGKILL"
                        kill -KILL "$pid" 2>/dev/null || true
                    fi
                else
                    log_warn "Process $pid on port $port is not ollama, skipping"
                fi
            done
        else
            log_info "No process found on port $port"
        fi
    done

    # Clean up PID files
    for gpu_id in "${GPU_IDS[@]}"; do
        rm -f "$LOG_DIR/ollama_gpu${gpu_id}.pid"
    done

    log_info "=== Cluster stopped ==="
}

main "$@"