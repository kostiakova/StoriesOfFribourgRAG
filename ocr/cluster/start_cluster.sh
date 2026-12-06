#!/bin/bash
set -euo pipefail

# OCR Cluster Management Script
# Starts 3 isolated ollama serve instances on GPUs 0, 1, 2
# Ports: 11435 (GPU 0 - RTX 3070), 11436 (GPU 1 - Quadro P2000), 11437 (GPU 2 - Quadro P2000)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"
LOG_DIR="$PROJECT_ROOT/logs"

MODEL_DIR="/usr/share/ollama/.ollama/models"
MODEL_NAME="qwen2.5vl:3b"
PORTS=(11435 11436 11437)
GPU_IDS=(0 1 2)

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

# Kill existing workers on our ports only
stop_existing_workers() {
    log_info "Stopping existing workers on ports ${PORTS[*]}..."
    for port in "${PORTS[@]}"; do
        pids=$(lsof -ti tcp:"$port" 2>/dev/null || true)
        if [[ -n "$pids" ]]; then
            log_warn "Found processes on port $port: $pids"
            for pid in $pids; do
                # Check if it's an ollama process
                if ps -p "$pid" -o comm= 2>/dev/null | grep -q ollama; then
                    log_info "Killing ollama process $pid on port $port"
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
        fi
    done
    sleep 2
}

# Wait for a port to be ready
wait_for_port() {
    local port=$1
    local timeout=60
    local elapsed=0
    log_info "Waiting for port $port to be ready..."
    while [[ $elapsed -lt $timeout ]]; do
        if curl -sf "http://127.0.0.1:$port/api/tags" >/dev/null 2>&1; then
            log_info "Port $port is ready"
            return 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    log_error "Timeout waiting for port $port"
    return 1
}

# Verify model is available on a port
verify_model() {
    local port=$1
    local model=$2
    log_info "Verifying model $model on port $port..."
    if OLLAMA_HOST=127.0.0.1:$port ollama list | grep -q "^$model"; then
        log_info "Model $model found on port $port"
        return 0
    else
        log_error "Model $model NOT found on port $port"
        return 1
    fi
}

# Start a single worker
start_worker() {
    local gpu_id=$1
    local port=$2
    local log_file="$LOG_DIR/ollama_gpu${gpu_id}.log"

    log_info "Starting worker on GPU $gpu_id (port $port)..."

    # GPU 0 (RTX 3070) uses CUDA, GPU 1&2 (Quadro P2000) use Vulkan
    # Need GGML_VK_VISIBLE_DEVICES to pin Vulkan to correct device
    # Use smaller context to enable mmproj offload on RTX 3070
    if [[ $gpu_id -eq 0 ]]; then
        # RTX 3070 - CUDA, 8GB VRAM -> use 3072 ctx to enable mmproj offload
        CUDA_VISIBLE_DEVICES=0 \
        OLLAMA_HOST=127.0.0.1:$port \
        OLLAMA_MODELS=$MODEL_DIR \
        OLLAMA_KEEP_ALIVE=-1 \
        OLLAMA_NUM_CTX=3072 \
        OLLAMA_NUM_BATCH=256 \
        nohup ollama serve > "$log_file" 2>&1 &
    else
        # Quadro P2000 - Vulkan backend (driver too old for CUDA)
        # Pin Vulkan to correct device index (1=first Quadro, 2=second Quadro)
        # 5GB VRAM - use 2048 ctx to try to fit mmproj
        CUDA_VISIBLE_DEVICES=$gpu_id \
        GGML_VK_VISIBLE_DEVICES=$gpu_id \
        OLLAMA_HOST=127.0.0.1:$port \
        OLLAMA_MODELS=$MODEL_DIR \
        OLLAMA_KEEP_ALIVE=-1 \
        OLLAMA_NUM_CTX=2048 \
        OLLAMA_NUM_BATCH=256 \
        nohup ollama serve > "$log_file" 2>&1 &
    fi

    local pid=$!
    echo $pid > "$LOG_DIR/ollama_gpu${gpu_id}.pid"
    log_info "Started worker PID $pid on GPU $gpu_id (port $port), log: $log_file"
}

# Main
main() {
    log_info "=== Starting OCR Cluster ==="
    log_info "Model directory: $MODEL_DIR"
    log_info "Model: $MODEL_NAME"
    log_info "GPUs: ${GPU_IDS[*]} -> Ports: ${PORTS[*]}"

    # Check model directory
    if [[ ! -d "$MODEL_DIR" ]]; then
        log_error "Model directory $MODEL_DIR does not exist"
        exit 1
    fi

    if [[ ! -r "$MODEL_DIR" ]]; then
        log_error "Model directory $MODEL_DIR is not readable"
        exit 1
    fi

    # Stop existing workers
    stop_existing_workers

    # Start 3 workers
    for i in "${!GPU_IDS[@]}"; do
        start_worker "${GPU_IDS[i]}" "${PORTS[i]}"
    done

    # Wait for all ports to be ready
    log_info "Waiting for all workers to be ready..."
    for port in "${PORTS[@]}"; do
        if ! wait_for_port "$port"; then
            log_error "Failed to start worker on port $port"
            exit 1
        fi
    done

    # Verify model on all ports
    log_info "Verifying model on all workers..."
    for port in "${PORTS[@]}"; do
        if ! verify_model "$port" "$MODEL_NAME"; then
            log_error "Model verification failed on port $port"
            exit 1
        fi
    done

    log_info "=== All 3 workers started successfully ==="
    log_info "Workers:"
    for i in "${!GPU_IDS[@]}"; do
        log_info "  GPU ${GPU_IDS[i]} -> Port ${PORTS[i]} (PID: $(cat $LOG_DIR/ollama_gpu${GPU_IDS[i]}.pid 2>/dev/null || echo 'unknown'))"
    done
    log_info "Logs in: $LOG_DIR/"
    log_info "To stop: $SCRIPT_DIR/stop_cluster.sh"
}

main "$@"