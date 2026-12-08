# source me. Environment and server helpers for the GPU jobs (HW3).
module load python/3.13.5
source /scratch/$USER/hw3/vllm/bin/activate
export HF_HOME=/scratch/$USER/hw3/hf HF_HUB_OFFLINE=1 HE_DIR=/scratch/$USER/hw3/human-eval
cd ~/hw3
# several of my jobs can share one node: a job-specific port (the first batch shared 8000 and the runs got mixed up)
export PORT=$((8000 + SLURM_JOB_ID % 1000))
mkdir -p results logs
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

start_server() {  # $1 = log file, the rest = extra vllm arguments
  local log=$1; shift
  nohup vllm serve Qwen/Qwen1.5-MoE-A2.7B-Chat --dtype float16 --gpu-memory-utilization 0.92 \
      --max-model-len 4096 --max-num-seqs 16 --port $PORT "$@" > "$log" 2>&1 &
  SERVER_PID=$!
}

wait_ready() {  # at most 12 minutes (an idle GPU for ~15 min gets the job cancelled)
  for i in $(seq 1 144); do
    curl --noproxy '*' -sf http://localhost:$PORT/v1/models > /dev/null && return 0
    kill -0 $SERVER_PID 2>/dev/null || return 2
    sleep 5
  done
  return 1
}

serve_with_retry() {  # $1 = log file, the rest = extra vllm args. Two attempts; the page cache stays warm.
  for a in 1 2; do
    start_server "$@"
    if wait_ready; then echo "server ready (attempt $a) at $(date)"; return 0; fi
    echo "attempt $a failed at $(date)"; kill $SERVER_PID 2>/dev/null; sleep 15
  done
  return 1
}

stop_server() { kill $SERVER_PID 2>/dev/null; sleep 5; }

grab_kv_lines() {  # $1 = serve log, $2 = output file
  grep -E "Available KV cache memory|GPU KV cache size|Maximum concurrency|Model loading took|Memory profiling|init engine" "$1" > "$2"
}
