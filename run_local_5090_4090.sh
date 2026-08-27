#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-run}"

CONDA_ENV="/data/xjz/miniconda3/envs/cu12.8"
PYTHON_BIN="${CONDA_ENV}/bin/python"
RAY_BIN="${CONDA_ENV}/bin/ray"
QWEN3_14B_MODEL="/data/xjz/model/qwen3-14b"
QWEN3_8B_MODEL="/data/xjz/model/qwen3-8b"

PROFILE_PATH="${SCRIPT_DIR}/src/post-training-recipe/local_5090_4090.py"
RFT_TRAIN_DATA="${SCRIPT_DIR}/src/post-training-recipe/demo-artifacts/data/retail_train.jsonl"
RFT_EVAL_DATA="${SCRIPT_DIR}/src/post-training-recipe/demo-artifacts/data/retail_val.jsonl"
SFT_TRAIN_DATA="${SCRIPT_DIR}/src/post-training-sft-recipe/demo-artifacts/data/retail_train_sft.jsonl"
SFT_EVAL_DATA="${SCRIPT_DIR}/src/post-training-sft-recipe/demo-artifacts/data/retail_val_sft.jsonl"

LOCAL_OUTPUT_DIR="${LOCAL_OUTPUT_DIR:-${SCRIPT_DIR}/local-output}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${SCRIPT_DIR}/.cache/huggingface}"
RAY_TEMP_ROOT="${RAY_TEMP_ROOT:-${LOCAL_OUTPUT_DIR}/ray-cluster}"

ACTOR_NODE_IP="127.0.0.2"
ROLLOUT_NODE_IP="127.0.0.3"
RAY_PORT="6379"
DASHBOARD_PORT="8265"
RAY_CLUSTER_ADDRESS="${ACTOR_NODE_IP}:${RAY_PORT}"
RAY_JOB_ADDRESS="http://${ACTOR_NODE_IP}:${DASHBOARD_PORT}"
ACTOR_NUM_CPUS=""
ROLLOUT_NUM_CPUS=""

export PATH="${CONDA_ENV}/bin:${PATH}"
LOCAL_NO_PROXY="localhost,127.0.0.1,127.0.0.2,127.0.0.3"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}${LOCAL_NO_PROXY}"
export no_proxy="${no_proxy:+${no_proxy},}${LOCAL_NO_PROXY}"

show_paths() {
  echo "Conda environment: ${CONDA_ENV}"
  echo "Qwen3-14B model:  ${QWEN3_14B_MODEL}"
  echo "Qwen3-8B model:   ${QWEN3_8B_MODEL}"
  echo "RFT train data:   ${RFT_TRAIN_DATA} (270 rows)"
  echo "RFT eval data:    ${RFT_EVAL_DATA} (62 rows)"
  echo "SFT train data:   ${SFT_TRAIN_DATA} (971 rows)"
  echo "SFT eval data:    ${SFT_EVAL_DATA} (241 rows)"
  echo "The four JSONL datasets are committed in this repository; no download is required."
}

gpu_name() {
  nvidia-smi -i "$1" --query-gpu=name --format=csv,noheader | head -n 1
}

require_gpu() {
  local gpu_id="$1"
  local expected="$2"
  local actual
  actual="$(gpu_name "${gpu_id}")"
  if [[ "${actual}" != *"${expected}"* ]]; then
    echo "GPU ${gpu_id}: expected ${expected}, found ${actual}" >&2
    exit 1
  fi
  echo "GPU ${gpu_id}: ${actual}"
}

warn_host_memory() {
  if [[ ! -r /proc/meminfo ]]; then
    return
  fi
  local memory_kib
  memory_kib="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
  if [[ -n "${memory_kib}" && "${memory_kib}" -lt 167772160 ]]; then
    echo "Warning: host RAM is below 160 GiB; Qwen3-8B Adam CPU offload may exhaust RAM." >&2
  fi
}

configure_cpu_resources() {
  local total_cpus
  total_cpus="$(nproc)"
  if [[ "${total_cpus}" -lt 8 ]]; then
    echo "At least 8 logical CPUs are required; found ${total_cpus}." >&2
    exit 1
  fi
  ACTOR_NUM_CPUS=$((total_cpus * 2 / 3))
  ROLLOUT_NUM_CPUS=$((total_cpus - ACTOR_NUM_CPUS))
  echo "Ray CPU resources: actor=${ACTOR_NUM_CPUS}, rollout=${ROLLOUT_NUM_CPUS} (host=${total_cpus})"
}

discover_python_root() {
  local module_name="$1"
  local marker="$2"
  "${PYTHON_BIN}" - "${module_name}" "${marker}" <<'PY'
import importlib.util
from pathlib import Path
import sys

module_name, marker = sys.argv[1:]
spec = importlib.util.find_spec(module_name)
if spec is None:
    raise SystemExit(1)
locations = list(spec.submodule_search_locations or [])
if spec.origin:
    locations.append(str(Path(spec.origin).parent))
for location in locations:
    current = Path(location).resolve()
    for candidate in (current, *current.parents):
        if (candidate / marker).is_file():
            print(candidate)
            raise SystemExit(0)
raise SystemExit(1)
PY
}

resolve_source_roots() {
  if [[ -z "${SLIME_ROOT:-}" ]]; then
    local candidate
    for candidate in /data/xjz/slime /root/slime /opt/slime; do
      if [[ -f "${candidate}/train_async.py" ]]; then
        SLIME_ROOT="${candidate}"
        break
      fi
    done
    if [[ -z "${SLIME_ROOT:-}" ]]; then
      SLIME_ROOT="$(discover_python_root slime train_async.py 2>/dev/null || true)"
    fi
  fi

  if [[ -z "${MEGATRON_ROOT:-}" ]]; then
    local candidate
    for candidate in /data/xjz/Megatron-LM /root/Megatron-LM /opt/Megatron-LM; do
      if [[ -f "${candidate}/megatron/__init__.py" ]]; then
        MEGATRON_ROOT="${candidate}"
        break
      fi
    done
    if [[ -z "${MEGATRON_ROOT:-}" ]]; then
      MEGATRON_ROOT="$(discover_python_root megatron megatron/__init__.py 2>/dev/null || true)"
    fi
  fi

  if [[ -z "${SLIME_ROOT:-}" || ! -f "${SLIME_ROOT}/train_async.py" ]]; then
    echo "Cannot locate SLIME source. Set SLIME_ROOT to the directory containing train_async.py." >&2
    exit 1
  fi
  if [[ -z "${MEGATRON_ROOT:-}" || ! -f "${MEGATRON_ROOT}/megatron/__init__.py" ]]; then
    echo "Cannot locate Megatron-LM source. Set MEGATRON_ROOT to its repository root." >&2
    exit 1
  fi
  export SLIME_ROOT MEGATRON_ROOT
  echo "SLIME source:      ${SLIME_ROOT}"
  echo "Megatron-LM:       ${MEGATRON_ROOT}"
}

check_python_environment() {
  "${PYTHON_BIN}" <<'PY'
import torch
import ray
import sglang
import transformer_engine.pytorch
from ray.dashboard.modules.job.sdk import JobSubmissionClient

if torch.version.cuda != "12.8":
    raise RuntimeError(f"Expected PyTorch CUDA 12.8, found {torch.version.cuda!r}")
print(f"Python environment OK: torch={torch.__version__}, CUDA={torch.version.cuda}, ray={ray.__version__}")
PY
}

validate_project_inputs() {
  "${PYTHON_BIN}" "${PROFILE_PATH}" \
    --validate-only \
    --validate-14b \
    --project-root "${SCRIPT_DIR}" \
    --output-root "${LOCAL_OUTPUT_DIR}" \
    --hf-home "${HF_CACHE_DIR}" \
    --slime-root "${SLIME_ROOT}" \
    --megatron-root "${MEGATRON_ROOT}" \
    --python-executable "${PYTHON_BIN}" \
    --qwen3-14b-model "${QWEN3_14B_MODEL}" \
    --qwen3-8b-model "${QWEN3_8B_MODEL}"
}

verify_direct_gpu_runtime() {
  CUDA_VISIBLE_DEVICES=0,1,4,5 "${PYTHON_BIN}" <<'PY'
import torch

assert torch.cuda.device_count() == 4, torch.cuda.device_count()
assert all(torch.cuda.get_device_capability(i) == (12, 0) for i in range(4))
assert "sm_120" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
(x @ x).float().mean().backward()
torch.cuda.synchronize()
print("Actor runtime OK: 4x sm_120 and BF16 backward")
PY

  CUDA_VISIBLE_DEVICES=2,3 "${PYTHON_BIN}" <<'PY'
import torch
import sglang

assert torch.cuda.device_count() == 2, torch.cuda.device_count()
assert all(torch.cuda.get_device_capability(i) == (8, 9) for i in range(2))
print("Rollout runtime OK: 2x sm_89 and SGLang import")
PY
}

ensure_no_existing_ray_cluster() {
  if pgrep -u "$(id -u)" -x raylet >/dev/null 2>&1; then
    echo "An existing Ray raylet owned by this user is running." >&2
    echo "Stop it explicitly with '$0 down' before starting this dedicated cluster." >&2
    exit 1
  fi
}

preflight() {
  command -v nvidia-smi >/dev/null
  [[ -x "${PYTHON_BIN}" ]] || { echo "Missing Conda Python: ${PYTHON_BIN}" >&2; exit 1; }
  [[ -x "${RAY_BIN}" ]] || { echo "Missing Ray CLI: ${RAY_BIN}" >&2; exit 1; }

  require_gpu 0 "5090"
  require_gpu 1 "5090"
  require_gpu 4 "5090"
  require_gpu 5 "5090"
  require_gpu 2 "4090"
  require_gpu 3 "4090"
  warn_host_memory
  configure_cpu_resources
  resolve_source_roots
  check_python_environment
  validate_project_inputs
  verify_direct_gpu_runtime
  mkdir -p "${LOCAL_OUTPUT_DIR}" "${HF_CACHE_DIR}" \
    "${RAY_TEMP_ROOT}/actor" "${RAY_TEMP_ROOT}/rollout"
}

start_cluster() {
  ensure_no_existing_ray_cluster

  echo "Starting actor Ray head on GPUs 0,1,4,5 (${ACTOR_NODE_IP})..."
  CUDA_VISIBLE_DEVICES=0,1,4,5 \
  RAY_TMPDIR="${RAY_TEMP_ROOT}/actor" \
  "${RAY_BIN}" start --head \
    --node-ip-address="${ACTOR_NODE_IP}" \
    --port="${RAY_PORT}" \
    --dashboard-host="${ACTOR_NODE_IP}" \
    --dashboard-port="${DASHBOARD_PORT}" \
    --min-worker-port=20000 \
    --max-worker-port=24999 \
    --num-cpus="${ACTOR_NUM_CPUS}" \
    --num-gpus=4 \
    --disable-usage-stats

  echo "Starting rollout Ray worker on GPUs 2,3 (${ROLLOUT_NODE_IP})..."
  if ! CUDA_VISIBLE_DEVICES=2,3 \
    RAY_TMPDIR="${RAY_TEMP_ROOT}/rollout" \
    "${RAY_BIN}" start --address="${RAY_CLUSTER_ADDRESS}" \
      --node-ip-address="${ROLLOUT_NODE_IP}" \
      --min-worker-port=25000 \
      --max-worker-port=29999 \
      --num-cpus="${ROLLOUT_NUM_CPUS}" \
      --num-gpus=2 \
      --disable-usage-stats; then
    echo "Rollout node failed to join; stopping the partial Ray cluster." >&2
    "${RAY_BIN}" stop --force || true
    exit 1
  fi
}

verify_cluster_topology() {
  RAY_ADDRESS="${RAY_CLUSTER_ADDRESS}" \
  ACTOR_NODE_IP="${ACTOR_NODE_IP}" \
  ROLLOUT_NODE_IP="${ROLLOUT_NODE_IP}" \
  "${PYTHON_BIN}" <<'PY'
import os
import time
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

actor_ip = os.environ["ACTOR_NODE_IP"]
rollout_ip = os.environ["ROLLOUT_NODE_IP"]
ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")

expected = {actor_ip: 4, rollout_ip: 2}
nodes_by_ip = {}
for _ in range(30):
    nodes_by_ip = {
        node["NodeManagerAddress"]: node
        for node in ray.nodes()
        if node["Alive"]
    }
    actual = {
        ip: int(nodes_by_ip.get(ip, {}).get("Resources", {}).get("GPU", 0))
        for ip in expected
    }
    if actual == expected:
        break
    time.sleep(2)
else:
    raise RuntimeError(
        f"Expected Ray GPU topology {expected}, found {actual}; alive nodes={list(nodes_by_ip)}"
    )

@ray.remote
def probe(expected_count, expected_capability, dependency):
    import torch
    count = torch.cuda.device_count()
    capabilities = [torch.cuda.get_device_capability(i) for i in range(count)]
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    if count != expected_count or any(cap != tuple(expected_capability) for cap in capabilities):
        raise RuntimeError(
            f"GPU visibility mismatch: count={count}, capabilities={capabilities}, names={names}"
        )
    if dependency == "transformer_engine":
        import transformer_engine.pytorch
    elif dependency == "sglang":
        import sglang
    return names

actor_names = ray.get(
    probe.options(
        num_gpus=4,
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=nodes_by_ip[actor_ip]["NodeID"], soft=False
        ),
    ).remote(4, (12, 0), "transformer_engine")
)
rollout_names = ray.get(
    probe.options(
        num_gpus=2,
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=nodes_by_ip[rollout_ip]["NodeID"], soft=False
        ),
    ).remote(2, (8, 9), "sglang")
)
print(f"Ray topology OK: actor={actor_names}; rollout={rollout_names}")
ray.shutdown()
PY
}

profile_args() {
  printf '%s\0' \
    --project-root "${SCRIPT_DIR}" \
    --output-root "${LOCAL_OUTPUT_DIR}" \
    --hf-home "${HF_CACHE_DIR}" \
    --slime-root "${SLIME_ROOT}" \
    --megatron-root "${MEGATRON_ROOT}" \
    --python-executable "${PYTHON_BIN}" \
    --qwen3-14b-model "${QWEN3_14B_MODEL}" \
    --qwen3-8b-model "${QWEN3_8B_MODEL}"
}

run_profile() {
  local mode="$1"
  local -a args=()
  while IFS= read -r -d '' value; do
    args+=("${value}")
  done < <(profile_args)
  if [[ "${mode}" == "execute" ]]; then
    args+=(--execute)
  fi

  CUDA_VISIBLE_DEVICES=0,1,4,5 \
  SLIME_RAY_JOB_ADDRESS="${RAY_JOB_ADDRESS}" \
  RAY_ADDRESS="${RAY_CLUSTER_ADDRESS}" \
  NCCL_IB_DISABLE=1 \
  NCCL_NVLS_ENABLE=0 \
  NCCL_SOCKET_IFNAME=lo \
  GLOO_SOCKET_IFNAME=lo \
  NVTE_FLASH_ATTN=0 \
  NVTE_FUSED_ATTN=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH="${SCRIPT_DIR}/src/post-training-recipe/demo-artifacts/code:${MEGATRON_ROOT}:${PYTHONPATH:-}" \
    "${PYTHON_BIN}" "${PROFILE_PATH}" "${args[@]}"
}

case "${ACTION}" in
  paths)
    show_paths
    ;;
  check)
    show_paths
    preflight
    echo "Preflight passed. No Ray process was started."
    ;;
  dry-run)
    show_paths
    preflight
    run_profile dry-run
    ;;
  run)
    show_paths
    preflight
    start_cluster
    if ! verify_cluster_topology; then
      echo "Ray topology validation failed; stopping the invalid cluster." >&2
      "${RAY_BIN}" stop --force || true
      exit 1
    fi
    "${RAY_BIN}" status --address="${RAY_CLUSTER_ADDRESS}"
    run_profile execute
    ;;
  status)
    "${RAY_BIN}" status --address="${RAY_CLUSTER_ADDRESS}"
    ;;
  down)
    echo "Stopping all Ray processes owned by the current user on this host."
    "${RAY_BIN}" stop --force
    ;;
  *)
    echo "Usage: $0 {paths|check|dry-run|run|status|down}" >&2
    exit 2
    ;;
esac
