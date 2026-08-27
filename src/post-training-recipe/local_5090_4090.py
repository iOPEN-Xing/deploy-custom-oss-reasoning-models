"""Native local Qwen3-8B profile for 4x RTX 5090 training + 2x RTX 4090 rollout."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess
from typing import Literal


CONDA_ENV_PATH = "/data/xjz/miniconda3/envs/cu12.8"
CONDA_PYTHON_PATH = f"{CONDA_ENV_PATH}/bin/python"
QWEN3_14B_MODEL_PATH = "/data/xjz/model/qwen3-14b"
QWEN3_8B_MODEL_PATH = "/data/xjz/model/qwen3-8b"
DEFAULT_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


@dataclass(frozen=True)
class LocalGPUProfile:
    actor_gpu_ids: tuple[int, ...]
    rollout_gpu_ids: tuple[int, ...]
    actor_gpu_model: str
    rollout_gpu_model: str

    def validate(self) -> None:
        actor = set(self.actor_gpu_ids)
        rollout = set(self.rollout_gpu_ids)
        if len(actor) != 4 or len(rollout) != 2:
            raise ValueError("This profile requires exactly four actor and two rollout GPUs.")
        if actor & rollout:
            raise ValueError("Actor and rollout GPU IDs must be disjoint.")
        if min(actor | rollout) < 0:
            raise ValueError("GPU IDs must be non-negative.")


LOCAL_PROFILE = LocalGPUProfile(
    actor_gpu_ids=(0, 1, 4, 5),
    rollout_gpu_ids=(2, 3),
    actor_gpu_model="RTX 5090",
    rollout_gpu_model="RTX 4090",
)
LOCAL_PROFILE.validate()


def option_value(command: list[str], option: str) -> str:
    """Return the value following a unique CLI option (also useful in tests)."""
    indices = [i for i, value in enumerate(command) if value == option]
    if len(indices) != 1 or indices[0] + 1 >= len(command):
        raise ValueError(f"Expected one value for {option}, found {len(indices)}.")
    return command[indices[0] + 1]


def validate_jsonl(path: str | Path, schema: Literal["rft", "sft"]) -> int:
    """Validate a bundled dataset's JSONL syntax and minimum training schema."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")

    count = 0
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{dataset_path}:{line_number}: empty JSONL row")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{dataset_path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(f"{dataset_path}:{line_number}: row must be an object")
            if schema == "rft":
                if not isinstance(row.get("input"), list) or not isinstance(
                    row.get("metadata"), dict
                ):
                    raise ValueError(
                        f"{dataset_path}:{line_number}: RFT row requires "
                        "list 'input' and object 'metadata'"
                    )
            elif schema == "sft":
                if not isinstance(row.get("input"), dict) or not isinstance(
                    row.get("target"), dict
                ):
                    raise ValueError(
                        f"{dataset_path}:{line_number}: SFT row requires "
                        "object 'input' and object 'target'"
                    )
            else:
                raise ValueError(f"Unsupported dataset schema: {schema}")
            count += 1

    if count == 0:
        raise ValueError(f"Dataset is empty: {dataset_path}")
    return count


def validate_model_dir(
    path: str | Path,
    *,
    expected_hidden_size: int,
    expected_num_layers: int,
) -> None:
    """Fail early when a local checkpoint is missing or is the wrong Qwen3 size."""
    model_path = Path(path)
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    expected = {
        "model_type": "qwen3",
        "hidden_size": expected_hidden_size,
        "num_hidden_layers": expected_num_layers,
    }
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        details = ", ".join(
            f"{key}={actual!r} (expected {wanted!r})"
            for key, (actual, wanted) in mismatches.items()
        )
        raise ValueError(f"Unexpected model at {model_path}: {details}")

    tokenizer_files = (
        model_path / "tokenizer.json",
        model_path / "tokenizer.model",
        model_path / "vocab.json",
    )
    if not any(path.is_file() for path in tokenizer_files):
        raise FileNotFoundError(f"No tokenizer assets found under: {model_path}")

    index_paths = (
        model_path / "model.safetensors.index.json",
        model_path / "pytorch_model.bin.index.json",
    )
    existing_indexes = [path for path in index_paths if path.is_file()]
    if existing_indexes:
        with existing_indexes[0].open("r", encoding="utf-8") as handle:
            weight_index = json.load(handle)
        weight_map = weight_index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid model weight index: {existing_indexes[0]}")
        shard_names = sorted(set(weight_map.values()))
        missing_shards = [name for name in shard_names if not (model_path / name).is_file()]
        if missing_shards:
            raise FileNotFoundError(
                f"Missing model weight shards under {model_path}: "
                + ", ".join(missing_shards)
            )
        empty_shards = [name for name in shard_names if (model_path / name).stat().st_size == 0]
        if empty_shards:
            raise ValueError(
                f"Empty model weight shards under {model_path}: "
                + ", ".join(empty_shards)
            )
    else:
        weight_files = [
            *model_path.glob("model*.safetensors"),
            *model_path.glob("pytorch_model*.bin"),
        ]
        if not weight_files:
            raise FileNotFoundError(f"No model weights found under: {model_path}")
        empty_weights = [path.name for path in weight_files if path.stat().st_size == 0]
        if empty_weights:
            raise ValueError(
                f"Empty model weight files under {model_path}: "
                + ", ".join(sorted(empty_weights))
            )


def validate_runtime_paths(
    *,
    project_root: str,
    slime_root: str,
    megatron_root: str,
    python_executable: str,
    qwen3_8b_model: str,
    qwen3_14b_model: str | None = None,
) -> dict[str, int]:
    """Validate all paths needed before starting or submitting a Ray job."""
    project = Path(project_root)
    recipe = project / "src" / "post-training-recipe"
    train_data = recipe / "demo-artifacts" / "data" / "retail_train.jsonl"
    eval_data = recipe / "demo-artifacts" / "data" / "retail_val.jsonl"

    required_files = (
        Path(python_executable),
        Path(slime_root) / "train_async.py",
        Path(megatron_root) / "megatron" / "__init__.py",
    )
    for required in required_files:
        if not required.is_file():
            raise FileNotFoundError(f"Required runtime file does not exist: {required}")

    validate_model_dir(
        qwen3_8b_model,
        expected_hidden_size=4096,
        expected_num_layers=36,
    )
    if qwen3_14b_model:
        validate_model_dir(
            qwen3_14b_model,
            expected_hidden_size=5120,
            expected_num_layers=40,
        )

    return {
        "rft_train": validate_jsonl(train_data, schema="rft"),
        "rft_eval": validate_jsonl(eval_data, schema="rft"),
    }


def build_training_command(
    project_root: str = DEFAULT_PROJECT_ROOT,
    output_root: str | None = None,
    hf_home: str | None = None,
    slime_root: str = "/data/xjz/slime",
    megatron_root: str = "/data/xjz/Megatron-LM",
    python_executable: str = CONDA_PYTHON_PATH,
    model_path: str = QWEN3_8B_MODEL_PATH,
) -> list[str]:
    """Build a memory-conservative full-parameter Qwen3-8B GRPO command."""
    project = Path(project_root)
    output = Path(output_root) if output_root else project / "local-output"
    hf_cache = Path(hf_home) if hf_home else project / ".cache" / "huggingface"
    slime = Path(slime_root)
    recipe = project / "src" / "post-training-recipe"
    code = recipe / "demo-artifacts" / "code"
    data = recipe / "demo-artifacts" / "data"

    return [
        python_executable,
        str(code / "retail_slime_train.py"),
        "--train_data", str(data / "retail_train.jsonl"),
        "--eval_data", str(data / "retail_val.jsonl"),
        "--output_dir", str(output / "checkpoints"),
        "--rollout_log_dir", str(output / "rollouts"),
        "--model_output", str(output / "model"),
        "--ray_temp", str(output / "ray"),
        "--hf_home_dir", str(hf_cache),
        # Both actor and frozen reference load the server-local 8B checkpoint.
        # Supplying checkpoint paths prevents huggingface_hub downloads.
        "--hf_checkpoint", model_path,
        "--ref_checkpoint", model_path,
        "--hf_model_id", "Qwen/Qwen3-8B",
        "--ref_model_id", "Qwen/Qwen3-8B",
        # Node IP ordering is deliberate: actor node 127.0.0.2 precedes rollout
        # node 127.0.0.3, keeping the 5090 and 4090 pools disjoint in SLIME.
        "--num_nodes", "2",
        "--num_gpus", "4",
        "--actor_num_nodes", "1",
        "--actor_gpus_per_node", "4",
        "--rollout_num_gpus", "2",
        "--rollout_num_gpus_per_engine", "1",
        "--tensor_parallel", "4",
        "--pipeline_parallel", "1",
        "--sglang_mem_fraction", "0.75",
        # Conservative first-run limits for 32 GiB consumer cards.
        "--max_tokens_per_gpu", "512",
        "--recompute_num_layers", "1",
        "--attention_backend", "unfused",
        "--global_batch_size", "8",
        "--rollout_batch_size", "2",
        "--n_samples_per_prompt", "4",
        "--rollout_max_response_len", "1024",
        "--eval_max_response_len", "1024",
        "--num_rollout", "200",
        "--update_weights_interval", "4",
        "--lr", "5e-7",
        "--kl_loss_coef", "0.03",
        "--entropy_coef", "0.0",
        "--eps_clip_high", "0.4",
        "--seq_length", "8192",
        "--model_script", str(slime / "scripts" / "models" / "qwen3-8B.sh"),
        "--slime_root", str(slime),
        "--megatron_root", megatron_root,
        # Complete fallback shape if this SLIME checkout lacks qwen3-8B.sh.
        "--hidden_size", "4096",
        "--num_attention_heads", "32",
        "--num_layers", "36",
        "--ffn_hidden_size", "12288",
        "--num_query_groups", "8",
        "--kv_channels", "128",
        "--vocab_size", "151936",
        "--qk_layernorm",
        # TP=4 gives DP=1. Adam states therefore need CPU offload to preserve
        # enough 5090 VRAM for activations.
        "--use_distributed_optimizer",
        "--optimizer_cpu_offload",
        "--overlap_cpu_optimizer",
        "--use_precision_aware_optimizer",
        "--skip_runtime_install",
        "--skip_dashboard",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Validate paths and execute; without this flag only print a dry run.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate local paths and datasets without printing/submitting training.",
    )
    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--hf-home", default=None)
    parser.add_argument("--slime-root", default="/data/xjz/slime")
    parser.add_argument("--megatron-root", default="/data/xjz/Megatron-LM")
    parser.add_argument("--python-executable", default=CONDA_PYTHON_PATH)
    parser.add_argument("--qwen3-8b-model", default=QWEN3_8B_MODEL_PATH)
    parser.add_argument("--qwen3-14b-model", default=QWEN3_14B_MODEL_PATH)
    parser.add_argument(
        "--validate-14b",
        action="store_true",
        help="Also validate the separate Qwen3-14B checkpoint used by the 14B pipeline.",
    )
    args = parser.parse_args()

    if args.execute or args.validate_only:
        counts = validate_runtime_paths(
            project_root=args.project_root,
            slime_root=args.slime_root,
            megatron_root=args.megatron_root,
            python_executable=args.python_executable,
            qwen3_8b_model=args.qwen3_8b_model,
            qwen3_14b_model=args.qwen3_14b_model if args.validate_14b else None,
        )
        print(
            f"Validated local runtime and RFT data: "
            f"train={counts['rft_train']}, eval={counts['rft_eval']}",
            flush=True,
        )
        if args.validate_only:
            return 0

    command = build_training_command(
        project_root=args.project_root,
        output_root=args.output_root,
        hf_home=args.hf_home,
        slime_root=args.slime_root,
        megatron_root=args.megatron_root,
        python_executable=args.python_executable,
        model_path=args.qwen3_8b_model,
    )
    print(shlex.join(command), flush=True)
    if args.execute:
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
