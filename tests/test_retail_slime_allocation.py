from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT
    / "src"
    / "post-training-recipe"
    / "demo-artifacts"
    / "code"
    / "retail_slime_train.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("retail_slime_allocation", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _args(**overrides):
    values = {
        "num_gpus": 4,
        "num_nodes": 2,
        "actor_num_nodes": 1,
        "actor_gpus_per_node": 4,
        "rollout_num_gpus": 2,
        "rollout_num_gpus_per_engine": 1,
        "tensor_parallel": 4,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


class RetailSlimeAllocationTests(unittest.TestCase):
    def test_explicit_heterogeneous_layout_is_not_rederived_as_homogeneous(self):
        module = _load_module()
        args = _args()

        module.resolve_gpu_allocation(args)

        self.assertEqual((args.actor_num_nodes, args.actor_gpus_per_node), (1, 4))
        self.assertEqual(args.rollout_num_gpus, 2)

    def test_partial_actor_override_is_rejected(self):
        module = _load_module()

        with self.assertRaisesRegex(ValueError, "together"):
            module.resolve_gpu_allocation(_args(actor_gpus_per_node=None))

    def test_rollout_engine_must_divide_rollout_pool(self):
        module = _load_module()

        with self.assertRaisesRegex(ValueError, "rollout_num_gpus_per_engine"):
            module.resolve_gpu_allocation(_args(rollout_num_gpus_per_engine=3))

    def test_local_profile_reaches_slime_with_offload_and_qwen8_shape(self):
        module = _load_module()
        profile_path = ROOT / "src" / "post-training-recipe" / "local_5090_4090.py"
        profile_spec = importlib.util.spec_from_file_location(
            "allocation_local_profile", profile_path
        )
        profile = importlib.util.module_from_spec(profile_spec)
        assert profile_spec and profile_spec.loader
        sys.modules[profile_spec.name] = profile
        profile_spec.loader.exec_module(profile)
        wrapper_argv = profile.build_training_command(slime_root="/srv/slime")[2:]

        with patch.object(sys, "argv", [str(MODULE_PATH), *wrapper_argv]):
            args = module.parse_args()
        module.resolve_gpu_allocation(args)
        args.hf_checkpoint = "/workspace/hf-cache/qwen3-8b"
        args.ref_checkpoint = "/workspace/hf-cache/qwen3-8b"
        command = module.build_slime_command(args)

        self.assertEqual(command[:2], ["python3", "/srv/slime/train_async.py"])
        self.assertIn("--optimizer-cpu-offload", command)
        self.assertIn("--use-distributed-optimizer", command)
        self.assertEqual(command[command.index("--attention-backend") + 1], "unfused")
        self.assertIn("--num-layers", command)
        self.assertEqual(command[command.index("--num-layers") + 1], "36")


if __name__ == "__main__":
    unittest.main()
