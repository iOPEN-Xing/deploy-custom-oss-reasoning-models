from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "post-training-recipe" / "helpers.py"


def _load_helpers():
    spec = importlib.util.spec_from_file_location("retail_helpers_contract", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class GPULayoutContractTests(unittest.TestCase):
    def setUp(self):
        self.helpers = _load_helpers()

    def _configure(self, **overrides):
        values = {
            "n_nodes": 4,
            "num_gpus": 8,
            "rollout_num_gpus": 16,
            "rollout_num_gpus_per_engine": 8,
            "sglang_mem_fraction": 0.85,
            "tensor_parallel": 8,
            "max_tokens_per_gpu": 1024,
        }
        values.update(overrides)
        return self.helpers.configure_gpu_layout(**values)

    def test_valid_layout_is_two_actor_and_two_rollout_nodes(self):
        layout = self._configure()
        self.assertEqual((layout.actor_nodes, layout.rollout_nodes), (2, 2))
        self.assertEqual(layout.sglang_engine_count, 2)

    def test_rollout_pool_must_use_whole_nodes(self):
        with self.assertRaisesRegex(ValueError, "whole nodes"):
            self._configure(rollout_num_gpus=12)

    def test_tensor_parallel_group_must_fit_on_one_node(self):
        with self.assertRaisesRegex(ValueError, "one node"):
            self._configure(tensor_parallel=16)

    def test_non_positive_values_fail_before_division(self):
        for field in (
            "n_nodes",
            "num_gpus",
            "rollout_num_gpus",
            "rollout_num_gpus_per_engine",
            "tensor_parallel",
            "max_tokens_per_gpu",
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    self._configure(**{field: 0})

    def test_memory_fraction_is_bounded(self):
        for value in (0, 1.1):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "sglang_mem_fraction"):
                    self._configure(sglang_mem_fraction=value)


if __name__ == "__main__":
    unittest.main()
