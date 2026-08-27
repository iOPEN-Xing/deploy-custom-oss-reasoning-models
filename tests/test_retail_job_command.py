from __future__ import annotations

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HELPERS_PATH = ROOT / "src" / "post-training-recipe" / "helpers.py"

spec = importlib.util.spec_from_file_location("retail_job_helpers", HELPERS_PATH)
assert spec and spec.loader
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


class RetailJobCommandTests(unittest.TestCase):
    def test_command_preserves_validated_rollout_engine_size(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            gpu = helpers.configure_gpu_layout(
                n_nodes=4,
                num_gpus=8,
                rollout_num_gpus=16,
                rollout_num_gpus_per_engine=4,
                sglang_mem_fraction=0.85,
                tensor_parallel=4,
                max_tokens_per_gpu=1024,
            )

        body = helpers.build_retail_request_body(
            gpu=gpu,
            train_dataset_id="azureai://example/train",
            code_dataset_id="azureai://example/code",
            model_dataset_id="azureai://example/model",
            job_name_prefix="test-retail",
            compute_cluster="Atlas100",
            environment_id="example/image:fixed",
            global_batch_size=32,
            learning_rate="6e-7",
            num_rollouts=200,
            rollout_batch_size=4,
            n_samples_per_prompt=8,
            rollout_max_response_len=1536,
            rollout_temperature="0.7",
            hf_model_id="Qwen/Qwen3-8B",
            hf_home="./hf_cache",
            project_endpoint="https://example.services.ai.azure.com/api/projects/example",
        )

        command = body["properties"]["command"]
        self.assertIn("--rollout_num_gpus_per_engine 4", command)


if __name__ == "__main__":
    unittest.main()
