from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "src" / "post-training-recipe" / "local_5090_4090.py"
COMPOSE_PATH = ROOT / "docker-compose.local-5090-4090.yml"
LAUNCHER_PATH = ROOT / "run_local_5090_4090.sh"


def _load_profile_module():
    spec = importlib.util.spec_from_file_location("local_5090_4090", PROFILE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class LocalHeterogeneousProfileTests(unittest.TestCase):
    def test_physical_gpu_roles_are_exact_and_disjoint(self):
        module = _load_profile_module()
        profile = module.LOCAL_PROFILE

        self.assertEqual(profile.actor_gpu_ids, (0, 1, 4, 5))
        self.assertEqual(profile.rollout_gpu_ids, (2, 3))
        self.assertTrue(set(profile.actor_gpu_ids).isdisjoint(profile.rollout_gpu_ids))
        self.assertEqual(profile.actor_gpu_model, "RTX 5090")
        self.assertEqual(profile.rollout_gpu_model, "RTX 4090")

    def test_local_command_uses_qwen3_8b_and_explicit_actor_rollout_pools(self):
        module = _load_profile_module()
        command = module.build_training_command(
            project_root=str(ROOT),
            slime_root="/srv/slime",
            megatron_root="/srv/Megatron-LM",
        )

        self.assertEqual(
            command[0], "/data/xjz/miniconda3/envs/cu12.8/bin/python"
        )
        self.assertEqual(
            module.option_value(command, "--hf_checkpoint"),
            "/data/xjz/model/qwen3-8b",
        )
        self.assertEqual(
            module.option_value(command, "--ref_checkpoint"),
            "/data/xjz/model/qwen3-8b",
        )
        self.assertEqual(
            module.option_value(command, "--model_script"),
            "/srv/slime/scripts/models/qwen3-8B.sh",
        )
        self.assertEqual(
            module.option_value(command, "--megatron_root"), "/srv/Megatron-LM"
        )
        self.assertEqual(
            module.option_value(command, "--train_data"),
            str(ROOT / "src/post-training-recipe/demo-artifacts/data/retail_train.jsonl"),
        )
        self.assertNotIn("/workspace", " ".join(command))
        self.assertEqual(module.option_value(command, "--actor_num_nodes"), "1")
        self.assertEqual(module.option_value(command, "--actor_gpus_per_node"), "4")
        self.assertEqual(module.option_value(command, "--rollout_num_gpus"), "2")
        self.assertEqual(
            module.option_value(command, "--rollout_num_gpus_per_engine"), "1"
        )
        self.assertEqual(module.option_value(command, "--tensor_parallel"), "4")
        self.assertEqual(module.option_value(command, "--max_tokens_per_gpu"), "512")
        self.assertEqual(module.option_value(command, "--attention_backend"), "unfused")
        self.assertIn("--optimizer_cpu_offload", command)
        self.assertIn("--use_distributed_optimizer", command)

    def test_server_paths_include_both_local_models_and_conda_environment(self):
        module = _load_profile_module()

        self.assertEqual(
            module.CONDA_ENV_PATH, "/data/xjz/miniconda3/envs/cu12.8"
        )
        self.assertEqual(module.QWEN3_14B_MODEL_PATH, "/data/xjz/model/qwen3-14b")
        self.assertEqual(module.QWEN3_8B_MODEL_PATH, "/data/xjz/model/qwen3-8b")

    def test_bundled_rft_dataset_is_valid_and_nonempty(self):
        module = _load_profile_module()
        data_dir = ROOT / "src/post-training-recipe/demo-artifacts/data"

        self.assertEqual(
            module.validate_jsonl(data_dir / "retail_train.jsonl", schema="rft"),
            270,
        )
        self.assertEqual(
            module.validate_jsonl(data_dir / "retail_val.jsonl", schema="rft"),
            62,
        )

    def test_model_validator_rejects_incomplete_weight_shards(self):
        module = _load_profile_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3",
                        "hidden_size": 4096,
                        "num_hidden_layers": 36,
                    }
                )
            )
            (model_dir / "tokenizer.json").write_text("{}")
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                            "lm_head.weight": "model-00002-of-00002.safetensors",
                        }
                    }
                )
            )
            (model_dir / "model-00001-of-00002.safetensors").touch()

            with self.assertRaisesRegex(FileNotFoundError, "00002-of-00002"):
                module.validate_model_dir(
                    model_dir,
                    expected_hidden_size=4096,
                    expected_num_layers=36,
                )

    def test_native_launcher_uses_conda_and_separate_ray_gpu_visibility(self):
        text = LAUNCHER_PATH.read_text()

        self.assertIn("/data/xjz/miniconda3/envs/cu12.8", text)
        self.assertIn("/data/xjz/model/qwen3-14b", text)
        self.assertIn("/data/xjz/model/qwen3-8b", text)
        self.assertIn("CUDA_VISIBLE_DEVICES=0,1,4,5", text)
        self.assertIn("CUDA_VISIBLE_DEVICES=2,3", text)
        self.assertIn('"${RAY_BIN}" start --head', text)
        self.assertIn('"${RAY_BIN}" start --address=', text)
        self.assertIn("--min-worker-port=20000", text)
        self.assertIn("--max-worker-port=24999", text)
        self.assertIn("--min-worker-port=25000", text)
        self.assertIn("--max-worker-port=29999", text)
        self.assertNotIn("docker compose", text)

    def test_compose_hard_partitions_devices_and_orders_actor_before_rollout(self):
        text = COMPOSE_PATH.read_text()

        self.assertIn('device_ids: ["0", "1", "4", "5"]', text)
        self.assertIn('device_ids: ["2", "3"]', text)
        self.assertIn("ipv4_address: 172.30.0.2", text)
        self.assertIn("ipv4_address: 172.30.0.3", text)
        self.assertIn("--num-gpus=4", text)
        self.assertIn("--num-gpus=2", text)
        self.assertIn("SLIME_RAY_JOB_ADDRESS: http://127.0.0.1:8265", text)
        self.assertIn('NVTE_FLASH_ATTN: "0"', text)
        self.assertIn('NVTE_FUSED_ATTN: "0"', text)


if __name__ == "__main__":
    unittest.main()
