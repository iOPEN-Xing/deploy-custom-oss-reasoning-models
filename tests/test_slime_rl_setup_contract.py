from __future__ import annotations

import importlib.util
import inspect
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "slime_rl_setup.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("slime_rl_setup_contract", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class _Credential:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def get_token(self, _scope):
        return types.SimpleNamespace(token="test-token")


class _Response:
    def __init__(self, status: str):
        self.status = status

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "properties": {
                "status": self.status,
                "outputs": {
                    "checkpoints": {
                        "assetName": "retail-sft-checkpoints",
                        "assetVersion": "20260826010101",
                    }
                },
            }
        }


class SlimeSetupContractTests(unittest.TestCase):
    def test_rft_submission_defaults_to_cold_start(self):
        module = _load_module()
        self.assertFalse(inspect.signature(module.submit_job).parameters["warm_start"].default)

    def test_sft_command_passes_explicit_eval_file(self):
        module = _load_module()
        command = module._sft_command(
            train_filename="train.jsonl",
            eval_filename="val.jsonl",
            base_model="Qwen/Qwen3-8B",
            epochs=1,
            batch_size=1,
            grad_accum=16,
            lr="2e-5",
            max_seq_len=4096,
            lora_r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            target_modules="qwen",
            val_frac=0,
            logging_steps=2,
            save_strategy="epoch",
            extra_pip="",
        )
        self.assertIn('--eval-jsonl "${{inputs.train_dataset}}/val.jsonl"', command)

    def test_wait_for_sft_lora_polls_until_completed(self):
        module = _load_module()
        module.ENV = types.SimpleNamespace(
            project_endpoint="https://account.services.ai.azure.com/api/projects/project",
            sft_job_id="sft-job",
        )
        responses = [_Response("Running"), _Response("Completed")]
        requests_module = types.SimpleNamespace(get=lambda *_args, **_kwargs: responses.pop(0))
        azure_module = types.ModuleType("azure")
        identity_module = types.ModuleType("azure.identity")
        identity_module.DefaultAzureCredential = _Credential

        with patch.dict(
            sys.modules,
            {"requests": requests_module, "azure": azure_module, "azure.identity": identity_module},
        ), patch("time.sleep", return_value=None):
            uri = module.wait_for_sft_lora(poll_interval_sec=1, max_wait_min=1)

        self.assertEqual(
            uri,
            "azureai://accounts/account/projects/project/data/"
            "retail-sft-checkpoints/versions/20260826010101",
        )
        self.assertEqual(responses, [])

    def test_wait_for_sft_lora_propagates_failed_job(self):
        module = _load_module()
        module.ENV = types.SimpleNamespace(
            project_endpoint="https://account.services.ai.azure.com/api/projects/project",
            sft_job_id="sft-job",
        )
        requests_module = types.SimpleNamespace(
            get=lambda *_args, **_kwargs: _Response("Failed")
        )
        azure_module = types.ModuleType("azure")
        identity_module = types.ModuleType("azure.identity")
        identity_module.DefaultAzureCredential = _Credential

        with patch.dict(
            sys.modules,
            {"requests": requests_module, "azure": azure_module, "azure.identity": identity_module},
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed"):
                module.wait_for_sft_lora(poll_interval_sec=1, max_wait_min=1)


if __name__ == "__main__":
    unittest.main()
