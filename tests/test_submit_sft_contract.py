from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT / "src" / "post-training-sft-recipe" / "recipe" / "submit_sft.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("submit_sft_contract", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class SubmitSFTContractTests(unittest.TestCase):
    def test_former_32b_recipe_now_uses_matching_qwen3_14b_assets(self):
        module = _load_module()

        self.assertEqual(module.ENV_VARS["SLIME_HF_MODEL_ID"], "Qwen/Qwen3-14B")
        self.assertEqual(module.ENV_VARS["SLIME_REF_MODEL_ID"], "Qwen/Qwen3-14B")
        self.assertIn("qwen3-14B.sh", module.COMMAND)
        self.assertNotIn("qwen3-32B.sh", module.COMMAND)
        payload = module.build_payload(
            "h100",
            sft_lora_dataset_uri="azureai://example/qwen3-14b-lora/version/1",
        )
        self.assertEqual(payload["properties"]["tags"]["agent"], "Qwen/Qwen3-14B")
        self.assertEqual(
            payload["properties"]["inputs"]["sft_lora_dataset"]["uri"],
            "azureai://example/qwen3-14b-lora/version/1",
        )

    def test_32b_lora_is_rejected_after_model_downgrade(self):
        module = _load_module()

        with self.assertRaisesRegex(ValueError, "cannot be loaded"):
            module.build_payload(
                "h100",
                sft_lora_dataset_uri="azureai://example/qwen3-32b-lora/version/1",
            )

    def test_azure_cli_token_command_does_not_use_a_shell(self):
        module = _load_module()
        with patch.object(module.subprocess, "check_output", return_value=b"token\n") as call:
            self.assertEqual(module.token(), "token")
        call.assert_called_once_with(
            [
                "az",
                "account",
                "get-access-token",
                "--resource",
                "https://ai.azure.com",
                "--query",
                "accessToken",
                "-o",
                "tsv",
            ]
        )


if __name__ == "__main__":
    unittest.main()
