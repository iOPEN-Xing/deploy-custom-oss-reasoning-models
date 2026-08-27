from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECIPE_DIR = ROOT / "src" / "post-training-recipe"
SUBMIT_JOB_PATH = RECIPE_DIR / "submit_job.py"
SETUP_PATH = ROOT / "src" / "slime_rl_setup.py"


def _load_submit_job():
    sys.path.insert(0, str(RECIPE_DIR))
    spec = importlib.util.spec_from_file_location("qwen8_submit_job", SUBMIT_JOB_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class ModelDowngradeContractTests(unittest.TestCase):
    def test_former_14b_rft_recipe_is_qwen3_8b(self):
        module = _load_submit_job()
        body, *_ = module.build_request_body(upload=False)
        command = body["properties"]["command"]

        self.assertEqual(module.HF_MODEL_ID, "Qwen/Qwen3-8B")
        self.assertIn("Qwen8B", module.JOB_NAME_PREFIX)
        self.assertIn("qwen3-8B.sh", command)
        self.assertIn("--hidden_size 4096", command)
        self.assertIn("--num_layers 36", command)
        self.assertIn("--ffn_hidden_size 12288", command)

    def test_notebook_helper_no_longer_claims_14b_adapter_compatibility(self):
        source = SETUP_PATH.read_text()

        self.assertNotIn("Qwen3-14B base model", source)
        self.assertIn("Qwen3-8B base model", source)
        self.assertIn('"Retail-RFT-Qwen8B"', source)


if __name__ == "__main__":
    unittest.main()
