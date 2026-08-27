from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "src" / "post-training-recipe" / "demo-artifacts" / "code"
sys.path.insert(0, str(CODE_DIR))

slime = types.ModuleType("slime")
slime_rollout = types.ModuleType("slime.rollout")
slime_sglang = types.ModuleType("slime.rollout.sglang_rollout")
slime_sglang.GenerateState = object
slime_utils = types.ModuleType("slime.utils")
slime_http = types.ModuleType("slime.utils.http_utils")
slime_http.post = None
slime_types = types.ModuleType("slime.utils.types")
slime_types.Sample = object

sys.modules.setdefault("slime", slime)
sys.modules.setdefault("slime.rollout", slime_rollout)
sys.modules.setdefault("slime.rollout.sglang_rollout", slime_sglang)
sys.modules.setdefault("slime.utils", slime_utils)
sys.modules.setdefault("slime.utils.http_utils", slime_http)
sys.modules.setdefault("slime.utils.types", slime_types)

spec = importlib.util.spec_from_file_location("production_retail_generate", CODE_DIR / "retail_generate.py")
assert spec and spec.loader
rollout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rollout)


class RetailRolloutContractTests(unittest.TestCase):
    def test_extracts_sglang_token_ids_and_logprobs_together(self) -> None:
        output = {
            "meta_info": {
                "output_token_logprobs": [
                    [-0.25, 101, "hello"],
                    [-0.50, 102, "world"],
                ]
            }
        }

        tokens, logprobs = rollout._extract_sglang_token_logprobs(output)

        self.assertEqual(tokens, [101, 102])
        self.assertEqual(logprobs, [-0.25, -0.50])

    def test_missing_sglang_logprobs_aborts_instead_of_fabricating_zeros(self) -> None:
        with self.assertRaisesRegex(ValueError, "output_token_logprobs"):
            rollout._extract_sglang_token_logprobs({"meta_info": {}})

    def test_retokenized_turn_must_match_sampled_token_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "token mismatch"):
            rollout._require_matching_turn_tokens([101, 999], [101, 102])


if __name__ == "__main__":
    unittest.main()
