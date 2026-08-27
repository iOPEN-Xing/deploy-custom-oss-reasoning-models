from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GRADER_PATH = (
    ROOT
    / "src"
    / "post-training-recipe"
    / "demo-artifacts"
    / "code"
    / "retail_grader_rft_tools_v3.py"
)

spec = importlib.util.spec_from_file_location("production_retail_grader", GRADER_PATH)
assert spec and spec.loader
grader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)


PERFECT_TEXT = (
    "Policy: approved\n"
    "Action: exchange for LI-009 (reason: exchange)\n"
    "Amount: $0.00"
)
ITEM = {
    "expected_resolution": "Action: exchange for LI-009 (reason: exchange). Amount: $0.00.",
    "expected_tools": [
        "get_order_details",
        "check_resolution_policy",
        "check_inventory",
        "calculate_resolution",
        "submit_resolution",
    ],
    "expected_actions": {"LI-009": {"action": "exchange", "reason": "exchange"}},
    "expected_amounts": {"LI-009_exchange": 0.0},
    "order_id": "ORD-007",
    "target_items": ["LI-009"],
}


def valid_calls(argument_key: str = "args") -> list[dict]:
    return [
        {"name": "get_order_details", argument_key: {"order_id": "ORD-007"}},
        {
            "name": "check_resolution_policy",
            argument_key: {
                "order_id": "ORD-007",
                "item_id": "LI-009",
                "reason": "doesnt_fit",
            },
        },
        {"name": "check_inventory", argument_key: {"sku": "P008-M"}},
        {
            "name": "calculate_resolution",
            argument_key: {
                "order_id": "ORD-007",
                "items": [{"item_id": "LI-009", "action": "exchange", "reason": "doesnt_fit"}],
            },
        },
        {
            "name": "submit_resolution",
            argument_key: {
                "order_id": "ORD-007",
                "resolution_summary": "Exchange LI-009 for the requested size.",
            },
        },
    ]


class RetailGraderContractTests(unittest.TestCase):
    def test_generated_final_response_is_scored_without_external_normalization(self) -> None:
        score = grader.grade(
            {"final_response": PERFECT_TEXT, "output_tools": valid_calls("args")},
            ITEM,
        )

        self.assertEqual(score, 1.0)

    def test_online_args_shape_with_empty_submit_is_capped(self) -> None:
        calls = valid_calls("args")
        calls[-1]["args"] = {}

        score = grader.grade({"output_text": PERFECT_TEXT, "output_tools": calls}, ITEM)

        self.assertEqual(score, 0.55)

    def test_current_submit_schema_receives_full_credit(self) -> None:
        score = grader.grade(
            {"output_text": PERFECT_TEXT, "output_tools": valid_calls("args")},
            ITEM,
        )

        self.assertEqual(score, 1.0)

    def test_arguments_shape_remains_supported(self) -> None:
        score = grader.grade(
            {"output_text": PERFECT_TEXT, "output_tools": valid_calls("arguments")},
            ITEM,
        )

        self.assertEqual(score, 1.0)

    def test_submit_for_wrong_order_is_capped(self) -> None:
        calls = valid_calls("args")
        calls[-1]["args"]["order_id"] = "ORD-404"

        score = grader.grade({"output_text": PERFECT_TEXT, "output_tools": calls}, ITEM)

        self.assertEqual(score, 0.55)


if __name__ == "__main__":
    unittest.main()
