import json
import unittest
from pathlib import Path

from checker import check_answer


CASES_FILE = Path(__file__).parents[1] / "examples" / "cases.json"


class CheckerExamplesTest(unittest.TestCase):
    def test_three_examples(self):
        cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 3)
        for case in cases:
            with self.subTest(case=case["name"]):
                results = check_answer(case["reference"], case["answer"])
                self.assertEqual(
                    [result.verdict for result in results],
                    case["expected"],
                )


class CheckerGuardrailTest(unittest.TestCase):
    def test_different_number_is_not_marked_supported(self):
        results = check_answer(
            "Customers may return items within 30 days.",
            "Customers may return items within 90 days.",
        )
        self.assertEqual(results[0].verdict, "uncertain")
        self.assertIn("number", results[0].reason)

    def test_different_number_unit_is_not_marked_supported(self):
        results = check_answer(
            "Customers may return items within 30 days.",
            "Customers may return items within 30 weeks.",
        )
        self.assertEqual(results[0].verdict, "uncertain")
        self.assertIn("number", results[0].reason)

    def test_negation_mismatch_is_not_marked_supported(self):
        results = check_answer(
            "Return shipping is not reimbursed.",
            "Return shipping is reimbursed.",
        )
        self.assertNotEqual(results[0].verdict, "supported")
        self.assertIn("negation", results[0].reason)


if __name__ == "__main__":
    unittest.main()
