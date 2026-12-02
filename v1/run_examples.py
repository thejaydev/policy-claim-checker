"""Run the three hand-written examples and print their verdicts."""

import json
from pathlib import Path

from checker import check_answer


CASES_FILE = Path(__file__).parent / "examples" / "cases.json"


def main() -> None:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    for case in cases:
        verdicts = check_answer(case["reference"], case["answer"])
        print(f"\n{case['name']}")
        for result in verdicts:
            print(f"  {result.verdict:10} {result.score:.2f}  {result.claim}")


if __name__ == "__main__":
    main()
