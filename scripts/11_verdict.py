"""Stage 6: verdict per model, from results/tables/summary.csv and prereg/decision_rules.yaml.
Prints the rule, the thresholds, the numbers and the verdict, in that order (plan section 9).

    python scripts/11_verdict.py
"""
import _bootstrap  # noqa: F401
import sys

import pandas as pd

from por import paths, toolbox, verdict
from por.io import write_csv


def main() -> int:
    rules_path = paths.REPO / "prereg" / "decision_rules.yaml"
    rules = verdict.load_rules(rules_path)
    print("RULES:", rules_path.read_text(encoding="utf-8"), sep="\n")
    summary = pd.read_csv(paths.REPO / "results" / "tables" / "summary.csv")
    rows = [verdict.decide(summary, rules, m) for m in toolbox.MODELS]
    df = pd.DataFrame(rows)
    write_csv(df.round(3), paths.REPO / "results" / "tables" / "verdict.csv")
    print("NUMBERS AND VERDICT:\n" + df.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
