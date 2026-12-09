"""Applies prereg/decision_rules.yaml to results/tables/summary.csv, per model."""
from __future__ import annotations

import pandas as pd
import yaml


def decide(summary: pd.DataFrame, rules: dict, model: str, seed: int = 100) -> dict:
    """Verdict under both no-answer variants; if they disagree the result is mixed."""
    main = _decide(summary, rules, model, seed, "MAE", "skill")
    if "MAE_strict" not in summary:
        return main
    strict = _decide(summary, rules, model, seed, "MAE_strict", "skill_strict")
    out = {**main, **{f"{k}_strict": v for k, v in strict.items() if k not in ("model",)}}
    if strict["verdict"] != main["verdict"]:
        out["verdict"] = f"mixed (main: {main['verdict']}, no-answer-as-failure: {strict['verdict']})"
    return out


def _decide(summary, rules, model, seed, mae_col, skill_col) -> dict:
    s = summary[(summary.win_len == rules["window"]) & (summary.method == model) & (summary.seed == seed)]
    get = lambda exp, col: float(s[s.exp == exp][col].iloc[0]) if (s.exp == exp).any() else float("nan")  # noqa: E731
    e1 = get("E1", mae_col)
    skills = {e: get(e, skill_col) for e in ("E2a", "E2b")}
    ratios = {e: get(e, mae_col) / e1 for e in ("E4", "E5")}
    r, k = rules["break_error_ratio"], rules["e2_skill"]
    missing = [n for n, v in {**skills, **ratios, "E1": e1}.items() if pd.isna(v)]
    if missing:
        verdict = f"incomplete (missing {missing})"
    elif all(v >= k["stays_close_min"] for v in skills.values()) and all(v >= r["rises_clearly_min"] for v in ratios.values()):
        verdict = "Result A"
    elif any(v < k["falls_below"] for v in skills.values()) or any(v <= r["about_same_max"] for v in ratios.values()):
        verdict = "Result B"
    else:
        verdict = "mixed"
    return {"model": model, "E1_MAE": e1, "E1_skill": get("E1", skill_col), **{f"{e}_skill": v for e, v in skills.items()},
            **{f"{e}_ratio": v for e, v in ratios.items()}, "verdict": verdict}


def load_rules(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
