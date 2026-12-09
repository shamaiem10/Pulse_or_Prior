import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from por import hr, splits, windows  # noqa: E402

FS = 30.0


@pytest.mark.parametrize("bpm", [50, 72, 95, 130, 170])
def test_hr_recovers_sine(bpm):
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(1 / 32, 1 / 22, 300))  # irregular frame timing, like UBFC
    x = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * rng.standard_normal(t.size) + 0.02 * t  # noise + drift
    est, snr = hr.window_hr(x, t)
    assert abs(est - bpm) < 1.0
    assert snr > 0


def test_hr_diff_input_matches_raw():
    t = np.arange(900) / FS
    x = np.sin(2 * np.pi * 1.3 * t)
    a, _ = hr.window_hr(x, t)
    b, _ = hr.window_hr(np.diff(x, prepend=x[0]), t, is_diff=True)
    assert abs(a - b) < 0.5


def test_flat_signal_gives_nan():
    est, _ = hr.fft_peak(np.zeros(300), FS)
    assert np.isnan(est)


def test_23fps_video_not_misread_as_30fps():
    t = np.arange(300) / 23.2
    est, _ = hr.window_hr(np.sin(2 * np.pi * 1.5 * t), t)
    assert abs(est - 90) < 1.0


def test_coverage_and_windows():
    assert windows.covered_frames(2000) == min(11 * 180, 15 * 128)  # 1920
    t = np.arange(2000) / FS
    w10 = windows.window_bounds(t, 1920, 10.0)
    assert w10 == [(i * 300, (i + 1) * 300) for i in range(6)]
    assert len(windows.window_bounds(t, 1920, 30.0)) == 2
    t23 = np.arange(1440) / 23.2  # 23 fps subject: 10 s = ~232 frames
    w = windows.window_bounds(t23, 1280, 10.0)
    assert all(abs((b - a) - 232) <= 1 for a, b in w) and w[-1][1] <= 1280


def test_splits_disjoint_and_shift_direction():
    subs = [f"subject{i}" for i in range(1, 43)]
    hr_ = {s: 60 + i for i, s in enumerate(subs)}
    lo2hi, hi2lo = splits.hr_shift(hr_)
    sp = {"standard": splits.standard(subs), "lo2hi": lo2hi, "hi2lo": hi2lo}
    splits.check(sp, subs)
    assert max(hr_[s] for s in lo2hi["train"]) < min(hr_[s] for s in lo2hi["test"])
    assert hi2lo["train"] == lo2hi["test"]


def test_check_catches_overlap():
    with pytest.raises(AssertionError):
        splits.check({"bad": {"train": ["a", "b"], "test": ["b"]}}, ["a", "b"])


def test_perturb_orders_keep_frame0():
    from por import perturb
    for kind in perturb.KINDS:
        o = perturb.frame_order(kind, 500, 38)
        assert len(o) == 500 and o[0] == 0
    sh = perturb.frame_order("shuffled", 500, 38)
    assert sorted(sh) == list(range(500)) and not (sh == np.arange(500)).all()
    assert (sh == perturb.frame_order("shuffled", 500, 38)).all()  # reproducible
    assert (perturb.frame_order("frozen", 500, 38) == 0).all()


def test_metrics_skill_mdc_and_window_check():
    import pandas as pd
    from por import metrics
    rows = []
    for subj, true in [("a", 60.0), ("b", 100.0)]:
        for i in range(3):
            rows.append({"subject": subj, "win_len": "10s", "win_idx": i, "true_hr": true, "method": "guess_train_mean",
                         "pred_hr": 80.0, "seed": -1})
            rows.append({"subject": subj, "win_len": "10s", "win_idx": i, "true_hr": true, "method": "model",
                         "pred_hr": true + (i - 1), "seed": 100})
    df = pd.DataFrame(rows)
    df["err"] = df.pred_hr - df.true_hr
    s = metrics.summary(df).set_index("method")
    assert s.loc["guess_train_mean", "MAE"] == 20 and abs(s.loc["model", "skill"] - (1 - (2 / 3) / 20)) < 1e-9
    assert abs(s.loc["model", "MDC95"] - 1.96 * np.sqrt(2) * 1.0) < 1e-9  # within-person SD = 1
    sw = metrics.person_swap(df).set_index("method")
    assert sw.loc["model", "gap"] > 30 and abs(sw.loc["guess_train_mean", "gap"]) < 1e-9
    metrics.check_same_windows(df, df[df.method == "model"])
    with pytest.raises(AssertionError):
        metrics.check_same_windows(df[~((df.method == "model") & (df.win_idx == 2))], df[df.method == "model"])


def test_verdict_rules():
    import pandas as pd
    from por import verdict
    rules = {"window": "10s", "e2_skill": {"stays_close_min": 0.5, "falls_below": 0.2},
             "break_error_ratio": {"rises_clearly_min": 2.0, "about_same_max": 1.25}}

    def summ(e2, e4, e5):
        return pd.DataFrame([{"exp": e, "win_len": "10s", "method": "m", "seed": 100, "MAE": mae, "skill": sk}
                             for e, mae, sk in [("E1", 2, 0.8), ("E2a", 3, e2), ("E2b", 3, e2), ("E4", e4, 0), ("E5", e5, 0)]])
    assert verdict.decide(summ(0.7, 10, 12), rules, "m")["verdict"] == "Result A"
    assert verdict.decide(summ(0.1, 10, 12), rules, "m")["verdict"] == "Result B"
    assert verdict.decide(summ(0.7, 2.2, 12), rules, "m")["verdict"] == "Result B"
    assert verdict.decide(summ(0.3, 10, 12), rules, "m")["verdict"] == "mixed"


def test_strict_mae_counts_no_answer_as_worst_error():
    import pandas as pd
    from por import metrics
    df = pd.DataFrame({"subject": ["a", "a"], "win_len": "10s", "win_idx": [0, 1], "true_hr": [60.0, 60.0],
                       "method": "m", "seed": 100, "pred_hr": [62.0, np.nan]})
    df["err"] = df.pred_hr - df.true_hr
    s = metrics.summary(df).iloc[0]
    assert s.MAE == 2 and s.coverage == 0.5
    assert s.MAE_strict == (2 + (240 - 60)) / 2
