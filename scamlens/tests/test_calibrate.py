"""Temperature scaling recovers a known over-confidence, and the unsure band honours its targets."""
import numpy as np

from scamlens.pretrain.calibrate import band, fit_temperature, logits, with_band


def test_recovers_a_known_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(int)
    over = 1 / (1 + np.exp(-3 * z))  # three times too confident
    assert abs(fit_temperature(logits(over), y) - 3.0) < 0.15


def test_band_meets_its_targets_on_the_data_it_was_chosen_on():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 4000)
    p = np.clip(0.5 + (y - 0.5) * 0.8 + rng.normal(0, 0.2, 4000), 0, 1)
    lo, hi = band(p, y, 0.01, 0.02)
    r = with_band(p, y, lo, hi)
    assert lo <= hi and r["false_alarms"] <= 0.01 and r["scams_called_safe"] <= 0.02 and r["unsure_rate"] > 0
