"""The post-training check flags a held-out part that got worse, and only that."""
from scamlens.pretrain.zorp_run import CHECK_TOLERANCE_BPC, compare

BOARD = [
    {"data": "eval-v1", "checkpoint": "run-a/step_100", "heldout_bpc": {"en": 1.24, "hi": 1.36}},
    {"data": "eval-v1", "checkpoint": "run-b/step_100", "heldout_bpc": {"en": 1.30, "hi": 1.33}},
    {"data": "eval-v0", "checkpoint": "run-z/step_1", "heldout_bpc": {"en": 0.10}},
]


def test_compares_with_the_best_per_part_on_the_same_data_only():
    v = compare({"en": 1.25, "hi": 1.34}, BOARD, "eval-v1")
    assert v["delta_vs_best"] == {"en": 0.01, "hi": 0.01}  # best en is run-a, best hi is run-b; eval-v0 ignored
    assert v["compared_with"] == 2


def test_worse_than_best_beyond_tolerance_is_a_regression():
    v = compare({"en": 1.24 + CHECK_TOLERANCE_BPC + 0.001, "hi": 1.30}, BOARD, "eval-v1")
    assert [r["group"] for r in v["regressions"]] == ["en"]
    assert v["regressions"][0]["best_checkpoint"] == "run-a/step_100"


def test_within_tolerance_or_new_parts_are_not_regressions():
    v = compare({"en": 1.24 + CHECK_TOLERANCE_BPC / 2, "sms": 9.9}, BOARD, "eval-v1")
    assert v["regressions"] == [] and "sms" not in v["delta_vs_best"]


def test_first_run_on_a_dataset_has_nothing_to_compare():
    assert compare({"en": 5.0}, BOARD, "eval-v9") == {"compared_with": 0, "delta_vs_best": {}, "regressions": []}
