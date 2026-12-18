import pytest

from cyber.report import compare, load_results, majority


def write(tmp_path, text):
    path = tmp_path / "r.jsonl"
    path.write_text(text)
    return path


def test_missing_case_is_a_fail(tmp_path):
    path = write(tmp_path, '{"case": "1", "passed": true}\n')
    assert load_results(path, ["1", "2"]) == {"1": True, "2": False}


def test_an_errored_case_is_a_fail(tmp_path):
    path = write(tmp_path, '{"case": "1", "error": "timeout"}\n{"case": "2", "passed": "false"}\n')
    assert load_results(path, ["1", "2"]) == {"1": False, "2": False}


@pytest.mark.parametrize("text", [
    '{"case": "9", "passed": true}\n',
    '{"case": "1", "passed": false}\n{"case": "1", "passed": true}\n',
])
def test_an_unlisted_or_repeated_case_is_refused(tmp_path, text):
    with pytest.raises(ValueError):
        load_results(write(tmp_path, text), ["1"])


def test_paired_counts_and_exact_p():
    base = {str(i): False for i in range(6)}
    tuned = {str(i): True for i in range(6)}
    r = compare(base, tuned)
    assert (r["n"], r["base_pass"], r["tuned_pass"]) == (6, 0, 6)
    assert (r["gained"], r["lost"]) == (6, 0) and r["p_value"] == pytest.approx(0.03125)


def test_no_disagreement_has_p_of_one():
    assert compare({"1": True}, {"1": True})["p_value"] == 1.0


def test_different_case_sets_are_refused():
    with pytest.raises(ValueError):
        compare({"1": True}, {"2": True})


def test_majority_of_three():
    assert majority([{"1": True}, {"1": True}, {"1": False}]) == {"1": True}
    assert majority([{"1": True}, {"1": False}]) == {"1": False}


def test_majority_over_different_case_sets_is_refused():
    with pytest.raises(ValueError):
        majority([{"1": True}, {"2": True}])
