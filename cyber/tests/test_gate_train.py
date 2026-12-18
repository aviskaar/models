import pytest

from cyber.gate_train import make_rows, verdict


def step(n, loss=1.0, mem=40.0):
    return {"type": "step", "step": n, "loss": loss, "memory_gb": mem}


INIT = {"type": "init", "dropped_tokens": 0, "corpus_tokens": 9}


def test_a_full_finite_run_under_the_limit_passes():
    ok, peak, loss, why = verdict(0, [INIT, step(1), step(50, 0.5, 41.0)], 50, 60)
    assert (ok, peak, loss, why) == (True, 41.0, 0.5, "")


@pytest.mark.parametrize("code, events, why", [
    (1, [INIT, {"type": "error", "message": "boom"}], "boom"),
    (-9, [INIT, step(3)], "exit -9"),
    (0, [INIT, step(49)], "step 50"),
    (0, [INIT, step(50, float("nan"))], "finite"),
    (0, [INIT, step(20, mem=61.0), step(50)], "61.0 GB"),
    (0, [{"type": "init", "dropped_tokens": 5}, step(50)], "dropped"),
])
def test_anything_else_fails_and_says_why(code, events, why):
    ok, _, _, reason = verdict(code, events, 50, 60)
    assert not ok and why in reason


def test_rows_reach_the_sequence_limit_without_passing_it():
    count = lambda messages: sum(len(m["content"]) for m in messages)
    rows = make_rows(count, max_seq_length=2000, n=8)
    sizes = [count(r["messages"]) for r in rows]
    assert len(rows) == 8 and max(sizes) <= 2000
    assert sum(s > 1800 for s in sizes) >= 2  # the worst case is exercised
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)
