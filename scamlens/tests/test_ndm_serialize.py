import pytest
import torch

from scamlens.ndm.serialize import MARKERS, Question, masks, pack

MARKER_ID = {m: 1000 + i for i, m in enumerate(MARKERS.values())}


def encode(text):
    return [ord(c) % 500 + 1 for c in text.replace(" ", "")]


Q1 = Question("choice", "kind?", ("scam", "legit"))
Q2 = Question("noul", "urgent?")


def test_question_validation():
    with pytest.raises(ValueError):
        Question("noul", "x", ("a", "b"))
    with pytest.raises(ValueError):
        Question("choice", "x", ("only",))
    with pytest.raises(ValueError):
        Question("vote", "x", ("a", "b"))


def test_siblings_share_start_positions():
    p = pack(encode, MARKER_ID, "hello", [Q1, Q2])
    state_len = 1 + len(encode("hello"))
    assert [p.positions[m] for m in p.question_markers] == [state_len, state_len]
    o1, o2 = p.option_markers[0]
    assert p.positions[o1] == p.positions[o2] == state_len + 1 + len(encode("kind?"))


def test_block_mask_ancestors_only():
    p = pack(encode, MARKER_ID, "hello", [Q1, Q2])
    _, _, full, _ = masks([p], pad_id=0, local_window=64)
    ok = full[0, 0] == 0
    s, q1, q2 = p.state_marker, p.question_markers[0], p.question_markers[1]
    o1, o2 = p.option_markers[0]
    assert ok[q1, s] and ok[o1, q1] and ok[o1, s]            # sees ancestors
    assert not ok[s, q1] and not ok[q1, q2] and not ok[q2, q1]  # state and sibling questions isolated
    assert not ok[o1, o2] and not ok[o2, o1] and not ok[q1, o1]  # sibling options isolated, no child to parent
    assert not ok[o1, q2]


def test_sliding_mask_limits_logical_distance():
    p = pack(encode, MARKER_ID, "x" * 100, [Q1])
    _, _, full, local = masks([p], pad_id=0, local_window=8)
    q = p.question_markers[0]
    assert (full[0, 0, q, p.state_marker] == 0) and (local[0, 0, q, p.state_marker] != 0)


def test_padding_rows_are_not_empty():
    a = pack(encode, MARKER_ID, "hi", [Q2])
    b = pack(encode, MARKER_ID, "a much longer message here", [Q1, Q2])
    _, _, full, _ = masks([a, b], pad_id=0, local_window=64)
    assert torch.all((full[:, 0] == 0).any(dim=-1))


def test_reordering_options_permutes_nothing_else():
    a = pack(encode, MARKER_ID, "hello", [Question("choice", "k", ("scam", "legit"))])
    b = pack(encode, MARKER_ID, "hello", [Question("choice", "k", ("legit", "scam"))])
    assert sorted(zip(a.input_ids, a.positions)) == sorted(zip(b.input_ids, b.positions))
