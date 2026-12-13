"""Prefix-tree serialisation of a decision request (ADR-025, after arXiv 2610.25553).

A request is a tree of blocks: the message (state) at the root, each question
under it, each option under its question. Every block starts with a role
marker token. The tree is packed into one sequence with:

- a block attention mask: a token attends only to tokens of its own block and
  of its ancestors. Questions cannot see each other and options cannot see
  each other, so adding, removing or reordering a sibling cannot change any
  other block's representation;
- logical positions: siblings start at the same position (every question
  starts right after the message, every option right after its question), so
  under rotary embeddings no sibling is "first".

Together these make option-order invariance and question isolation hold by
construction rather than by training.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

MARKERS = {"state": "[S]", "choice": "[QC]", "noul": "[QN]", "score": "[QS]", "option": "[O]"}
QTYPES = ("choice", "noul", "score")


@dataclass(frozen=True)
class Question:
    qtype: str          # "choice" | "noul" | "score"
    text: str
    options: tuple[str, ...] = ()   # empty for noul

    def __post_init__(self):
        if self.qtype not in QTYPES:
            raise ValueError(f"unknown question type {self.qtype!r}")
        if self.qtype == "noul" and self.options:
            raise ValueError("a noul question has no options")
        if self.qtype != "noul" and len(self.options) < 2:
            raise ValueError("choice and score questions need at least two options")


@dataclass
class Packed:
    input_ids: list[int]
    positions: list[int]
    block_of: list[int]                 # block index of every token
    ancestors: list[set[int]]           # per block: itself and its ancestors
    state_marker: int
    question_markers: list[int]
    option_markers: list[list[int]]     # per question, in the order given
    qtypes: list[str] = field(default_factory=list)


def pack(encode, marker_id: dict[str, int], message: str, questions: list[Question],
         max_state_tokens: int = 160) -> Packed:
    """`encode(text) -> list[int]` with no special tokens; `marker_id` maps MARKERS values to ids."""
    ids, pos, block_of, ancestors = [], [], [], []

    def add_block(marker: str, text: str, start: int, parents: set[int], limit: int | None = None) -> tuple[int, int]:
        b = len(ancestors)
        ancestors.append(parents | {b})
        toks = [marker_id[marker]] + encode(text)[:limit]
        first = len(ids)
        for k, t in enumerate(toks):
            ids.append(t)
            pos.append(start + k)
            block_of.append(b)
        return first, start + len(toks)

    state_marker, state_end = add_block(MARKERS["state"], message, 0, set(), max_state_tokens)
    q_markers, o_markers = [], []
    for q in questions:
        qb = len(ancestors)
        qm, q_end = add_block(MARKERS[q.qtype], q.text, state_end, {0})
        q_markers.append(qm)
        o_markers.append([add_block(MARKERS["option"], o, q_end, {0, qb})[0] for o in q.options])
    return Packed(ids, pos, block_of, ancestors, state_marker, q_markers, o_markers, [q.qtype for q in questions])


def masks(batch: list[Packed], pad_id: int, local_window: int, dtype=torch.float32):
    """Pad a batch and build the two additive masks ModernBERT's layers take.

    Returns input_ids, position_ids, full mask, sliding mask. The sliding mask is
    the block mask further limited to |logical position difference| <= local_window.
    Padding keys are masked; a padding query attends only to itself so no row is empty.
    """
    n = max(len(p.input_ids) for p in batch)
    neg = torch.finfo(dtype).min
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    pos = torch.zeros((len(batch), n), dtype=torch.long)
    allowed = torch.zeros((len(batch), n, n), dtype=torch.bool)
    for i, p in enumerate(batch):
        L = len(p.input_ids)
        ids[i, :L] = torch.tensor(p.input_ids)
        pos[i, :L] = torch.tensor(p.positions)
        blocks = torch.tensor(p.block_of)
        nb = len(p.ancestors)
        anc = torch.zeros((nb, nb), dtype=torch.bool)
        for b, a in enumerate(p.ancestors):
            anc[b, list(a)] = True
        allowed[i, :L, :L] = anc[blocks][:, blocks]
        idx = torch.arange(L, n)
        allowed[i, idx, idx] = True
    dist = (pos[:, :, None] - pos[:, None, :]).abs()
    local = allowed & (dist <= local_window)

    def additive(m):
        out = torch.zeros(m.shape, dtype=dtype)
        out.masked_fill_(~m, neg)
        return out[:, None]

    return ids, pos, additive(allowed), additive(local)
