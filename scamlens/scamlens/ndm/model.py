"""Narrow-Decision-Model heads on an mmBERT encoder (ADR-025, after arXiv 2610.25553).

    question vector  q = W_q [h_state ; h_question] + type_embedding
    option vectors   o = SetHead(W_o h_option)          (options of one question attend to each other)
    Choice / Score   softmax over (q . o) / sqrt(d)     (relative scoring)
    Noul             sigmoid(w . [h_question ; h_state])

The adequacy ("none of these") head is not in this prototype: the data has no
"none fits" labels yet.

The token embedding table is frozen except the new marker rows, as in the paper.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from scamlens.ndm.serialize import MARKERS, QTYPES, Packed, masks


class SetHead(nn.Module):
    """Two pre-norm attention layers over a question's options, no positions, zero-initialised outputs.

    With no positional information and permutation-equivariant attention, reordering the options
    reorders the outputs and nothing else. Zero-initialised outputs make it start as the identity.
    """

    def __init__(self, d: int, heads: int = 6, layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(layers):
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True,
                                               norm_first=True)
            nn.init.zeros_(layer.self_attn.out_proj.weight), nn.init.zeros_(layer.self_attn.out_proj.bias)
            nn.init.zeros_(layer.linear2.weight), nn.init.zeros_(layer.linear2.bias)
            self.layers.append(layer)

    def forward(self, x):  # x: [1, K, d]
        for layer in self.layers:
            x = layer(x)
        return x


class NDM(nn.Module):
    def __init__(self, backbone, tokenizer, marker_ids: dict[str, int], frozen_vocab: int,
                 freeze_embeddings: bool = True):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.marker_ids = marker_ids
        d = backbone.config.hidden_size
        self.d = d
        self.local_window = backbone.config.local_attention // 2
        self.q_proj = nn.Linear(2 * d, d)
        self.o_proj = nn.Linear(d, d)
        self.type_emb = nn.Embedding(len(QTYPES), d)
        self.set_head = SetHead(d)
        self.noul = nn.Linear(2 * d, 1)

        emb = backbone.get_input_embeddings().weight
        if not freeze_embeddings:
            return

        def keep_only_new_rows(grad):  # frozen table, trainable marker rows
            grad = grad.clone()
            grad[:frozen_vocab] = 0
            return grad
        emb.register_hook(keep_only_new_rows)

    @classmethod
    def from_pretrained(cls, model_id: str, freeze_embeddings: bool = True):
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        frozen_vocab = len(tok)
        tok.add_special_tokens({"additional_special_tokens": list(MARKERS.values())})
        backbone = AutoModel.from_pretrained(model_id, attn_implementation="sdpa")
        backbone.resize_token_embeddings(len(tok))
        marker_ids = {m: tok.convert_tokens_to_ids(m) for m in MARKERS.values()}
        return cls(backbone, tok, marker_ids, frozen_vocab, freeze_embeddings)

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def forward(self, batch: list[Packed]) -> list[list[torch.Tensor]]:
        """Per example, per question: Choice/Score -> log-probabilities over its options; Noul -> logit."""
        dev = next(self.parameters()).device
        ids, pos, full, local = masks(batch, self.tokenizer.pad_token_id, self.local_window)
        h = self.backbone(input_ids=ids.to(dev), position_ids=pos.to(dev),
                          attention_mask={"full_attention": full.to(dev),
                                          "sliding_attention": local.to(dev)}).last_hidden_state
        out = []
        for i, p in enumerate(batch):
            hs = h[i, p.state_marker]
            answers = []
            for qm, opts, qt in zip(p.question_markers, p.option_markers, p.qtypes):
                hq = h[i, qm]
                if qt == "noul":
                    answers.append(self.noul(torch.cat([hq, hs]))[0])
                    continue
                q = self.q_proj(torch.cat([hs, hq])) + self.type_emb.weight[QTYPES.index(qt)]
                o = self.set_head(self.o_proj(h[i, opts])[None])[0]
                answers.append(torch.log_softmax(o @ q / math.sqrt(self.d), dim=-1))
            out.append(answers)
        return out
