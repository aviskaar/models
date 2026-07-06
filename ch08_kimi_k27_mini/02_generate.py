# Load an Aviskaar checkpoint saved by 01_train_kimi_mini.py and sample from it.
#
# Usage:
#   python 02_generate.py --checkpoint checkpoints/aviskaar_xxs_real.pt --prompt "def " \
#       --max-new-tokens 200 --temperature 0.8 --top-k 50

import argparse

import tiktoken
import torch

from llms_from_scratch.kimi_k27_mini import KimiK27MiniModel


def generate(model, idx, max_new_tokens, context_length, temperature, top_k, device):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_length:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :].float()

        if top_k is not None:
            top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            threshold = top_vals[:, -1].unsqueeze(-1)
            logits = torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)

        if temperature is not None and temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat([idx, idx_next], dim=1)
    return idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="def ")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]

    model = KimiK27MiniModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint from step {ckpt.get('global_step', '?')} "
          f"({ckpt.get('tokens_seen', '?')} tokens seen)")

    tokenizer = tiktoken.get_encoding("gpt2")
    encoded = tokenizer.encode(args.prompt, allowed_special={"<|endoftext|>"})
    idx = torch.tensor(encoded, device=device).unsqueeze(0)

    out = generate(
        model, idx,
        max_new_tokens=args.max_new_tokens,
        context_length=cfg["context_length"],
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )

    text = tokenizer.decode(out[0].tolist())
    print("\n--- Generated ---\n")
    print(text)


if __name__ == "__main__":
    main()
