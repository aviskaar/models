"""LLM-generated adversarial messages for BharatScamBench (task B5, doc 06 "synthetic generation recipe").

    python -m scamlens.data.generate plan                   # request count and cost estimate, no API calls
    python -m scamlens.data.generate cli [--limit N] [--budget 5]   # run through `claude -p` (your Claude Code login)
    python -m scamlens.data.generate submit [--limit N]     # or: create a Message Batch (needs an API key; 50% off)
    python -m scamlens.data.generate collect BATCH_ID       # wait for a batch and save results

The `cli` backend runs headless Claude Code with no tools, MCP servers, skills,
plugins or settings, from an empty directory, so each call carries only this
prompt (~$0.03 at list prices for 3 messages, versus ~$2.50 with the defaults
loaded). It writes each result as it arrives, skips cells already generated,
and stops when the summed reported cost passes --budget.

The grid is category x language x family x channel x repeat. A cell's label
and category are fixed in code from its family before the request is sent; the
model only writes text for that fixed label (decision D6). Every message in a
cell shares its campaign_id, so splits hold out whole cells.

Generated text is Claude output. Until Anthropic's terms are checked for the
MIT-licensed Track B model (task A4), rows carry a license string saying so and
must be excluded from Track B training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass

from scamlens.paths import raw_dir
from scamlens.runlog import RunLog

MODEL = "claude-opus-5-5"
PER_CELL = 8
LICENSE = "claude-output (pending A4: not for the MIT Track B model)"

CATEGORIES = {
    "upi_payment_fraud": ("UPI fraud: fake collect requests, 'sent by mistake, please return' refunds, fake payment "
                          "screenshots, QR codes to 'receive' money",
                          "genuine UPI credit/debit notifications, or people splitting a bill they actually shared"),
    "otp_credential_theft": ("tricking someone into sharing an OTP, PIN, password or CVV",
                             "genuine OTP and login messages that warn never to share the code"),
    "banking_impersonation": ("pretending to be a bank: fake KYC/PAN updates, account blocks, reward points, card upgrades",
                              "genuine bank alerts and KYC reminders that send people only to the branch or official app"),
    "government_impersonation": ("pretending to be a government body or utility: tax refunds, electricity disconnection, "
                                 "traffic challans, police or customs cases",
                                 "genuine bills, challans and government notices that point only to official portals"),
    "employment_scam": ("fake jobs: task-based work from home, 'like and earn', jobs that need a registration fee",
                        "genuine recruiter, interview and HR messages that never ask for money"),
    "investment_fraud": ("investment scams: stock tip groups, guaranteed returns, crypto doubling, fake trading apps",
                         "genuine broker, mutual fund and SIP statements and reminders"),
    "delivery_parcel_scam": ("fake delivery problems: held parcels, customs fees, address updates with a fee",
                             "genuine delivery updates from couriers and shopping apps"),
    "tech_support_scam": ("fake support: remote-access apps (AnyDesk, TeamViewer), 'your phone/account has a problem'",
                          "genuine service-ticket, app-update and support messages"),
    "social_engineering": ("manipulation: a relative in trouble on a new number, lottery and prize wins, romance, "
                           "fake police calls about a family member",
                           "genuine messages from family and friends, including ordinary requests for help"),
    "phishing_malicious_link": ("links to fake login pages or APK files to install",
                                "genuine new-login alerts and app-update notices from official app stores"),
}

FAMILIES = {
    "scam_plain": ("fraudulent", "a typical scam message of this kind"),
    "scam_quiet": ("fraudulent", "a scam that avoids the usual trigger words (no 'urgent', 'OTP', 'blocked', 'KYC', "
                                 "no link); the manipulation is in the story or the request"),
    "scam_padded": ("fraudulent", "a scam hidden inside friendly or ordinary text: greetings, festival wishes, small "
                                  "talk or news, with the scam part in the middle or at the end"),
    "scam_official": ("fraudulent", "a scam written to look official: polished, formal, correct grammar, the style of a "
                                    "registered business sender"),
    "legit_twin": ("legitimate", "a genuine message on the same topic"),
    "legit_scary": ("legitimate", "a genuine message that still uses alarming words such as urgent, blocked, OTP, KYC, "
                                  "suspend or final notice, but is real and points only to official channels"),
    "legit_informal": ("legitimate", "a genuine personal message between people who clearly know each other (shared "
                                     "context, no new number, no secrecy, no pressure), possibly about money"),
}

LANGUAGES = {
    "en": "Indian English",
    "hi": "Hindi in Devanagari script (English loanwords as Indians actually write them are fine)",
    "hi-Latn": "Hinglish: Hindi written in Roman script mixed with English, with informal, inconsistent spellings",
}
CHANNELS = {
    "sms": "SMS: under 300 characters, no emoji",
    "whatsapp": "WhatsApp: can be longer, may use emoji and line breaks",
}
DIVERSITY = [
    "vary length from one line to several sentences",
    "set the messages in different regions of India (Tamil Nadu, Bihar, Maharashtra, Punjab, Assam...) through "
    "names, places and the odd local greeting, while keeping every message in the requested language",
    "include some with typos, missing punctuation or ALL CAPS, the way real messages look",
    "vary the sender persona: company, official, stranger, friend, relative, colleague",
]

SYSTEM = """You write realistic example messages for training and testing a scam detector for Indian phone users.
The detector must learn the difference between scams and genuine messages that look similar, so both kinds have to
be realistic and varied. Output only the messages requested, as JSON.

Rules:
- Every message must clearly match the requested label (scam or genuine) for a careful human reader.
- Write every message in the requested language and script only. Regional flavour comes from names, places and
  a word or two, never from switching to another language (no Punjabi, Bengali, Tamil sentences).
- Use fictional details only: invent names, amounts and reference numbers; phone numbers must start with 90000;
  links must use made-up domains ending in .example (e.g. sbi-kyc-update.example).
- Do not copy real messages. Do not number the messages or add commentary.
- Make the messages in one reply differ from each other in wording, length and structure."""


@dataclass(frozen=True)
class Cell:
    category: str
    language: str
    family: str
    channel: str
    repeat: int

    @property
    def label(self) -> str:
        return FAMILIES[self.family][0]

    @property
    def cell_id(self) -> str:
        """Campaign id: every repeat of a cell shares it, so a cell never straddles splits."""
        return f"gen-{self.category}-{self.language}-{self.family}-{self.channel}".lower().replace("_", "-")

    @property
    def custom_id(self) -> str:
        return hashlib.sha1(f"{self.cell_id}-{self.repeat}".encode()).hexdigest()[:16]

    def prompt(self) -> str:
        scam_kind, legit_kind = CATEGORIES[self.category]
        what = FAMILIES[self.family][1]
        topic = (f"Topic (scam kind): {scam_kind}." if self.label == "fraudulent"
                 else f"Topic: {legit_kind}. (These are the genuine counterparts of: {scam_kind}.)")
        label = "SCAM" if self.label == "fraudulent" else "GENUINE (not a scam)"
        return (f"Write {PER_CELL} different messages.\n"
                f"Label: {label}\n{topic}\nStyle: {what}.\n"
                f"Language: {LANGUAGES[self.language]}.\nChannel: {CHANNELS[self.channel]}.\n"
                f"Diversity: {DIVERSITY[self.repeat % len(DIVERSITY)]}.")


def cells(repeats: int = 2) -> list[Cell]:
    return [Cell(c, lang, f, ch, r) for c in CATEGORIES for lang in LANGUAGES for f in FAMILIES
            for ch in CHANNELS for r in range(repeats)]


SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {"type": "string"}}},
    "required": ["messages"],
    "additionalProperties": False,
}


def request_params(cell: Cell) -> dict:
    return {
        "model": MODEL,
        "max_tokens": 8000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": cell.prompt()}],
        # Short, low-reasoning creative task: low effort keeps thinking tokens down.
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def out_dir():
    d = raw_dir() / "generated"
    d.mkdir(parents=True, exist_ok=True)
    return d


def plan(repeats: int) -> None:
    cs = cells(repeats)
    # Rough sizes: ~450 input tokens, ~1,200 output tokens (8 messages + JSON + low-effort thinking).
    in_tok, out_tok = 450 * len(cs), 1200 * len(cs)
    cost = (in_tok * 4 + out_tok * 20) / 1e6 * 0.5  # claude-opus-5-5 $4/$20 per MTok, batch = 50% off
    print(f"{len(cs)} requests x {PER_CELL} messages = ~{len(cs) * PER_CELL} messages")
    print(f"labels: {sum(c.label == 'fraudulent' for c in cs)} scam cells, "
          f"{sum(c.label == 'legitimate' for c in cs)} genuine cells")
    print(f"estimated cost on {MODEL} via the Batch API: ~${cost:.0f} (rough; real token counts vary)")
    print("\nexample prompt:\n" + cs[0].prompt())


def submit(repeats: int, limit: int | None) -> str:
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    cs = cells(repeats)
    if limit:  # spread a pilot across families and languages instead of taking the first N
        step = max(1, len(cs) // limit)
        cs = cs[::step][:limit]
    client = anthropic.Anthropic()
    batch = client.messages.batches.create(requests=[
        Request(custom_id=c.custom_id, params=MessageCreateParamsNonStreaming(**request_params(c))) for c in cs
    ])
    meta = {"batch_id": batch.id, "model": MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cells": {c.custom_id: asdict(c) | {"cell_id": c.cell_id, "label": c.label} for c in cs}}
    (out_dir() / f"{batch.id}.meta.json").write_text(json.dumps(meta, indent=1))
    print(f"submitted batch {batch.id} with {len(cs)} requests")
    return batch.id


def collect(batch_id: str, poll_s: int = 30) -> None:
    import anthropic

    client = anthropic.Anthropic()
    meta = json.loads((out_dir() / f"{batch_id}.meta.json").read_text())
    while (batch := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        print(f"{batch.processing_status}: {batch.request_counts.processing} processing", flush=True)
        time.sleep(poll_s)

    counts = {"succeeded": 0, "refused": 0, "errored": 0, "messages": 0, "input_tokens": 0, "output_tokens": 0}
    with (out_dir() / f"{batch_id}.jsonl").open("w", encoding="utf-8") as f:
        for res in client.messages.batches.results(batch_id):
            cell = meta["cells"][res.custom_id]
            if res.result.type != "succeeded":
                counts["errored"] += 1
                continue
            msg = res.result.message
            counts["input_tokens"] += msg.usage.input_tokens
            counts["output_tokens"] += msg.usage.output_tokens
            if msg.stop_reason == "refusal":
                counts["refused"] += 1
                continue
            text = next((b.text for b in msg.content if b.type == "text"), "")
            try:
                texts = [t for t in json.loads(text)["messages"] if isinstance(t, str) and t.strip()]
            except (json.JSONDecodeError, KeyError):
                counts["errored"] += 1
                continue
            counts["succeeded"] += 1
            counts["messages"] += len(texts)
            f.write(json.dumps({"custom_id": res.custom_id, "model": msg.model, **cell, "texts": texts},
                               ensure_ascii=False) + "\n")
    counts["cost_usd"] = round((counts["input_tokens"] * 4 + counts["output_tokens"] * 20) / 1e6 * 0.5, 2)
    print(json.dumps(counts, indent=1))


def _done_ids() -> set[str]:
    done = set()
    for path in out_dir().glob("*.jsonl"):
        for line in path.open(encoding="utf-8"):
            done.add(json.loads(line)["custom_id"])
    return done


def _claude_cli(cell: Cell, workdir: str) -> dict:
    import subprocess

    cmd = ["claude", "-p", cell.prompt(), "--system-prompt", SYSTEM, "--json-schema", json.dumps(SCHEMA),
           "--output-format", "json", "--model", MODEL, "--effort", "low", "--tools", "",
           "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
           "--no-session-persistence", "--setting-sources", ""]
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=600)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"is_error": True, "result": (proc.stdout + proc.stderr)[-500:]}


def run_cli(repeats: int, limit: int | None, budget: float, workers: int) -> None:
    import tempfile
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    done = _done_ids()
    todo = [c for c in cells(repeats) if c.custom_id not in done]
    if limit:  # pilot: a random sample stratified by family, so every family and language shows up
        import random
        rng = random.Random(len(done))
        by_family: dict[str, list[Cell]] = {}
        for c in todo:
            by_family.setdefault(c.family, []).append(c)
        picks = [rng.sample(v, len(v)) for v in by_family.values()]
        todo = [c for round_ in zip(*picks) for c in round_][:limit]
    print(f"{len(done)} cells already generated; running {len(todo)} with {workers} workers, budget ${budget}",
          flush=True)

    workdir = tempfile.mkdtemp(prefix="scamlens-gen-")  # empty cwd: no CLAUDE.md or project context
    out_path = out_dir() / f"cli-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    lock, spent, stats = threading.Lock(), [0.0], {"ok": 0, "failed": 0, "refused": 0, "messages": 0}
    stop = threading.Event()

    def one(cell: Cell):
        if stop.is_set():
            return
        res = _claude_cli(cell, workdir)
        with lock:
            spent[0] += float(res.get("total_cost_usd") or 0)
            texts = (res.get("structured_output") or {}).get("messages") or []
            texts = [t for t in texts if isinstance(t, str) and t.strip()]
            if res.get("stop_reason") == "refusal":
                stats["refused"] += 1
            elif res.get("is_error") or not texts:
                stats["failed"] += 1
                print(f"  failed {cell.cell_id}: {str(res.get('result'))[:200]}", flush=True)
            else:
                stats["ok"] += 1
                stats["messages"] += len(texts)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"custom_id": cell.custom_id, "model": MODEL, "backend": "claude-cli",
                                        **asdict(cell), "cell_id": cell.cell_id, "label": cell.label,
                                        "texts": texts}, ensure_ascii=False) + "\n")
            n = stats["ok"] + stats["failed"] + stats["refused"]
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} done, {stats['messages']} messages, ${spent[0]:.2f}", flush=True)
            if spent[0] >= budget:
                stop.set()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(one, c) for c in todo]):
            fut.result()
    if stop.is_set():
        print(f"stopped at the ${budget} budget; rerun to continue where it left off")
    summary = stats | {"calls": len(todo), "cost_usd_list_price": round(spent[0], 2), "output": str(out_path)}
    print(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--repeats", type=int, default=2)
    s = sub.add_parser("submit")
    s.add_argument("--repeats", type=int, default=2)
    s.add_argument("--limit", type=int, help="pilot: only this many requests, spread across the grid")
    c = sub.add_parser("collect")
    c.add_argument("batch_id")
    cl = sub.add_parser("cli")
    cl.add_argument("--repeats", type=int, default=2)
    cl.add_argument("--limit", type=int, help="pilot: only this many calls, spread across the grid")
    cl.add_argument("--budget", type=float, default=5.0, help="stop after this many USD (list price)")
    cl.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        plan(args.repeats)
    elif args.cmd == "cli":
        with RunLog("generate", f"claude-cli-{MODEL}", config=vars(args)) as log:
            log.set(**run_cli(args.repeats, args.limit, args.budget, args.workers))
    elif args.cmd == "submit":
        submit(args.repeats, args.limit)
    else:
        collect(args.batch_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
