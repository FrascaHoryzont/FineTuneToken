"""Chat inference for MiniPLE base and SFT checkpoints.

Uses the exact template of `sft/template.py`, so the unmodified base model and a
tuned model are prompted identically -- which `docs/TRACKS.md` §E requires:
*"Run both the unmodified base model and tuned model under documented prompting
and decoding conditions."*

    # one prompt, interactively
    python chat.py --checkpoint runs/sft_response_1m/sft_final.pt --interactive

    # batch, for IFEval and the preregistered prompt set
    python chat.py --checkpoint baselines/50b/final_l3_mix.pt \
        --prompts prompts.jsonl --out runs/base_outputs.jsonl

Decoding defaults to greedy, stops at `<|assistant_end|>`, and is capped by
`--max-new-tokens` and the 2048-token context.

**Why this does not use `inference.KVGenerator`:** that runtime requires CUDA
and the pinned FlashAttention build (`inference.py:22`), and its cached path
goes through `attention_sinks.cached_attention_with_sink`, which raises without
it. `model.py` is not ours to change, so generation here recomputes the prefix
each step through the portable SDPA path. That is O(T^2) rather than O(T), and
batching amortizes it; see `docs/SFT_USAGE.md` for the cost and for when to
prefer a larger `--batch-size`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import MiniPLE, MiniPLEConfig
from sft.collate import bucket_indices
from sft.template import (
    ASSISTANT_END_ID,
    BOS_ID,
    MAX_SEQ_LEN,
    ConversationTooLongError,
    InvalidConversationError,
    load_tokenizer,
    render,
)
from train import autocast_context, choose_device, sha256_file

REPO_ROOT = Path(__file__).resolve().parent

#: Generation stops at either. `<|bos|>` is the pretraining document delimiter,
#: so a base model that never learned the chat template usually emits it to end
#: a "document"; honouring both keeps base and SFT decoding identical.
STOP_IDS = (ASSISTANT_END_ID, BOS_ID)


def choose_dtype(spec: str, device: torch.device) -> torch.dtype:
    """BF16 on CUDA, FP32 on CPU and MPS -- as in `train_sft.py`."""
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp32":
        return torch.float32
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_model(path: Path, device: torch.device) -> tuple[MiniPLE, dict[str, Any]]:
    """Load any MiniPLE checkpoint: the supplied base, or one of our SFT runs."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_config", "model"):
        if key not in state:
            raise SystemExit(f"{path} has no {key!r}; it is not a MiniPLE checkpoint")
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "auto"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    provenance = {
        "checkpoint": str(path),
        "checkpoint_sha256": sha256_file(path),
        "step": int(state.get("step", -1)) + 1,
        "stage": state.get("schedule", {}).get("stage", "pretrain"),
        "sft": state.get("sft"),
    }
    del state
    return model.to(device).eval(), provenance


def sample_next(logits: torch.Tensor, *, temperature: float, top_k: int,
                top_p: float) -> torch.Tensor:
    """One token per row. `temperature == 0` is greedy."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits.float() / temperature
    indices = None
    if top_k:
        logits, indices = logits.topk(min(top_k, logits.size(-1)), dim=-1)
    elif top_p < 1:
        logits, indices = logits.sort(dim=-1, descending=True)
    probabilities = logits.softmax(dim=-1)
    if top_p < 1:
        remove = probabilities.cumsum(dim=-1) > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        probabilities = probabilities.masked_fill(remove, 0)
    choice = torch.multinomial(probabilities, 1)
    return (choice if indices is None else indices.gather(-1, choice)).squeeze(-1)


@torch.no_grad()
def generate(model: MiniPLE, prompts: Sequence[Sequence[int]], *, max_new_tokens: int,
             device: torch.device, dtype: torch.dtype, temperature: float,
             top_k: int, top_p: float, pad_id: int = BOS_ID) -> list[dict[str, Any]]:
    """Greedy or sampled continuation for a batch of right-padded prompts.

    Each row writes its next token at its own length, so prompts of different
    lengths share one buffer without left-padding -- which would be unsafe here,
    since `model.py` has no per-sample attention mask and a real token would
    then attend to leading pads. Under causal attention, positions after a row's
    write cursor cannot influence it.
    """
    batch_size = len(prompts)
    lengths = torch.tensor([len(prompt) for prompt in prompts], device=device)
    context = model.cfg.max_seq_len
    longest = int(lengths.max())
    room = min(max_new_tokens, context - longest)
    if room < 1:
        raise ValueError(
            f"prompt of {longest} tokens leaves no room inside the {context}-token context")

    buffer = torch.full((batch_size, longest + room), pad_id, dtype=torch.long, device=device)
    for row, prompt in enumerate(prompts):
        buffer[row, :len(prompt)] = torch.tensor(prompt, dtype=torch.long, device=device)

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    produced = [[] for _ in range(batch_size)]
    stop_reason = ["length"] * batch_size
    rows = torch.arange(batch_size, device=device)

    for _ in range(room):
        width = int(lengths.max())
        with autocast_context(device, dtype):
            hidden = model._decoder(buffer[:, :width])
        # Each row predicts from its own last real position.
        last = hidden[rows, lengths - 1]
        logits = F.linear(last.float(), model.token_embedding.weight.float())
        tokens = sample_next(logits, temperature=temperature, top_k=top_k, top_p=top_p)

        for row in range(batch_size):
            if finished[row]:
                continue
            token = int(tokens[row])
            if token in STOP_IDS:
                finished[row] = True
                stop_reason[row] = "stop_token"
                continue
            produced[row].append(token)
            buffer[row, int(lengths[row])] = token
            lengths[row] += 1
            if int(lengths[row]) >= context:
                finished[row] = True
                stop_reason[row] = "context_limit"
        if bool(finished.all()):
            break

    return [{"tokens": produced[row], "stop_reason": stop_reason[row],
             "prompt_tokens": len(prompts[row]), "generated_tokens": len(produced[row])}
            for row in range(batch_size)]


def decode_response(tokenizer, tokens: Sequence[int]) -> str:
    return tokenizer.decode(list(tokens), skip_special_tokens=False)


def build_prompt(messages: Sequence[dict[str, str]], tokenizer, *, context: int,
                 conversation_id: str | None = None) -> list[int]:
    """Render a generation prompt ending in `<|assistant_start|>`."""
    rendered = render(messages, tokenizer, for_generation=True,
                      max_seq_len=min(MAX_SEQ_LEN, context),
                      conversation_id=conversation_id)
    return list(rendered.ids)


def decoding_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "strategy": "greedy" if args.temperature == 0 else "sampling",
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "stop_token_ids": list(STOP_IDS),
        "stop_tokens": ["<|assistant_end|>", "<|bos|>"],
        "context_limit": MAX_SEQ_LEN,
        "seed": args.seed,
        "template": "sft/template.py (docs/SFT_SPEC.md §2)",
    }


def run_batch(args: argparse.Namespace, model: MiniPLE, tokenizer,
              provenance: dict[str, Any], device: torch.device,
              dtype: torch.dtype) -> int:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
            args.prompts.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if "messages" not in payload:
            raise SystemExit(f"{args.prompts}:{line_number} has no 'messages'")
        payload.setdefault("id", f"{args.prompts.name}:{line_number}")
        records.append(payload)
    if not records:
        raise SystemExit(f"{args.prompts} has no prompts")

    context = model.cfg.max_seq_len
    prompts: list[list[int]] = []
    for record in records:
        try:
            prompts.append(build_prompt(record["messages"], tokenizer, context=context,
                                        conversation_id=str(record["id"])))
        except (InvalidConversationError, ConversationTooLongError) as error:
            raise SystemExit(f"{args.prompts} id={record['id']}: {error}") from error

    started = time.monotonic()
    results: list[dict[str, Any] | None] = [None] * len(records)
    groups = bucket_indices([len(prompt) for prompt in prompts],
                            [str(record["id"]) for record in records],
                            args.batch_size)
    done = 0
    for group in groups:
        outputs = generate(model, [prompts[index] for index in group],
                           max_new_tokens=args.max_new_tokens, device=device, dtype=dtype,
                           temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
        for index, output in zip(group, outputs):
            results[index] = output
        done += len(group)
        print(f"  generated {done}/{len(records)}", flush=True)

    elapsed = time.monotonic() - started
    settings = decoding_settings(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for record, output in zip(records, results):
            stream.write(json.dumps({
                **record,
                "response": decode_response(tokenizer, output["tokens"]),
                "generation": {
                    "stop_reason": output["stop_reason"],
                    "prompt_tokens": output["prompt_tokens"],
                    "generated_tokens": output["generated_tokens"],
                    **settings,
                    "checkpoint_sha256": provenance["checkpoint_sha256"],
                },
            }) + "\n")

    sidecar = args.out.with_suffix(args.out.suffix + ".meta.json")
    total_generated = sum(output["generated_tokens"] for output in results)
    sidecar.write_text(json.dumps({
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model": provenance,
        "decoding": settings,
        "prompts_file": str(args.prompts),
        "prompts": len(records),
        "output_file": str(args.out),
        "batch_size": args.batch_size,
        "device": str(device),
        "precision": str(dtype),
        "torch_version": torch.__version__,
        "seconds": elapsed,
        "generated_tokens": total_generated,
        "stop_reasons": {reason: sum(1 for output in results
                                     if output["stop_reason"] == reason)
                         for reason in ("stop_token", "length", "context_limit")},
    }, indent=2) + "\n")

    print(f"wrote {args.out} ({len(records)} responses) and {sidecar}")
    print(f"{total_generated:,} tokens in {elapsed:.1f}s")
    return 0


def run_interactive(args: argparse.Namespace, model: MiniPLE, tokenizer,
                    provenance: dict[str, Any], device: torch.device,
                    dtype: torch.dtype) -> int:
    print(f"checkpoint {provenance['checkpoint']} sha256={provenance['checkpoint_sha256'][:16]}…")
    print(f"stage={provenance['stage']}  device={device}  dtype={dtype}")
    print(f"decoding: {json.dumps(decoding_settings(args))}")
    print("Type a message; blank line or Ctrl-D exits. /reset clears the history.\n")

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    context = model.cfg.max_seq_len

    while True:
        try:
            line = input("user> ").strip()
        except EOFError:
            print()
            return 0
        if not line:
            return 0
        if line == "/reset":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            print("(history cleared)\n")
            continue

        messages.append({"role": "user", "content": line})
        try:
            prompt = build_prompt(messages, tokenizer, context=context)
        except (InvalidConversationError, ConversationTooLongError) as error:
            print(f"(cannot render: {error})")
            messages.pop()
            continue
        output = generate(model, [prompt], max_new_tokens=args.max_new_tokens,
                          device=device, dtype=dtype, temperature=args.temperature,
                          top_k=args.top_k, top_p=args.top_p)[0]
        response = decode_response(tokenizer, output["tokens"])
        print(f"assistant> {response}")
        print(f"  [{output['generated_tokens']} tokens, stop: {output['stop_reason']}]\n")
        messages.append({"role": "assistant", "content": response})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Base or SFT checkpoint")
    parser.add_argument("--tokenizer-dir", type=Path, default=None,
                        help="Directory holding the frozen tokenizer.json "
                             "(default: baselines/validation)")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interactive", action="store_true", help="Manual chat loop")
    mode.add_argument("--prompts", type=Path, default=None,
                      help="JSONL of {id, messages} to answer in batch")

    parser.add_argument("--out", type=Path, default=None,
                        help="JSONL for batch responses; a .meta.json sidecar is written beside it")
    parser.add_argument("--system", default=None,
                        help="System message for interactive mode (folded into the first user turn)")

    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 selects greedy decoding (the default for comparisons)")
    parser.add_argument("--top-k", type=int, default=0, help="0 disables top-k")
    parser.add_argument("--top-p", type=float, default=1.0, help="1 disables nucleus filtering")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Prompts generated together in batch mode")

    parser.add_argument("--device", default="auto", help="auto, cuda, mps, cpu, cuda:0, ...")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--seed", type=int, default=1337)

    args = parser.parse_args(argv)
    if args.prompts is not None and args.out is None:
        parser.error("--prompts needs --out")
    if args.max_new_tokens < 1 or args.batch_size < 1:
        parser.error("--max-new-tokens and --batch-size must be positive")
    if args.temperature < 0:
        parser.error("--temperature must not be negative")
    if args.top_k < 0:
        parser.error("--top-k must not be negative")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    model, provenance = load_model(args.checkpoint, device)
    tokenizer = load_tokenizer(args.tokenizer_dir) if args.tokenizer_dir else load_tokenizer()

    if args.interactive:
        return run_interactive(args, model, tokenizer, provenance, device, dtype)
    return run_batch(args, model, tokenizer, provenance, device, dtype)


if __name__ == "__main__":
    raise SystemExit(main())
