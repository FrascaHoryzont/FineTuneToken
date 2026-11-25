"""Validate SFT conversation files against the Track E data contract.

Checks the JSONL format of `docs/SFT_SPEC.md`, reports token-length statistics
under the project's real chat template, lists conversations that exceed the
context window, and checks duplicate and cross-split leakage.

This script reports; it never rewrites a data file. Over-long conversations must
be dropped by the data step, not truncated.

    python scripts/validate_sft_data.py data/sample_sft.jsonl
    python scripts/validate_sft_data.py data/train.jsonl data/dev.jsonl data/test.jsonl \
        --out runs/data_summary.json

Exit status: 0 clean, 1 problems found, 2 bad usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Iterator, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sft.template import (
    ConversationTooLongError,
    InvalidConversationError,
    MAX_SEQ_LEN,
    load_tokenizer,
    render,
)

# Near-duplicate detection. MinHash+LSH generates candidate pairs so there is no
# quadratic scan; each candidate is then scored with an *exact* Jaccard over the
# shingle hashes, so the threshold means what it says.
#
# 128 permutations in 32 bands of 4 gives candidate recall 1-(1-s^4)^32: 0.873 at
# s=0.5, 0.988 at s=0.6, ~1.0 at s>=0.7. The earlier 8x8 banding reached only
# 0.770 at s=0.8 and 0.127 at s=0.6, i.e. it silently missed real duplicates.
PERMUTATIONS = 128
BANDS = 32
MERSENNE_PRIME = (1 << 61) - 1
WHITESPACE = re.compile(r"\s+")


class Problem:
    """One finding, with enough context for Frasca to fix the data."""

    def __init__(self, kind: str, detail: str, *, path: str | None = None,
                 line: int | None = None, conversation_id: str | None = None):
        self.kind = kind
        self.detail = detail
        self.path = path
        self.line = line
        self.conversation_id = conversation_id

    def __str__(self) -> str:
        where = []
        if self.path:
            where.append(self.path if self.line is None else f"{self.path}:{self.line}")
        if self.conversation_id:
            where.append(f"id={self.conversation_id}")
        prefix = f"{' '.join(where)}: " if where else ""
        return f"{prefix}[{self.kind}] {self.detail}"

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "detail": self.detail, "file": self.path,
                "line": self.line, "id": self.conversation_id}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("files", nargs="+", type=Path,
                        help="JSONL conversation files; several are checked for mutual overlap")
    parser.add_argument("--tokenizer-dir", type=Path, default=None,
                        help="Directory holding the frozen tokenizer.json "
                             "(default: baselines/validation)")
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN,
                        help=f"Context limit for the rendered conversation (default: {MAX_SEQ_LEN})")
    parser.add_argument("--allow-over-length", action="store_true",
                        help="Report over-long conversations as a warning instead of a failure")
    parser.add_argument("--near-dup", action=argparse.BooleanOptionalAction, default=True,
                        help="Check near-duplicates with MinHash (default: enabled)")
    parser.add_argument("--near-dup-threshold", type=float, default=0.7,
                        help="Exact Jaccard similarity that counts as a near-duplicate (default: 0.7)")
    parser.add_argument("--shingle-size", type=int, default=4,
                        help="Words per shingle; falls back to characters for very short text (default: 4)")
    parser.add_argument("--max-report", type=int, default=20,
                        help="Ids listed per finding category on stdout (default: 20)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the machine-readable summary here")
    args = parser.parse_args(argv)
    if args.max_seq_len < 2 or args.shingle_size < 1 or args.max_report < 1:
        parser.error("--max-seq-len, --shingle-size and --max-report must be positive")
    if not 0 < args.near_dup_threshold <= 1:
        parser.error("--near-dup-threshold must be in (0, 1]")
    return args


def iter_lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                yield line_number, line


def normalize(messages: Sequence[dict[str, str]]) -> str:
    """Role-tagged, whitespace- and case-normalized text for duplicate checks."""
    parts = [f"{message['role']}: {message['content']}" for message in messages]
    return WHITESPACE.sub(" ", " ".join(parts)).strip().lower()


def shingles(text: str, size: int) -> set[str]:
    words = text.split()
    if len(words) >= size:
        return {" ".join(words[index:index + size]) for index in range(len(words) - size + 1)}
    # Too short for word shingles: fall back to characters so near-identical
    # one-liners still collide instead of silently skipping the check.
    if len(text) >= size:
        return {text[index:index + size] for index in range(len(text) - size + 1)}
    return {text} if text else set()


def _coefficients() -> list[tuple[int, int]]:
    """Deterministic MinHash permutation coefficients (no seed to configure)."""
    pairs = []
    for index in range(PERMUTATIONS):
        digest = hashlib.blake2b(index.to_bytes(4, "big"), digest_size=16).digest()
        a = int.from_bytes(digest[:8], "big") % (MERSENNE_PRIME - 1) + 1
        b = int.from_bytes(digest[8:], "big") % MERSENNE_PRIME
        pairs.append((a, b))
    return pairs


COEFFICIENTS = _coefficients()


def shingle_hashes(text: str, shingle_size: int) -> frozenset[int]:
    """64-bit hashes of the shingle set. Kept instead of the strings: compact
    enough to hold for a large file, and enough for an exact Jaccard."""
    return frozenset(
        int.from_bytes(hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest(), "big")
        for piece in shingles(text, shingle_size)
    )


def signature(hashed: frozenset[int]) -> tuple[int, ...] | None:
    if not hashed:
        return None
    return tuple(
        min((a * value + b) % MERSENNE_PRIME for value in hashed) for a, b in COEFFICIENTS
    )


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    """Exact Jaccard similarity of two shingle-hash sets."""
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def percentile(values: list[int], fraction: float) -> int:
    """Nearest-rank percentile on a sorted list; exact and dependency-free."""
    if not values:
        return 0
    index = min(len(values) - 1, max(0, round(fraction * (len(values) - 1))))
    return values[index]


def describe(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": int(statistics.median(ordered)),
        "mean": round(statistics.fmean(ordered), 1),
        "p90": percentile(ordered, 0.90),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1],
        "total": sum(ordered),
    }


def validate_file(path: Path, tokenizer, args: argparse.Namespace,
                  problems: list[Problem]) -> dict[str, Any]:
    """Validate one file and return its statistics plus duplicate-check records."""
    rendered_lengths: list[int] = []
    assistant_lengths: list[int] = []
    turn_counts: list[int] = []
    by_source: dict[str, int] = {}
    over_length: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    valid = 0
    total = 0

    for line_number, line in iter_lines(path):
        total += 1
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(Problem("bad-json", str(error), path=str(path), line=line_number))
            continue
        if not isinstance(payload, dict):
            problems.append(Problem("bad-record", "line is not a JSON object",
                                    path=str(path), line=line_number))
            continue

        conversation_id = payload.get("id")
        source = payload.get("source")
        unknown = set(payload) - {"id", "source", "messages"}
        if unknown:
            problems.append(Problem("unexpected-keys", f"extra keys {sorted(unknown)}",
                                    path=str(path), line=line_number,
                                    conversation_id=str(conversation_id)))
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            problems.append(Problem("bad-id", "'id' must be a non-empty string",
                                    path=str(path), line=line_number))
            continue
        if not isinstance(source, str) or not source.strip():
            problems.append(Problem("bad-source", "'source' must be a non-empty string",
                                    path=str(path), line=line_number,
                                    conversation_id=conversation_id))
            continue
        if conversation_id in seen_ids:
            problems.append(Problem(
                "duplicate-id", f"id already used on line {seen_ids[conversation_id]}",
                path=str(path), line=line_number, conversation_id=conversation_id))
            continue
        seen_ids[conversation_id] = line_number

        messages = payload.get("messages")
        try:
            # max_seq_len=None so an over-long conversation is measured, not just rejected.
            rendering = render(messages, tokenizer, max_seq_len=None,
                               conversation_id=conversation_id)
        except InvalidConversationError as error:
            problems.append(Problem("invalid-conversation", str(error), path=str(path),
                                    line=line_number, conversation_id=conversation_id))
            continue

        length = len(rendering)
        if length > args.max_seq_len:
            over_length.append({"id": conversation_id, "line": line_number, "tokens": length})
            problems.append(Problem(
                "over-length",
                f"renders to {length:,} tokens, over the {args.max_seq_len:,} limit; "
                "drop this conversation in the data step",
                path=str(path), line=line_number, conversation_id=conversation_id))
            if not args.allow_over_length:
                continue

        valid += 1
        rendered_lengths.append(length)
        assistant_lengths.append(rendering.assistant_token_count)
        turn_counts.append(sum(1 for message in messages if message.get("role") == "assistant"))
        by_source[source] = by_source.get(source, 0) + 1
        records.append({
            "id": conversation_id,
            "line": line_number,
            "normalized": normalize(rendering_messages(messages)),
        })

    supervised = sum(assistant_lengths)
    rendered_total = sum(rendered_lengths)
    stats = {
        "file": str(path),
        "lines": total,
        "valid": valid,
        "over_length": len(over_length),
        "over_length_ids": [entry["id"] for entry in over_length],
        "rendered_tokens": describe(rendered_lengths),
        "assistant_tokens": describe(assistant_lengths),
        "assistant_turns": describe(turn_counts),
        "by_source": dict(sorted(by_source.items())),
        "supervised_fraction": round(supervised / rendered_total, 4) if rendered_total else 0.0,
    }
    return {"stats": stats, "records": records}


def rendering_messages(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Messages as plain role/content dicts for normalization."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def check_duplicates(per_file: dict[str, list[dict[str, Any]]], args: argparse.Namespace,
                     problems: list[Problem]) -> dict[str, Any]:
    """Exact and near-duplicate checks within and across files."""
    exact: dict[str, list[tuple[str, str, int]]] = {}
    for path, records in per_file.items():
        for record in records:
            digest = hashlib.blake2b(record["normalized"].encode("utf-8"),
                                     digest_size=16).hexdigest()
            exact.setdefault(digest, []).append((path, record["id"], record["line"]))

    exact_groups = [group for group in exact.values() if len(group) > 1]
    for group in exact_groups:
        files = {path for path, _, _ in group}
        kind = "exact-duplicate-across-files" if len(files) > 1 else "exact-duplicate"
        where = ", ".join(f"{path}:{line} (id={cid})" for path, cid, line in group)
        problems.append(Problem(kind, f"identical normalized conversation at {where}"))

    near_pairs: list[dict[str, Any]] = []
    candidate_count = 0
    if args.near_dup:
        hashed: dict[tuple[str, str], frozenset[int]] = {}
        signatures: dict[tuple[str, str], tuple[int, ...]] = {}
        for path, records in per_file.items():
            for record in records:
                pieces = shingle_hashes(record["normalized"], args.shingle_size)
                sig = signature(pieces)
                if sig is not None:
                    hashed[(path, record["id"])] = pieces
                    signatures[(path, record["id"])] = sig

        rows = PERMUTATIONS // BANDS
        buckets: dict[tuple[int, bytes], list[tuple[str, str]]] = {}
        for key, sig in signatures.items():
            for band in range(BANDS):
                chunk = sig[band * rows:(band + 1) * rows]
                digest = hashlib.blake2b(
                    repr(chunk).encode("utf-8"), digest_size=8).digest()
                buckets.setdefault((band, digest), []).append(key)

        candidates: set[tuple[tuple[str, str], tuple[str, str]]] = set()
        for members in buckets.values():
            if len(members) < 2:
                continue
            ordered = sorted(members)
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    candidates.add((ordered[i], ordered[j]))
        candidate_count = len(candidates)

        # LSH only proposes; the exact Jaccard decides, so the threshold is not
        # blurred by MinHash estimation noise (about +/-0.04 at 128 permutations).
        for left, right in sorted(candidates):
            score = jaccard(hashed[left], hashed[right])
            if score < args.near_dup_threshold:
                continue
            pair = {"left_file": left[0], "left_id": left[1],
                    "right_file": right[0], "right_id": right[1],
                    "jaccard": round(score, 3)}
            near_pairs.append(pair)
            kind = ("near-duplicate-across-files" if left[0] != right[0]
                    else "near-duplicate")
            problems.append(Problem(
                kind,
                f"{left[0]} id={left[1]} ~ {right[0]} id={right[1]} "
                f"(Jaccard {score:.3f} >= {args.near_dup_threshold})"))

    ids_by_file = {path: {record["id"] for record in records}
                   for path, records in per_file.items()}
    overlaps = []
    paths = sorted(ids_by_file)
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            shared = sorted(ids_by_file[paths[i]] & ids_by_file[paths[j]])
            if shared:
                overlaps.append({"left": paths[i], "right": paths[j], "ids": shared})
                problems.append(Problem(
                    "split-id-overlap",
                    f"{paths[i]} and {paths[j]} share {len(shared)} id(s): "
                    f"{shared[:args.max_report]}"))

    return {
        "method": {
            "normalization": "role-tagged text, whitespace collapsed, lowercased",
            "exact": "blake2b-128 of the normalized conversation",
            "near_duplicate": (
                f"MinHash+LSH candidates ({PERMUTATIONS} permutations, {BANDS} bands x "
                f"{PERMUTATIONS // BANDS} rows) over {args.shingle_size}-word shingles "
                "(character shingles for very short text), scored with an exact Jaccard"
                if args.near_dup else "disabled"
            ),
            "near_duplicate_threshold": args.near_dup_threshold if args.near_dup else None,
            "near_duplicate_candidate_pairs": candidate_count if args.near_dup else None,
        },
        "exact_duplicate_groups": [
            [{"file": path, "id": cid, "line": line} for path, cid, line in group]
            for group in exact_groups
        ],
        "near_duplicate_pairs": near_pairs,
        "split_id_overlaps": overlaps,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for path in args.files:
        if not path.is_file():
            print(f"error: not a file: {path}", file=sys.stderr)
            return 2

    tokenizer = (load_tokenizer(args.tokenizer_dir) if args.tokenizer_dir
                 else load_tokenizer())

    problems: list[Problem] = []
    file_stats = []
    per_file: dict[str, list[dict[str, Any]]] = {}
    for path in args.files:
        result = validate_file(path, tokenizer, args, problems)
        file_stats.append(result["stats"])
        per_file[str(path)] = result["records"]

    duplicates = check_duplicates(per_file, args, problems)

    blocking = [p for p in problems
                if not (args.allow_over_length and p.kind == "over-length")]
    summary = {
        "schema_version": 1,
        "files": file_stats,
        "duplicates": duplicates,
        "settings": {
            "max_seq_len": args.max_seq_len,
            "allow_over_length": args.allow_over_length,
            "shingle_size": args.shingle_size,
            "near_dup": args.near_dup,
            "near_dup_threshold": args.near_dup_threshold,
        },
        "problem_count": len(problems),
        "problems": [p.as_dict() for p in problems],
        "ok": not blocking,
    }

    for stats in file_stats:
        print(f"\n{stats['file']}")
        print(f"  lines {stats['lines']:,}  valid {stats['valid']:,}  "
              f"over-length {stats['over_length']:,}")
        rendered, assistant = stats["rendered_tokens"], stats["assistant_tokens"]
        if rendered.get("count"):
            print(f"  rendered tokens   min {rendered['min']}  median {rendered['median']}  "
                  f"mean {rendered['mean']}  p90 {rendered['p90']}  p99 {rendered['p99']}  "
                  f"max {rendered['max']}  total {rendered['total']:,}")
            print(f"  assistant tokens  min {assistant['min']}  median {assistant['median']}  "
                  f"mean {assistant['mean']}  p90 {assistant['p90']}  p99 {assistant['p99']}  "
                  f"max {assistant['max']}  total {assistant['total']:,}")
            print(f"  supervised fraction (response-only / all non-pad): "
                  f"{stats['supervised_fraction']:.1%}")
            print(f"  by source: {stats['by_source']}")
        if stats["over_length_ids"]:
            shown = stats["over_length_ids"][:args.max_report]
            more = len(stats["over_length_ids"]) - len(shown)
            print(f"  over-length ids: {shown}" + (f" (+{more} more)" if more else ""))

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems[:args.max_report * 5]:
            print(f"  {problem}")
        if len(problems) > args.max_report * 5:
            print(f"  ... {len(problems) - args.max_report * 5} more")
    else:
        print("\nNo problems found.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nSummary written to {args.out}")

    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
