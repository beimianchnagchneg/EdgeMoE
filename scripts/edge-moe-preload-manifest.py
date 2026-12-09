#!/usr/bin/env python3
"""Build an EdgeMoE preload manifest from first-microbatch calibration logs.

Run a fresh driver process with EDGE_MOE_CALIBRATE_FIRST_BATCH=1 for each
representative prompt, saving each run's stderr separately. Use logs from the
same model. Set --per-layer to fit the ordinary slots in the target cache.
"""

import argparse
from collections import Counter
from pathlib import Path

LAYERS = 40
EXPERTS = 256
TOP_K = 8
PREFIX = "[EdgeMoE first-batch counts] "


def read_counts(path):
    rows = []
    batch_size = None
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if not line.startswith(PREFIX):
                continue
            layer, size, *counts = map(int, line[len(PREFIX):].split())
            if (layer != len(rows) or not 2 <= size <= 128 or len(counts) != EXPERTS
                    or (batch_size is not None and size != batch_size)
                    or any(n < 0 or n > size for n in counts) or sum(counts) != size * TOP_K):
                raise ValueError(f"{path}: invalid counts at layer {layer}")
            batch_size = size
            rows.append(counts)
    if len(rows) != LAYERS:
        raise ValueError(f"{path}: expected one first microbatch with {LAYERS} layers, got {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-layer", type=int, required=True, help="maximum ordinary preload slots per layer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("logs", type=Path, nargs="+", help="one driver stderr log per calibration prompt")
    args = parser.parse_args()
    if not 1 <= args.per_layer <= EXPERTS:
        parser.error(f"--per-layer must be between 1 and {EXPERTS}")

    frequency = [Counter() for _ in range(LAYERS)]
    assignments = [Counter() for _ in range(LAYERS)]
    for log in args.logs:
        for layer, counts in enumerate(read_counts(log)):
            observed = {e: count for e, count in enumerate(counts) if count}
            frequency[layer].update(observed.keys())
            assignments[layer].update(observed)

    # An expert is read only once per layer/microbatch, even if many tokens select it.
    manifest = []
    for layer in range(LAYERS):
        ranked = sorted(frequency[layer], key=lambda e: (-frequency[layer][e], -assignments[layer][e], e))
        manifest.extend(f"{layer} {e}\n" for e in ranked[:args.per_layer])
    args.output.write_text("".join(manifest), encoding="ascii")
    print(f"{len(manifest)} slots across {LAYERS} layers from {len(args.logs)} prompts -> {args.output}")


if __name__ == "__main__":
    main()
