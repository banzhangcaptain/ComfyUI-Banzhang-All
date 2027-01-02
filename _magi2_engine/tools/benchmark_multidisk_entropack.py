#!/usr/bin/env python3
"""Validate and benchmark a 3-disk repacked MAGI-2 EntroPack model against the originals.

Reads with EntroPackSlabReader on CPU (pin_memory=False) in the same slab order as a real
step, using the engine's 8-thread prefetch queue.  No GPU memory is used.  This measures the
cold disk read path only, which is what the multi-disk layout is designed to accelerate.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from _magi2_engine.backend import slab_plan  # noqa: E402
from _magi2_engine.backend.entropack_ops import (  # noqa: E402
    EntroPackSlabReader,
    entropack_model_bytes,
    is_entropack_dir,
)

SRC = Path(r"D:\Models\magi2\diffusion_models\entropack_perexpert_2.2b_sharded")
NEW = Path(r"D:\Models\magi2\diffusion_models\entropack_perexpert_2.2b_sharded_3disk")
LAYERS = (2, 10, 20, 30)
PREFETCH = 8


def make_reader(path: Path) -> EntroPackSlabReader:
    return EntroPackSlabReader(
        path,
        device="cpu",
        ram_cache_bytes=0,
        vram_cache_bytes=0,
        pin_memory=False,
        io_threads=8,
        prefetch_ahead=PREFETCH,
        staging_cap_bytes=0,
        enable_ping_pong=False,
        direct_io=True,
    )


def layer_keys(reader: EntroPackSlabReader, layer: int) -> list[str]:
    order = slab_plan.reading_order(reader.weight_map)
    prefix = f"block.layers.{layer}."
    return [k for k in order if k.startswith(prefix)]


def read_layer(reader: EntroPackSlabReader, keys: list[str]) -> float:
    """Read all slabs of a layer with bounded prefetch; returns bytes read."""
    total = 0
    reader.prefetch_slabs(keys[:PREFETCH])
    t0 = time.perf_counter()
    for i, key in enumerate(keys):
        blob = reader._read_slab_cpu(key)
        total += blob.numel() * blob.element_size()
        reader.prefetch_slabs(keys[i + 1 : i + 1 + PREFETCH])
    dt = time.perf_counter() - t0
    print(f"    layer {keys[0].split('.')[2] if keys else '?'}: {total / 1e9:.2f} GB in {dt:.2f}s = {total / dt / 1e9:.2f} GB/s", flush=True)
    return total


def benchmark(label: str, path: Path, layers: tuple[int, ...]) -> tuple[float, float]:
    print(f"\n[{label}] {path}", flush=True)
    print(f"  is_entropack_dir={is_entropack_dir(path)} model_bytes={entropack_model_bytes(path) / 1e9:.2f} GB", flush=True)
    reader = make_reader(path)
    try:
        # warm up with a tiny shard so disk spin-up doesn't pollute the measured layers
        warm = layer_keys(reader, 1)
        if warm:
            read_layer(reader, warm)
        total_bytes = 0.0
        t0 = time.perf_counter()
        for layer in layers:
            keys = layer_keys(reader, layer)
            n = len(keys)
            # Print the target distribution for the first measured layer.
            if layer == layers[0]:
                prefixes: dict[str, int] = {}
                for k in keys:
                    sh = reader.weight_map[k]
                    p = sh.split("/")[0] if "/" in sh else "root"
                    prefixes[p] = prefixes.get(p, 0) + 1
                print(f"  layer {layer} slabs={n} shard_prefixes={prefixes}", flush=True)
            total_bytes += read_layer(reader, keys)
        elapsed = time.perf_counter() - t0
    finally:
        reader.close()
    print(f"  TOTAL {label}: {total_bytes / 1e9:.2f} GB in {elapsed:.2f}s = {total_bytes / elapsed / 1e9:.2f} GB/s", flush=True)
    return total_bytes, elapsed


def verify_reader_paths() -> None:
    print("[verify] shard path resolution through junctions", flush=True)
    reader = make_reader(NEW)
    try:
        by_prefix: dict[str, list[str]] = {"c": [], "d": [], "k": []}
        for k, sh in reader.weight_map.items():
            p = sh.split("/")[0]
            if p in by_prefix and len(by_prefix[p]) < 4:
                by_prefix[p].append(k)
        for prefix, keys in by_prefix.items():
            for k in keys:
                path = reader._base_dir / reader.weight_map[k]
                assert path.is_file(), f"missing {path}"
                print(f"  {prefix}: {reader.weight_map[k]} -> {path} OK", flush=True)
                break
        # byte-exact comparison against source for a handful of slabs from each disk
        src = make_reader(SRC)
        new = make_reader(NEW)
        try:
            checked = 0
            for prefix in "cdk":
                for k in by_prefix[prefix]:
                    # pick keys small enough to read pairwise quickly
                    info = src._open_shard(src.weight_map[k])[2][k]
                    nbytes = info["data_offsets"][1] - info["data_offsets"][0]
                    if nbytes > 80 << 20:
                        continue
                    a = src._read_slab_cpu(k)
                    b = new._read_slab_cpu(k)
                    if not torch.equal(a, b):
                        raise SystemExit(f"BYTE MISMATCH {k} ({prefix})")
                    h = hashlib.sha256(a.numpy().tobytes()).hexdigest()[:12]
                    print(f"  bytes match {prefix}: {k} ({nbytes / 1e6:.1f} MB, sha={h})", flush=True)
                    checked += 1
                    break
            if checked != 3:
                raise SystemExit(f"only checked {checked} keys")
        finally:
            src.close()
            new.close()
    finally:
        reader.close()


def main() -> int:
    verify_reader_paths()
    n1, t1 = benchmark("ORIGINAL single-disk", SRC, LAYERS)
    n2, t2 = benchmark("3-DISK interleaved", NEW, LAYERS)
    print(
        f"\n[SUMMARY] same {n1 / 1e9:.2f} GB: original {t1:.2f}s ({n1 / t1 / 1e9:.2f} GB/s) -> "
        f"3-disk {t2:.2f}s ({n2 / t2 / 1e9:.2f} GB/s), disk-read speedup = {t1 / t2:.2f}x",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
