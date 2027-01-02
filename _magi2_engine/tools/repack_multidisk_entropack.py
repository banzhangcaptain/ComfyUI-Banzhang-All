#!/usr/bin/env python3
"""Repack a sharded MAGI-2 EntroPack model into 3-disk slab-interleaved shards.

For every source shard (normally one transformer layer) this writes three safetensors files
on C:, D: and K:.  Slabs are assigned round-robin in ``slab_plan.reading_order`` so the
engine's 8-thread prefetch queue reads adjacent slabs from three different physical NVMe
drives at the same time.

The original model directory is never modified.  New files are written to:
  <base>/d/model-XXXXX-d.safetensors   (base is on D:)
  <disk-c>/model-XXXXX-c.safetensors
  <disk-k>/model-XXXXX-k.safetensors

The new model directory expects directory junctions ``c`` and ``k`` inside ``<base>``
pointing at ``<disk-c>`` and ``<disk-k>``; weight_map entries are relative paths such as
``c/model-00004-c.safetensors`` so the existing loader works without path hacks.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAGE = 4096
CHUNK = 8 << 20
NAME = re.compile(r"block\.layers\.(\d+)\.(.*)\.ep_slab_(\d+)$")


def _is_expert(key: str) -> bool:
    return ".moe_mlp.W_" in key


def _order_key(key: str):
    m = NAME.match(key)
    if not m:
        return None
    return (
        int(m.group(1)),
        _is_expert(key),
        int(m.group(3)) if _is_expert(key) else 0,
        "W_down" in key,
        key,
    )


def _nbytes(info: dict) -> int:
    return int(info["data_offsets"][1]) - int(info["data_offsets"][0])


def read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def assign_groups(keys: list[str], hdr: dict, weights: dict[str, float]) -> tuple[dict[str, list[str]], dict[str, int]]:
    slab_keys = [k for k in keys if _order_key(k) is not None]
    slab_keys.sort(key=_order_key)
    slab_set = set(slab_keys)
    other = sorted(k for k in keys if k not in slab_set)
    groups: dict[str, list[str]] = {"c": [], "d": [], "k": []}
    totals = {"c": 0, "d": 0, "k": 0}
    # Greedy bandwidth-weighted assignment: assign each slab in reading order to the disk
    # whose load/weight ratio is lowest, keeping consecutive slabs spread across all drives.
    for key in slab_keys + other:
        disk = min(("c", "d", "k"), key=lambda d: (totals[d] + 0.5 * _nbytes(hdr[key])) / max(weights[d], 1e-9))
        groups[disk].append(key)
        totals[disk] += _nbytes(hdr[key])
    return groups, totals


def build_layout(src_hdr: dict, keys: list[str]) -> tuple[bytes, int, dict[str, int]]:
    """Build padded page-aligned safetensors header and key -> data offset map."""
    entries: dict[str, dict] = {}
    offsets: dict[str, int] = {}
    off = 0
    for key in keys:
        info = src_hdr[key]
        n = _nbytes(info)
        entries[key] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [off, off + n],
        }
        offsets[key] = off
        off = (off + n + PAGE - 1) // PAGE * PAGE
    header: dict = {}
    md = src_hdr.get("__metadata__")
    if md is not None:
        header["__metadata__"] = md
    header.update(entries)
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    total_hdr_end = ((8 + len(raw) + PAGE - 1) // PAGE) * PAGE
    hdr_len = total_hdr_end - 8
    raw += b" " * (hdr_len - len(raw))
    return struct.pack("<Q", hdr_len) + raw, off, offsets


def _write_one_disk(src: Path, src_data_start: int, src_hdr: dict, keys: list[str], dst: Path) -> None:
    """Write one target shard sequentially (one thread per physical disk)."""
    header_bytes, data_len, offsets = build_layout(src_hdr, keys)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        with src.open("rb", buffering=0) as sf, tmp.open("wb", buffering=0) as df:
            df.write(header_bytes)
            written = 0
            for key in keys:
                info = src_hdr[key]
                start = int(info["data_offsets"][0])
                nbytes = _nbytes(info)
                if nbytes <= 0:
                    continue
                dst_off = offsets[key]
                if dst_off > written:
                    df.write(b"\0" * (dst_off - written))
                    written = dst_off
                sf.seek(src_data_start + start)
                left = nbytes
                while left > 0:
                    chunk = sf.read(min(CHUNK, left))
                    if not chunk:
                        raise EOFError(f"short read in {src} at {start}")
                    df.write(chunk)
                    left -= len(chunk)
                written += nbytes
            if data_len > written:
                df.write(b"\0" * (data_len - written))
            df.flush()
        os.replace(tmp, dst)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def write_source_shards(
    src: Path,
    src_data_start: int,
    src_hdr: dict,
    groups: dict[str, list[str]],
    dst_by_disk: dict[str, Path],
) -> None:
    """Write all three target shards concurrently, one sequential stream per physical disk."""
    with ThreadPoolExecutor(max_workers=max(1, len(dst_by_disk))) as ex:
        futs = [
            ex.submit(_write_one_disk, src, src_data_start, src_hdr, groups[d], dst)
            for d, dst in dst_by_disk.items()
        ]
        for f in futs:
            f.result()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--disk-c", required=True, type=Path)
    p.add_argument("--disk-k", required=True, type=Path)
    p.add_argument("--weights", default="c=0.25,d=0.58,k=0.17",
                   help="relative disk bandwidth shares for c,d,k")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _parse_weights(text: str) -> dict[str, float]:
    out = {}
    for part in text.split(","):
        k, v = part.split("=", 1)
        out[k.strip()] = max(1e-6, float(v))
    if set(out) != {"c", "d", "k"}:
        raise SystemExit("--weights must define c=,d=,k=")
    return out


def main() -> int:
    args = parse_args()
    src_dir: Path = args.source
    base: Path = args.base
    c_dir: Path = args.disk_c
    k_dir: Path = args.disk_k
    weights = _parse_weights(args.weights)
    d_dir = base / "d"
    for p in (base, d_dir, c_dir, k_dir):
        p.mkdir(parents=True, exist_ok=True)
    idx_path = src_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    shard_names = sorted({v for v in weight_map.values()})
    print(f"[repack] source={src_dir} shards={len(shard_names)} keys={len(weight_map)}", flush=True)

    # preflight header scan + exact target size per disk
    plans: list[tuple[Path, int, dict, dict[str, list[str]], dict[str, int]]] = []
    need = {"c": 0, "d": 0, "k": 0}
    for name in shard_names:
        src = src_dir / name
        data_start, hdr = read_header(src)
        keys = [k for k in hdr if k != "__metadata__"]
        groups, totals = assign_groups(keys, hdr, weights)
        plans.append((src, data_start, hdr, groups, totals))
        for d in need:
            if groups[d]:
                need[d] += sum(_nbytes(hdr[k]) for k in groups[d]) + 1_000_000
    free = {d: shutil.disk_usage(p).free for d, p in (("c", c_dir), ("d", d_dir), ("k", k_dir))}
    print("[repack] target bytes GiB:", {d: round(need[d] / (1024 ** 3), 2) for d in "cdk"}, flush=True)
    print("[repack] free GiB:", {d: round(free[d] / (1024 ** 3), 2) for d in "cdk"}, flush=True)
    for d in "cdk":
        if need[d] + 3 * (1024 ** 3) > free[d]:
            raise SystemExit(f"not enough free space on disk {d}: need {need[d]} free {free[d]}")

    new_wm: dict[str, str] = {}
    written_bytes = {"c": 0, "d": 0, "k": 0}
    t_all = time.perf_counter()
    for n, (src, data_start, hdr, groups, totals) in enumerate(plans, 1):
        src_name = src.name
        stem = src_name[:-len(".safetensors")]
        dst_by_disk: dict[str, Path] = {}
        rel_by_disk: dict[str, str] = {}
        for d, root in (("c", c_dir), ("d", d_dir), ("k", k_dir)):
            if not groups[d]:
                continue
            fn = f"{stem}-{d}.safetensors"
            dst_by_disk[d] = root / fn
            rel_by_disk[d] = f"{d}/{fn}" if d != "d" else f"d/{fn}"
            for k in groups[d]:
                new_wm[k] = rel_by_disk[d]
        pending = {d: p for d, p in dst_by_disk.items() if not (p.exists() and not args.overwrite and p.stat().st_size > 0)}
        if pending:
            t0 = time.perf_counter()
            write_source_shards(
                src, data_start, hdr,
                {d: groups[d] for d in pending},
                {d: dst_by_disk[d] for d in pending},
            )
            dt = time.perf_counter() - t0
            layer_bytes = sum(_nbytes(hdr[k]) for d in pending for k in groups[d])
            print(f"[repack] {n:02d}/{len(plans)} {src_name}: {layer_bytes / 1e9:.2f} GB -> {len(pending)} shards {dt:.1f}s", flush=True)
        else:
            print(f"[repack] {n:02d}/{len(plans)} {src_name}: reuse existing", flush=True)
        for d in "cdk":
            written_bytes[d] += sum(_nbytes(hdr[k]) for k in groups[d])

    if set(new_wm) != set(weight_map):
        missing = set(weight_map) - set(new_wm)
        raise SystemExit(f"weight map incomplete: {len(missing)} missing keys")
    new_idx = {"metadata": idx.get("metadata", {}), "weight_map": new_wm}
    out_idx = base / "model.safetensors.index.json"
    tmp_idx = out_idx.with_name(out_idx.name + ".tmp")
    tmp_idx.write_text(json.dumps(new_idx, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_idx, out_idx)
    manifest = {
        "format": "magi2_entropack_v1_multidisk_repack",
        "source": str(src_dir),
        "base": str(base),
        "disk_c": str(c_dir),
        "disk_k": str(k_dir),
        "shards_per_source": 3,
        "keys": len(new_wm),
        "source_shards": len(shard_names),
        "weights": weights,
        "target_bytes_gib": {d: round(written_bytes[d] / (1024 ** 3), 2) for d in "cdk"},
    }
    (base / "multidisk_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[repack] DONE in {time.perf_counter() - t_all:.1f}s; index={out_idx}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
