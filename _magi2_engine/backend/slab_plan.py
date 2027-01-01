"""Where every slab of an EntroPack model lives when the model is larger than the RAM it may use.

Some experts stay on the card and take no RAM. Of the rest, the share that does not fit is read from the disk in every step.
Both are spread evenly over the model: the disk then works during the whole step, while the card calculates. With the ones on
the card together at the beginning, the disk had nothing to do in the first fifth of a step, and the card waited later."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_NAME = re.compile(r"block\.layers\.(\d+)\.(.*)\.ep_slab_(\d+)$")


def is_expert(key: str) -> bool:
    return ".moe_mlp.W_" in key


def reading_order(keys) -> list[str]:
    """The slabs in the order in which a step needs them: layer by layer, the experts last, both parts of one together."""
    found = []
    for key in keys:
        m = _NAME.match(key)
        if m:
            found.append(((int(m[1]), is_expert(key), int(m[3]) if is_expert(key) else 0, "W_down" in key, key), key))
    return [key for _, key in sorted(found)]


@dataclass
class Plan:
    card: set[str] = field(default_factory=set)
    disk: set[str] = field(default_factory=set)


def _layer_and_slab(key: str) -> tuple[int, int]:
    m = _NAME.match(key)
    if not m:
        return (-1, -1)
    return (int(m[1]), int(m[3]))


def make(
    order: list[str],
    size: dict[str, int],
    ram: int,
    card: int,
    hotness: dict[str, float] | None = None,
) -> Plan | None:
    """``None`` if everything fits in RAM.

    When ``hotness`` is provided, preserves the exact per-layer VRAM/RAM/Disk byte quotas
    (keeping cross-layer SSD prefetch pipelining uniform) while placing the hottest
    (W_gate_up, W_down) slab pairs of each layer into VRAM/RAM and the coldest into Disk.
    """
    if sum(size[k] for k in order) <= ram:
        return None
    plan = Plan()
    experts = [k for k in order if is_expert(k)]
    total = sum(size[k] for k in experts)
    if total <= 0:
        return plan
    room, share, owed = card, min(1.0, card / total), 0.0
    for k in experts:
        owed += share * size[k]
        if owed >= size[k] * 0.999 and size[k] <= room:
            plan.card.add(k)
            owed -= size[k]
            room -= size[k]
    rest = [k for k in experts if k not in plan.card]
    need = sum(size[k] for k in rest)
    if not need:
        return plan
    ram_room = ram - sum(size[k] for k in order if not is_expert(k)) - max(size[k] for k in rest)
    left = min(need, max(0, need - ram_room))
    share, owed = left / total, 0.0
    for k in experts:
        owed += share * size[k]  # also for the ones on the card, so that the reads are even over the whole model
        if k not in plan.card and owed >= size[k] * 0.999:
            plan.disk.add(k)
            owed -= size[k]
            left -= size[k]
    for k in reversed(rest):  # rounding must not leave more in RAM than fits
        if left <= 0:
            break
        if k not in plan.disk:
            plan.disk.add(k)
            left -= size[k]

    if not hotness:
        return plan

    # 层内热点优先重分配：严格沿用每层的 VRAM / Disk 字节配额，不破坏跨层磁盘流水线重叠
    layer_card_quota: dict[int, int] = {}
    layer_disk_quota: dict[int, int] = {}
    layer_pairs: dict[int, dict[int, list[str]]] = {}
    for k in experts:
        li, si = _layer_and_slab(k)
        layer_pairs.setdefault(li, {}).setdefault(si, []).append(k)
        if k in plan.card:
            layer_card_quota[li] = layer_card_quota.get(li, 0) + size[k]
        if k in plan.disk:
            layer_disk_quota[li] = layer_disk_quota.get(li, 0) + size[k]

    hot_plan = Plan()
    global_card_left = card
    for li in sorted(layer_pairs):
        pairs = list(layer_pairs[li].items())  # [(slab_idx, [gu_key, dn_key]), ...]
        # 同对共享最高热度，按热度降序、原编号升序稳定排列
        pairs.sort(key=lambda item: (-max((hotness.get(k, 0.0) for k in item[1]), default=0.0), item[0]))

        c_quota = min(layer_card_quota.get(li, 0), global_card_left)
        used_c = 0
        rem_pairs: list[tuple[int, list[str]]] = []
        for si, ks in pairs:
            psz = sum(size[k] for k in ks)
            if used_c + psz <= c_quota and psz <= global_card_left:
                for k in ks:
                    hot_plan.card.add(k)
                used_c += psz
                global_card_left -= psz
            else:
                rem_pairs.append((si, ks))

        # 剩余对从最冷（末尾）起填入该层 disk 配额，最热保留在 RAM
        d_quota = layer_disk_quota.get(li, 0)
        used_d = 0
        for si, ks in reversed(rem_pairs):
            if used_d >= d_quota:
                break
            psz = sum(size[k] for k in ks)
            for k in ks:
                hot_plan.disk.add(k)
            used_d += psz

    # 全局 RAM 硬红线兜底：若因成对对齐导致留在 RAM 的专家超出 ram_room，按全局最冷依次移入 disk
    ram_experts = [k for k in experts if k not in hot_plan.card and k not in hot_plan.disk]
    ram_used = sum(size[k] for k in ram_experts)
    if ram_used > max(0, ram_room):
        # 按热度升序（最冷优先）移出 RAM
        ram_experts.sort(key=lambda k: (hotness.get(k, 0.0), _layer_and_slab(k)))
        for k in ram_experts:
            if ram_used <= max(0, ram_room):
                break
            hot_plan.disk.add(k)
            ram_used -= size[k]

    return hot_plan
