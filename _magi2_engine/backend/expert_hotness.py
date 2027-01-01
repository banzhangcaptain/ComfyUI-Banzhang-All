# -*- coding: utf-8 -*-
"""MAGI-2 EntroPack 专家与 Slab 热度自动采集与持久化模块。

零额外显存、无 GPU 同步开销：
- 仅在 CPU 已有的路由计数表上做整数累加；
- 统计每个 64-专家 slab 的命中步数 / 路由 token 数 / 0-token 跳过次数，用于层内热点优先缓存；
- 同步记录每层单专家累计激活 token 数，便于长期观察专家冷热分布（零破坏、不修改原权重）。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

# 运行中的实时采集器注册表（key = profile path 字符串），用于采样中途向前端雷达提供真实实时快照
_LIVE_LOCK = threading.Lock()
_LIVE_TRACKERS: dict[str, "ExpertHotnessTracker"] = {}


def _hotness_store_dir() -> Path:
    """定位可写的用户统计目录，绝不写入模型本体目录。"""
    # 优先放在 ComfyUI/user/default/bz_magi2_hotness
    try:
        import folder_paths  # type: ignore

        get_user = getattr(folder_paths, "get_user_directory", None)
        if callable(get_user):
            base = Path(get_user()) / "default" / "bz_magi2_hotness"
            base.mkdir(parents=True, exist_ok=True)
            return base
    except Exception:
        pass
    # 回退到本插件根目录 _cache/magi2_hotness
    pkg_root = Path(__file__).resolve().parents[2]
    base = pkg_root / "_cache" / "magi2_hotness"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _model_profile_path(model_dir: str | Path) -> Path:
    p = Path(model_dir).expanduser()
    name = p.name or "magi2_entropack"
    safe = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in name)[:48]
    # 使用目录名 + 规范路径摘要区分不同模型副本，避免串台
    sig = hashlib.sha1(str(p.resolve() if p.exists() else p).lower().encode("utf-8")).hexdigest()[:8]
    return _hotness_store_dir() / f"{safe}_{sig}.json"


def _load_profile(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": 1, "runs": 0, "slabs": {}, "experts": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("slabs"), dict):
            data.setdefault("version", 1)
            data.setdefault("runs", 0)
            data.setdefault("experts", {})
            return data
    except Exception:
        pass
    return {"version": 1, "runs": 0, "slabs": {}, "experts": {}}


def get_hotness_summary(model_dir: str | Path) -> dict[str, Any]:
    """只读读取指定 EntroPack 模型的历史热度统计摘要，供节点报告展示。"""
    path = _model_profile_path(model_dir)
    data = _load_profile(path)
    runs = int(data.get("runs", 0) or 0)
    slabs = data.get("slabs", {}) or {}
    experts = data.get("experts", {}) or {}
    total_slabs = len(slabs)
    cold_slabs = 0
    total_hits = 0
    total_skips = 0
    for val in slabs.values():
        if isinstance(val, list) and len(val) >= 3:
            h, _, sk = int(val[0]), int(val[1]), int(val[2])
            total_hits += h
            total_skips += sk
            if sk > h:
                cold_slabs += 1
    total_experts = 0
    zero_experts = 0
    for counts in experts.values():
        if isinstance(counts, list):
            total_experts += len(counts)
            zero_experts += sum(1 for c in counts if int(c) <= 0)
    return {
        "path": str(path),
        "runs": runs,
        "active": runs >= 1 and total_slabs > 0,
        "total_slabs": total_slabs,
        "cold_slabs": cold_slabs,
        "skip_ratio": (total_skips / max(1, total_hits + total_skips)) if (total_hits + total_skips) > 0 else 0.0,
        "total_experts": total_experts,
        "zero_experts": zero_experts,
    }


class ExpertHotnessTracker:
    """单次 EntroPack 采样会话的热度采集器，结束后原子合并落盘。"""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.path = _model_profile_path(self.model_dir)
        self._hist = _load_profile(self.path)
        self._dirty = False
        # 本次会话增量：gu_key -> [hits, tokens, skips]
        self._cur_slabs: dict[str, list[int]] = {}
        # 本次会话单专家增量：layer_str -> list[int]
        self._cur_experts: dict[str, list[int]] = {}
        # 当前 slab 存放层级：gu_key -> 2(显存) / 1(内存) / 0(硬盘)
        self._cur_tiers: dict[str, int] = {}
        self._chunk_experts: int = int(self._hist.get("chunk_experts", 64) or 64)
        self._recorded_calls = 0
        with _LIVE_LOCK:
            _LIVE_TRACKERS[str(self.path)] = self

    def unregister_live(self) -> None:
        with _LIVE_LOCK:
            if _LIVE_TRACKERS.get(str(self.path)) is self:
                _LIVE_TRACKERS.pop(str(self.path), None)

    def set_plan_tiers(
        self,
        card_keys: Any,
        disk_keys: Any,
        order: Any,
        chunk_experts: int = 64,
    ) -> None:
        """记录本次 slab_plan 真实分配结果：2=显存常驻, 1=内存缓存, 0=硬盘直读。"""
        card_set = set(card_keys or ())
        disk_set = set(disk_keys or ())
        tiers: dict[str, int] = {}
        for key in (order or ()):
            if ".W_gate_up." not in key:
                continue
            if key in card_set:
                tiers[key] = 2
            elif key in disk_set:
                tiers[key] = 0
            else:
                tiers[key] = 1
        self._cur_tiers = tiers
        if chunk_experts and int(chunk_experts) > 0:
            self._chunk_experts = int(chunk_experts)

    @property
    def history_runs(self) -> int:
        return int(self._hist.get("runs", 0) or 0)

    def has_history(self) -> bool:
        return self.history_runs >= 1 and bool(self._hist.get("slabs"))

    def hotness_map(self) -> dict[str, float]:
        """返回 W_gate_up 与 W_down 共享的 slab 综合热度分；无历史时返回空 dict。"""
        if not self.has_history():
            return {}
        out: dict[str, float] = {}
        slabs = self._hist.get("slabs", {}) or {}
        for gu_key, val in slabs.items():
            if not isinstance(val, list) or len(val) < 3:
                continue
            hits = float(val[0])
            toks = float(val[1])
            skips = float(val[2])
            # 命中率优先，其次按平均路由 token 密度拉开区分度
            hit_rate = hits / max(1.0, hits + skips)
            avg_toks = toks / max(1.0, hits + skips)
            score = hit_rate * 1_000_000.0 + avg_toks
            out[gu_key] = score
            if ".W_gate_up." in gu_key:
                out[gu_key.replace(".W_gate_up.", ".W_down.")] = score
        return out

    def record_slab(
        self,
        li: int,
        global_expert_start: int,
        gu_key: str,
        slab_counts: list[int],
        slab_tok_total: int,
    ) -> None:
        """零开销记录一个 64-专家 slab 与内部单专家的本次路由激活情况。"""
        self._dirty = True
        self._recorded_calls += 1
        st = self._cur_slabs.get(gu_key)
        if st is None:
            st = [0, 0, 0]
            self._cur_slabs[gu_key] = st
        if slab_tok_total > 0:
            st[0] += 1
            st[1] += int(slab_tok_total)
        else:
            st[2] += 1

        lkey = str(li)
        span = len(slab_counts) if slab_counts else self._chunk_experts
        end_idx = global_expert_start + span
        arr = self._cur_experts.get(lkey)
        if arr is None:
            arr = [0] * end_idx
            self._cur_experts[lkey] = arr
        elif len(arr) < end_idx:
            arr.extend([0] * (end_idx - len(arr)))
        if slab_tok_total > 0 and slab_counts:
            for offset, c in enumerate(slab_counts):
                if c:
                    arr[global_expert_start + offset] += int(c)

    def flush(self) -> dict[str, Any]:
        """将本次会话统计原子合并写入磁盘，返回汇总信息。"""
        if not self._dirty or self._recorded_calls == 0:
            if self._cur_tiers:
                self._hist["tiers"] = dict(self._cur_tiers)
                self._hist["chunk_experts"] = self._chunk_experts
            return get_hotness_summary(self.model_dir)

        hist_slabs = self._hist.setdefault("slabs", {})
        for gu_key, cur in self._cur_slabs.items():
            old = hist_slabs.get(gu_key)
            if isinstance(old, list) and len(old) >= 3:
                old[0] = int(old[0]) + cur[0]
                old[1] = int(old[1]) + cur[1]
                old[2] = int(old[2]) + cur[2]
            else:
                hist_slabs[gu_key] = [cur[0], cur[1], cur[2]]

        hist_exp = self._hist.setdefault("experts", {})
        for lkey, cur_arr in self._cur_experts.items():
            old_arr = hist_exp.get(lkey)
            if isinstance(old_arr, list):
                if len(old_arr) < len(cur_arr):
                    old_arr.extend([0] * (len(cur_arr) - len(old_arr)))
                for i, c in enumerate(cur_arr):
                    if c:
                        old_arr[i] = int(old_arr[i]) + c
            else:
                hist_exp[lkey] = list(cur_arr)

        if self._cur_tiers:
            self._hist["tiers"] = dict(self._cur_tiers)
        self._hist["chunk_experts"] = self._chunk_experts
        self._hist["runs"] = int(self._hist.get("runs", 0) or 0) + 1
        self._hist["version"] = 2

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(self._hist, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(str(tmp_path), str(self.path))
        except Exception as exc:
            print(f"[MAGI2-EntroPack] 专家热度统计写入跳过: {exc}", flush=True)

        self._cur_slabs.clear()
        self._cur_experts.clear()
        self._dirty = False
        return get_hotness_summary(self.model_dir)


def _parse_tier_key(gu_key: str) -> tuple[int, int] | None:
    """解析 block.layers.{L}.mlp.moe_mlp.W_gate_up.ep_slab_{c:03d} -> (L, c)。"""
    parts = gu_key.split(".")
    if len(parts) < 7:
        return None
    try:
        li = int(parts[2])
        tail = parts[-1]
        if not tail.startswith("ep_slab_"):
            return None
        ci = int(tail.split("_")[-1])
        return li, ci
    except Exception:
        return None


def _build_radar_payload(
    experts_map: dict[str, list[int]],
    tiers_map: dict[str, int],
    runs: int,
    chunk_experts: int,
    live: bool,
    path: Path,
) -> dict[str, Any]:
    """将专家计数表与 slab 缓存层级整理为前端 Canvas 可直接绘制的紧凑矩阵。"""
    layer_ids_set: set[int] = set()
    for k in experts_map.keys():
        try:
            layer_ids_set.add(int(k))
        except Exception:
            pass
    parsed_tiers: dict[int, dict[int, int]] = {}
    for gu_key, tval in (tiers_map or {}).items():
        parsed = _parse_tier_key(gu_key)
        if parsed is not None:
            li, ci = parsed
            layer_ids_set.add(li)
            parsed_tiers.setdefault(li, {})[ci] = int(tval)

    layers = sorted(layer_ids_set)
    if not layers:
        return {
            "ok": True,
            "has_data": False,
            "live": live,
            "runs": runs,
            "chunk_experts": chunk_experts,
            "layers": [],
            "experts_per_layer": 0,
            "counts": [],
            "tiers": [],
            "summary": {
                "total": 0,
                "active": 0,
                "zero": 0,
                "vram": 0,
                "ram": 0,
                "disk": 0,
                "active_pct": 0.0,
            },
            "path": str(path),
        }

    # 推导每层专家数（兼容只有 tiers 尚无 counts 的首步瞬间）
    epl = 0
    for arr in experts_map.values():
        if isinstance(arr, list) and len(arr) > epl:
            epl = len(arr)
    for tmap in parsed_tiers.values():
        if tmap:
            epl = max(epl, (max(tmap.keys()) + 1) * max(1, chunk_experts))
    if epl <= 0:
        epl = max(64, chunk_experts)
    n_slabs = max(1, (epl + chunk_experts - 1) // max(1, chunk_experts))

    counts_mat: list[list[int]] = []
    tiers_mat: list[list[int]] = []
    total_exp = 0
    active_exp = 0
    zero_exp = 0
    vram_exp = 0
    ram_exp = 0
    disk_exp = 0

    for li in layers:
        raw_arr = experts_map.get(str(li))
        row = [0] * epl
        if isinstance(raw_arr, list):
            lim = min(epl, len(raw_arr))
            for i in range(lim):
                row[i] = int(raw_arr[i] or 0)
        counts_mat.append(row)

        tmap = parsed_tiers.get(li, {})
        trow = [int(tmap.get(c, 0)) for c in range(n_slabs)]
        tiers_mat.append(trow)

        for i, cnt in enumerate(row):
            total_exp += 1
            if cnt > 0:
                active_exp += 1
            else:
                zero_exp += 1
            ci = min(n_slabs - 1, i // max(1, chunk_experts))
            tv = trow[ci]
            if tv == 2:
                vram_exp += 1
            elif tv == 1:
                ram_exp += 1
            else:
                disk_exp += 1

    return {
        "ok": True,
        "has_data": True,
        "live": live,
        "runs": runs,
        "chunk_experts": chunk_experts,
        "layers": layers,
        "experts_per_layer": epl,
        "counts": counts_mat,
        "tiers": tiers_mat,
        "summary": {
            "total": total_exp,
            "active": active_exp,
            "zero": zero_exp,
            "vram": vram_exp,
            "ram": ram_exp,
            "disk": disk_exp,
            "active_pct": round((active_exp * 100.0) / max(1, total_exp), 1),
        },
        "path": str(path),
    }


def get_radar_snapshot(model_dir: str | Path) -> dict[str, Any]:
    """获取指定模型的专家雷达快照（运行中自动合并实时计数与当前缓存层级）。"""
    path = _model_profile_path(model_dir)
    with _LIVE_LOCK:
        live_tracker = _LIVE_TRACKERS.get(str(path))

    if live_tracker is not None:
        # 合并历史 + 当前会话增量（不修改原对象）
        hist_exp = live_tracker._hist.get("experts", {}) or {}
        merged_exp: dict[str, list[int]] = {
            k: list(v) for k, v in hist_exp.items() if isinstance(v, list)
        }
        for lkey, cur_arr in list(live_tracker._cur_experts.items()):
            cur_copy = list(cur_arr)
            old_arr = merged_exp.get(lkey)
            if old_arr is None:
                merged_exp[lkey] = cur_copy
            else:
                if len(old_arr) < len(cur_copy):
                    old_arr.extend([0] * (len(cur_copy) - len(old_arr)))
                for i, c in enumerate(cur_copy):
                    if c:
                        old_arr[i] = int(old_arr[i]) + int(c)
        tiers_map = dict(live_tracker._cur_tiers) if live_tracker._cur_tiers else dict(live_tracker._hist.get("tiers", {}) or {})
        return _build_radar_payload(
            merged_exp,
            tiers_map,
            runs=int(live_tracker._hist.get("runs", 0) or 0),
            chunk_experts=int(live_tracker._chunk_experts or 64),
            live=True,
            path=path,
        )

    data = _load_profile(path)
    return _build_radar_payload(
        data.get("experts", {}) or {},
        data.get("tiers", {}) or {},
        runs=int(data.get("runs", 0) or 0),
        chunk_experts=int(data.get("chunk_experts", 64) or 64),
        live=False,
        path=path,
    )


def reset_hotness(model_dir: str | Path) -> bool:
    """清空指定模型的历史热度统计文件（绝不触碰模型权重本身）。"""
    path = _model_profile_path(model_dir)
    with _LIVE_LOCK:
        live_tracker = _LIVE_TRACKERS.get(str(path))
        if live_tracker is not None:
            live_tracker._hist = {"version": 2, "runs": 0, "slabs": {}, "experts": {}, "tiers": {}}
            live_tracker._cur_slabs.clear()
            live_tracker._cur_experts.clear()
    try:
        if path.is_file():
            path.unlink()
        return True
    except Exception:
        return False
