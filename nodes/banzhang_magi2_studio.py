# -*- coding: utf-8 -*-
"""
🎬 MAGI-2 全能音视频引擎（BanZhang_MAGI2Studio）
面向 1000+ 不同 NVIDIA 显卡 / 内存 / 硬盘设备的傻瓜式一体化 MAGI-2 节点。
复用官方 MAGI-2-ComfyUI 引擎（不修改第三方插件），融合：
- 千卡自适应显存/内存/注意力/直读调度
- 全模型自定义选择 + 外部目录扫描
- 自定义时长滑块 + 帧率预设(12.5/25)与手动输入
- 完整保留官方 40 层实时进度、Shifted Euler 双曲线与 Live Preview 画面预览
"""

import gc
import importlib
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import torch

from ..core.magi2_adaptive import (
    check_magi2_runtime_env,
    compute_adaptive_plan,
    ensure_entropack_runtime,
    ensure_magi2_base_deps,
    import_official_magi2,
    probe_hardware,
    scan_all_models,
)
from ..core.magi2_rack_bridge import resolve_rack_bindings

DEFAULT_CONFIG = {
    "mode": "t2v",
    "prompt": "雨夜霓虹街头的赛博朋克咖啡馆，镜头缓缓推进，温暖灯光倒映在湿润地面，伴随细雨声与轻柔爵士钢琴。",
    "aspect": "16:9",
    "width": 640,
    "height": 352,
    "seconds": 5,
    "fps_mode": "12.5",
    "fps": 12.5,
    "speed_preset": "fast8",
    "steps": 8,
    "seed": -1,
    "strategy": "balanced",
    "extra_dir": "",
    "model": "",
    "lora": "none",
    "lora_strength": 1.0,
    "skip_layers": "auto",
    "text_encoder": "auto",
    "video_decoder": "auto",
    "audio_decoder": "auto",
    "i2v_vae": "auto",
    "audio_stats": "auto",
    "manual_hw": False,
    "vram_preset": "Manual",
    "vram_cache_gb": 0.0,
    "ram_cache_gb": 0.0,
    "experts_per_batch": 64,
    "token_chunk": 1024,
    "tile_size": -1,
    "attention_backend": "Auto",
    "entropack_compute": "Auto",
    "sampler_name": "unipc2_bh2_logsnr",
    "scheduler": "magi2_shifted",
    "speed_mode": "Exact",
    "top_k": 8,
    "video_shift": 7.0,
    "audio_shift": 3.0,
    "preview_step": 0,
    "direct_io": True,
    "prefetch": True,
    "fast_grouped_mm": True,
    "save_resume_checkpoint": False,
    "batch_size": 1,
    "spark_keep_percent": 30.0,
    "grow": "Off",
    "refiner_enable": False,
    "refiner_model": "auto",
    "refiner_lora": "auto",
    "refiner_size": "Trained size (about 2.1x)",
    "refiner_noise": 220,
    "rack_first_frame_slot": "auto",
    "rack_ref_image_slot": "auto",
    "rack_guide_audio_slot": "auto",
    "rack_strip_tags": True,
}

# 注册 HTTP 接口（遵守单路径单 method 铁律）
try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/bz_magi2/probe")
    async def bz_magi2_probe(request):
        q = request.rel_url.query
        extra_dir = (q.get("extra_dir") or "").strip().strip('"').strip("'").strip()
        strategy = (q.get("strategy") or "balanced").strip()
        try:
            width = int(float(q.get("width") or 640))
        except Exception:
            width = 640
        try:
            height = int(float(q.get("height") or 352))
        except Exception:
            height = 352
        try:
            seconds = max(0, min(30, int(round(float(q.get("seconds") or 5)))))
        except Exception:
            seconds = 5
        try:
            fps = float(q.get("fps") or 12.5)
        except Exception:
            fps = 12.5
        try:
            batch_size = max(1, int(float(q.get("batch_size") or 1)))
        except Exception:
            batch_size = 1
        model_hint = str(q.get("model") or "").strip().strip('"').strip("'").strip()
        hw_only = str(q.get("hw_only") or "").strip() in ("1", "true", "yes")

        hw = probe_hardware(extra_dir=extra_dir)
        if hw_only:
            is_ep = _detect_is_entropack(model_hint)
            plan = compute_adaptive_plan(
                hw,
                strategy=strategy,
                width=width,
                height=height,
                seconds=seconds,
                fps=fps,
                batch_size=1,
                is_entropack=is_ep,
            )
            return web.json_response({
                "ok": True,
                "hw_only": True,
                "hw": hw,
                "plan": plan,
            })

        models = scan_all_models(extra_dir=extra_dir)
        eff_model_hint = model_hint or (models.get("defaults") or {}).get("model", "")
        is_ep = _detect_is_entropack(eff_model_hint)
        plan = compute_adaptive_plan(
            hw,
            strategy=strategy,
            width=width,
            height=height,
            seconds=seconds,
            fps=fps,
            batch_size=1,
            is_entropack=is_ep,
        )

        samplers = ["unipc2_bh2_logsnr", "unipc2_bh2_shifted", "euler", "euler_ancestral", "heun", "dpm_2", "lms", "dpmpp_2m", "uni_pc"]
        schedulers = ["magi2_shifted", "simple", "normal", "karras", "sgm_uniform", "beta"]
        try:
            mods = import_official_magi2()
            sampler_cls = getattr(mods["nodes"], "MAGI2Sampler", None)
            if sampler_cls is not None:
                in_types = sampler_cls.INPUT_TYPES()
                req = in_types.get("required", {})
                if "sampler_name" in req and isinstance(req["sampler_name"][0], (list, tuple)):
                    samplers = list(req["sampler_name"][0])
                if "scheduler" in req and isinstance(req["scheduler"][0], (list, tuple)):
                    schedulers = list(req["scheduler"][0])
        except Exception:
            pass

        return web.json_response({
            "ok": True,
            "hw": hw,
            "plan": plan,
            "models": models,
            "samplers": samplers,
            "schedulers": schedulers,
        })

    @PromptServer.instance.routes.post("/bz_magi2/free_vram")
    async def bz_magi2_free_vram(request):
        _deep_release_magi2_memory(drop_kept_ram=True, trim_ws=True, unload_comfy_models=True)
        hw = probe_hardware()
        return web.json_response({"ok": True, "hw": hw})

    @PromptServer.instance.routes.get("/bz_magi2/expert_radar")
    async def bz_magi2_expert_radar(request):
        q = request.rel_url.query
        extra_dir = str(q.get("extra_dir") or "").strip()
        model_hint = str(q.get("model") or "").strip()
        model_path = _resolve_radar_model_path(extra_dir, model_hint)
        if not model_path:
            return web.json_response({
                "ok": True,
                "has_data": False,
                "live": False,
                "runs": 0,
                "layers": [],
                "experts_per_layer": 0,
                "counts": [],
                "tiers": [],
                "summary": {"total": 0, "active": 0, "zero": 0, "vram": 0, "ram": 0, "disk": 0, "active_pct": 0.0},
            })
        try:
            from .._magi2_engine.backend.expert_hotness import get_radar_snapshot
            snap = get_radar_snapshot(model_path)
            snap["model_name"] = Path(model_path).name
            return web.json_response(snap)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @PromptServer.instance.routes.post("/bz_magi2/expert_radar_clear")
    async def bz_magi2_expert_radar_clear(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        extra_dir = str((body or {}).get("extra_dir") or "").strip()
        model_hint = str((body or {}).get("model") or "").strip()
        model_path = _resolve_radar_model_path(extra_dir, model_hint)
        cleared = False
        if model_path:
            try:
                from .._magi2_engine.backend.expert_hotness import reset_hotness
                cleared = reset_hotness(model_path)
            except Exception:
                cleared = False
        return web.json_response({"ok": True, "cleared": cleared})

except Exception as _route_err:
    print("[班长·MAGI-2全能引擎] HTTP 路由注册跳过:", _route_err)


def _resolve_radar_model_path(extra_dir: str, model_hint: str) -> str:
    """将前端传入的模型选择解析为真实本地路径，用于查询/清空对应模型的专家雷达统计。"""
    hint = str(model_hint or "").strip().strip('"').strip("'").strip()
    if hint and hint != "auto" and _is_existing_path(hint):
        return str(Path(hint).expanduser())
    try:
        models = scan_all_models(extra_dir=extra_dir)
        items = models.get("model") or []
        if hint and hint != "auto":
            for it in items:
                val = str(it.get("value") or "")
                lbl = str(it.get("label") or "")
                if val == hint or Path(val).name == hint or hint in lbl:
                    if _is_existing_path(val):
                        return str(Path(val).expanduser())
        # 尝试匹配默认模型
        def_val = str((models.get("defaults") or {}).get("model") or "")
        if def_val and _is_existing_path(def_val):
            return str(Path(def_val).expanduser())
        # 兜底取第一个本地存在的模型
        for it in items:
            val = str(it.get("value") or "")
            if val and _is_existing_path(val):
                return str(Path(val).expanduser())
    except Exception:
        pass
    try:
        mods = import_official_magi2()
        discovered = mods["paths"].discover_models("model") or {}
        if hint and hint in discovered:
            return str(discovered[hint])
        for p in discovered.values():
            return str(p)
    except Exception:
        pass
    return ""


def _deep_release_magi2_memory(
    drop_kept_ram: bool = False,
    trim_ws: bool = True,
    unload_comfy_models: bool = False,
) -> None:
    """按严格物理释放顺序回收 MAGI-2 锁页内存、CuPy 内存池、显存与 Windows 工作集。"""
    if drop_kept_ram:
        for _mname, _mod in list(sys.modules.items()):
            if _mod is not None and (_mname == "kept_ram" or _mname.endswith(".kept_ram")):
                _drop_fn = getattr(_mod, "drop", None)
                if callable(_drop_fn):
                    try:
                        _drop_fn()
                    except Exception:
                        pass
    try:
        import comfy.model_management as mm
        if unload_comfy_models:
            mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    # 双次 GC：打破层 hook 循环引用，促使 weakref.finalize（VirtualFree/cudaHostUnregister）立即触发
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass
        # 归还 PyTorch CachingHostAllocator 囤积的锁页内存（empty_cache 不释放 host pinned）
        try:
            if hasattr(torch._C, "_host_emptyCache"):
                torch._C._host_emptyCache()
        except Exception:
            pass
    # 归还 CuPy 独立 GPU 池与锁页内存池（仅在已导入时清理，不触发额外导入）
    cp = sys.modules.get("cupy")
    if cp is not None:
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    # Windows 惰性工作集收缩：促使系统立即回收已释放的空闲物理页
    if trim_ws and os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            handle = k32.GetCurrentProcess()
            try:
                k32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
            except Exception:
                pass
            try:
                psapi = ctypes.windll.psapi
                psapi.EmptyWorkingSet(handle)
            except Exception:
                pass
        except Exception:
            pass


def _is_existing_path(val):
    if not val or val in ("auto", "none", "Auto", "None"):
        return False
    try:
        return Path(str(val)).expanduser().exists()
    except Exception:
        return False


def _detect_is_entropack(model_sel):
    """优先调用底层 entropack_ops.is_entropack_dir 真实识别 EntroPack 模型，辅以文件名兜底。"""
    if not model_sel:
        return False
    s = str(model_sel).strip().strip('"').strip("'").strip()
    if not s:
        return False
    try:
        from .._magi2_engine.backend.entropack_ops import is_entropack_dir
        p = Path(s).expanduser()
        if p.exists() and is_entropack_dir(p):
            return True
    except Exception:
        pass
    return "entropack" in Path(s).name.lower()


def _is_placeholder_black_frame(img):
    """识别上游媒体架取帧节点在空槽时输出的 64x64 全黑占位图，避免误触发 I2V/R2V。"""
    if img is None:
        return False
    try:
        if hasattr(img, "ndim") and img.ndim == 4:
            if int(img.shape[0]) == 1 and int(img.shape[1]) == 64 and int(img.shape[2]) == 64:
                if float(img.abs().max().item()) == 0.0:
                    return True
    except Exception:
        pass
    return False


def _resolve_component_sel(kind, raw_sel, models_info, paths_mod):
    """将 'auto' 解析为真实组件：若用户指定了有效外部目录且扫到对应组件，优先使用外部目录，否则回退 ComfyUI 默认目录。"""
    sel = str(raw_sel or "auto").strip().strip('"').strip("'").strip() or "auto"
    if sel != "auto":
        if _is_existing_path(sel):
            return sel
        # 若不是现存绝对路径，检查是否仍在默认目录中；找不到则回退 auto 逻辑
        try:
            if sel in (paths_mod.discover_models(kind) or {}):
                return sel
        except Exception:
            pass
        # 尝试按文件名匹配外部目录已扫到的项
        ext_fb_any = (models_info.get("ext_fallbacks") or {}).get(kind, "")
        if ext_fb_any and _is_existing_path(ext_fb_any):
            return ext_fb_any
        return sel

    ext_fb = (models_info.get("ext_fallbacks") or {}).get(kind, "")
    if models_info.get("extra_dir_valid") and ext_fb and _is_existing_path(ext_fb):
        return ext_fb

    try:
        discovered = paths_mod.discover_models(kind)
        if discovered:
            if kind == "text_encoder":
                return "auto"
            choices = paths_mod.choices_for(kind)
            if choices:
                return choices[0]
    except Exception:
        pass
    if ext_fb and _is_existing_path(ext_fb):
        return ext_fb
    return "auto"


def _merge_config(raw_json):
    cfg = dict(DEFAULT_CONFIG)
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                cfg.update(parsed)
        except Exception:
            pass
    return cfg


_STAGE_TIMES_LOCK = threading.Lock()
_STAGE_TIMES_KEEP = 30


def _stage_times_file() -> Path:
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_user_directory()) / "magi2_stage_times.json"
    except Exception:
        return Path.home() / ".cache" / "magi2_stage_times.json"


def _load_stage_times() -> dict:
    try:
        data = json.loads(_stage_times_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_stage_times_entries(entries: list) -> None:
    if not entries:
        return
    try:
        with _STAGE_TIMES_LOCK:
            data = _load_stage_times()
            for bucket, row in entries:
                cur = data.get(bucket)
                if not isinstance(cur, list):
                    cur = []
                cur.append(row)
                data[bucket] = cur[-_STAGE_TIMES_KEEP:]
            path = _stage_times_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
    except OSError:
        pass


def _calc_latent_frames(seconds: float, fps: float) -> int:
    if seconds <= 0:
        return 1
    return max(1, -(-(round(seconds * fps) - 1) // 4) + 1)


def _median_recent(rows: list, key: str = "sec", take: int = 3):
    vals = []
    for r in reversed(rows):
        if isinstance(r, dict):
            v = r.get(key)
            if isinstance(v, (int, float)) and v > 0:
                vals.append(float(v))
                if len(vals) >= take:
                    break
    if not vals:
        return None
    vals.sort()
    mid = len(vals) // 2
    return vals[mid] if (len(vals) % 2 == 1) else (vals[mid - 1] + vals[mid]) / 2.0


def _scaled_nearest_sec(rows: list, work: float, work_key: str, min_sec: float = 1.0):
    cands = [
        r for r in rows
        if isinstance(r, dict)
        and isinstance(r.get("sec"), (int, float))
        and r["sec"] > 0
        and isinstance(r.get(work_key), (int, float))
        and r[work_key] > 0
    ]
    if not cands or work <= 0:
        return None
    # Fit an affine workload model when two or more workload buckets exist; otherwise scale
    # the nearest measured row (keeps behaviour unchanged for one-point histories).
    buckets: dict[float, list[float]] = {}
    for r in cands:
        w = float(r[work_key])
        buckets.setdefault(w, []).append(float(r["sec"]))
    pts = sorted(
        (w, vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2.0)
        for w, vals in ((w, sorted(vs)) for w, vs in buckets.items())
    )
    if len(pts) >= 2:
        n = len(pts)
        sx = sum(x for x, _ in pts)
        sy = sum(y for _, y in pts)
        sxx = sum(x * x for x, _ in pts)
        sxy = sum(x * y for x, y in pts)
        den = n * sxx - sx * sx
        if den > 0:
            slope = (n * sxy - sx * sy) / den
            intercept = (sy - slope * sx) / n
            if slope > 0:
                pred = intercept + slope * work
                lo = min(y for _, y in pts) * 0.5
                hi = max(y for _, y in pts) * max(1.0, work / max(x for x, _ in pts)) * 1.5
                return max(min_sec, max(lo, min(pred, hi)))
    near = min(reversed([r for r in cands if isinstance(r.get(work_key), (int, float))]),
               key=lambda r: abs(1.0 - float(r[work_key]) / work))
    ratio = work / float(near[work_key])
    ratio = max(0.25, min(4.0, ratio))
    return max(min_sec, float(near["sec"]) * ratio)


class _FullRunTracker:
    """跟踪整条视频生成（编码 / 采样 / 精修 / 解码）的真实耗时与全流程预计剩余时间。"""

    def __init__(
        self,
        unique_id,
        monitor_mod,
        t0: float,
        width: int,
        height: int,
        seconds: float,
        fps: float,
        steps: int,
        speed_mode: str,
        model_name: str,
        refiner_enable: bool,
        has_ref: bool,
        refiner_size_mode: str = "Trained size (about 2.1x)",
        refiner_mod=None,
        times_mod=None,
    ):
        self.unique_id = unique_id
        self.monitor_mod = monitor_mod
        self.t0 = float(t0)
        self.width = int(width)
        self.height = int(height)
        self.seconds = float(seconds)
        self.fps = float(fps)
        self.steps = int(steps)
        self.speed_mode = str(speed_mode or "Exact")
        self.model_name = str(model_name or "")
        self.refiner_enable = bool(refiner_enable)
        self.has_ref = bool(has_ref)
        self.times_mod = times_mod
        self.emit_enabled = unique_id is not None and monitor_mod is not None

        # 推导最终输出规格（开启 Refiner 时输出分辨率与帧率均放大）
        self.out_w = int(width)
        self.out_h = int(height)
        self.out_fps = float(fps)
        if self.refiner_enable:
            if refiner_size_mode == "Exactly 2x":
                self.out_w, self.out_h = self.width * 2, self.height * 2
            elif refiner_mod is not None and hasattr(refiner_mod, "trained_size"):
                try:
                    self.out_w, self.out_h = refiner_mod.trained_size(self.width, self.height)
                except Exception:
                    self.out_w, self.out_h = self.width * 2, self.height * 2
            else:
                self.out_w, self.out_h = self.width * 2, self.height * 2
            self.out_fps = float(fps) * 2.0

        self.store = _load_stage_times()
        self.durations = {}
        self._pending_records = []
        self._cur_stage = "prepare"
        self._stage_t0 = self.t0
        self._recompute_estimates()

    def _work_metrics(self):
        out_frames = 1 if self.seconds <= 0 else max(1, round(self.seconds * self.out_fps))
        out_px_frames = float(self.out_w * self.out_h * out_frames)
        out_lat_t = _calc_latent_frames(self.seconds, self.out_fps)
        ref_work = float(out_lat_t * max(1, self.out_w // 16) * max(1, self.out_h // 16))
        return out_px_frames, ref_work

    def _recompute_estimates(self):
        out_px_frames, ref_work = self._work_metrics()
        self._out_px_frames = out_px_frames
        self._ref_work = ref_work

        # 1. 文本编码
        te_bucket = "encode_text_ref" if self.has_ref else "encode_text_plain"
        te_est = _median_recent(self.store.get(te_bucket, []))
        if te_est is None:
            self._encode_text_eta = 95.0 if self.has_ref else 65.0
            self._encode_text_is_est = True
        else:
            self._encode_text_eta = te_est
            self._encode_text_is_est = False

        # 2. 采样（直接复用官方 times.py 历史记录）
        self._sample_prior_eta = None
        if self.times_mod is not None and self.model_name:
            try:
                tok = self.times_mod.tokens(self.width, self.height, self.seconds, self.fps)
                est = self.times_mod.estimate(self.model_name, self.speed_mode, tok, 1, self.steps)
                if est is not None and est > 0:
                    self._sample_prior_eta = float(est)
            except Exception:
                self._sample_prior_eta = None

        # 3. Refiner（纯文本重编码 + 1步放大精修）
        if self.refiner_enable:
            rt_est = _median_recent(self.store.get("refiner_text", []))
            if rt_est is None:
                self._refiner_text_eta = 8.0
                self._refiner_text_is_est = True
            else:
                self._refiner_text_eta = rt_est
                self._refiner_text_is_est = False

            r_est = _scaled_nearest_sec(self.store.get("refiner", []), ref_work, "ref_work", min_sec=10.0)
            if r_est is None:
                # 首次无本地记录时的保守工作量估算，界面会明确标注“估算”
                self._refiner_eta = max(25.0, ref_work * 0.0018)
                self._refiner_is_est = True
            else:
                self._refiner_eta = r_est
                self._refiner_is_est = False
        else:
            self._refiner_text_eta = 0.0
            self._refiner_text_is_est = False
            self._refiner_eta = 0.0
            self._refiner_is_est = False

        # 4. 解码（视频 + 立体声音频 VAE）
        d_est = _scaled_nearest_sec(self.store.get("decode", []), out_px_frames, "out_px_frames", min_sec=4.0)
        if d_est is None:
            self._decode_eta = max(8.0, (out_px_frames / 1000.0) * 0.00045 + 6.0)
            self._decode_is_est = True
        else:
            self._decode_eta = d_est
            self._decode_is_est = False

    def set_output_dims(self, out_w: int, out_h: int, out_fps: float):
        if int(out_w) != self.out_w or int(out_h) != self.out_h or abs(float(out_fps) - self.out_fps) > 1e-3:
            self.out_w = int(out_w)
            self.out_h = int(out_h)
            self.out_fps = float(out_fps)
            self._recompute_estimates()

    def post_sampling_eta(self):
        total = self._refiner_text_eta + self._refiner_eta + self._decode_eta
        is_est = bool(self._decode_is_est or self._refiner_is_est or self._refiner_text_is_est)
        return float(total), is_est

    def _build_breakdown(self, sample_eta=None, refiner_eta=None, decode_eta=None, encode_eta=None):
        parts = []
        if encode_eta is not None and encode_eta > 0.5:
            parts.append("编码约 {}".format(self._fmt_short(encode_eta)))
        if sample_eta is not None and sample_eta > 0.5:
            parts.append("采样 {}".format(self._fmt_short(sample_eta)))
        elif sample_eta is None and self._cur_stage in ("prepare", "encode_ref", "encode_text", "latent"):
            parts.append("采样待测速")
        eff_ref = (self._refiner_text_eta + self._refiner_eta) if refiner_eta is None else float(refiner_eta)
        if self.refiner_enable and eff_ref > 0.5:
            parts.append("精修{} {}".format("约" if self._refiner_is_est else "", self._fmt_short(eff_ref)).replace("  ", " "))
        eff_dec = self._decode_eta if decode_eta is None else float(decode_eta)
        if eff_dec > 0.5:
            parts.append("解码{} {}".format("约" if self._decode_is_est else "", self._fmt_short(eff_dec)).replace("  ", " "))
        return " + ".join(parts)

    @staticmethod
    def _fmt_short(sec: float) -> str:
        s = max(0.0, float(sec))
        if s < 60.0:
            return "{:.0f}s".format(s)
        total = int(round(s))
        return "{}分{}秒".format(total // 60, total % 60)

    def _emit_raw(self, **data):
        if not self.emit_enabled:
            return
        try:
            payload = dict(data)
            payload.setdefault("is_studio", True)
            payload.setdefault("refiner_enabled", self.refiner_enable)
            payload.setdefault("elapsed_total_s", round(time.time() - self.t0, 1))
            self.monitor_mod.notify(self.unique_id, **payload)
        except Exception:
            pass

    def enter_stage(self, stage: str, label: str = ""):
        self._cur_stage = stage
        self._stage_t0 = time.time()
        post_eta, post_est = self.post_sampling_eta()
        eta_total = None
        is_est = post_est
        encode_rem = None
        sample_rem = None
        ref_rem = self._refiner_text_eta + self._refiner_eta if self.refiner_enable else 0.0
        dec_rem = self._decode_eta

        if stage in ("prepare", "encode_ref", "encode_text", "latent"):
            if stage in ("prepare", "encode_ref", "encode_text"):
                encode_rem = self._encode_text_eta
                is_est = is_est or self._encode_text_is_est
            else:
                encode_rem = 0.0
            sample_rem = self._sample_prior_eta
            if sample_rem is not None:
                eta_total = max(0.0, encode_rem + sample_rem + post_eta)
            else:
                eta_total = None
                is_est = True
        elif stage == "refiner_text":
            eta_total = max(0.0, self._refiner_text_eta + self._refiner_eta + self._decode_eta)
        elif stage == "refiner":
            eta_total = max(0.0, self._refiner_eta + self._decode_eta)
            ref_rem = self._refiner_eta
        elif stage == "decode":
            eta_total = max(0.0, self._decode_eta)
            ref_rem = 0.0
            is_est = bool(self._decode_is_est)

        self._emit_raw(
            phase="stage",
            stage=stage,
            label=label,
            steps=self.steps,
            eta_total_s=round(eta_total, 1) if eta_total is not None else None,
            eta_s=round(eta_total, 1) if eta_total is not None else None,
            eta_is_est=bool(is_est),
            stage_eta_s=round(
                encode_rem if stage in ("prepare", "encode_ref", "encode_text")
                else (self._refiner_text_eta if stage == "refiner_text"
                      else (self._refiner_eta if stage == "refiner" else self._decode_eta)),
                1,
            ),
            breakdown=self._build_breakdown(
                sample_eta=sample_rem if stage in ("prepare", "encode_ref", "encode_text", "latent") else 0.0,
                refiner_eta=ref_rem,
                decode_eta=dec_rem,
                encode_eta=encode_rem,
            ),
        )

    def end_stage(self, stage: str, elapsed_s=None):
        sec = float(elapsed_s) if elapsed_s is not None else max(0.0, time.time() - self._stage_t0)
        self.durations[stage] = sec
        if stage == "encode_text" and sec > 1.0:
            bucket = "encode_text_ref" if self.has_ref else "encode_text_plain"
            self._pending_records.append((bucket, {"sec": round(sec, 2), "has_ref": self.has_ref}))
        elif stage == "refiner_text" and sec > 0.2:
            self._pending_records.append(("refiner_text", {"sec": round(sec, 2)}))
        elif stage == "refiner" and sec > 1.0:
            self._pending_records.append(("refiner", {"sec": round(sec, 2), "ref_work": round(self._ref_work, 1)}))
        elif stage == "decode" and sec > 0.5:
            self._pending_records.append(("decode", {"sec": round(sec, 2), "out_px_frames": round(self._out_px_frames, 1)}))

    def emit_refiner_progress(self, cur: int, total: int, elapsed_r: float):
        if not self.emit_enabled or total <= 0:
            return
        layer_num = ((max(1, cur) - 1) % 40) + 1
        tiles = max(1, (total + 39) // 40)
        tile_idx = min(tiles, ((max(1, cur) - 1) // 40) + 1)
        if cur >= 2 and elapsed_r > 0.5:
            ref_rem = max(0.0, (elapsed_r / float(cur)) * float(max(0, total - cur)))
            ref_est = False
        else:
            ref_rem = max(0.0, self._refiner_eta - elapsed_r)
            ref_est = self._refiner_is_est
        eta_total = ref_rem + self._decode_eta
        is_est = bool(ref_est or self._decode_is_est)
        v_cur, v_peak = self.monitor_mod.gpu_vram_gb()
        self._emit_raw(
            phase="stage",
            stage="refiner",
            cur=int(cur),
            total=int(total),
            layer=int(layer_num),
            tile=int(tile_idx),
            tiles=int(tiles),
            eta_total_s=round(eta_total, 1),
            eta_s=round(eta_total, 1),
            eta_is_est=is_est,
            vram_cur_gb=v_cur,
            vram_peak_gb=v_peak,
            breakdown=self._build_breakdown(sample_eta=0.0, refiner_eta=ref_rem, decode_eta=self._decode_eta),
        )

    def intercept_monitor(self, payload: dict) -> dict:
        phase = payload.get("phase")
        now = time.time()
        elapsed_total = round(now - self.t0, 1)
        payload["is_studio"] = True
        payload["elapsed_total_s"] = elapsed_total
        payload["refiner_enabled"] = self.refiner_enable

        if phase in ("start", "running", "done"):
            self._cur_stage = "sampling"
            post_eta, post_est = self.post_sampling_eta()
            payload["stage"] = "sampling"
            payload["post_eta_s"] = round(post_eta, 1)
            payload["eta_is_est"] = bool(post_est)
            sample_eta = payload.get("eta_s")
            if phase == "start":
                sample_eta = self._sample_prior_eta
                if sample_eta is not None:
                    eta_total = max(0.0, float(sample_eta) + post_eta)
                    payload["sample_eta_s"] = round(float(sample_eta), 1)
                    payload["eta_total_s"] = round(eta_total, 1)
                    payload["eta_s"] = round(eta_total, 1)
                else:
                    payload["sample_eta_s"] = None
                    payload["eta_total_s"] = None
                    payload["eta_is_est"] = True
                payload["breakdown"] = self._build_breakdown(sample_eta=sample_eta)
            elif phase == "running":
                if isinstance(sample_eta, (int, float)) and sample_eta >= 0:
                    eta_total = max(0.0, float(sample_eta) + post_eta)
                    payload["sample_eta_s"] = round(float(sample_eta), 1)
                    payload["eta_total_s"] = round(eta_total, 1)
                    payload["eta_s"] = round(eta_total, 1)
                    payload["breakdown"] = self._build_breakdown(sample_eta=float(sample_eta))
                else:
                    payload["sample_eta_s"] = None
                    payload["eta_total_s"] = None
                    payload["eta_is_est"] = True
                    payload["breakdown"] = self._build_breakdown(sample_eta=None)
            elif phase == "done":
                self.durations["sampling"] = float(payload.get("elapsed_s") or 0.0)
                eta_total = max(0.0, post_eta)
                payload["sample_eta_s"] = 0.0
                payload["eta_total_s"] = round(eta_total, 1)
                payload["eta_s"] = round(eta_total, 1)
                payload["breakdown"] = self._build_breakdown(sample_eta=0.0)
        return payload

    def finish(self, elapsed_total: float):
        _save_stage_times_entries(self._pending_records)
        self._pending_records = []
        encode_s = float(self.durations.get("encode_ref", 0.0)) + float(self.durations.get("encode_text", 0.0))
        sampling_s = float(self.durations.get("sampling", 0.0))
        refiner_s = float(self.durations.get("refiner_text", 0.0)) + float(self.durations.get("refiner", 0.0))
        decode_s = float(self.durations.get("decode", 0.0))
        self._emit_raw(
            phase="complete",
            stage="complete",
            steps=self.steps,
            eta_total_s=0.0,
            eta_s=0.0,
            elapsed_total_s=round(float(elapsed_total), 1),
            stage_durations={
                "encode_s": round(encode_s, 1),
                "sampling_s": round(sampling_s, 1),
                "refiner_s": round(refiner_s, 1),
                "decode_s": round(decode_s, 1),
                "total_s": round(float(elapsed_total), 1),
            },
        )


class BanZhang_MAGI2Studio:
    """🎬 MAGI-2 全能音视频引擎（千卡自适应 · 一体化 Bento 工作台）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config_json": (
                    "STRING",
                    {
                        "default": json.dumps(DEFAULT_CONFIG, ensure_ascii=False),
                        "multiline": False,
                    },
                ),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "guide_audio": ("AUDIO",),
                "ref_image": ("IMAGE",),
                "refs": ("H3_REFS",),
                "prompt_text": ("STRING", {"forceInput": True}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "report")
    FUNCTION = "generate"
    CATEGORY = "👨‍🏫班长/视频处理"
    DESCRIPTION = "MAGI-2 千卡自适应一体化音视频生成引擎：自动匹配不同 N 卡显存/内存/注意力后端，支持外部目录全模型选择、自定义时长与帧率、40 层实时进度与画面预览。"

    def generate(
        self,
        config_json,
        first_frame=None,
        guide_audio=None,
        ref_image=None,
        refs=None,
        prompt_text=None,
        unique_id=None,
    ):
        t0 = time.time()
        ensure_magi2_base_deps()
        env_issues = check_magi2_runtime_env()
        if env_issues:
            raise RuntimeError(
                "当前 ComfyUI 环境缺少运行 MAGI-2 所需的依赖，请先补齐后重试：\n- "
                + "\n- ".join(env_issues)
            )
        cfg = _merge_config(config_json)
        mods = import_official_magi2()
        nodes_mod = mods["nodes"]
        pipeline_mod = mods["pipeline"]
        paths_mod = mods["paths"]

        # 0.0 过滤上游媒体架取帧节点的 64x64 空槽全黑占位图，防止误触发 I2V / R2V
        if _is_placeholder_black_frame(first_frame):
            print("⚠️ [班长·MAGI-2] 检测到「首帧图像」为空槽 64×64 纯黑占位图，已自动忽略。")
            first_frame = None
        if _is_placeholder_black_frame(ref_image):
            print("⚠️ [班长·MAGI-2] 检测到「参考图像」为空槽 64×64 纯黑占位图，已自动忽略。")
            ref_image = None

        # 0. 可选解析媒体架 (H3_REFS) 与文案台 (prompt_text)，独立端口优先级更高
        ext_prompt_clean = None
        rack_note = ""
        if prompt_text is not None and not str(prompt_text).strip():
            print(
                "⚠️ [班长·MAGI-2] 检测到已接「外接提示词(文案台)」但内容为空"
                "（无 H3 导演台时请在文案台填写「片子级基调」，或断开连线改用本节点输入框），"
                "本次已自动回退使用本节点提示词。"
            )
        if refs is not None or (prompt_text is not None and str(prompt_text).strip()):
            raw_ext_prompt = str(prompt_text) if (prompt_text is not None and str(prompt_text).strip()) else str(cfg.get("prompt") or "")
            rack_res = resolve_rack_bindings(
                refs=refs,
                prompt_text=raw_ext_prompt,
                first_frame_slot=cfg.get("rack_first_frame_slot", "auto"),
                ref_image_slot=cfg.get("rack_ref_image_slot", "auto"),
                guide_audio_slot=cfg.get("rack_guide_audio_slot", "auto"),
                strip_tags=bool(cfg.get("rack_strip_tags", True)),
                mode=str(cfg.get("mode") or "t2v"),
                max_audio_seconds=max(5.0, float(cfg.get("seconds") or 5.0) + 2.0),
            )
            if first_frame is None and rack_res["first_frame"] is not None:
                first_frame = rack_res["first_frame"]
            if ref_image is None and rack_res["ref_image"] is not None:
                ref_image = rack_res["ref_image"]
            if guide_audio is None and rack_res["guide_audio"] is not None:
                guide_audio = rack_res["guide_audio"]
            if prompt_text is not None and str(prompt_text).strip():
                ext_prompt_clean = rack_res["prompt"]
            elif refs is not None:
                ext_prompt_clean = rack_res["prompt"]
            rack_note = rack_res["summary"]
            print("🗂️ [班长·MAGI-2] 已接入媒体架/文案台 → {}".format(rack_note))

        extra_dir = str(cfg.get("extra_dir") or "").strip().strip('"').strip("'").strip()
        width = max(64, min(2048, int(cfg.get("width") or 640) // 16 * 16))
        height = max(64, min(2048, int(cfg.get("height") or 352) // 16 * 16))
        seconds = max(0, min(30, int(round(float(cfg.get("seconds") if cfg.get("seconds") is not None else 5)))))
        fps = max(1.0, min(60.0, float(cfg.get("fps") or 12.5)))
        raw_batch = int(cfg.get("batch_size") or 1)
        if raw_batch > 1:
            print("⚠️ [班长·MAGI-2] 本节点为单视频输出，已自动将 batch_size={} 锁定为 1 以避免白烧多倍算力。".format(raw_batch))
        batch_size = 1
        strategy = str(cfg.get("strategy") or "balanced")

        # 1. 实时硬件探测 + 扫描模型 + 优先解析主模型（以便识别 EntroPack 叠加 5.5G 显存护盾）
        hw = probe_hardware(extra_dir=extra_dir)
        models_info = scan_all_models(extra_dir=extra_dir)

        model_sel = str(cfg.get("model") or "").strip().strip('"').strip("'").strip()
        avail_model_opts = models_info.get("models") or []
        avail_model_vals = {m["value"] for m in avail_model_opts}
        if model_sel and not _is_existing_path(model_sel) and model_sel not in avail_model_vals:
            base_low = Path(model_sel).name.lower()
            matched = ""
            for m in avail_model_opts:
                if Path(m["value"]).name.lower() == base_low:
                    matched = m["value"]
                    break
            model_sel = matched or models_info["defaults"].get("model", "")
        if not model_sel:
            model_sel = models_info["defaults"].get("model", "")
        if not model_sel:
            raise RuntimeError(
                "未找到任何 MAGI-2 视频主模型。请检查模型目录或在节点中填写「外部模型目录」（支持任意盘符）并点击扫描。"
            )

        model_override = model_sel if _is_existing_path(model_sel) else ""
        model_name_arg = model_sel
        is_entropack = _detect_is_entropack(model_sel)

        if is_entropack:
            ensure_entropack_runtime()

        plan = compute_adaptive_plan(
            hw,
            strategy=strategy,
            width=width,
            height=height,
            seconds=seconds,
            fps=fps,
            batch_size=batch_size,
            is_entropack=is_entropack,
        )

        manual_hw = bool(cfg.get("manual_hw", False))
        if manual_hw:
            vram_preset = str(cfg.get("vram_preset") or "Manual")
            vram_cache_gb = max(0.0, float(cfg.get("vram_cache_gb") or 0.0))
            ram_cache_gb = max(0.0, float(cfg.get("ram_cache_gb") or 0.0))
            experts_per_batch = max(8, min(256, int(cfg.get("experts_per_batch") or 64)))
            token_chunk = max(256, min(4096, int(cfg.get("token_chunk") or 1024)))
            tile_size = int(cfg.get("tile_size") if cfg.get("tile_size") is not None else -1)
            attn_raw = str(cfg.get("attention_backend") or "Auto")
            attention_backend = plan["attention_backend"] if attn_raw == "Auto" else attn_raw
            direct_io = bool(cfg.get("direct_io", True))
            prefetch = bool(cfg.get("prefetch", True))
            fast_grouped_mm = bool(cfg.get("fast_grouped_mm", True))
        else:
            vram_preset = plan["vram_preset"]
            vram_cache_gb = plan["vram_cache_gb"]
            ram_cache_gb = plan["ram_cache_gb"]
            experts_per_batch = plan["experts_per_batch"]
            token_chunk = max(256, min(4096, int(plan["token_chunk"])))
            tile_size = plan["tile_size"]
            attn_raw = str(cfg.get("attention_backend") or "Auto")
            attention_backend = plan["attention_backend"] if attn_raw == "Auto" else attn_raw
            direct_io = plan["direct_io"]
            prefetch = plan["prefetch"]
            fast_grouped_mm = plan["fast_grouped_mm"]

        # 底层 MAGI2LoadModel 对非 EntroPack 模型遇到 ram_gb <= 0 会覆盖为自动吃满空闲 RAM；
        # 传 0.01 (10MB) 可真正实现“禁用内存缓存”，避免 16G 内存机器逻辑反转。
        eff_ram_gb_arg = 0.01 if (not is_entropack and ram_cache_gb <= 0.0) else ram_cache_gb
        ep_compute_raw = str(cfg.get("entropack_compute") or "Auto")
        entropack_compute = plan.get("entropack_compute", "BF16 (Exact)") if ep_compute_raw == "Auto" else ep_compute_raw

        print(
            "🎬 [班长·MAGI-2全能引擎] GPU: {} ({}) | 空闲显存 {:.1f}/{:.1f}G | 可用内存 {:.1f}/{:.1f}G{}".format(
                hw["gpu_name"],
                hw["arch_label"],
                hw["vram_free_gb"],
                hw["vram_total_gb"],
                hw["ram_free_gb"],
                hw["ram_total_gb"],
                " | EntroPack 护盾模式" if is_entropack else "",
            )
        )
        print(
            "⚙️ [班长·MAGI-2调度] 策略={} | 显存缓存={}G | 内存缓存={}G | 专家批次={} | 分块={} | 注意力={}{}".format(
                "手动覆写" if manual_hw else strategy,
                vram_cache_gb,
                ram_cache_gb,
                experts_per_batch,
                token_chunk,
                attention_backend,
                " | EntroPack计算={}".format(entropack_compute) if is_entropack else "",
            )
        )
        sec_label = "单帧" if seconds <= 0 else "{}s".format(seconds)
        _cfg_steps = max(1, min(32, int(cfg.get("steps") or 8)))
        _cfg_speed_mode = str(cfg.get("speed_mode") or "Exact")
        _cfg_refiner_on = bool(cfg.get("refiner_enable", False))
        _cfg_refiner_size = str(cfg.get("refiner_size") or "Trained size (about 2.1x)")
        print(
            "📐 [班长·MAGI-2规格] {}x{} | 时长 {} | 帧率 {} fps | {} 步 | seed={}".format(
                width,
                height,
                sec_label,
                fps,
                _cfg_steps,
                int(cfg.get("seed") if cfg.get("seed") is not None else -1),
            )
        )

        # 初始化全流程进度与预计剩余时长跟踪器（与底层 MAGI2Sampler 复用同一模块实例，兼容热重载）
        _engine_pkg = getattr(nodes_mod, "__package__", "") or ""
        _monitor_mod = None
        _times_mod = None
        try:
            if _engine_pkg:
                _monitor_mod = importlib.import_module(_engine_pkg + ".backend.monitor")
                _times_mod = importlib.import_module(_engine_pkg + ".backend.times")
        except Exception:
            pass
        _tracker = _FullRunTracker(
            unique_id=unique_id,
            monitor_mod=_monitor_mod,
            t0=t0,
            width=width,
            height=height,
            seconds=seconds,
            fps=fps,
            steps=_cfg_steps,
            speed_mode=_cfg_speed_mode,
            model_name=os.path.basename(str(model_override or model_sel)),
            refiner_enable=_cfg_refiner_on,
            has_ref=(ref_image is not None),
            refiner_size_mode=_cfg_refiner_size,
            refiner_mod=mods.get("refiner"),
            times_mod=_times_mod,
        )
        _tracker.enter_stage("prepare", "准备与加载模型")

        # 3. 加载主模型（调用官方 MAGI2LoadModel，兼容透传 entropack_compute）
        loader = nodes_mod.MAGI2LoadModel()
        _load_kw = dict(
            model=model_name_arg,
            ram_gb=eff_ram_gb_arg,
            vram_preset=vram_preset,
            vram_cache_gb=vram_cache_gb,
            experts_per_batch=experts_per_batch,
            token_chunk=token_chunk,
            prefetch=prefetch,
            fast_grouped_mm=fast_grouped_mm,
            direct_io=direct_io,
            model_path_override=model_override,
        )
        try:
            import inspect
            if "entropack_compute" in inspect.signature(loader.load).parameters:
                _load_kw["entropack_compute"] = entropack_compute
        except Exception:
            pass
        (model_bundle,) = loader.load(**_load_kw)

        # 4. 挂载加速 LoRA（按用户选择或自动推荐；若工作流残留旧 LoRA 不存在则自动回退）
        lora_sel = str(cfg.get("lora") or "auto").strip().strip('"').strip("'").strip()
        if lora_sel == "auto":
            lora_sel = models_info["defaults"].get("lora", "none")
        elif lora_sel and lora_sel.lower() != "none":
            avail_lora_opts = models_info.get("loras") or []
            avail_lora_vals = {x["value"] for x in avail_lora_opts}
            if not _is_existing_path(lora_sel) and lora_sel not in avail_lora_vals:
                base_low = Path(lora_sel).name.lower()
                matched_lr = ""
                for x in avail_lora_opts:
                    if x["value"] != "none" and Path(x["value"]).name.lower() == base_low:
                        matched_lr = x["value"]
                        break
                lora_sel = matched_lr or models_info["defaults"].get("lora", "none")

        lora_used_label = "未使用"
        if lora_sel and lora_sel.lower() != "none":
            lora_loader = nodes_mod.MAGI2W4A8LoadLoRA()
            lora_override = lora_sel if _is_existing_path(lora_sel) else ""
            lora_strength = float(cfg.get("lora_strength") if cfg.get("lora_strength") is not None else 1.0)
            skip_layers = str(cfg.get("skip_layers") or "auto")
            (model_bundle,) = lora_loader.load_lora(
                model=model_bundle,
                lora=lora_sel,
                strength=lora_strength,
                lora_path_override=lora_override,
                skip_layers=skip_layers,
            )
            lora_used_label = "{} (权重={}, skip={})".format(Path(lora_sel).name, lora_strength, skip_layers)

        # 5. 处理可选参考图 R2V
        prompt_str = ext_prompt_clean if (ext_prompt_clean is not None and ext_prompt_clean.strip()) else str(cfg.get("prompt") or "").strip()
        if not prompt_str:
            prompt_str = DEFAULT_CONFIG["prompt"]

        i2v_vae_sel = _resolve_component_sel("vae", cfg.get("i2v_vae"), models_info, paths_mod)
        audio_dec_sel = _resolve_component_sel("audio_decoder", cfg.get("audio_decoder"), models_info, paths_mod)
        video_dec_sel = _resolve_component_sel("video_decoder", cfg.get("video_decoder"), models_info, paths_mod)
        te_sel = _resolve_component_sel("text_encoder", cfg.get("text_encoder"), models_info, paths_mod)
        audio_stats_sel = str(cfg.get("audio_stats") or "auto").strip() or "auto"
        if audio_stats_sel == "auto":
            ext_stats = (models_info.get("ext_fallbacks") or {}).get("audio_stats", "")
            audio_stats_override = ext_stats if _is_existing_path(ext_stats) else ""
        else:
            audio_stats_override = audio_stats_sel if _is_existing_path(audio_stats_sel) else ""

        ref_spec = None
        ref_latents = None
        if ref_image is not None:
            if not any(tag in prompt_str.lower() for tag in ("@image1", "figure_1", "ref_1")):
                prompt_str = "figure_1 " + prompt_str
            ref_media_node = nodes_mod.MAGI2W4A8ReferenceMedia()
            if hasattr(ref_image, "ndim") and ref_image.ndim == 4 and ref_image.shape[0] > 1:
                batch_n = int(ref_image.shape[0])
                if batch_n > 50:
                    # 防止视频帧批量直连参考图端口触发底层 50 图上限报错，自动等距抽帧至 16 张
                    step_idx = [int(round(i * (batch_n - 1) / 15.0)) for i in range(16)]
                    ref_image = ref_image[step_idx]
                    print(
                        "⚠️ [班长·MAGI-2] 「参考图像」输入包含 {} 帧（超过上限 50 张），已自动等距抽选 16 张关键帧。".format(
                            batch_n
                        )
                    )
                    batch_n = int(ref_image.shape[0])
                for idx in range(0, batch_n, 4):
                    chunk = ref_image[idx : idx + 4]
                    kw = {"prev_refs": ref_spec, "image": chunk[0:1]}
                    if chunk.shape[0] > 1:
                        kw["image_2"] = chunk[1:2]
                    if chunk.shape[0] > 2:
                        kw["image_3"] = chunk[2:3]
                    if chunk.shape[0] > 3:
                        kw["image_4"] = chunk[3:4]
                    (ref_spec,) = ref_media_node.build(**kw)
            else:
                (ref_spec,) = ref_media_node.build(image=ref_image)

            ref_vae_arg = i2v_vae_sel
            if not ref_vae_arg or ref_vae_arg == "auto":
                avail_v = paths_mod.choices_for("vae")
                ref_vae_arg = avail_v[0] if avail_v else "Wan2.2_VAE.pth"
            ref_aud_arg = audio_dec_sel
            if not ref_aud_arg or ref_aud_arg == "auto":
                avail_a = paths_mod.choices_for("audio_decoder")
                ref_aud_arg = avail_a[0] if avail_a else "ear_vae"

            _tracker.enter_stage("encode_ref", "编码参考媒体")
            enc_ref_node = nodes_mod.MAGI2W4A8EncodeReferences()
            (ref_latents,) = enc_ref_node.encode(
                references=ref_spec,
                vae=ref_vae_arg,
                audio_decoder=ref_aud_arg,
                audio_stats_override=audio_stats_override,
            )
            _tracker.end_stage("encode_ref")

        # 6. 文本编码（调用官方 MAGI2W4A8TextEncode）
        text_encoder_node = nodes_mod.MAGI2W4A8TextEncode()
        tokenizer_dir = ""
        tok_candidates = []
        if _is_existing_path(te_sel):
            te_p = Path(te_sel).expanduser()
            parent = te_p.parent if te_p.is_file() else te_p
            tok_candidates.extend([parent / "Qwen3.5-27B", parent / "text_encoder", parent])
        if extra_dir and _is_existing_path(extra_dir):
            ext_root = Path(extra_dir).expanduser()
            tok_candidates.extend([ext_root / "Qwen3.5-27B", ext_root / "text_encoder", ext_root])
        for cand in tok_candidates:
            if (cand / "config.json").is_file() and (
                (cand / "tokenizer.json").is_file() or (cand / "tokenizer_config.json").is_file()
            ):
                tokenizer_dir = str(cand)
                break

        _tracker.enter_stage("encode_text", "文本特征编码")
        (positive_cond,) = text_encoder_node.encode(
            text_encoder=te_sel,
            prompt=prompt_str,
            clip=None,
            references=ref_spec,
            tokenizer_dir=tokenizer_dir,
        )
        _tracker.end_stage("encode_text")

        # 7. 构建潜空间（支持 12.5 / 25.0 预设以及手动自定义 fps，完整透传外部 VAE/EAR/audio_stats 路径）
        _tracker.enter_stage("latent", "构建潜空间")
        if guide_audio is not None and seconds <= 0:
            raise ValueError("单帧模式（时长=0）不支持引导音频，请将时长调至 1 秒以上，或在槽位绑定条把引导音频设为「不使用」。")

        use_standard_empty = (
            (fps in (12.5, 25.0))
            and (guide_audio is None)
            and (first_frame is None or not _is_existing_path(i2v_vae_sel))
        )
        if use_standard_empty:
            empty_node = nodes_mod.MAGI2EmptyLatent()
            (latent_dict,) = empty_node.create(
                width=width,
                height=height,
                seconds=seconds,
                fps=fps,
                batch_size=batch_size,
                first_frame=first_frame,
                vae=None,
                vae_name=i2v_vae_sel,
                guide_audio=None,
            )
        else:
            # 自定义帧率、引导音频或外部路径：按官方相同契约组装 latent_dict，并透传 audio_stats_override
            ff_lat = None
            if first_frame is not None:
                if _is_existing_path(i2v_vae_sel):
                    vae_path = Path(i2v_vae_sel).expanduser()
                else:
                    vae_name_eff = i2v_vae_sel
                    if vae_name_eff == "auto":
                        avail_v = paths_mod.choices_for("vae")
                        vae_name_eff = avail_v[0] if avail_v else "Wan2.2_VAE.pth"
                    vae_path = paths_mod.resolve_asset("vae", vae_name_eff)
                ff_lat = pipeline_mod.encode_first_frame(
                    vae_path=vae_path,
                    image=first_frame,
                    width=width,
                    height=height,
                    code_dir=model_bundle["code_dir"],
                )
            ga_dict = None
            if guide_audio is not None:
                if _is_existing_path(audio_dec_sel):
                    ear_path = Path(audio_dec_sel).expanduser()
                else:
                    aud_name_eff = audio_dec_sel
                    if aud_name_eff == "auto":
                        avail_a = paths_mod.choices_for("audio_decoder")
                        aud_name_eff = avail_a[0] if avail_a else "ear_vae"
                    ear_path = paths_mod.resolve_asset("audio_decoder", aud_name_eff)
                ga_dict = pipeline_mod.encode_guide_audio(
                    guide_audio,
                    ear_path,
                    model_bundle["code_dir"],
                    audio_stats_override=audio_stats_override,
                )
            latent_dict = {
                "width": width,
                "height": height,
                "seconds": seconds,
                "fps": float(fps),
                "batch_size": batch_size,
                "first_frame": ff_lat,
                "guide_audio": ga_dict,
            }

        # 8. 采样（保留官方 live_metrics=True + unique_id，直通 40 层进度 + 调度曲线 + Live Preview）
        raw_seed = int(cfg.get("seed") if cfg.get("seed") is not None else -1)
        seed = random.randint(0, 2 ** 31 - 1) if raw_seed < 0 else raw_seed
        steps = max(1, min(32, int(cfg.get("steps") or 8)))
        sampler_name = str(cfg.get("sampler_name") or "unipc2_bh2_logsnr")
        scheduler = str(cfg.get("scheduler") or "magi2_shifted")
        speed_mode = str(cfg.get("speed_mode") or "Exact")
        top_k = max(1, min(8, int(cfg.get("top_k") or 8)))
        video_shift = max(0.5, min(15.0, float(cfg.get("video_shift") if cfg.get("video_shift") is not None else 7.0)))
        audio_shift = max(0.5, min(15.0, float(cfg.get("audio_shift") if cfg.get("audio_shift") is not None else 3.0)))
        # 面板已内置高清动态预览 (live_metrics / film_cb)，禁用底层潜空间伪彩 b_preview，避免节点底部出现花色叠图
        preview_step = 0
        save_resume = bool(cfg.get("save_resume_checkpoint", False))
        spark_keep_percent = max(5.0, min(95.0, float(cfg.get("spark_keep_percent") or 30.0)))
        grow_mode = str(cfg.get("grow") or "Off")
        if grow_mode not in ("Off", "2 sizes", "3 sizes"):
            grow_mode = "Off"

        # Grow 组合参数防崩校验：v0.2.31 支持 euler / unipc2_bh2_logsnr / unipc2_bh2_shifted + magi2_shifted + shift 7.0 & 3.0
        if grow_mode != "Off":
            if (
                sampler_name not in ("euler", "unipc2_bh2_logsnr", "unipc2_bh2_shifted")
                or scheduler != "magi2_shifted"
                or abs(video_shift - 7.0) > 1e-4
                or abs(audio_shift - 3.0) > 1e-4
            ):
                print(
                    "⚠️ [班长·MAGI-2] 开启「低分起手加速(Grow)」需使用兼容采样参数"
                    "（unipc2_bh2_logsnr 或 euler / magi2_shifted / shift 7.0 & 3.0），已自动临时对齐以避免报错。"
                )
                if sampler_name not in ("euler", "unipc2_bh2_logsnr", "unipc2_bh2_shifted"):
                    sampler_name = "unipc2_bh2_logsnr"
                scheduler = "magi2_shifted"
                video_shift = 7.0
                audio_shift = 3.0

        sampler_node = nodes_mod.MAGI2Sampler()
        # Grow 放大需读取 Wan2.2_VAE.pth；若用户使用外部目录，直接透传外部路径避免降级 bicubic 重影
        if grow_mode != "Off" and _is_existing_path(i2v_vae_sel):
            _ext_vae_p = Path(i2v_vae_sel).expanduser()
            sampler_node._vae_path = lambda _p=_ext_vae_p: _p

        def _run_sample(cur_bundle):
            return sampler_node.sample(
                model=cur_bundle,
                positive=positive_cond,
                latent_image=latent_dict,
                seed=seed,
                steps=steps,
                sampler_name=sampler_name,
                scheduler=scheduler,
                speed_mode=speed_mode,
                live_metrics=True,
                top_k=top_k,
                video_shift=video_shift,
                audio_shift=audio_shift,
                attention_backend=attention_backend,
                spark_keep_percent=spark_keep_percent,
                preview_step=preview_step,
                save_resume_checkpoint=save_resume,
                ref_latents=ref_latents,
                grow=grow_mode,
                unique_id=unique_id,
            )

        try:
            if _monitor_mod is not None and hasattr(_monitor_mod, "set_interceptor"):
                _monitor_mod.set_interceptor(_tracker.intercept_monitor)
            try:
                samples_dict, sampler_report = _run_sample(model_bundle)
            except torch.cuda.OutOfMemoryError:
                if manual_hw:
                    raise
                # 非手动覆写模式触发 OOM 时，自动清显存并切换底层 Auto 安全模式降配抢救一次
                print("⚠️ [班长·MAGI-2] 检测到显存不足，自动切换至安全防爆模式降配重试…")
                _deep_release_magi2_memory(drop_kept_ram=False, trim_ws=False, unload_comfy_models=False)
                rescue_vram = max(0.0, round(vram_cache_gb * 0.4, 1))
                _rescue_kw = dict(
                    model=model_name_arg,
                    ram_gb=eff_ram_gb_arg,
                    vram_preset="Auto (Detect GPU)",
                    vram_cache_gb=rescue_vram,
                    experts_per_batch=min(32, experts_per_batch),
                    token_chunk=min(1024, token_chunk),
                    prefetch=prefetch,
                    fast_grouped_mm=fast_grouped_mm,
                    direct_io=direct_io,
                    model_path_override=model_override,
                )
                if "entropack_compute" in _load_kw:
                    _rescue_kw["entropack_compute"] = entropack_compute
                (rescue_bundle,) = loader.load(**_rescue_kw)
                if lora_sel and lora_sel.lower() != "none":
                    lora_loader = nodes_mod.MAGI2W4A8LoadLoRA()
                    lora_override = lora_sel if _is_existing_path(lora_sel) else ""
                    lora_strength = float(cfg.get("lora_strength") if cfg.get("lora_strength") is not None else 1.0)
                    skip_layers = str(cfg.get("skip_layers") or "auto")
                    (rescue_bundle,) = lora_loader.load_lora(
                        model=rescue_bundle,
                        lora=lora_sel,
                        strength=lora_strength,
                        lora_path_override=lora_override,
                        skip_layers=skip_layers,
                    )
                model_bundle = rescue_bundle
                samples_dict, sampler_report = _run_sample(model_bundle)
        finally:
            if _monitor_mod is not None and hasattr(_monitor_mod, "set_interceptor"):
                _monitor_mod.set_interceptor(None)

        # 8.5 可选 Refiner 1 步高清放大精修（自动倍帧：12.5→25 / 25→50 fps + 自动分块防爆显存，声音原样保留）
        refiner_note = ""
        if bool(cfg.get("refiner_enable", False)):
            # 长耗时采样期间若触发热重载，sys.modules 可能被清理；进入 Refiner 前毫秒级自愈重挂
            mods = import_official_magi2()
            paths_mod = mods["paths"]
            pipeline_mod = mods["pipeline"]
            nodes_mod = mods["nodes"]
            refiner_mod = mods.get("refiner")
            if refiner_mod is None:
                raise RuntimeError("当前内置引擎缺少 Refiner 模块，无法启用精修。")
            _in_fps = float(samples_dict.get("fps", fps))
            if _in_fps not in (12.5, 25.0):
                raise ValueError("Refiner 精修仅支持 12.5 fps 或 25 fps 输入（自动倍帧至 25 / 50 fps），请先调整帧率。")

            def _resolve_refiner_file(sel_val, is_adapter):
                s = str(sel_val or "auto").strip().strip('"').strip("'").strip()
                if s and s != "auto" and _is_existing_path(s):
                    return s
                fb_key = "refiner_lora" if is_adapter else "refiner"
                ext_fb = (models_info.get("ext_fallbacks") or {}).get(fb_key, "")
                if s == "auto":
                    if models_info.get("extra_dir_valid") and ext_fb and _is_existing_path(ext_fb):
                        return ext_fb
                    found_map = refiner_mod._found() if is_adapter else refiner_mod._found(("diffusion_models", "magi2"))
                    cands = [str(p) for n, p in found_map.items() if refiner_mod._is_adapter(n) == is_adapter]
                    if cands:
                        return cands[0]
                    if ext_fb and _is_existing_path(ext_fb):
                        return ext_fb
                    raise FileNotFoundError(
                        "未找到 MAGI-2 Refiner {}。请下载 magi2_refiner_int8_convrot.safetensors（7 GB）与 "
                        "magi2_refiner_distill_1step_lora.safetensors 放入外部模型目录或 ComfyUI/models 对应目录。".format(
                            "1步精修 LoRA" if is_adapter else "精修模型"
                        )
                    )
                return refiner_mod.where(s)

            ref_model_path = _resolve_refiner_file(cfg.get("refiner_model"), False)
            ref_lora_path = _resolve_refiner_file(cfg.get("refiner_lora"), True)
            ref_size_mode = str(cfg.get("refiner_size") or "Trained size (about 2.1x)")
            ref_noise = max(1, min(600, int(cfg.get("refiner_noise") or 220)))

            import comfy.model_management as mm
            import comfy.utils as comfy_utils

            r_device = mm.get_torch_device()
            r_w, r_h = int(samples_dict["width"]), int(samples_dict["height"])
            r_w, r_h = (r_w * 2, r_h * 2) if ref_size_mode == "Exactly 2x" else refiner_mod.trained_size(r_w, r_h)
            _tracker.set_output_dims(r_w, r_h, _in_fps * 2.0)
            _tracker.enter_stage("refiner_text", "精修文本重编码")
            r_texts = positive_cond.get("texts") or [positive_cond["text"]]
            r_prompts = positive_cond.get("prompts") or [positive_cond.get("prompt", prompt_str)]
            try:
                if _is_existing_path(te_sel):
                    te_path_for_ref = Path(te_sel).expanduser()
                else:
                    te_path_for_ref = paths_mod.resolve_asset("text_encoder", te_sel)
                try:
                    r_texts = pipeline_mod.encode_plain(te_path_for_ref, r_prompts, model_bundle["code_dir"])
                except Exception:
                    if tokenizer_dir and _is_existing_path(tokenizer_dir) and hasattr(pipeline_mod, "W4A8JointTextEncoder"):
                        pipeline_mod.free_memory(r_device, unload_models=True)
                        _enc = pipeline_mod.W4A8JointTextEncoder(
                            qwen_w4a8_path=te_path_for_ref,
                            tokenizer_dir=Path(tokenizer_dir),
                            device=r_device,
                            stream_layers=True,
                        )
                        try:
                            r_texts = [_enc.encode_plain(p) for p in r_prompts]
                        finally:
                            _enc.close()
                    else:
                        raise
            except Exception as _te_err:
                print("⚠️ [班长·MAGI-2 Refiner] 纯文本重编码跳过，复用采样提示词特征: {}".format(_te_err))

            _tracker.end_stage("refiner_text")
            mm.unload_all_models()
            mm.soft_empty_cache()
            r_t0 = time.perf_counter()
            _tracker.enter_stage("refiner", "Refiner 1步高清精修")
            print(
                "✨ [班长·MAGI-2 Refiner] 开始 1 步高清精修: {}x{}@12.5fps → {}x{}@25fps | 模型={} | LoRA={}".format(
                    samples_dict["width"],
                    samples_dict["height"],
                    r_w,
                    r_h,
                    Path(ref_model_path).name,
                    Path(ref_lora_path).name,
                )
            )
            r_weights = refiner_mod.load(ref_model_path, ref_lora_path, r_device)
            r_bar = comfy_utils.ProgressBar(refiner_mod.LAYERS)

            def _r_tick(_):
                mm.throw_exception_if_processing_interrupted()
                r_bar.update(1)

            def _r_progress(cur, total):
                mm.throw_exception_if_processing_interrupted()
                r_bar.update_absolute(int(cur), int(total))
                _tracker.emit_refiner_progress(int(cur), int(total), time.perf_counter() - r_t0)

            try:
                samples_dict = refiner_mod.refine(
                    samples_dict,
                    r_texts,
                    r_weights,
                    r_w,
                    r_h,
                    seed,
                    r_device,
                    _r_tick,
                    ref_noise,
                    progress=_r_progress,
                )
            finally:
                del r_weights
                _deep_release_magi2_memory(drop_kept_ram=False, trim_ws=False, unload_comfy_models=False)
            r_sec = time.perf_counter() - r_t0
            _tracker.end_stage("refiner", r_sec)
            width, height = r_w, r_h
            _out_fps = float(samples_dict.get("fps", _in_fps * 2.0))
            refiner_note = "已开启 ({}x{} @ {:g}fps, 耗时 {:.1f}s)".format(r_w, r_h, _out_fps, r_sec)
            print("✨ [班长·MAGI-2 Refiner] 精修完成（自动分块防爆显存），耗时 {:.1f}s".format(r_sec))

        # 9. 解码（调用官方 MAGI2Decode；先校验挂载防止热重载后延迟导入失效）
        _tracker.enter_stage("decode", "音画解码")
        mods = import_official_magi2()
        nodes_mod = mods["nodes"]
        decode_node = nodes_mod.MAGI2Decode()
        images, audio, fps_out = decode_node.decode(
            samples=samples_dict,
            vae=None,
            video_decoder=video_dec_sel,
            audio_decoder=audio_dec_sel,
            tile_size=tile_size,
            audio_stats_override=audio_stats_override,
            clip_index=0,
        )
        _tracker.end_stage("decode")
        # 单帧模式开启 Refiner 时，底层按 25fps 尾帧对齐会补出 1 帧重复帧；裁剪回单帧
        if seconds <= 0 and bool(cfg.get("refiner_enable", False)) and hasattr(images, "shape") and int(images.shape[0]) > 1:
            images = images[:1]

        hotness_line = ""
        if is_entropack:
            try:
                from .._magi2_engine.backend.expert_hotness import get_hotness_summary
                _ep_dir = model_override or model_sel
                if _ep_dir and _is_existing_path(_ep_dir):
                    _hs = get_hotness_summary(_ep_dir)
                    if _hs.get("runs", 0) > 0:
                        hotness_line = "专家热度统计: 已累计 {} 次采样 · 仅用于雷达观察(不参与采样/不减少读取量) · 已观测 {} 块 (冷块 {}, 零激活专家 {}/{})".format(
                            _hs["runs"],
                            _hs["total_slabs"],
                            _hs["cold_slabs"],
                            _hs["zero_experts"],
                            _hs["total_experts"],
                        )
            except Exception:
                pass

        elapsed = time.time() - t0
        _tracker.finish(elapsed)
        report_lines = [
            "=== 班长 · MAGI-2 全能音视频引擎报告 ===",
            "设备: {} ({}) | 显存 {:.1f}G | 内存 {:.1f}G".format(
                hw["gpu_name"], hw["arch_label"], hw["vram_total_gb"], hw["ram_total_gb"]
            ),
            "调度: {} | 显存缓存 {}G · 内存缓存 {}G · 专家批次 {} · 分块 {} · 注意力 {}".format(
                "手动" if manual_hw else strategy,
                vram_cache_gb,
                ram_cache_gb,
                experts_per_batch,
                token_chunk,
                attention_backend,
            ),
            "模型: {} | LoRA: {}".format(Path(model_sel).name, lora_used_label),
            "精修: {}".format(refiner_note or "关闭"),
            "规格: {}x{} · {} @ {} fps · {} 步 · seed={}".format(
                width, height, sec_label, fps_out, steps, seed
            ),
            "总耗时: {:.1f} 秒".format(elapsed),
        ]
        if hotness_line:
            report_lines.insert(4, hotness_line)
        if sampler_report:
            report_lines.append("")
            report_lines.append(str(sampler_report))

        # 显式解除局部大对象引用，再深度释放锁页内存、CuPy 池、显存与 Windows 工作集
        samples_dict = None
        decode_node = None
        model_bundle = None
        positive_cond = None
        latent_dict = None
        ref_latents = None
        sampler_node = None
        loader = None
        _deep_release_magi2_memory(drop_kept_ram=False, trim_ws=True, unload_comfy_models=False)

        return (images, audio, float(fps_out), "\n".join(report_lines))


NODE_CLASS_MAPPINGS = {
    "BanZhang_MAGI2Studio": BanZhang_MAGI2Studio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_MAGI2Studio": "🎬 MAGI-2 全能音视频引擎",
}
