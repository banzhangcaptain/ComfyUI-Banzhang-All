# -*- coding: utf-8 -*-
"""
MAGI-2 千卡自适应调度引擎 & 外部模型目录扫描库
仅复用已安装的官方 MAGI-2-ComfyUI 底层模块，不修改任何第三方插件文件。
"""

import ctypes
import importlib
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

# 缓存官方插件模块，避免重复导入
_MAGI2_MOD_CACHE = {}


def find_official_plugin_dir():
    """定位 MAGI-2 推理内核目录（优先使用本插件内置 _magi2_engine，缺失时回退外部插件）。"""
    here = Path(__file__).resolve()
    repo_root = here.parent.parent
    custom_nodes_dir = repo_root.parent
    candidates = [
        repo_root / "_magi2_engine",
        custom_nodes_dir / "MAGI-2-ComfyUI",
        custom_nodes_dir / "ComfyUI-MAGI-2",
    ]
    for p in candidates:
        if (p / "nodes.py").is_file() and (p / "backend").is_dir():
            return p
    return None


def _is_cache_alive():
    """校验缓存中的官方模块及其根包是否仍完整存在于 sys.modules（防止热重载清理后出现假命中）。"""
    if not _MAGI2_MOD_CACHE.get("loaded"):
        return False
    pkg_name = _MAGI2_MOD_CACHE.get("pkg_name")
    pkg_obj = _MAGI2_MOD_CACHE.get("pkg")
    if not pkg_name or sys.modules.get(pkg_name) is not pkg_obj:
        return False
    checks = (
        (pkg_name + ".nodes", _MAGI2_MOD_CACHE.get("nodes")),
        (pkg_name + ".backend.paths", _MAGI2_MOD_CACHE.get("paths")),
        (pkg_name + ".backend.pipeline", _MAGI2_MOD_CACHE.get("pipeline")),
    )
    for mod_key, mod_obj in checks:
        if mod_obj is None or sys.modules.get(mod_key) is not mod_obj:
            return False
    if (pkg_name + ".backend") not in sys.modules:
        return False
    return True


def _find_host_loaded_magi2(plugin_dir):
    """优先复用 ComfyUI 宿主已加载的 MAGI-2-ComfyUI 包，共享缓存且天然随热重载同步。"""
    try:
        target_nodes = (plugin_dir / "nodes.py").resolve()
    except Exception:
        target_nodes = plugin_dir / "nodes.py"

    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name.startswith("_bz_official_magi2_pkg"):
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            if Path(mod_file).resolve() != target_nodes:
                continue
        except Exception:
            continue
        pkg_name = getattr(mod, "__package__", None)
        if not pkg_name or pkg_name not in sys.modules:
            continue
        pkg_obj = sys.modules.get(pkg_name)
        if pkg_obj is None or not hasattr(pkg_obj, "__path__"):
            continue
        try:
            paths_mod = importlib.import_module(pkg_name + ".backend.paths")
            pipeline_mod = importlib.import_module(pkg_name + ".backend.pipeline")
            advisor_mod = None
            try:
                advisor_mod = importlib.import_module(pkg_name + ".backend.advisor")
            except Exception:
                advisor_mod = None
            return {
                "loaded": True,
                "pkg_name": pkg_name,
                "pkg": pkg_obj,
                "plugin_dir": plugin_dir,
                "paths": paths_mod,
                "pipeline": pipeline_mod,
                "nodes": mod,
                "advisor": advisor_mod,
            }
        except Exception:
            continue
    return None


def import_official_magi2():
    """以包形式安全导入 MAGI-2 推理内核（优先本插件内置 _magi2_engine，零外部插件依赖、兼容热重载）。"""
    if _is_cache_alive():
        return _MAGI2_MOD_CACHE

    # 缓存失效（例如热重载清理了 sys.modules），先清空旧引用
    _MAGI2_MOD_CACHE.clear()

    plugin_dir = find_official_plugin_dir()
    if plugin_dir is None:
        raise RuntimeError(
            "未检测到 MAGI-2 推理内核（_magi2_engine 目录缺失）。请确认班长全家桶文件完整。"
        )

    # 0. 优先：如果是本插件内置的 _magi2_engine 且当前在包上下文中，直接走原生相对导入（最稳、天然支持热重载）
    builtin_dir = Path(__file__).resolve().parent.parent / "_magi2_engine"
    if __package__ and plugin_dir.resolve() == builtin_dir.resolve():
        parent_pkg = __package__.rsplit(".", 1)[0] if "." in __package__ else ""
        engine_pkg_name = (parent_pkg + "._magi2_engine") if parent_pkg else "_magi2_engine"
        try:
            engine_pkg = importlib.import_module(engine_pkg_name)
            paths_mod = importlib.import_module(engine_pkg_name + ".backend.paths")
            pipeline_mod = importlib.import_module(engine_pkg_name + ".backend.pipeline")
            nodes_mod = importlib.import_module(engine_pkg_name + ".nodes")
            advisor_mod = None
            try:
                advisor_mod = importlib.import_module(engine_pkg_name + ".backend.advisor")
            except Exception:
                advisor_mod = None
            _MAGI2_MOD_CACHE.update({
                "loaded": True,
                "pkg_name": engine_pkg_name,
                "pkg": engine_pkg,
                "plugin_dir": plugin_dir,
                "paths": paths_mod,
                "pipeline": pipeline_mod,
                "nodes": nodes_mod,
                "advisor": advisor_mod,
            })
            return _MAGI2_MOD_CACHE
        except Exception:
            pass

    # 1. 其次：复用 ComfyUI 宿主已经加载好的官方 MAGI-2-ComfyUI 包
    host_bundle = _find_host_loaded_magi2(plugin_dir)
    if host_bundle is not None:
        _MAGI2_MOD_CACHE.update(host_bundle)
        return _MAGI2_MOD_CACHE

    # 2. 兜底：宿主尚未加载时，以独立命名空间包加载，并在重建前清理残缺旧条目
    pkg_name = "_bz_official_magi2_pkg"
    if pkg_name not in sys.modules:
        for stale_key in [
            k for k in list(sys.modules.keys())
            if k == pkg_name or k.startswith(pkg_name + ".")
        ]:
            sys.modules.pop(stale_key, None)

        init_py = plugin_dir / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(init_py),
            submodule_search_locations=[str(plugin_dir)],
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("无法为 MAGI-2-ComfyUI 构建模块加载规范。")
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = pkg
        # 不直接 exec __init__.py 以免重复注册节点，仅作为命名空间包挂载子模块

    def _load_sub(rel_mod):
        full = pkg_name + "." + rel_mod
        if full in sys.modules:
            return sys.modules[full]
        parts = rel_mod.split(".")
        # 确保中间包已挂载
        cur_pkg = pkg_name
        cur_dir = plugin_dir
        for p in parts[:-1]:
            cur_pkg = cur_pkg + "." + p
            cur_dir = cur_dir / p
            if cur_pkg not in sys.modules:
                sub_init = cur_dir / "__init__.py"
                if sub_init.is_file():
                    sub_spec = importlib.util.spec_from_file_location(
                        cur_pkg,
                        str(sub_init),
                        submodule_search_locations=[str(cur_dir)],
                    )
                    sub_mod = importlib.util.module_from_spec(sub_spec)
                    sys.modules[cur_pkg] = sub_mod
                    sub_spec.loader.exec_module(sub_mod)
                else:
                    ns_mod = importlib.util.module_from_spec(
                        importlib.machinery.ModuleSpec(cur_pkg, None, is_package=True)
                    )
                    ns_mod.__path__ = [str(cur_dir)]
                    sys.modules[cur_pkg] = ns_mod

        target_file = plugin_dir.joinpath(*parts).with_suffix(".py")
        spec = importlib.util.spec_from_file_location(full, str(target_file))
        if spec is None or spec.loader is None:
            raise RuntimeError("无法加载官方模块: " + str(target_file))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    paths_mod = _load_sub("backend.paths")
    pipeline_mod = _load_sub("backend.pipeline")
    nodes_mod = _load_sub("nodes")
    advisor_mod = None
    try:
        advisor_mod = _load_sub("backend.advisor")
    except Exception:
        advisor_mod = None

    _MAGI2_MOD_CACHE.update({
        "loaded": True,
        "pkg_name": pkg_name,
        "pkg": sys.modules[pkg_name],
        "plugin_dir": plugin_dir,
        "paths": paths_mod,
        "pipeline": pipeline_mod,
        "nodes": nodes_mod,
        "advisor": advisor_mod,
    })
    return _MAGI2_MOD_CACHE


def _query_nvidia_smi():
    """优先通过 nvidia-smi 获取真实空闲显存与总显存（避免 Windows 共享内存虚报）。"""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if not lines:
            return None
        idx = 0
        if torch.cuda.is_available():
            try:
                idx = torch.cuda.current_device()
            except Exception:
                idx = 0
        line = lines[idx] if idx < len(lines) else lines[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            return {
                "name": parts[0],
                "total_gb": round(float(parts[1]) / 1024.0, 2),
                "free_gb": round(float(parts[2]) / 1024.0, 2),
                "used_gb": round(float(parts[3]) / 1024.0, 2),
            }
    except Exception:
        pass
    return None


def _query_ram():
    """查询系统物理内存总量与当前可用内存（GiB）。"""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {
            "total_gb": round(vm.total / (1024.0 ** 3), 2),
            "free_gb": round(vm.available / (1024.0 ** 3), 2),
            "used_pct": round(vm.percent, 1),
        }
    except Exception:
        pass

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            total = ms.ullTotalPhys / (1024.0 ** 3)
            avail = ms.ullAvailPhys / (1024.0 ** 3)
            used_pct = ((total - avail) / total * 100.0) if total > 0 else 0.0
            return {
                "total_gb": round(total, 2),
                "free_gb": round(avail, 2),
                "used_pct": round(used_pct, 1),
            }
        except Exception:
            pass

    return {"total_gb": 32.0, "free_gb": 16.0, "used_pct": 50.0}


def _detect_attention_backends():
    """检测本机实际可用的 MAGI-2 注意力加速后端（严格与 _magi2_engine/backend/attention.py 对齐）。"""
    avail = ["Default"]
    has_sage = False
    has_flash = False
    has_triton = False
    has_sol_sparse = False
    has_spark = False

    try:
        import sageattention  # noqa: F401
        has_sage = True
        avail.append("SageAttention")
    except Exception:
        pass

    try:
        import triton  # noqa: F401
        has_triton = True
    except Exception:
        pass

    try:
        import comfy_kitchen as ck
        has_spark = True
        if hasattr(ck, "sol_attn_is_available") and ck.sol_attn_is_available():
            has_sol_sparse = True
            avail.append("Sol Sparse")
        avail.append("Spark")
    except Exception:
        pass

    try:
        import flash_attn  # noqa: F401
        has_flash = True
        avail.append("Flash H8")
    except Exception:
        pass

    return {
        "available": avail,
        "sage": has_sage,
        "triton": has_triton,
        "sol_sparse": has_sol_sparse,
        "flash": has_flash,
        "spark": has_spark,
    }


def check_magi2_runtime_env():
    """检查 MAGI-2 内核所需的宿主 Python 依赖，返回缺失或版本过低的清晰中文提示列表。"""
    issues = []
    try:
        import comfy_kitchen  # noqa: F401
    except Exception:
        issues.append(
            "缺少依赖 comfy_kitchen（最新版 ComfyUI 官方内置组件）。请更新 ComfyUI 或执行：pip install comfy-kitchen"
        )
    try:
        import diffusers  # noqa: F401
    except Exception:
        issues.append(
            "缺少依赖 diffusers（TurboVAE 视频解码器必需）。请执行：pip install diffusers"
        )
    try:
        import imageio_ffmpeg  # noqa: F401
    except Exception:
        issues.append(
            "缺少依赖 imageio-ffmpeg（音视频参考与编码必需）。请执行：pip install imageio-ffmpeg"
        )
    try:
        import transformers
        ver_str = getattr(transformers, "__version__", "0.0")
        parts = []
        for seg in ver_str.split(".")[:2]:
            digits = "".join(ch for ch in seg if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        while len(parts) < 2:
            parts.append(0)
        if tuple(parts[:2]) < (5, 17):
            issues.append(
                "transformers 版本过低（当前 {}，MAGI-2 Qwen3.5 文本编码器要求 >= 5.17）。请升级：pip install -U transformers".format(
                    ver_str
                )
            )
    except Exception:
        issues.append(
            "缺少依赖 transformers >= 5.17（Qwen3.5 文本编码器必需）。请执行：pip install -U transformers"
        )
    return issues


def _detect_disk_info(probe_path=None):
    """获取模型目录所在磁盘的剩余空间。"""
    target = None
    if probe_path and os.path.exists(probe_path):
        target = probe_path
    else:
        target = str(Path(__file__).resolve())
    try:
        usage = shutil.disk_usage(target)
        drive = os.path.splitdrive(os.path.abspath(target))[0] or "/"
        return {
            "drive": drive,
            "free_gb": round(usage.free / (1024.0 ** 3), 1),
            "total_gb": round(usage.total / (1024.0 ** 3), 1),
        }
    except Exception:
        return {"drive": "", "free_gb": 0.0, "total_gb": 0.0}


def probe_hardware(extra_dir=""):
    """综合探测 NVIDIA 显卡、SM 算力、显存、内存、加速后端与磁盘状态。"""
    smi = _query_nvidia_smi()
    gpu_name = "未检测到 NVIDIA GPU"
    vram_total = 0.0
    vram_free = 0.0
    vram_used = 0.0
    sm_major = 0
    sm_minor = 0
    arch_label = "CPU / 未知"

    if torch.cuda.is_available():
        try:
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            gpu_name = props.name
            sm_major = int(props.major)
            sm_minor = int(props.minor)
            free_b, total_b = torch.cuda.mem_get_info(dev)
            torch_total = round(total_b / (1024.0 ** 3), 2)
            torch_free = round(free_b / (1024.0 ** 3), 2)
            if smi:
                gpu_name = smi["name"] or gpu_name
                vram_total = smi["total_gb"]
                vram_free = min(smi["free_gb"], torch_free)
                vram_used = round(max(0.0, vram_total - vram_free), 2)
            else:
                vram_total = torch_total
                vram_free = torch_free
                vram_used = round(max(0.0, vram_total - vram_free), 2)
        except Exception:
            if smi:
                gpu_name = smi["name"]
                vram_total = smi["total_gb"]
                vram_free = smi["free_gb"]
                vram_used = smi["used_gb"]
    elif smi:
        gpu_name = smi["name"]
        vram_total = smi["total_gb"]
        vram_free = smi["free_gb"]
        vram_used = smi["used_gb"]

    if sm_major >= 10:
        arch_label = "Blackwell (SM {}.{})".format(sm_major, sm_minor)
    elif sm_major == 9:
        arch_label = "Hopper (SM {}.{})".format(sm_major, sm_minor)
    elif sm_major == 8 and sm_minor >= 9:
        arch_label = "Ada (SM {}.{})".format(sm_major, sm_minor)
    elif sm_major == 8:
        arch_label = "Ampere (SM {}.{})".format(sm_major, sm_minor)
    elif sm_major == 7 and sm_minor >= 5:
        arch_label = "Turing (SM {}.{})".format(sm_major, sm_minor)
    elif sm_major > 0:
        arch_label = "SM {}.{}".format(sm_major, sm_minor)

    ram = _query_ram()
    attn = _detect_attention_backends()
    disk = _detect_disk_info(extra_dir if extra_dir else None)

    return {
        "gpu_name": gpu_name,
        "sm_major": sm_major,
        "sm_minor": sm_minor,
        "arch_label": arch_label,
        "vram_total_gb": vram_total,
        "vram_free_gb": vram_free,
        "vram_used_gb": vram_used,
        "ram_total_gb": ram["total_gb"],
        "ram_free_gb": ram["free_gb"],
        "ram_used_pct": ram["used_pct"],
        "attention": attn,
        "disk": disk,
        "plugin_ready": find_official_plugin_dir() is not None,
    }


def estimate_compute_vram_gb(width, height, seconds, fps, batch_size=1):
    """估算当前画幅与时长在 MAGI-2 DiT 采样阶段需要的计算显存（GiB）。"""
    w = max(64, int(width))
    h = max(64, int(height))
    sec = max(0.04, float(seconds))
    fps_f = max(1.0, float(fps))
    bs = max(1, int(batch_size))

    t_lat = max(1, int(math.ceil(sec * fps_f / 4.0)) + 1)
    v_tokens = (w // 16) * (h // 16) * t_lat
    a_tokens = max(1, int(math.ceil(sec * 25.0)))
    total_tokens = v_tokens + a_tokens
    # 与官方 pipeline.py 3.5 + tokens/1000 * 0.21 保持同量级
    compute_gb = 3.5 + (total_tokens / 1000.0) * (0.21 + 0.10 * (bs - 1))
    return round(compute_gb, 2)


def compute_adaptive_plan(
    hw,
    strategy="balanced",
    width=640,
    height=352,
    seconds=5.0,
    fps=12.5,
    batch_size=1,
):
    """
    千卡自适应调度公式：
    根据真实空闲显存、系统可用内存、GPU SM 架构和本次分辨率/时长，
    动态给出最优 VRAM 缓存、RAM 缓存、experts_per_batch、token_chunk、tile_size 与注意力后端。
    """
    vram_total = float(hw.get("vram_total_gb") or 0.0)
    vram_free = float(hw.get("vram_free_gb") or 0.0)
    ram_total = float(hw.get("ram_total_gb") or 32.0)
    ram_free = float(hw.get("ram_free_gb") or 16.0)
    sm_major = int(hw.get("sm_major") or 0)
    attn_info = hw.get("attention") or {}

    compute_gb = estimate_compute_vram_gb(width, height, seconds, fps, batch_size)

    if strategy == "conservative":
        vram_shield = 3.5 if vram_total >= 16.0 else 2.2
        ram_reserve = max(12.0, ram_total * 0.30)
        epb_cap = 64
        chunk_cap = 1024
    elif strategy == "aggressive":
        vram_shield = 1.6 if vram_total >= 16.0 else 1.2
        ram_reserve = max(6.5, ram_total * 0.16)
        epb_cap = 128
        chunk_cap = 2048
    else:
        # balanced：智能满载（推荐）
        vram_shield = 2.5 if vram_total >= 16.0 else 1.8
        ram_reserve = max(8.5, ram_total * 0.22)
        epb_cap = 128
        chunk_cap = 2048

    # 1. 显存权重缓存预算（动态公式，解决 24G 卡锁死 7G 与低显存不弹性问题）
    raw_vram_cache = vram_free - compute_gb - vram_shield
    if vram_total < 14.0:
        # 8G / 12G 显卡优先保算力不爆显存
        vram_cache_gb = max(0.0, round(min(raw_vram_cache, 2.0), 1))
    else:
        # 上限 78 GiB（与官方 80G 卡一致）
        vram_cache_gb = max(0.0, round(min(raw_vram_cache, 78.0), 1))

    # 2. 系统内存权重缓存预算（解决 32G 内存原版减 20G 归零痛点）
    if ram_total < 20.0:
        # 16G 内存仅留极少或 0 缓存，防止系统虚拟内存抖动
        ram_cache_gb = max(0.0, round(min(ram_free - 8.5, 2.0), 1))
    else:
        ram_cache_gb = max(0.0, round(min(ram_free - ram_reserve, 128.0), 1))

    # 3. 专家批次与 token 分块
    headroom = vram_free - compute_gb - vram_cache_gb
    if vram_total < 14.0 or headroom < 1.5:
        experts_per_batch = 16
        token_chunk = 512
    elif vram_total < 20.0:
        experts_per_batch = min(64, epb_cap)
        token_chunk = 1024 if (width * height <= 640 * 352) else 512
    else:
        experts_per_batch = epb_cap if (width * height <= 960 * 544) else 64
        token_chunk = chunk_cap if (width * height <= 960 * 544) else 1024

    # 4. VAE 解码分块
    if vram_total >= 28.0:
        tile_size = 0
    elif vram_total >= 16.0:
        tile_size = 512
    else:
        tile_size = 256

    # 5. 注意力后端自动择优（按 GPU 架构 + 真实可用后端，绝不把纯 triton 误判为 Sol Sparse）
    if sm_major >= 8 and attn_info.get("sage"):
        rec_attn = "SageAttention"
    elif sm_major >= 8 and attn_info.get("sol_sparse"):
        rec_attn = "Sol Sparse"
    elif sm_major >= 8 and attn_info.get("flash"):
        rec_attn = "Flash H8"
    else:
        rec_attn = "Default"

    # 6. Triton grouped GEMM 仅 Ampere(SM 8.0+) 支持
    fast_grouped_mm = bool(sm_major >= 8 and attn_info.get("triton"))

    # 7. 读盘状态标签
    if vram_cache_gb + ram_cache_gb >= 120.0:
        io_badge = "全量常驻内存/显存"
    elif vram_cache_gb + ram_cache_gb >= 18.0:
        io_badge = "显存+内存混合热缓存"
    elif vram_cache_gb + ram_cache_gb >= 4.0:
        io_badge = "热点专家缓存 + 硬盘直读"
    else:
        io_badge = "低内存流式直读模式"

    # 仅在确实能显著提升性能时走 Manual，否则对 8G/12G 卡给 Auto 让官方 OOM 抢救全开
    if vram_total < 14.0 and strategy == "conservative":
        vram_preset = "Auto (Detect GPU)"
    else:
        vram_preset = "Manual"

    return {
        "strategy": strategy,
        "vram_preset": vram_preset,
        "vram_cache_gb": vram_cache_gb,
        "ram_cache_gb": ram_cache_gb,
        "experts_per_batch": int(experts_per_batch),
        "token_chunk": int(token_chunk),
        "tile_size": int(tile_size),
        "attention_backend": rec_attn,
        "fast_grouped_mm": fast_grouped_mm,
        "prefetch": True,
        "direct_io": True,
        "vram_shield_gb": round(vram_shield, 1),
        "compute_vram_gb": compute_gb,
        "io_badge": io_badge,
    }


def _scan_extra_directory(extra_dir):
    """扫描用户指定的外部目录（最多向下 3 层），分类识别 MAGI-2 全套模型。"""
    found = {
        "models": [],
        "loras": [],
        "text_encoders": [],
        "video_decoders": [],
        "audio_decoders": [],
        "i2v_vaes": [],
        "audio_stats": [],
    }
    if not extra_dir:
        return found
    root = Path(extra_dir).expanduser()
    if not root.exists() or not root.is_dir():
        return found

    visited = set()
    queue = [(root, 0)]
    max_depth = 3

    while queue:
        cur, depth = queue.pop(0)
        try:
            real = str(cur.resolve())
        except Exception:
            real = str(cur)
        if real in visited:
            continue
        visited.add(real)

        # 目录级识别
        if (cur / "model.safetensors.index.json").is_file():
            # 检查是不是主模型分片目录（排除 text_encoder）
            lname = cur.name.lower()
            if "qwen" not in lname and "text_encoder" not in lname:
                found["models"].append({"label": "[外部] " + cur.name, "value": str(cur)})
                continue
        if (cur / "config.json").is_file() and (cur / "model.safetensors").is_file():
            lname = cur.name.lower()
            if "qwen" not in lname and "text_encoder" not in lname:
                found["video_decoders"].append({"label": "[外部] " + cur.name, "value": str(cur)})
                continue
        if (cur / "pretrained_weight" / "ear_vae_44k.pyt").is_file():
            found["audio_decoders"].append({"label": "[外部] " + cur.name, "value": str(cur)})
            continue
        if (cur / "config.json").is_file() and (
            (cur / "tokenizer.json").is_file() or (cur / "tokenizer_config.json").is_file()
        ):
            if "qwen" in cur.name.lower() or "text_encoder" in cur.name.lower():
                found["text_encoders"].append({"label": "[外部] " + cur.name, "value": str(cur)})

        if depth >= max_depth:
            continue

        try:
            entries = list(cur.iterdir())
        except Exception:
            continue

        for entry in entries:
            if entry.is_dir():
                queue.append((entry, depth + 1))
                continue
            if not entry.is_file():
                continue
            name = entry.name
            low = name.lower()
            if low == "audio_latent_stats.safetensors":
                found["audio_stats"].append({"label": "[外部] " + name, "value": str(entry)})
            elif low.endswith(".pyt") and "ear" in low:
                found["audio_decoders"].append({"label": "[外部] " + name, "value": str(entry)})
            elif low.endswith(".gguf") and ("qwen" in low or "text" in low):
                found["text_encoders"].append({"label": "[外部] " + name, "value": str(entry)})
            elif low.endswith(".pth") and ("wan" in low or "vae" in low):
                found["i2v_vaes"].append({"label": "[外部] " + name, "value": str(entry)})
            elif low.endswith(".safetensors"):
                if "qwen" in low:
                    found["text_encoders"].append({"label": "[外部] " + name, "value": str(entry)})
                elif ("turbo" in low and "vae" in low) or "turbo_vaed" in low:
                    found["video_decoders"].append({"label": "[外部] " + name, "value": str(entry)})
                elif ("wan2" in low or "wan_2" in low) and "vae" in low:
                    found["i2v_vaes"].append({"label": "[外部] " + name, "value": str(entry)})
                elif "lora" in low or "dmd" in low or "distill" in low or "loras" in str(entry.parent).lower():
                    if "lighttae" not in low and "taew" not in low and "audio_latent_stats" not in low:
                        found["loras"].append({"label": "[外部] " + name, "value": str(entry)})
                elif (
                    "magi" in low
                    and "lighttae" not in low
                    and "taew" not in low
                    and "vae" not in low
                    and "audio_latent_stats" not in low
                ):
                    found["models"].append({"label": "[外部] " + name, "value": str(entry)})

    return found


def _dedupe_options(items):
    seen = set()
    out = []
    for it in items:
        val = str(it.get("value", ""))
        if not val or val in seen:
            continue
        seen.add(val)
        out.append(it)
    return out


def scan_all_models(extra_dir=""):
    """合并官方 MAGI-2-ComfyUI 模型发现结果与外部自定义目录扫描结果。"""
    result = {
        "models": [],
        "loras": [{"label": "关闭 (不使用加速 LoRA)", "value": "none"}],
        "text_encoders": [{"label": "自动识别 (推荐)", "value": "auto"}],
        "video_decoders": [{"label": "自动识别 (TurboVAE)", "value": "auto"}],
        "audio_decoders": [{"label": "自动识别 (EAR VAE 44k)", "value": "auto"}],
        "i2v_vaes": [{"label": "自动识别 (Wan2.2 VAE)", "value": "auto"}],
        "audio_stats": [{"label": "自动识别", "value": "auto"}],
        "defaults": {
            "model": "",
            "lora": "none",
            "text_encoder": "auto",
            "video_decoder": "auto",
            "audio_decoder": "auto",
            "i2v_vae": "auto",
        },
        "extra_dir_valid": bool(extra_dir and os.path.isdir(os.path.expanduser(extra_dir))),
    }

    try:
        mods = import_official_magi2()
        paths_mod = mods["paths"]
        try:
            paths_mod.register_comfy_folders()
        except Exception:
            pass

        def _add_discovered(kind, target_key):
            try:
                disc = paths_mod.discover_models(kind)
            except Exception:
                disc = {}
            if isinstance(disc, dict):
                for name, p in disc.items():
                    result[target_key].append({"label": str(name), "value": str(name)})
            elif isinstance(disc, (list, tuple)):
                for name in disc:
                    result[target_key].append({"label": str(name), "value": str(name)})

        _add_discovered("model", "models")
        _add_discovered("lora", "loras")
        _add_discovered("text_encoder", "text_encoders")
        _add_discovered("video_decoder", "video_decoders")
        _add_discovered("audio_decoder", "audio_decoders")
        _add_discovered("vae", "i2v_vaes")
    except Exception:
        pass

    ext = _scan_extra_directory(extra_dir)
    for k in ("models", "loras", "text_encoders", "video_decoders", "audio_decoders", "i2v_vaes", "audio_stats"):
        result[k].extend(ext.get(k, []))
        result[k] = _dedupe_options(result[k])

    # 记录外部目录找到的首个同类组件，便于用户保持「自动识别(auto)」且默认 models/ 为空时无缝回退
    result["ext_fallbacks"] = {
        "text_encoder": ext["text_encoders"][0]["value"] if ext["text_encoders"] else "",
        "video_decoder": ext["video_decoders"][0]["value"] if ext["video_decoders"] else "",
        "audio_decoder": ext["audio_decoders"][0]["value"] if ext["audio_decoders"] else "",
        "vae": ext["i2v_vaes"][0]["value"] if ext["i2v_vaes"] else "",
        "audio_stats": ext["audio_stats"][0]["value"] if ext["audio_stats"] else "",
    }

    # 选出最合理的默认值（主模型优先 qtip_2bit，LoRA 优先 dmd2 v4 > v3）
    if result["models"]:
        picked = result["models"][0]["value"]
        for m in result["models"]:
            if "qtip_2bit" in m["label"].lower():
                picked = m["value"]
                break
        result["defaults"]["model"] = picked

    best_lora = "none"
    for lr in result["loras"]:
        low = lr["label"].lower()
        if "dmd2_v4" in low or "dmd2" in low and "v4" in low:
            best_lora = lr["value"]
            break
    if best_lora == "none":
        for lr in result["loras"]:
            low = lr["label"].lower()
            if "dmd2" in low:
                best_lora = lr["value"]
                break
    result["defaults"]["lora"] = best_lora

    return result
