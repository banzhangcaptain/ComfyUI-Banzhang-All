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
    """校验缓存中的官方模块及其根包/祖先包是否仍完整存在于 sys.modules（防止热重载清理后出现假命中）。"""
    if not _MAGI2_MOD_CACHE.get("loaded"):
        return False
    pkg_name = _MAGI2_MOD_CACHE.get("pkg_name")
    pkg_obj = _MAGI2_MOD_CACHE.get("pkg")
    if not pkg_name or sys.modules.get(pkg_name) is not pkg_obj:
        return False
    # 校验所有祖先包前缀均存在于 sys.modules，防止延迟相对导入触发 ModuleNotFoundError
    if "." in pkg_name:
        parts = pkg_name.split(".")
        for i in range(1, len(parts)):
            ancestor = ".".join(parts[:i])
            if ancestor not in sys.modules:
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
    if (pkg_name + ".backend.w4a8_ops") not in sys.modules:
        return False
    ref_obj = _MAGI2_MOD_CACHE.get("refiner")
    if ref_obj is not None and sys.modules.get(pkg_name + ".backend.refiner") is not ref_obj:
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

    # 0. 内置 _magi2_engine 统一挂载到独立纯合法顶层包名 "_bz_magi2_engine"：
    #    绝不继承 ComfyUI 以绝对路径作为插件根包名（如 "K:\\...\\ComfyUI-Banzhang-All"），
    #    彻底避免热重载或延迟相对导入（如 from .attention import ...）时因父包名失效报 ModuleNotFoundError。
    builtin_dir = Path(__file__).resolve().parent.parent / "_magi2_engine"
    is_builtin_engine = plugin_dir.resolve() == builtin_dir.resolve()

    # 1. 仅对外部官方 MAGI-2-ComfyUI 目录，优先复用 ComfyUI 宿主已加载的包
    if not is_builtin_engine:
        host_bundle = _find_host_loaded_magi2(plugin_dir)
        if host_bundle is not None:
            _MAGI2_MOD_CACHE.update(host_bundle)
            return _MAGI2_MOD_CACHE

    # 2. 独立顶层命名空间包加载（内置引擎用 "_bz_magi2_engine"，外部回退用 "_bz_official_magi2_pkg"）
    pkg_name = "_bz_magi2_engine" if is_builtin_engine else "_bz_official_magi2_pkg"
    if pkg_name not in sys.modules or not getattr(sys.modules.get(pkg_name), "__path__", None):
        for stale_key in [
            k for k in list(sys.modules.keys())
            if k == pkg_name or k.startswith(pkg_name + ".")
        ]:
            sys.modules.pop(stale_key, None)

        init_py = plugin_dir / "__init__.py"
        if init_py.is_file():
            spec = importlib.util.spec_from_file_location(
                pkg_name,
                str(init_py),
                submodule_search_locations=[str(plugin_dir)],
            )
            if spec is None or spec.loader is None:
                raise RuntimeError("无法为 MAGI-2 推理内核构建模块加载规范。")
            pkg = importlib.util.module_from_spec(spec)
        else:
            spec = importlib.machinery.ModuleSpec(pkg_name, None, is_package=True)
            spec.submodule_search_locations = [str(plugin_dir)]
            pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [str(plugin_dir)]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg
        # 不直接 exec 顶层 __init__.py 以免重复注册节点，仅作为包根承载子模块

    def _load_sub(rel_mod):
        full = pkg_name + "." + rel_mod
        if full in sys.modules:
            return sys.modules[full]
        parts = rel_mod.split(".")
        # 确保中间包已挂载且 __path__ / submodule_search_locations 完整，支持运行时延迟相对导入
        cur_pkg = pkg_name
        cur_dir = plugin_dir
        for p in parts[:-1]:
            cur_pkg = cur_pkg + "." + p
            cur_dir = cur_dir / p
            if cur_pkg not in sys.modules or not getattr(sys.modules.get(cur_pkg), "__path__", None):
                sub_init = cur_dir / "__init__.py"
                if sub_init.is_file():
                    sub_spec = importlib.util.spec_from_file_location(
                        cur_pkg,
                        str(sub_init),
                        submodule_search_locations=[str(cur_dir)],
                    )
                    sub_mod = importlib.util.module_from_spec(sub_spec)
                    sub_mod.__path__ = [str(cur_dir)]
                    sub_mod.__package__ = cur_pkg
                    sys.modules[cur_pkg] = sub_mod
                    sub_spec.loader.exec_module(sub_mod)
                else:
                    ns_spec = importlib.machinery.ModuleSpec(cur_pkg, None, is_package=True)
                    ns_spec.submodule_search_locations = [str(cur_dir)]
                    ns_mod = importlib.util.module_from_spec(ns_spec)
                    ns_mod.__path__ = [str(cur_dir)]
                    ns_mod.__package__ = cur_pkg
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
    refiner_mod = None
    try:
        refiner_mod = _load_sub("backend.refiner")
    except Exception:
        refiner_mod = None
    # 预加载 Refiner 运行期依赖子模块，避免 20+ 分钟采样后延迟相对导入因热重载清包报错
    for _pre_mod in ("backend.w4a8_ops", "backend.pread_safetensors", "backend.refiner_quant"):
        try:
            _load_sub(_pre_mod)
        except Exception:
            pass

    _MAGI2_MOD_CACHE.update({
        "loaded": True,
        "pkg_name": pkg_name,
        "pkg": sys.modules[pkg_name],
        "plugin_dir": plugin_dir,
        "paths": paths_mod,
        "pipeline": pipeline_mod,
        "nodes": nodes_mod,
        "advisor": advisor_mod,
        "refiner": refiner_mod,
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
    has_similar = False
    has_entropack = False

    has_mamad = False
    cuda_ok = False
    sm_major = 0
    try:
        if torch.cuda.is_available():
            cuda_ok = True
            sm_major = int(torch.cuda.get_device_capability(0)[0])
            _ma = None
            try:
                from .._magi2_engine.backend import mamad_attention as _ma
            except Exception:
                try:
                    _ma = importlib.import_module("_magi2_engine.backend.mamad_attention")
                except Exception:
                    _ma = None
            if _ma is not None and _ma.usable(torch.device("cuda", 0)):
                has_mamad = True
                avail.insert(0, "Mamad Attention")
    except Exception:
        pass

    if cuda_ok:
        has_similar = True
        avail.append("Similar")

    try:
        import sageattention  # noqa: F401
        if cuda_ok:
            has_sage = True
            avail.append("SageAttention")
    except Exception:
        pass

    try:
        import triton  # noqa: F401
        has_triton = True
    except Exception:
        pass

    # comfy_kitchen 探测：Sol Sparse 与 Spark 独立判断，避免签名差异导致互相吞掉
    try:
        import comfy_kitchen as ck
        if cuda_ok:
            if hasattr(ck, "sol_attn_is_available"):
                sol_ok = False
                dev = torch.device("cuda", 0)
                for args in ((dev, 128), (dev,), ()):
                    try:
                        sol_ok = bool(ck.sol_attn_is_available(*args))
                        break
                    except TypeError:
                        continue
                    except Exception:
                        break
                if sol_ok:
                    has_sol_sparse = True
                    avail.append("Sol Sparse")
            # Spark 需要 comfy-kitchen >= 0.2.44 且 CUDA 可用（或存在对应实现）
            ck_ver = str(getattr(ck, "__version__", "") or "")
            ver_ok = True
            if ck_ver:
                try:
                    parts = [int(p) for p in ck_ver.split(".")[:3]]
                    while len(parts) < 3:
                        parts.append(0)
                    ver_ok = tuple(parts) >= (0, 2, 44)
                except Exception:
                    ver_ok = True
            if ver_ok:
                has_spark = True
                avail.append("Spark")
    except Exception:
        pass

    # Flash H8 底层走 PyTorch 内置 aten._scaled_dot_product_flash_attention（无需 flash_attn 包）
    if cuda_ok and sm_major >= 8:
        has_flash = True
        avail.append("Flash H8")

    try:
        import cupy  # noqa: F401
        import entropack  # noqa: F401
        has_entropack = True
    except Exception:
        pass

    return {
        "available": avail,
        "mamad": has_mamad,
        "sage": has_sage,
        "triton": has_triton,
        "sol_sparse": has_sol_sparse,
        "flash": has_flash,
        "spark": has_spark,
        "similar": has_similar,
        "entropack": has_entropack,
    }


def _auto_pip_disabled():
    val = str(os.environ.get("BANZHANG_NO_AUTO_PIP", "")).strip().lower()
    return val in ("1", "true", "yes", "on")


def _plugin_wheels_args():
    """若插件根目录存在 wheels/ 文件夹，则附加 --find-links 支持离线/断网自动安装。"""
    wheels_dir = Path(__file__).resolve().parent.parent / "wheels"
    if wheels_dir.is_dir():
        return ["--find-links", str(wheels_dir)]
    return []


def _parse_ver_tuple(ver_str, n=2):
    parts = []
    for seg in str(ver_str or "0").split(".")[:n]:
        digits = "".join(ch for ch in seg if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < n:
        parts.append(0)
    return tuple(parts[:n])


def _current_numpy_pin():
    """锁住用户当前 numpy 版本，防止 pip 安装子依赖时把 numpy 1.x 偷升到 2.x 导致 cv2/numba 报错。"""
    try:
        import numpy as _np
        ver = str(getattr(_np, "__version__", "")).strip()
        if ver:
            return "numpy=={}".format(ver), _parse_ver_tuple(ver, 2)
    except Exception:
        pass
    return None, (0, 0)


def ensure_magi2_base_deps():
    """按需自动补装 MAGI-2 的轻量通用纯 Python 依赖（diffusers / imageio-ffmpeg），绝不改动 PyTorch / NumPy。"""
    if _auto_pip_disabled():
        return
    missing = []
    try:
        import diffusers  # noqa: F401
    except Exception:
        missing.append("diffusers>=0.30.0")
    try:
        import imageio_ffmpeg  # noqa: F401
    except Exception:
        missing.append("imageio-ffmpeg>=0.4.0")
    if not missing:
        return

    print("📦 [班长·MAGI-2] 首次运行检测到缺少基础通用依赖 {}，正在安全自动安装（不改动 PyTorch/NumPy）...".format(", ".join(missing)), flush=True)
    np_pin, _ = _current_numpy_pin()
    cmd = [sys.executable, "-m", "pip", "install"] + _plugin_wheels_args() + missing
    if np_pin:
        cmd.append(np_pin)
    try:
        subprocess.run(cmd, check=True, timeout=600)
        importlib.invalidate_caches()
        print("✅ [班长·MAGI-2] 基础依赖自动安装完成。", flush=True)
    except Exception as exc:
        print("⚠️ [班长·MAGI-2] 基础依赖自动安装未成功（{}），后续将提示手动安装命令。".format(exc), flush=True)


def _check_cupy_cuda_match():
    """检查当前已安装的 cupy 是否与 PyTorch CUDA 主版本匹配且 NVRTC 可用。返回 (ok, reason)。"""
    try:
        import cupy
    except Exception:
        return False, "missing"
    cuda_ver = getattr(torch.version, "cuda", None)
    if not cuda_ver:
        return False, "no_cuda"
    torch_cuda_major = _parse_ver_tuple(cuda_ver, 1)[0]
    try:
        rt_ver = int(cupy.cuda.runtime.runtimeGetVersion())
        cupy_cuda_major = rt_ver // 1000
        if cupy_cuda_major != torch_cuda_major:
            return False, "mismatch_{}_vs_{}".format(cupy_cuda_major, torch_cuda_major)
    except Exception as exc:
        return False, "runtime_err:{}".format(exc)
    # 额外探测 NVRTC 动态库是否可加载（拦截 CUDA 13 下装了 cupy-cuda12x 缺 nvrtc64_120_0.dll 的隐蔽坑）
    try:
        _ = cupy.cuda.nvrtc.getVersion()
    except Exception as exc:
        return False, "nvrtc_err:{}".format(exc)
    return True, "ok"


def ensure_entropack_runtime():
    """
    当用户选用 EntroPack 量化模型时，按需智能安装/修复 EntroPack 运行时（dahuffman + 匹配 CUDA 的 cupy + --no-deps entropack）。
    严格原则：
      1) 绝不改动用户的 PyTorch；
      2) 强制锁定用户当前 numpy 版本，防止把 numpy 1.x 偷升到 2.x 破坏 cv2/numba；
      3) CUDA 13 + PyTorch < 2.10（或 numpy 1.x）自动选用 cupy-cuda13x==13.6.0，避开 cupy 14 Stream 协议与 numpy 2 冲突；
      4) 若环境变量 BANZHANG_NO_AUTO_PIP=1 则仅检查不安装。
    """
    has_ep = False
    has_dh = False
    try:
        import entropack  # noqa: F401
        has_ep = True
    except Exception:
        pass
    try:
        import dahuffman  # noqa: F401
        has_dh = True
    except Exception:
        pass

    cupy_was_loaded = "cupy" in sys.modules
    cupy_ok, cupy_reason = _check_cupy_cuda_match()
    if has_ep and has_dh and cupy_ok:
        return

    cuda_ver = getattr(torch.version, "cuda", None)
    if not cuda_ver:
        raise RuntimeError(
            "EntroPack 量化模型需要 NVIDIA CUDA 版 PyTorch，当前环境未检测到 CUDA 支持。请改选 QTIP / W4A8 模型。"
        )
    cuda_major = _parse_ver_tuple(cuda_ver, 1)[0]
    torch_ver_t = _parse_ver_tuple(getattr(torch, "__version__", "0.0"), 2)
    np_pin, np_ver_t = _current_numpy_pin()

    if cuda_major == 12:
        cupy_pkg = "cupy-cuda12x<14"
        wrong_cupy = "cupy-cuda13x"
    elif cuda_major >= 13:
        # PyTorch < 2.10 缺少 __cuda_stream__ 协议，且 numpy 1.x 环境不能装要求 numpy>=2 的 cupy 14.x
        if torch_ver_t < (2, 10) or (np_ver_t[0] > 0 and np_ver_t[0] < 2):
            cupy_pkg = "cupy-cuda13x==13.6.0"
        else:
            cupy_pkg = "cupy-cuda13x>=14"
        wrong_cupy = "cupy-cuda12x"
    else:
        raise RuntimeError(
            "EntroPack 运行时仅支持 CUDA 12.x / 13.x（当前 CUDA {}）。请改选 QTIP / W4A8 模型。".format(cuda_ver)
        )

    manual_tip = (
        "手动安装命令（不改动 PyTorch）：\n"
        "  pip install \"dahuffman>=0.4\" \"{}\" {}\n"
        "  pip install --no-deps entropack"
    ).format(cupy_pkg, ("\"{}\"".format(np_pin) if np_pin else ""))

    if _auto_pip_disabled():
        raise RuntimeError(
            "当前选择了 EntroPack 模型，但环境缺少/不匹配运行时（cupy状态={}，entropack={}），且已设置 BANZHANG_NO_AUTO_PIP=1 禁用自动安装。\n{}".format(
                cupy_reason, has_ep, manual_tip
            )
        )

    print(
        "📦 [班长·MAGI-2] 首次使用 EntroPack 模型，正在按本机环境（PyTorch {} / CUDA {}）自动配置安全运行时（不改动 PyTorch）...".format(
            getattr(torch, "__version__", "?"), cuda_ver
        ),
        flush=True,
    )
    wheels_args = _plugin_wheels_args()

    try:
        # 若此前装了错配 CUDA 版本的 cupy，先卸载干净
        if not cupy_ok and cupy_reason != "missing":
            print("🔧 [班长·MAGI-2] 检测到已有 CuPy 与 CUDA {} 不匹配（{}），正在清理错配版本...".format(cuda_ver, cupy_reason), flush=True)
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", wrong_cupy, "cupy-cuda13x" if cupy_pkg.startswith("cupy-cuda13x==") else wrong_cupy], check=False, timeout=180)

        pkgs = []
        if not has_dh:
            pkgs.append("dahuffman>=0.4")
        if not cupy_ok:
            pkgs.append(cupy_pkg)
        if pkgs:
            if np_pin:
                pkgs.append(np_pin)
            subprocess.run([sys.executable, "-m", "pip", "install"] + wheels_args + pkgs, check=True, timeout=600)

        if not has_ep:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps"] + wheels_args + ["entropack"], check=True, timeout=300)

        importlib.invalidate_caches()
    except Exception as exc:
        raise RuntimeError(
            "自动安装 EntroPack 运行时失败：{}\n{}\n或者改选无需额外依赖的 QTIP / W4A8 模型。".format(exc, manual_tip)
        )

    # 如果本次修复替换了进程中已加载的旧 cupy C 扩展，必须重启一次 ComfyUI 才能彻底生效
    if cupy_was_loaded and not cupy_ok:
        raise RuntimeError(
            "✅ 已自动为您安装/修复与 CUDA {} 匹配的 EntroPack 运行时（{} + entropack，未改动 PyTorch）。\n"
            "由于旧版 CuPy 已在本次进程中加载，请重启一次 ComfyUI 即可直接流畅运行 EntroPack 模型！".format(cuda_ver, cupy_pkg)
        )

    ok_after, reason_after = _check_cupy_cuda_match()
    try:
        import entropack  # noqa: F401
        import dahuffman  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "EntroPack 运行时已安装但当前进程导入失败（{}），请重启一次 ComfyUI 后再试。".format(exc)
        )
    if not ok_after:
        raise RuntimeError(
            "EntroPack 运行时已安装（{}），请重启一次 ComfyUI 以加载新的 CUDA 运行时。".format(reason_after)
        )
    print("✅ [班长·MAGI-2] EntroPack 安全运行时已就绪（{} + entropack）。".format(cupy_pkg), flush=True)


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
    cleaned = _clean_extra_dir(probe_path) if probe_path else ""
    if cleaned and os.path.exists(cleaned):
        target = cleaned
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


def estimate_compute_vram_gb(width, height, seconds, fps, batch_size=1, attention_backend="Auto"):
    """估算当前画幅与时长在 MAGI-2 DiT 采样阶段需要的计算显存（GiB）。
    区分现代低显存注意力（Mamad / Sage / Sol Sparse / Flash H8）与默认全量注意力，
    避免高估 5~6 GiB 导致 24G+ 显卡缓存吃不满。
    """
    w = max(64, int(width))
    h = max(64, int(height))
    sec = max(0.04, float(seconds))
    fps_f = max(1.0, float(fps))
    bs = max(1, int(batch_size))

    t_lat = max(1, int(math.ceil(sec * fps_f / 4.0)) + 1)
    v_tokens = (w // 16) * (h // 16) * t_lat
    a_tokens = max(1, int(math.ceil(sec * 25.0)))
    total_tokens = v_tokens + a_tokens

    attn_key = str(attention_backend or "Auto")
    low_mem_attn = attn_key in ("Mamad Attention", "SageAttention", "Sol Sparse", "Flash H8", "Spark")
    if low_mem_attn:
        # 经 RTX 3090 实测校准：736x416 10s (含参考图 44.4k tokens) 非缓存 PyTorch 峰值 11.55 GiB
        compute_gb = 4.2 + (total_tokens / 1000.0) * (0.185 + 0.08 * (bs - 1))
    else:
        # 默认全量注意力保持保守估算
        compute_gb = 4.5 + (total_tokens / 1000.0) * (0.24 + 0.10 * (bs - 1))
    return round(compute_gb, 2)


def compute_adaptive_plan(
    hw,
    strategy="balanced",
    width=640,
    height=352,
    seconds=5.0,
    fps=12.5,
    batch_size=1,
    is_entropack=False,
):
    """
    千卡自适应调度公式（第一性原理全硬件闭环）：
    根据真实空闲显存、系统可用内存、GPU SM 架构、注意力后端和本次分辨率/时长，
    动态给出最优 VRAM 缓存、RAM 缓存、experts_per_batch、token_chunk、tile_size 与注意力后端。
    既保证 8G/12G/16G 显卡与 16G/32G 内存绝不爆显存/内存、24G 显卡绝不触发 Windows WDDM 共享显存溢出，
    又让 24G/32G/48G/80G 显卡与 64G/128G 内存充分吃满。
    """
    vram_total = float(hw.get("vram_total_gb") or 0.0)
    vram_free = float(hw.get("vram_free_gb") or 0.0)
    ram_total = float(hw.get("ram_total_gb") or 32.0)
    ram_free = float(hw.get("ram_free_gb") or 16.0)
    sm_major = int(hw.get("sm_major") or 0)
    attn_info = hw.get("attention") or {}

    # 0. 先择优确定注意力后端（用于精准估算激活显存峰值）
    if attn_info.get("mamad"):
        rec_attn = "Mamad Attention"
    elif sm_major >= 8 and attn_info.get("sage"):
        rec_attn = "SageAttention"
    elif sm_major >= 8 and attn_info.get("sol_sparse"):
        rec_attn = "Sol Sparse"
    elif sm_major >= 8 and attn_info.get("flash"):
        rec_attn = "Flash H8"
    else:
        rec_attn = "Default"

    compute_gb = estimate_compute_vram_gb(
        width, height, seconds, fps, batch_size, attention_backend=rec_attn
    )

    # WDDM 防溢出基准护盾：Windows 下超过物理显存 ~90% 会静默落入共享显存（速度暴跌 6~10 倍）
    if os.name == "nt":
        wddm_base = max(2.0, min(4.5, vram_total * 0.12)) if vram_total >= 14.0 else 1.8
    else:
        wddm_base = max(1.6, min(3.5, vram_total * 0.08)) if vram_total >= 14.0 else 1.4

    # 与底层 entropack_ops._compute_memory_streaming_profile 对齐的动态系统保留公式
    # 额外为 OS 页面缓存 + Qwen/ComfyUI 残留留出安全余量，避免 32G 内存机器跌破 4G 引发分页抖动
    if ram_total <= 18.0 or ram_free < 10.0:
        staging_est_gb = 0.375
    elif ram_total <= 36.0 or ram_free < 26.0:
        staging_est_gb = 1.0
    elif ram_total <= 72.0 or ram_free < 56.0:
        staging_est_gb = 2.0
    else:
        staging_est_gb = 3.5
    base_os_reserve = max(6.5, min(14.0, ram_total * 0.24)) + staging_est_gb + 2.5

    if strategy == "conservative":
        vram_shield = max(wddm_base + 1.2, 3.6 if vram_total >= 16.0 else 2.4)
        ram_reserve = base_os_reserve + (2.0 if ram_total >= 32.0 else 1.5)
        epb_cap = 64
        chunk_cap = 1024
    elif strategy == "aggressive":
        vram_shield = max(wddm_base - 0.5, 2.0 if vram_total >= 16.0 else 1.5)
        ram_reserve = max(6.8, base_os_reserve - (2.5 if ram_total >= 24.0 else 1.5))
        epb_cap = 128
        chunk_cap = 2048
    else:
        # balanced：智能满载（推荐）
        vram_shield = max(wddm_base + 0.3, 2.5 if vram_total >= 16.0 else 1.8)
        ram_reserve = max(7.2, base_os_reserve - (1.0 if ram_total >= 24.0 else 0.5))
        epb_cap = 128
        chunk_cap = 2048

    # EntroPack 需额外 GPU 解包工作区 + CUDA 分配器碎片护盾（防 Windows WDDM 共享显存静默降速）
    if is_entropack:
        if strategy == "conservative":
            vram_shield = max(vram_shield, wddm_base + (2.4 if vram_total >= 16.0 else 1.6))
        elif strategy == "aggressive":
            vram_shield = max(vram_shield, wddm_base - (0.25 if vram_total >= 16.0 else 0.1))
        else:
            vram_shield = max(vram_shield, wddm_base + (0.9 if vram_total >= 16.0 else 0.7))

    # 1. 显存权重缓存预算（动态闭环公式：低卡保算力不爆，大卡充分吃满至 90 GiB）
    raw_vram_cache = vram_free - compute_gb - vram_shield
    if vram_total < 10.0:
        # 8G 显卡全力保计算显存不爆
        vram_cache_gb = 0.0
    elif vram_total < 14.0:
        # 12G 显卡允许少量安全热缓存（最多 2.5 GiB），长视频自动收缩至 0
        vram_cache_gb = max(0.0, round(min(raw_vram_cache, 2.5), 1))
    else:
        # 16G/24G/32G/48G/80G/96G 显卡动态吃满，留足 vram_shield 安全垫
        vram_cache_gb = max(0.0, round(min(raw_vram_cache, 90.0), 1))

    # 2. 系统内存权重缓存预算（与底层 entropack_ops 闭环对齐，16G 防抖、32G 吃满不崩、64G/128G 不浪费）
    if ram_total < 20.0:
        ram_cache_gb = max(0.0, round(min(ram_free - ram_reserve, 3.5), 1))
    else:
        ram_cache_gb = max(0.0, round(min(ram_free - ram_reserve, 160.0), 1))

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

    # 4. VAE 解码分块（解码前主模型已卸载释放显存；16G+ 显卡优先整帧 GPU 直出，遇极端长视频 OOM 底层会自动降级分块）
    if vram_total >= 16.0:
        tile_size = 0
    elif vram_total >= 10.0:
        tile_size = 512
    else:
        tile_size = 256

    # 5.5 EntroPack 专家计算精度自动择优：RTX 40/50 系 (SM 8.9+) 优先 INT8 (Fast) 提速 15%~33%；其余卡保持 BF16 (Exact)
    sm_minor = int(hw.get("sm_minor") or 0)
    rec_ep_compute = "INT8 (Fast)" if (sm_major > 8 or (sm_major == 8 and sm_minor >= 9)) else "BF16 (Exact)"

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
        "entropack_compute": rec_ep_compute,
        "fast_grouped_mm": fast_grouped_mm,
        "prefetch": True,
        "direct_io": True,
        "vram_shield_gb": round(vram_shield, 1),
        "compute_vram_gb": compute_gb,
        "io_badge": io_badge,
    }


def _clean_extra_dir(extra_dir):
    if not extra_dir:
        return ""
    return str(extra_dir).strip().strip('"').strip("'").strip()


def _scan_extra_directory(extra_dir):
    """扫描用户指定的外部目录（最多向下 5 层），分类识别 MAGI-2 全套模型（含 EntroPack 与 Refiner）。"""
    found = {
        "models": [],
        "loras": [],
        "text_encoders": [],
        "video_decoders": [],
        "audio_decoders": [],
        "i2v_vaes": [],
        "audio_stats": [],
        "refiners": [],
        "refiner_loras": [],
    }
    extra_dir = _clean_extra_dir(extra_dir)
    if not extra_dir:
        return found
    root = Path(extra_dir).expanduser()
    if not root.exists() or not root.is_dir():
        return found

    visited = set()
    queue = [(root, 0)]
    max_depth = 5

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
            lname = cur.name.lower()
            if "refiner" in lname:
                found["refiners"].append({"label": "[外部] " + cur.name, "value": str(cur)})
                continue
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
            # 仅当目录内真实存在 .safetensors 权重时才视为文本编码器，过滤纯 tokenizer 空壳目录
            if ("qwen" in cur.name.lower() or "text_encoder" in cur.name.lower()) and any(
                cur.glob("*.safetensors")
            ):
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
                # AudioVAE 要求传入含 pretrained_weight/ear_vae_44k.pyt 的目录；若直接扫到子文件则归位到上两级目录
                if entry.parent.name.lower() == "pretrained_weight":
                    ear_dir = entry.parent.parent
                    found["audio_decoders"].append({"label": "[外部] " + ear_dir.name, "value": str(ear_dir)})
            elif low.endswith(".pt") and ("refiner" in low or "adapter" in low or "1step" in low):
                found["refiner_loras"].append({"label": "[外部] " + name, "value": str(entry)})
            elif low.endswith(".pth") and ("wan" in low or "vae" in low):
                found["i2v_vaes"].append({"label": "[外部] " + name, "value": str(entry)})
            elif low.endswith(".safetensors"):
                if "qwen" in low:
                    found["text_encoders"].append({"label": "[外部] " + name, "value": str(entry)})
                elif "refiner" in low:
                    if "lora" in low or "1step" in low or "adapter" in low or "distill" in low:
                        found["refiner_loras"].append({"label": "[外部] " + name, "value": str(entry)})
                    else:
                        found["refiners"].append({"label": "[外部] " + name, "value": str(entry)})
                elif low.startswith("entropack_"):
                    found["models"].append({"label": "[外部] " + name, "value": str(entry)})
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
    extra_dir = _clean_extra_dir(extra_dir)
    result = {
        "models": [],
        "loras": [{"label": "关闭 (不使用加速 LoRA)", "value": "none"}],
        "text_encoders": [{"label": "自动识别 (推荐)", "value": "auto"}],
        "video_decoders": [{"label": "自动识别 (TurboVAE)", "value": "auto"}],
        "audio_decoders": [{"label": "自动识别 (EAR VAE 44k)", "value": "auto"}],
        "i2v_vaes": [{"label": "自动识别 (Wan2.2 VAE)", "value": "auto"}],
        "audio_stats": [{"label": "自动识别", "value": "auto"}],
        "refiners": [{"label": "自动识别 (INT8 / BF16)", "value": "auto"}],
        "refiner_loras": [{"label": "自动识别 (1步精修 LoRA)", "value": "auto"}],
        "defaults": {
            "model": "",
            "lora": "none",
            "text_encoder": "auto",
            "video_decoder": "auto",
            "audio_decoder": "auto",
            "i2v_vae": "auto",
            "refiner": "auto",
            "refiner_lora": "auto",
        },
        "extra_dir_valid": bool(extra_dir and os.path.isdir(os.path.expanduser(extra_dir))),
    }

    ext = _scan_extra_directory(extra_dir)
    all_keys = (
        "models", "loras", "text_encoders", "video_decoders",
        "audio_decoders", "i2v_vaes", "audio_stats", "refiners", "refiner_loras",
    )

    # 若用户指定了有效的外部目录，优先把外部目录扫出的模型与组件排在前面
    if result["extra_dir_valid"]:
        for k in all_keys:
            result[k].extend(ext.get(k, []))

    try:
        mods = import_official_magi2()
        paths_mod = mods["paths"]
        refiner_mod = mods.get("refiner")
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

        if refiner_mod is not None and hasattr(refiner_mod, "_found"):
            try:
                found_ref = refiner_mod._found(("diffusion_models", "magi2"))
                for name in found_ref:
                    if not refiner_mod._is_adapter(name):
                        result["refiners"].append({"label": str(name), "value": str(name)})
            except Exception:
                pass
            try:
                found_ad = refiner_mod._found()
                for name in found_ad:
                    if refiner_mod._is_adapter(name):
                        result["refiner_loras"].append({"label": str(name), "value": str(name)})
            except Exception:
                pass
    except Exception:
        pass

    if not result["extra_dir_valid"]:
        for k in all_keys:
            result[k].extend(ext.get(k, []))

    for k in all_keys:
        result[k] = _dedupe_options(result[k])

    # 记录外部目录找到的首个同类组件，便于用户保持「自动识别(auto)」时优先/无缝回退到外部目录
    result["ext_fallbacks"] = {
        "model": ext["models"][0]["value"] if ext["models"] else "",
        "lora": ext["loras"][0]["value"] if ext["loras"] else "",
        "text_encoder": ext["text_encoders"][0]["value"] if ext["text_encoders"] else "",
        "video_decoder": ext["video_decoders"][0]["value"] if ext["video_decoders"] else "",
        "audio_decoder": ext["audio_decoders"][0]["value"] if ext["audio_decoders"] else "",
        "vae": ext["i2v_vaes"][0]["value"] if ext["i2v_vaes"] else "",
        "audio_stats": ext["audio_stats"][0]["value"] if ext["audio_stats"] else "",
        "refiner": ext["refiners"][0]["value"] if ext["refiners"] else "",
        "refiner_lora": ext["refiner_loras"][0]["value"] if ext["refiner_loras"] else "",
    }

    # 选出最合理的默认值（外部目录有效且有模型时优先从外部目录挑；主模型优先 entropack > qtip_2bit，LoRA 优先 dmd2 v4 > v3）
    model_pool = ext["models"] if (result["extra_dir_valid"] and ext["models"]) else result["models"]
    if model_pool:
        picked = model_pool[0]["value"]
        for kw in ("entropack", "qtip_2bit"):
            hit = next((m["value"] for m in model_pool if kw in m["label"].lower()), "")
            if hit:
                picked = hit
                break
        result["defaults"]["model"] = picked

    lora_pool = ext["loras"] if (result["extra_dir_valid"] and ext["loras"]) else result["loras"]
    best_lora = "none"
    for lr in lora_pool:
        low = lr["label"].lower()
        if "dmd2_v4" in low or ("dmd2" in low and "v4" in low):
            best_lora = lr["value"]
            break
    if best_lora == "none":
        for lr in lora_pool:
            low = lr["label"].lower()
            if "dmd2" in low:
                best_lora = lr["value"]
                break
    result["defaults"]["lora"] = best_lora

    return result
