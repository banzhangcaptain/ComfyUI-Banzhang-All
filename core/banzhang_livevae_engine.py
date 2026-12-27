# -*- coding: utf-8 -*-
"""
⚡ 班长全家桶 — LiveVAE 流式视频 VAE 核心引擎（MiniMax-H3 / Wan2.2）
================================================================================
基于 MeiGen-AI/LiveVAE (Apache 2.0) 架构实现，面向 Windows/Linux 全平台 ComfyUI 用户：
  1. 三层自适应 2D 局部窗口注意力后端（零编译门槛）：
     - natten  : 若环境已装 NATTEN >= 0.21，优先走原生 FNA 算子；
     - triton  : 内置通用 Triton 2D 7x7 窗口注意力核（兼容 3090/4090/5090/H100，
                 零中间显存拷贝，无需 NATTEN）；
     - pytorch : 纯 PyTorch 分块窗口注意力兜底，确保裸机 Windows 100% 开箱即用。
  2. 原生 ComfyUI VAE 协议伪装 + ModelPatcher 显存托管：
     - 可直接接入官方 VAEDecode / VAEEncode、BanZhang_H3VAEDecodeFast、
       导演台 CSGlideCastCS、以及 BanzhangOmniModelLoader；
     - 自动配合「🛡️ 显存守卫」与「🧹 系统净化」卸载/换页，不常驻抢占显存。
  3. 自动识别 safetensors 权重类型（H3 / Wan2.2、Encoder / Decoder），无需额外 JSON。
================================================================================
"""

from __future__ import annotations

import importlib
import os
import math
import subprocess
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors import safe_open
    from safetensors.torch import load_file as load_safetensors
except Exception:
    safe_open = None
    load_safetensors = None

try:
    import comfy.model_management as model_management
    import comfy.model_patcher as model_patcher
    import comfy.utils as comfy_utils
except Exception:
    model_management = None
    model_patcher = None
    comfy_utils = None


# ==============================================================================
# 内置官方配置（与 MeiGen-AI/LiveVAE configs/h3.json、configs/wan2.2.json 完全一致）
# ==============================================================================

LIVEVAE_CONFIGS: dict[str, dict] = {
    "h3": {
        "name": "h3",
        "latent_channels": 24,
        "latent_mean": [
            0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
            -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
            -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
            -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
            -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
            -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
        ],
        "latent_std": [
            1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
            1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
            0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
            0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
            2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
            3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
        ],
        "patch_size": 16,
        "patch_size_t": 4,
        "frames_per_latent": (1, 4, 4, 4, 4),
        "frames_per_latent_repeat": True,
        "rope_theta": 10000.0,
        "rope_axes_dim": (16, 16, 16),
        "rope_time_unit": "frame",
        "rope_time_scale": 1.6666667,
        "rope_spatial_step": 0.5333333,
        "rope_precision": "bfloat16",
        "encoder": {
            "num_layers": 12,
            "num_attention_heads": 32,
            "attention_head_dim": 64,
            "window_size": (2, 7, 7),
            "num_register_tokens": 4,
            "ffn_mult": 4,
            "norm_eps": 1e-5,
        },
        "decoder": {
            "num_layers": 12,
            "num_attention_heads": 40,
            "attention_head_dim": 64,
            "window_size": (2, 7, 7),
            "num_register_tokens": 4,
            "ffn_mult": 4,
            "norm_eps": 1e-5,
        },
    },
    "wan2.2": {
        "name": "wan2.2",
        "latent_channels": 48,
        "latent_mean": [
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
            -0.1382, 0.0542, 0.2813, 0.0891, 0.157, -0.0098, 0.0375, -0.1825,
            -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
            -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.123,
            -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.052, 0.3748,
            0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
        ],
        "latent_std": [
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013,
            0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
            0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
            0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
            0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
            0.3971, 1.06, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
        ],
        "patch_size": 16,
        "patch_size_t": 4,
        "frames_per_latent": (1, 4),
        "frames_per_latent_repeat": False,
        "rope_theta": 10000.0,
        "rope_axes_dim": (24, 20, 20),
        "rope_time_unit": "latent",
        "rope_time_scale": 1.0,
        "rope_spatial_step": 1.0,
        "rope_precision": "float64",
        "encoder": {
            "num_layers": 12,
            "num_attention_heads": 40,
            "attention_head_dim": 64,
            "window_size": (2, 7, 7),
            "num_register_tokens": 4,
            "ffn_mult": 4,
            "norm_eps": 1e-5,
        },
        "decoder": {
            "num_layers": 12,
            "num_attention_heads": 39,
            "attention_head_dim": 64,
            "window_size": (2, 7, 7),
            "num_register_tokens": 4,
            "ffn_mult": 4,
            "norm_eps": 1e-5,
        },
    },
}

PIXEL_CHANNELS = 3
ROPE_PRECISIONS = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


# ==============================================================================
# 后端探测与通用 Triton 2D 局部窗口注意力核（支持全系 NVIDIA GPU）
# ==============================================================================

_HAS_NATTEN = False
_natten_fna_generic = None
try:
    from natten.backends.fna import cutlass_fna_generic as _natten_fna_generic
    _HAS_NATTEN = True
except Exception:
    _HAS_NATTEN = False

_HAS_TRITON = False
_TRITON_KERNEL = None
_TRITON_INSTALL_TRIED = False
_NO_AUTO_PIP_ENV = "BANZHANG_NO_AUTO_PIP"
triton = None
tl = None


def _build_triton_kernel():
    """在 Triton 可用时构建并缓存 2D 7x7 局部窗口注意力核（支持运行期安装后即时生效）。"""
    global _TRITON_KERNEL
    if _TRITON_KERNEL is not None:
        return _TRITON_KERNEL
    if not _HAS_TRITON or triton is None or tl is None:
        return None

    @triton.jit
    def _triton_window_attn_2d_kernel(
        Q_ptr, K_ptr, V_ptr, Out_ptr, Lse_ptr,
        stride_qb, stride_qn, stride_qh, stride_qd,
        stride_kb, stride_kn, stride_kh, stride_kd,
        stride_vb, stride_vn, stride_vh, stride_vd,
        stride_ob, stride_on, stride_oh, stride_od,
        stride_lb, stride_ln, stride_lh,
        H_grid, W_grid,
        NUM_HEADS,
        scale,
        KH: tl.constexpr,
        KW: tl.constexpr,
        K_PAD: tl.constexpr,
        D_HEAD: tl.constexpr,
    ):
        """每个 program 处理一个 (batch, head, spatial_token) 的 KH x KW 局部窗口注意力。
        零中间显存拷贝，精确复现 NATTEN 边界内缩（无 padding）逻辑，输出 (out, lse)。
        """
        pid_bh = tl.program_id(0)
        pid_n = tl.program_id(1)

        b = pid_bh // NUM_HEADS
        h = pid_bh % NUM_HEADS
        r = pid_n // W_grid
        c = pid_n % W_grid

        r_start = tl.maximum(0, tl.minimum(H_grid - KH, r - (KH // 2)))
        c_start = tl.maximum(0, tl.minimum(W_grid - KW, c - (KW // 2)))

        offs_d = tl.arange(0, D_HEAD)
        offs_k = tl.arange(0, K_PAD)
        k_win = KH * KW
        mask_k = offs_k < k_win

        dr = offs_k // KW
        dc = offs_k % KW
        kv_n = (r_start + dr) * W_grid + (c_start + dc)

        # 加载当前 query: (D_HEAD,)
        q_ptrs = Q_ptr + b * stride_qb + pid_n * stride_qn + h * stride_qh + offs_d * stride_qd
        q = tl.load(q_ptrs).to(tl.float32)

        # 一次加载窗口内所有 K: (K_PAD, D_HEAD)
        k_ptrs = (
            K_ptr
            + b * stride_kb
            + kv_n[:, None] * stride_kn
            + h * stride_kh
            + offs_d[None, :] * stride_kd
        )
        k_tile = tl.load(k_ptrs, mask=mask_k[:, None], other=0.0).to(tl.float32)

        # 计算窗口注意力分数与 logsumexp
        scores = tl.sum(k_tile * q[None, :], axis=1) * scale
        scores = tl.where(mask_k, scores, float("-inf"))
        m = tl.max(scores, axis=0)
        p = tl.exp(scores - m)
        s = tl.sum(p, axis=0)
        lse = m + tl.log(s)
        w = p / s

        # 一次加载窗口内所有 V: (K_PAD, D_HEAD)
        v_ptrs = (
            V_ptr
            + b * stride_vb
            + kv_n[:, None] * stride_vn
            + h * stride_vh
            + offs_d[None, :] * stride_vd
        )
        v_tile = tl.load(v_ptrs, mask=mask_k[:, None], other=0.0).to(tl.float32)
        out = tl.sum(v_tile * w[:, None], axis=0)

        out_ptrs = Out_ptr + b * stride_ob + pid_n * stride_on + h * stride_oh + offs_d * stride_od
        tl.store(out_ptrs, out.to(Out_ptr.dtype.element_ty))

        lse_ptr = Lse_ptr + b * stride_lb + pid_n * stride_ln + h * stride_lh
        tl.store(lse_ptr, lse)

    _TRITON_KERNEL = _triton_window_attn_2d_kernel
    return _TRITON_KERNEL


def _import_triton() -> bool:
    """尝试导入 triton 与 triton.language 并刷新就绪状态。"""
    global _HAS_TRITON, triton, tl
    if _HAS_TRITON and triton is not None and tl is not None:
        return True
    try:
        importlib.invalidate_caches()
        _t = importlib.import_module("triton")
        _tl = importlib.import_module("triton.language")
        triton = _t
        tl = _tl
        _HAS_TRITON = True
        return True
    except Exception:
        triton = None
        tl = None
        _HAS_TRITON = False
        return False


def _find_local_triton_wheel() -> Optional[Path]:
    """在插件根目录 wheels/ 中查找匹配当前 Python 版本的 triton-windows 离线包。"""
    wheels_dir = Path(__file__).resolve().parents[1] / "wheels"
    if not wheels_dir.is_dir():
        return None
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    candidates = sorted(wheels_dir.glob("triton_windows-*.whl"), reverse=True)
    for cand in candidates:
        name = cand.name.lower()
        if py_tag in name or "abi3" in name or "py3-none" in name:
            return cand
    return None


def _try_auto_install_triton() -> bool:
    """Windows + 算力 >= 7.0 的 CUDA 显卡缺少 Triton 时自动安装 triton-windows。

    安装优先级：
      1) 插件根目录 wheels/ 下的离线 triton_windows-*.whl（断网可用）；
      2) 在线 pip 安装 triton-windows（超时 300s）。
    任何失败均静默回退到内置纯 PyTorch 后端，绝不阻塞启动或打断出片。
    设环境变量 BANZHANG_NO_AUTO_PIP=1 可关闭自动安装。
    """
    global _TRITON_INSTALL_TRIED
    if _import_triton():
        return True
    if _TRITON_INSTALL_TRIED:
        return False
    _TRITON_INSTALL_TRIED = True

    if os.environ.get(_NO_AUTO_PIP_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        print(f"[⚡ LiveVAE] 已设 {_NO_AUTO_PIP_ENV}=1，跳过自动安装 triton-windows，将使用纯 PyTorch 后端。")
        return False
    if sys.platform != "win32" or not torch.cuda.is_available():
        return False
    cap = get_cuda_capability()
    if cap < (7, 0):
        return False

    local_whl = _find_local_triton_wheel()
    if local_whl is not None:
        attempts = [
            (
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", "--no-index", str(local_whl)],
                f"本地离线包 wheels/{local_whl.name}",
            ),
            (
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", str(local_whl)],
                f"本地离线包(含依赖) wheels/{local_whl.name}",
            ),
        ]
    else:
        attempts = [
            (
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "triton-windows"],
                "在线源 (triton-windows)",
            ),
        ]

    last_err = ""
    for cmd, desc in attempts:
        print(f"[⚡ LiveVAE] 未检测到 Triton，正在尝试从 {desc} 自动安装以启用极速视频编解码（仅首次执行）...")
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if res.returncode == 0 and _import_triton():
                _build_triton_kernel()
                print(f"[⚡ LiveVAE] ✅ triton-windows 自动安装成功（来源：{desc}），已立即启用 Triton 加速！")
                return True
            tail_lines = (res.stderr or res.stdout or "").strip().splitlines()[-2:]
            last_err = " | ".join(tail_lines)
        except Exception as exc:
            last_err = str(exc)

    print(f"[⚡ LiveVAE] ⚠️ triton-windows 自动安装未成功，已自动回退到纯 PyTorch 后端（不影响正常出片）：{last_err}")
    return False


# 模块加载时仅做轻量探测，绝不在启动期触发 pip 安装
_import_triton()
if _HAS_TRITON:
    _build_triton_kernel()


def get_cuda_capability() -> tuple[int, int]:
    """返回当前 CUDA 显卡算力 (major, minor)；无 CUDA 时返回 (0, 0)。"""
    if not torch.cuda.is_available():
        return (0, 0)
    try:
        return tuple(int(v) for v in torch.cuda.get_device_capability(0))
    except Exception:
        return (0, 0)


def resolve_livevae_dtype(requested: str | torch.dtype | None = "auto") -> torch.dtype:
    """按显卡算力自动选择安全且最快的运行精度：
    - 算力 >= 8.0（RTX 2050 / 30 / 40 / 50 系等）：优先 bf16；
    - 算力 <  8.0（RTX 2060~2080 / GTX 16 系 / GTX 10 系）：自动走 fp16，避免无原生 bf16 报错或降速。
    """
    cap = get_cuda_capability()
    bf16_hw_ok = (cap >= (8, 0)) if torch.cuda.is_available() else True

    if requested is None or (isinstance(requested, str) and requested.strip().lower() in ("", "auto")):
        return torch.bfloat16 if bf16_hw_ok else torch.float16

    if requested == torch.float16 or (isinstance(requested, str) and requested.strip().lower() in ("fp16", "float16")):
        return torch.float16

    if requested == torch.bfloat16 or (isinstance(requested, str) and requested.strip().lower() in ("bf16", "bfloat16")):
        if not bf16_hw_ok:
            print(f"[⚡ LiveVAE] 当前显卡算力 {cap[0]}.{cap[1]} 不支持原生 BF16，已自动切换为 FP16 运行。")
            return torch.float16
        return torch.bfloat16

    return torch.bfloat16 if bf16_hw_ok else torch.float16


def resolve_window_backend(requested: str = "auto") -> str:
    """选择最优可用窗口注意力后端：auto 按 natten(>=8.0) -> triton(>=7.0) -> pytorch 降级。
    在 Windows + 算力 >= 7.0 的显卡上若缺少 Triton，会先尝试从本地 wheels/ 或在线自动安装一次 triton-windows。
    """
    req = (requested or "auto").strip().lower()
    has_cuda = torch.cuda.is_available()
    cap = get_cuda_capability()
    natten_ok = _HAS_NATTEN and has_cuda and cap >= (8, 0)

    if req == "natten":
        if natten_ok:
            return "natten"
        print("[⚡ LiveVAE] 当前环境或显卡不支持 NATTEN，自动降级为可用后端。")
        req = "auto"

    if req == "pytorch":
        return "pytorch"

    # auto 且已有 natten 时直接用 natten，不必触发 Triton 安装
    if req == "auto" and natten_ok:
        return "natten"

    # 需要用到 Triton 时，若 Windows + 算力 >= 7.0 尚未安装，先尝试离线 wheels/ 优先 + 在线兜底自动安装
    if has_cuda and cap >= (7, 0) and not _HAS_TRITON:
        _try_auto_install_triton()

    triton_ok = _HAS_TRITON and (_build_triton_kernel() is not None) and has_cuda and cap >= (7, 0)

    if req == "triton":
        if triton_ok:
            return "triton"
        if has_cuda and cap < (7, 0):
            print(f"[⚡ LiveVAE] 当前显卡算力 {cap[0]}.{cap[1]} 低于 Triton 最低要求 (7.0)，已自动切换纯 PyTorch 后端。")
        else:
            print("[⚡ LiveVAE] 未检测到可用 Triton/CUDA，自动降级为纯 PyTorch。")
        return "pytorch"

    if triton_ok:
        return "triton"
    return "pytorch"


_WIN_IDX_CACHE: dict[tuple[int, int, int, int, str], torch.Tensor] = {}


def _get_window_indices(h: int, w: int, kh: int, kw: int, device: torch.device) -> torch.Tensor:
    key = (h, w, kh, kw, str(device))
    idx = _WIN_IDX_CACHE.get(key)
    if idx is None:
        eff_kh, eff_kw = min(kh, h), min(kw, w)
        half_h, half_w = eff_kh // 2, eff_kw // 2
        rows = torch.arange(h, device=device)
        cols = torch.arange(w, device=device)
        r_start = (rows - half_h).clamp(0, max(0, h - eff_kh))
        c_start = (cols - half_w).clamp(0, max(0, w - eff_kw))
        r_win = r_start[:, None] + torch.arange(eff_kh, device=device)[None, :]
        c_win = c_start[:, None] + torch.arange(eff_kw, device=device)[None, :]
        rr = r_win[:, None, :, None].expand(h, w, eff_kh, eff_kw)
        cc = c_win[None, :, None, :].expand(h, w, eff_kh, eff_kw)
        idx = (rr * w + cc).reshape(h * w, eff_kh * eff_kw)
        if len(_WIN_IDX_CACHE) > 32:
            _WIN_IDX_CACHE.clear()
        _WIN_IDX_CACHE[key] = idx
    return idx


def window_attention_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    height: int,
    width: int,
    kernel_size: tuple[int, int],
    scale: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """统一 2D 局部窗口注意力接口。
    输入 q, k, v: (B, N, H, D) 其中 N = height * width
    返回 out: (B, N, H, D), lse: (B, N, H) float32
    """
    kh = min(kernel_size[0], height)
    kw = min(kernel_size[1], width)
    B, N, H, D = q.shape

    if backend == "natten" and _HAS_NATTEN and q.is_cuda:
        shape = (B, height, width, H, D)
        out, lse = _natten_fna_generic(
            q.contiguous().view(shape),
            k.contiguous().view(shape),
            v.contiguous().view(shape),
            kernel_size=(kh, kw),
            stride=(1, 1),
            dilation=(1, 1),
            is_causal=(False, False),
            scale=scale,
            return_lse=True,
        )
        return out.view(B, N, H, D), lse.view(B, N, H)

    if backend == "triton" and _HAS_TRITON and q.is_cuda and (kh * kw <= 64) and (D in (32, 64, 128)):
        kernel = _build_triton_kernel()
        if kernel is not None:
            q_c = q.contiguous()
            k_c = k.contiguous()
            v_c = v.contiguous()
            out = torch.empty_like(q_c)
            lse = torch.empty((B, N, H), device=q.device, dtype=torch.float32)
            k_pad = 1 << (kh * kw - 1).bit_length()
            if k_pad < 16:
                k_pad = 16
            grid = (B * H, N)
            kernel[grid](
                q_c, k_c, v_c, out, lse,
                q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
                k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
                v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                height, width, H, scale,
                KH=kh, KW=kw, K_PAD=k_pad, D_HEAD=D,
                num_warps=4,
            )
            return out, lse

    # 纯 PyTorch 零依赖兜底（按 head 分块控制显存峰值）
    win_idx = _get_window_indices(height, width, kh, kw, q.device)
    K = win_idx.shape[1]
    flat_idx = win_idx.reshape(-1)
    out = torch.empty_like(q)
    lse = torch.empty((B, N, H), device=q.device, dtype=torch.float32)
    q_bhnd = q.permute(0, 2, 1, 3)
    k_bhnd = k.permute(0, 2, 1, 3)
    v_bhnd = v.permute(0, 2, 1, 3)
    head_chunk = 8 if N >= 2048 else 16
    for h0 in range(0, H, head_chunk):
        h1 = min(H, h0 + head_chunk)
        qh = q_bhnd[:, h0:h1]
        kh_w = k_bhnd[:, h0:h1].index_select(2, flat_idx).view(B, h1 - h0, N, K, D)
        vh_w = v_bhnd[:, h0:h1].index_select(2, flat_idx).view(B, h1 - h0, N, K, D)
        logits = torch.einsum("bhnd,bhnkd->bhnk", qh, kh_w).float() * scale
        lse_h = torch.logsumexp(logits, dim=-1)
        probs = (logits - lse_h.unsqueeze(-1)).exp().to(q.dtype)
        out_h = torch.einsum("bhnk,bhnkd->bhnd", probs, vh_w)
        out[:, :, h0:h1, :] = out_h.permute(0, 2, 1, 3)
        lse[:, :, h0:h1] = lse_h.permute(0, 2, 1)
    return out, lse


def fmha_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Carrier 短序列全注意力（5~10 个 token），返回 (out, lse)。"""
    q_t = q.permute(0, 2, 1, 3)  # (B, H, Nq, D)
    k_t = k.permute(0, 2, 1, 3)
    v_t = v.permute(0, 2, 1, 3)
    logits = torch.matmul(q_t, k_t.transpose(-2, -1)).float() * scale
    lse = torch.logsumexp(logits, dim=-1)
    probs = (logits - lse.unsqueeze(-1)).exp().to(q.dtype)
    out = torch.matmul(probs, v_t).permute(0, 2, 1, 3)
    return out, lse.permute(0, 2, 1)


# ==============================================================================
# 模型基础组件（权重键名与官方 LiveVAE safetensors 100% 精确对齐）
# ==============================================================================

def _latent_span(frames_per_latent: tuple[int, ...], repeat: bool, index: int) -> int:
    n = len(frames_per_latent)
    return frames_per_latent[index % n if repeat else min(index, n - 1)]


def _first_frame(frames_per_latent: tuple[int, ...], repeat: bool, index: int) -> int:
    n = len(frames_per_latent)
    if repeat:
        return (index // n) * sum(frames_per_latent) + sum(frames_per_latent[: index % n])
    return sum(frames_per_latent[: min(index, n - 1)]) + max(0, index - (n - 1)) * frames_per_latent[-1]


def _rms_norm(x: torch.Tensor, normalized_shape, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    w = weight.float() if weight is not None else None
    return F.rms_norm(x.float(), normalized_shape, w, eps).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = x_rot.chunk(2, dim=-1)
    rotated = x_rot * cos + torch.cat([-second, first], dim=-1) * sin
    if x_pass.shape[-1] == 0:
        return rotated
    return torch.cat([rotated, x_pass], dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.normalized_shape, self.weight, self.eps)


class _GateProjection(nn.Module):
    def __init__(self, dim: int, inner_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, 2 * inner_dim)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, ffn_mult: int) -> None:
        super().__init__()
        inner_dim = ffn_mult * dim
        self.net = nn.ModuleList([_GateProjection(dim, inner_dim), nn.Identity(), nn.Linear(inner_dim, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_layer, out_layer = self.net[0].proj, self.net[2]
        inner, gate = F.linear(x, gate_layer.weight, gate_layer.bias).chunk(2, dim=-1)
        return F.linear(inner * F.silu(gate), out_layer.weight, out_layer.bias)


class _WindowCache:
    def __init__(self, max_latents: int) -> None:
        self.max_latents = max_latents
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.keys)

    def push(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.keys.append(key)
        self.values.append(value)
        if len(self.keys) > self.max_latents:
            del self.keys[0], self.values[0]


class _Patchify(nn.Module):
    def __init__(self, patch_size: int, patch_size_t: int) -> None:
        super().__init__()
        self.patch_size, self.patch_size_t = patch_size, patch_size_t

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, C, slots, H, W = frames.shape
        p, pt = self.patch_size, self.patch_size_t
        nl, h, w = slots // pt, H // p, W // p
        x = frames.view(B, C, nl, pt, h, p, w, p)
        return x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, nl * h * w, C * pt * p * p)


class _Unpatchify(nn.Module):
    def __init__(self, patch_size: int, patch_size_t: int, channels: int = PIXEL_CHANNELS) -> None:
        super().__init__()
        self.patch_size, self.patch_size_t, self.channels = patch_size, patch_size_t, channels

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        B = tokens.shape[0]
        p, pt, c = self.patch_size, self.patch_size_t, self.channels
        x = tokens.view(B, 1, height, width, c, pt, p, p)
        return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, c, pt, height * p, width * p)


class _RoPE3D(nn.Module):
    def __init__(self, theta: float, axes_dim: tuple[int, int, int], spatial_step: float, precision: str) -> None:
        super().__init__()
        self.axes_dim = tuple(int(d) for d in axes_dim)
        self.spatial_step = float(spatial_step)
        self.precision = precision
        self._compute_dtype = torch.float64 if precision == "float64" else torch.float32
        self._freqs = [
            (1.0 / theta ** (torch.arange(0, d, 2, dtype=self._compute_dtype) / d)).to(ROPE_PRECISIONS[precision])
            for d in self.axes_dim
        ]
        self._tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, times: torch.Tensor, height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tuple(times.tolist()), height, width, str(device))
        table = self._tables.get(key)
        if table is None:
            grids = [
                times.to(device=device, dtype=torch.float32),
                torch.arange(height, dtype=torch.float32, device=device) * self.spatial_step,
                torch.arange(width, dtype=torch.float32, device=device) * self.spatial_step,
            ]
            positions = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)[None].to(self._compute_dtype)
            angles = torch.cat([positions[..., axis, None] * freq.to(device=device, dtype=self._compute_dtype) for axis, freq in enumerate(self._freqs)], dim=-1)
            angles = angles.tile(2).unsqueeze(2)
            table = (angles.cos().float(), angles.sin().float())
            if len(self._tables) > 32:
                self._tables.clear()
            self._tables[key] = table
        return table


class _CausalWindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, window_size: tuple[int, int, int], eps: float, backend: str) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.window_size = tuple(int(k) for k in window_size)
        self.backend = backend
        inner_dim = num_heads * head_dim
        self.norm_q = _RMSNorm(head_dim, eps, elementwise_affine=False)
        self.norm_k = _RMSNorm(head_dim, eps, elementwise_affine=False)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim)])

    def new_cache(self) -> _WindowCache:
        return _WindowCache(max_latents=self.window_size[0] - 1)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int], cache: _WindowCache) -> torch.Tensor:
        height, width = grid
        patch_tokens = height * width
        num_latents = len(cache) + 1
        dtype = x.dtype
        scale = self.head_dim ** -0.5

        cos, sin = rope
        cos = cos.view(num_latents, patch_tokens, 1, -1).to(dtype)
        sin = sin.view(num_latents, patch_tokens, 1, -1).to(dtype)

        query = _rms_norm(self.to_q(x).unflatten(2, (self.num_heads, self.head_dim)), (self.head_dim,), None, self.norm_q.eps)
        key = _rms_norm(self.to_k(x).unflatten(2, (self.num_heads, self.head_dim)), (self.head_dim,), None, self.norm_k.eps)
        value = self.to_v(x).unflatten(2, (self.num_heads, self.head_dim))

        patch_query = query[:, :patch_tokens]
        rotated_query = _apply_rope(patch_query, cos[-1], sin[-1])

        all_keys = [*cache.keys, key]
        all_values = [*cache.values, value]

        kernel_size = (self.window_size[1], self.window_size[2])
        patch_outs: list[torch.Tensor] = []
        patch_lses: list[torch.Tensor] = []

        for i, (k_lat, v_lat) in enumerate(zip(all_keys, all_values)):
            rot_k = _apply_rope(k_lat[:, :patch_tokens], cos[i], sin[i])
            out, lse = window_attention_2d(
                rotated_query, rot_k, v_lat[:, :patch_tokens],
                height, width, kernel_size, scale, self.backend,
            )
            patch_outs.append(out)
            patch_lses.append(lse)

        register_key = torch.cat([k_lat[:, patch_tokens:] for k_lat in all_keys], dim=1)
        register_value = torch.cat([v_lat[:, patch_tokens:] for v_lat in all_values], dim=1)
        out_pc, lse_pc = fmha_with_lse(patch_query, register_key, register_value, scale)
        patch_outs.append(out_pc)
        patch_lses.append(lse_pc)

        # Carrier queries attend to all tokens of each latent in window
        register_query = query[:, patch_tokens:]
        reg_outs: list[torch.Tensor] = []
        reg_lses: list[torch.Tensor] = []
        for k_lat, v_lat in zip(all_keys, all_values):
            out_r, lse_r = fmha_with_lse(register_query, k_lat, v_lat, scale)
            reg_outs.append(out_r)
            reg_lses.append(lse_r)

        cache.push(key, value)

        # 精确 log-sum-exp 合并
        def _merge(outs: list[torch.Tensor], lses: list[torch.Tensor]) -> torch.Tensor:
            lse_stack = torch.stack([l.float() for l in lses], dim=0)
            weights = (lse_stack - lse_stack.logsumexp(dim=0, keepdim=True)).exp().unsqueeze(-1).unbind(0)
            return sum(o.float() * w for o, w in zip(outs, weights)).to(dtype)

        patch_rows = _merge(patch_outs, patch_lses)
        reg_rows = _merge(reg_outs, reg_lses)
        merged = torch.cat([patch_rows, reg_rows], dim=1).flatten(2, 3)
        return self.to_out[0](merged)


class _CausalWindowBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, window_size: tuple[int, int, int], ffn_mult: int, norm_eps: float, backend: str) -> None:
        super().__init__()
        self.norm1 = _RMSNorm(dim, norm_eps)
        self.attn = _CausalWindowAttention(dim, num_heads, head_dim, window_size, norm_eps, backend)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = _RMSNorm(dim, norm_eps)
        self.ff = _FeedForward(dim, ffn_mult)
        self.scale2 = nn.Parameter(torch.zeros(dim))

    def new_cache(self) -> _WindowCache:
        return self.attn.new_cache()

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int], cache: _WindowCache) -> torch.Tensor:
        attn_out = self.attn.forward(self.norm1.forward(x), rope, grid, cache)
        x = x + attn_out * self.scale1
        x = x + self.ff.forward(self.norm2.forward(x)) * self.scale2
        return x


class _LiveVAETrunkBase(nn.Module):
    def __init__(self, cfg: dict, part: str, backend: str) -> None:
        super().__init__()
        pcfg = cfg[part]
        self.part = part
        self.model_name = cfg["name"]
        self.dim = pcfg["num_attention_heads"] * pcfg["attention_head_dim"]
        self.latent_channels = int(cfg["latent_channels"])
        self.patch_size = int(cfg["patch_size"])
        self.patch_size_t = int(cfg["patch_size_t"])
        self.frames_per_latent = tuple(int(f) for f in cfg["frames_per_latent"])
        self.frames_per_latent_repeat = bool(cfg["frames_per_latent_repeat"])
        self.rope_time_unit = str(cfg["rope_time_unit"])
        self.rope_time_scale = float(cfg["rope_time_scale"])
        self.window_size = tuple(int(k) for k in pcfg["window_size"])
        self.backend = backend

        self.register_buffer("latent_mean", torch.tensor(cfg["latent_mean"], dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("latent_std", torch.tensor(cfg["latent_std"], dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)
        self.register_tokens = nn.Parameter(torch.zeros(1, pcfg["num_register_tokens"], self.dim))
        self.rope = _RoPE3D(cfg["rope_theta"], cfg["rope_axes_dim"], cfg["rope_spatial_step"], cfg["rope_precision"])
        self.transformer_blocks = nn.ModuleList([
            _CausalWindowBlock(
                dim=self.dim,
                num_heads=pcfg["num_attention_heads"],
                head_dim=pcfg["attention_head_dim"],
                window_size=self.window_size,
                ffn_mult=pcfg["ffn_mult"],
                norm_eps=pcfg["norm_eps"],
                backend=backend,
            )
            for _ in range(pcfg["num_layers"])
        ])
        self.norm_out = nn.LayerNorm(self.dim, eps=pcfg["norm_eps"])

    def set_backend(self, backend: str) -> None:
        self.backend = backend
        for blk in self.transformer_blocks:
            blk.attn.backend = backend

    def _window_times(self, first: int, last: int) -> torch.Tensor:
        idx = range(first, last + 1)
        if self.rope_time_unit == "frame":
            units = [_first_frame(self.frames_per_latent, self.frames_per_latent_repeat, i) for i in idx]
        else:
            units = list(idx)
        times = self.rope_time_scale * torch.tensor(units, dtype=torch.float32)
        return times - times[0]


class LiveVAEEncoderNet(_LiveVAETrunkBase):
    def __init__(self, cfg: dict, backend: str) -> None:
        super().__init__(cfg, "encoder", backend)
        self.patchify = _Patchify(self.patch_size, self.patch_size_t)
        self.proj_in = nn.Linear(PIXEL_CHANNELS * self.patch_size_t * self.patch_size * self.patch_size, self.dim)
        self.proj_out = nn.Linear(self.dim, 2 * self.latent_channels)

    @torch.inference_mode()
    def encode_video(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, T, H, W) in [-1, 1] -> normalized latents (B, C, T_lat, H/16, W/16)"""
        B, C, T, H, W = x.shape
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(f"LiveVAE 编码要求分辨率为 {self.patch_size} 的倍数，当前为 {W}x{H}")
        h, w = H // self.patch_size, W // self.patch_size
        device = self.register_tokens.device
        dtype = self.proj_in.weight.dtype

        caches = [blk.new_cache() for blk in self.transformer_blocks]
        carriers = torch.cat([self.register_tokens, torch.zeros_like(self.register_tokens[:, :1])], dim=1)
        carriers_b = carriers.expand(B, -1, -1)

        pieces: list[torch.Tensor] = []
        pos = 0
        lat_idx = 0
        while pos < T:
            if model_management is not None:
                model_management.throw_exception_if_processing_interrupted()
            span = _latent_span(self.frames_per_latent, self.frames_per_latent_repeat, lat_idx)
            if pos + span > T:
                # 末尾不足一个 span 时按最后一帧补齐（兼容 ComfyUI 单帧/非对齐输入）
                chunk_real = x[:, :, pos:T].to(device=device, dtype=dtype)
                pad_n = (pos + span) - T
                chunk_real = torch.cat([chunk_real, chunk_real[:, :, -1:].expand(-1, -1, pad_n, -1, -1)], dim=2)
            else:
                chunk_real = x[:, :, pos:pos + span].to(device=device, dtype=dtype)
            pos += span

            if span < self.patch_size_t:
                zeros = chunk_real.new_zeros(B, PIXEL_CHANNELS, self.patch_size_t - span, H, W)
                chunk_in = torch.cat([zeros, chunk_real], dim=2)
            else:
                chunk_in = chunk_real

            tokens = self.proj_in(self.patchify(chunk_in))
            tokens = torch.cat([tokens, carriers_b], dim=1)

            times = self._window_times(lat_idx - len(caches[0]), lat_idx)
            rope = self.rope(times, h, w, device)
            for blk, cache in zip(self.transformer_blocks, caches):
                tokens = blk.forward(tokens, rope, (h, w), cache)
            lat_idx += 1

            moments = self.proj_out(self.norm_out(tokens[:, : h * w]))
            moments = moments.view(B, 1, h, w, -1).permute(0, 4, 1, 2, 3)
            mean = moments[:, : self.latent_channels]
            z = (mean.float() - self.latent_mean.to(device)) / self.latent_std.to(device)
            pieces.append(z.cpu())

        return torch.cat(pieces, dim=2)


class LiveVAEDecoderNet(_LiveVAETrunkBase):
    def __init__(self, cfg: dict, backend: str) -> None:
        super().__init__(cfg, "decoder", backend)
        self.proj_in = nn.Linear(self.latent_channels, self.dim)
        self.proj_out = nn.Linear(self.dim, PIXEL_CHANNELS * self.patch_size_t * self.patch_size * self.patch_size)
        self.unpatchify = _Unpatchify(self.patch_size, self.patch_size_t)

    def output_num_frames(self, num_latents: int) -> int:
        return sum(_latent_span(self.frames_per_latent, self.frames_per_latent_repeat, i) for i in range(num_latents))

    @torch.inference_mode()
    def iter_decode_video(
        self,
        z: torch.Tensor,
        chunk_latents: int = 4,
        output_device: Optional[torch.device] = None,
    ):
        """O(1) 常量内存流式解码生成器：每解完一小批 latent 立刻 yield [B, 3, T_chunk, H, W]，
        绝不整段分配完整视频张量，供 FrameSink / H3帧流直写编码器管道。"""
        B, C, T_lat, h, w = z.shape
        if C != self.latent_channels:
            raise ValueError(f"LiveVAE 解码通道不匹配：期望 {self.latent_channels}，实际 {C}")
        # 以实际计算权重 proj_in.weight.device 为准，兼容部分加载(full load: False)场景
        device = self.proj_in.weight.device
        dtype = self.proj_in.weight.dtype
        out_dev = output_device if output_device is not None else torch.device("cpu")
        chunk_latents = max(1, int(chunk_latents))

        caches = [blk.new_cache() for blk in self.transformer_blocks]
        reg = self.register_tokens.to(device=device, dtype=dtype)
        carriers = torch.cat([reg, torch.zeros_like(reg[:, :1])], dim=1)
        carriers_b = carriers.expand(B, -1, -1)
        mean_d = self.latent_mean.to(device=device, dtype=torch.float32)
        std_d = self.latent_std.to(device=device, dtype=torch.float32)

        buf = []
        for j in range(T_lat):
            if model_management is not None:
                model_management.throw_exception_if_processing_interrupted()
            zj = z[:, :, j:j + 1].to(device=device, dtype=torch.float32)
            zj = (zj * std_d + mean_d).to(dtype)
            tokens = self.proj_in(zj[:, :, 0].permute(0, 2, 3, 1).reshape(B, h * w, C))
            tokens = torch.cat([tokens, carriers_b], dim=1)

            times = self._window_times(j - len(caches[0]), j)
            rope = self.rope(times, h, w, device)
            for blk, cache in zip(self.transformer_blocks, caches):
                tokens = blk.forward(tokens, rope, (h, w), cache)

            span = _latent_span(self.frames_per_latent, self.frames_per_latent_repeat, j)
            out_dev_proj = self.proj_out.weight.device
            tok_out = tokens[:, : h * w]
            if tok_out.device != out_dev_proj:
                tok_out = tok_out.to(out_dev_proj)
            pix = self.unpatchify(self.proj_out(self.norm_out(tok_out)), h, w)
            pix = pix[:, :, self.patch_size_t - span:].float()
            pix = pix.mul_(0.5).add_(0.5).clamp_(0.0, 1.0)
            buf.append(pix.to(device=out_dev, non_blocking=False))

            if len(buf) >= chunk_latents or j == T_lat - 1:
                yield buf[0] if len(buf) == 1 else torch.cat(buf, dim=2)
                buf.clear()

    @torch.inference_mode()
    def decode_video(
        self,
        z: torch.Tensor,
        output_device: Optional[torch.device] = None,
        output_buffer: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """z: (B, C, T_lat, h, w) normalized latents -> float32 pixels (B, 3, T, H, W) in [0, 1]。
        若传入 output_buffer 则直接写入，消除双倍整段 float32 内存拷贝。"""
        B, C, T_lat, h, w = z.shape
        if C != self.latent_channels:
            raise ValueError(f"LiveVAE 解码通道不匹配：期望 {self.latent_channels}，实际 {C}")
        out_dev = output_buffer.device if output_buffer is not None else (
            output_device if output_device is not None else torch.device("cpu")
        )
        total_frames = self.output_num_frames(T_lat)
        if output_buffer is not None:
            out_buf = output_buffer
        else:
            out_buf = torch.empty(
                (B, PIXEL_CHANNELS, total_frames, h * self.patch_size, w * self.patch_size),
                device=out_dev,
                dtype=torch.float32,
            )

        write_pos = 0
        for chunk in self.iter_decode_video(z, chunk_latents=1, output_device=out_dev):
            span = int(chunk.shape[2])
            out_buf[:, :, write_pos:write_pos + span].copy_(chunk, non_blocking=False)
            write_pos += span

        return out_buf


# ==============================================================================
# 权重自动探测与配对（支持单文件或成对文件）
# ==============================================================================

def inspect_livevae_safetensors(path: str) -> Optional[dict]:
    """零内存开销探测一个 safetensors 文件是否为 LiveVAE 权重（兼容官方双文件与二合一单文件）。
    若不是返回 None；若是返回 {"family": "h3"|"wan2.2", "part": "encoder"|"decoder"|"both", "latent_channels": int}。
    """
    if not path or not os.path.isfile(path) or not path.lower().endswith(".safetensors"):
        return None
    if safe_open is None:
        return None
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            # 1) 二合一单文件格式（encoder.* + decoder.* 前缀）
            if (
                "encoder.register_tokens" in keys
                and "decoder.register_tokens" in keys
                and "encoder.transformer_blocks.0.attn.to_q.weight" in keys
                and "decoder.transformer_blocks.0.attn.to_q.weight" in keys
            ):
                enc_in = tuple(f.get_slice("encoder.proj_in.weight").get_shape())
                enc_out = tuple(f.get_slice("encoder.proj_out.weight").get_shape())
                dec_in = tuple(f.get_slice("decoder.proj_in.weight").get_shape())
                dec_out = tuple(f.get_slice("decoder.proj_out.weight").get_shape())
                if enc_in[1] != 3072 or dec_out[0] != 3072:
                    return None
                enc_ch = enc_out[0] // 2
                dec_ch = dec_in[1]
                if enc_ch != dec_ch:
                    return None
                if enc_ch == 24:
                    return {"family": "h3", "part": "both", "latent_channels": 24}
                if enc_ch == 48:
                    return {"family": "wan2.2", "part": "both", "latent_channels": 48}
                return None

            # 2) 官方拆分单半文件格式（encoder.safetensors 或 decoder.safetensors）
            if "register_tokens" not in keys or "transformer_blocks.0.attn.to_q.weight" not in keys:
                return None
            proj_in_shape = tuple(f.get_slice("proj_in.weight").get_shape())
            proj_out_shape = tuple(f.get_slice("proj_out.weight").get_shape())
    except Exception:
        return None

    # Encoder: proj_in=(dim, 3*4*16*16=3072), proj_out=(2*C, dim)
    # Decoder: proj_in=(dim, C), proj_out=(3072, dim)
    if proj_in_shape[1] == 3072:
        part = "encoder"
        latent_ch = proj_out_shape[0] // 2
    elif proj_out_shape[0] == 3072:
        part = "decoder"
        latent_ch = proj_in_shape[1]
    else:
        return None

    if latent_ch == 24:
        family = "h3"
    elif latent_ch == 48:
        family = "wan2.2"
    else:
        return None
    return {"family": family, "part": part, "latent_channels": latent_ch}


def find_paired_livevae_file(path: str, target_part: str, family: str) -> Optional[str]:
    """在同一目录自动寻找配对的另一半（例如给了 decoder.safetensors 自动找 encoder.safetensors）。"""
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        return None
    # 优先检查标准文件名
    preferred = os.path.join(folder, f"{target_part}.safetensors")
    if os.path.isfile(preferred):
        info = inspect_livevae_safetensors(preferred)
        if info and info["part"] == target_part and info["family"] == family:
            return preferred
    # 再扫描同目录其他 safetensors
    try:
        for fn in os.listdir(folder):
            if not fn.lower().endswith(".safetensors"):
                continue
            cand = os.path.join(folder, fn)
            if os.path.abspath(cand) == os.path.abspath(path):
                continue
            info = inspect_livevae_safetensors(cand)
            if info and info["part"] == target_part and info["family"] == family:
                return cand
    except Exception:
        pass
    return None


# ==============================================================================
# ComfyUI 标准 VAE 协议包装器（接入 ModelPatcher 显存调度）
# ==============================================================================

class _LiveVAEFirstStage(nn.Module):
    """封装 encoder / decoder 子网络作为 ComfyUI VAE 的 first_stage_model。"""

    def __init__(self, cfg: dict, encoder: Optional[LiveVAEEncoderNet], decoder: Optional[LiveVAEDecoderNet]) -> None:
        super().__init__()
        self._bz_is_livevae = True
        self.livevae_family = cfg["name"]
        self.frames_per_latent = tuple(int(f) for f in cfg["frames_per_latent"])
        self.frames_per_latent_repeat = bool(cfg["frames_per_latent_repeat"])
        self.patch_size = int(cfg["patch_size"])
        self.encoder = encoder
        self.decoder = decoder

    def decode_output_shape(self, latent_shape) -> tuple[int, int, int, int, int]:
        B, _C, T_lat, h, w = latent_shape
        nf = sum(_latent_span(self.frames_per_latent, self.frames_per_latent_repeat, i) for i in range(T_lat))
        return (B, PIXEL_CHANNELS, nf, h * self.patch_size, w * self.patch_size)

    def encode(self, x: torch.Tensor, device=None) -> torch.Tensor:
        if self.encoder is None:
            raise RuntimeError(
                f"当前 LiveVAE ({self.livevae_family}) 仅加载了解码器，未加载编码器权重。"
                "如需编码参考图/参考视频，请同时放置或选择对应的 encoder.safetensors。"
            )
        if x.ndim == 4:
            x = x.unsqueeze(2)
        return self.encoder.encode_video(x)

    def decode(self, z: torch.Tensor, output_buffer: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.decoder is None:
            raise RuntimeError(
                f"当前 LiveVAE ({self.livevae_family}) 仅加载了编码器，未加载解码器权重。"
                "如需解码视频，请同时放置或选择对应的 decoder.safetensors。"
            )
        out_dev = output_buffer.device if output_buffer is not None else torch.device("cpu")
        return self.decoder.decode_video(z, output_device=out_dev, output_buffer=output_buffer)

    def iter_decode(
        self,
        z: torch.Tensor,
        chunk_latents: int = 4,
        output_device: Optional[torch.device] = None,
    ):
        if self.decoder is None:
            raise RuntimeError(
                f"当前 LiveVAE ({self.livevae_family}) 仅加载了编码器，未加载解码器权重。"
                "如需解码视频，请同时放置或选择对应的 decoder.safetensors。"
            )
        out_dev = output_device if output_device is not None else torch.device("cpu")
        yield from self.decoder.iter_decode_video(z, chunk_latents=chunk_latents, output_device=out_dev)


class LiveVAEComfyWrapper:
    """完全兼容 ComfyUI `comfy.sd.VAE` 协议的 LiveVAE 包装对象。"""

    def __init__(
        self,
        family: str,
        encoder_path: Optional[str] = None,
        decoder_path: Optional[str] = None,
        backend: str = "auto",
        dtype: str | torch.dtype = "auto",
    ) -> None:
        if family not in LIVEVAE_CONFIGS:
            raise ValueError(f"不支持的 LiveVAE 模型家族: {family}")
        if not encoder_path and not decoder_path:
            raise ValueError("LiveVAE 至少需要提供 encoder 或 decoder 权重之一")

        self._bz_is_livevae = True
        self.livevae_family = family
        self.cfg = LIVEVAE_CONFIGS[family]
        self.backend = resolve_window_backend(backend)
        self.vae_dtype = resolve_livevae_dtype(dtype)
        self.device = model_management.vae_device() if model_management is not None else torch.device("cuda:0")
        self.offload_device = model_management.vae_offload_device() if model_management is not None else torch.device("cpu")

        enc_net = None
        dec_net = None

        if encoder_path:
            enc_net = LiveVAEEncoderNet(self.cfg, self.backend)
            sd = self._load_part_sd(encoder_path, "encoder.")
            enc_net.load_state_dict(sd, strict=True)
            enc_net.to(device=self.offload_device, dtype=self.vae_dtype).eval()
            del sd

        if decoder_path:
            dec_net = LiveVAEDecoderNet(self.cfg, self.backend)
            sd = self._load_part_sd(decoder_path, "decoder.")
            dec_net.load_state_dict(sd, strict=True)
            dec_net.to(device=self.offload_device, dtype=self.vae_dtype).eval()
            del sd

        self.first_stage_model = _LiveVAEFirstStage(self.cfg, enc_net, dec_net).eval()
        # 编码器(1.5G)与解码器(2.4G)分拆为两个独立 ModelPatcher：
        # 编码时只进编码器、解码时只进解码器，显著降低 4G/6G 低显存显卡峰值占用
        if model_patcher is not None:
            self.encoder_patcher = (
                model_patcher.ModelPatcher(enc_net, load_device=self.device, offload_device=self.offload_device)
                if enc_net is not None
                else None
            )
            self.decoder_patcher = (
                model_patcher.ModelPatcher(dec_net, load_device=self.device, offload_device=self.offload_device)
                if dec_net is not None
                else None
            )
            # 外部节点（如 H3 VAE 快速解码）直接 load vae.patcher 时，仅加载解码器
            self.patcher = self.decoder_patcher or self.encoder_patcher
        else:
            self.encoder_patcher = None
            self.decoder_patcher = None
            self.patcher = None

        # ComfyUI VAE 常用兼容属性
        self.latent_channels = int(self.cfg["latent_channels"])
        self.output_channels = 3
        self.latent_dim = 3
        self.downscale_index_formula = (4, 16, 16)
        self.upscale_index_formula = (4, 16, 16)
        self.downscale_ratio = (self._downscale_t, 16, 16)
        self.upscale_ratio = (self._upscale_t, 16, 16)
        self.output_device = model_management.intermediate_device() if model_management is not None else torch.device("cpu")

        parts_str = "+".join(p for p, ok in (("编码器", enc_net is not None), ("解码器", dec_net is not None)) if ok)
        print(
            f"[⚡ LiveVAE] 已就绪: 家族={family.upper()} | 模块={parts_str}(按需分载) | "
            f"后端={self.backend} | 精度={str(self.vae_dtype).replace('torch.', '')}"
        )

    @staticmethod
    def _load_sd(path: str) -> dict:
        if load_safetensors is not None and path.lower().endswith(".safetensors"):
            return load_safetensors(path, device="cpu")
        if comfy_utils is not None:
            return comfy_utils.load_torch_file(path)
        return torch.load(path, map_location="cpu")

    @classmethod
    def _load_part_sd(cls, path: str, prefix: str) -> dict:
        """按需读取官方单半文件或二合一单文件中的指定子网权重（零冗余内存读取）。"""
        if safe_open is not None and path.lower().endswith(".safetensors"):
            with safe_open(path, framework="pt", device="cpu") as f:
                all_keys = list(f.keys())
                prefixed = [k for k in all_keys if k.startswith(prefix)]
                if prefixed:
                    plen = len(prefix)
                    return {k[plen:]: f.get_tensor(k) for k in prefixed}
                return {k: f.get_tensor(k) for k in all_keys}
        sd = cls._load_sd(path)
        prefixed = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        return prefixed if prefixed else sd

    def _downscale_t(self, n_frames: int) -> int:
        fpl = self.cfg["frames_per_latent"]
        rep = self.cfg["frames_per_latent_repeat"]
        count = covered = 0
        while covered < n_frames:
            covered += _latent_span(fpl, rep, count)
            count += 1
        return max(1, count)

    def _upscale_t(self, n_latents: int) -> int:
        fpl = self.cfg["frames_per_latent"]
        rep = self.cfg["frames_per_latent_repeat"]
        return sum(_latent_span(fpl, rep, i) for i in range(n_latents))

    def spacial_compression_encode(self) -> int:
        return 16

    def spacial_compression_decode(self) -> int:
        return 16

    def temporal_compression_decode(self) -> int:
        return 4

    def process_input(self, image: torch.Tensor) -> torch.Tensor:
        return image * 2.0 - 1.0

    def process_output(self, image: torch.Tensor) -> torch.Tensor:
        return image

    def memory_used_encode(self, shape, dtype) -> int:
        # 编码器权重已由 encoder_patcher 单独统计，这里只留单帧流式激活余量（约 1.0 GB）
        return int(1.0 * (1024 ** 3))

    def memory_used_decode(self, shape, dtype) -> int:
        # 解码器权重已由 decoder_patcher 单独统计，这里只留单帧流式激活余量（约 1.2 GB）
        return int(1.2 * (1024 ** 3))

    def _ensure_loaded(self, part: str, mem_req: int) -> None:
        target_patcher = self.encoder_patcher if part == "encoder" else self.decoder_patcher
        if model_management is not None and target_patcher is not None:
            model_management.load_models_gpu([target_patcher], memory_required=mem_req)
            return
        # 无 ComfyUI 托管环境时的独立按需换页：先把另一半挪回 CPU，再把当前半部上 GPU
        if part == "encoder":
            if self.first_stage_model.decoder is not None:
                self.first_stage_model.decoder.to(device=self.offload_device)
            if self.first_stage_model.encoder is not None:
                self.first_stage_model.encoder.to(device=self.device, dtype=self.vae_dtype)
        else:
            if self.first_stage_model.encoder is not None:
                self.first_stage_model.encoder.to(device=self.offload_device)
            if self.first_stage_model.decoder is not None:
                self.first_stage_model.decoder.to(device=self.device, dtype=self.vae_dtype)

    @torch.inference_mode()
    def encode(self, pixel_samples: torch.Tensor) -> torch.Tensor:
        """兼容 ComfyUI `VAE.encode(pixel_samples)`：
        输入 [F, H, W, C] 或 [B, F, H, W, C] in [0, 1]，输出 [B, C_lat, T_lat, H/16, W/16]。
        """
        if pixel_samples.ndim == 4:
            # [F, H, W, 3] -> [1, 3, F, H, W]
            x = pixel_samples[..., :3].permute(3, 0, 1, 2).unsqueeze(0)
        elif pixel_samples.ndim == 5:
            if pixel_samples.shape[-1] in (3, 4):
                # [B, F, H, W, 3] -> [B, 3, F, H, W]
                x = pixel_samples[..., :3].permute(0, 4, 1, 2, 3)
            else:
                x = pixel_samples
        else:
            raise ValueError(f"LiveVAE.encode 不支持的输入形状: {tuple(pixel_samples.shape)}")

        x = self.process_input(x.float())
        self._ensure_loaded("encoder", self.memory_used_encode(x.shape, self.vae_dtype))
        return self.first_stage_model.encode(x).to(self.output_device)

    def encode_tiled(self, pixel_samples: torch.Tensor, **kwargs) -> torch.Tensor:
        # LiveVAE 本身就是流式恒定显存，直接走 encode 即可
        return self.encode(pixel_samples)

    @torch.inference_mode()
    def decode(self, samples_in: torch.Tensor, vae_options: Optional[dict] = None) -> torch.Tensor:
        """兼容 ComfyUI `VAE.decode(samples_in)`：
        输入 [B, C_lat, T_lat, h, w]，输出 [F, H, W, 3]（B=1）或 [B, F, H, W, 3] in [0, 1]。
        """
        if samples_in.ndim != 5:
            raise ValueError(f"LiveVAE.decode 期望 5D 视频潜空间，实际为 {tuple(samples_in.shape)}")
        self._ensure_loaded("decoder", self.memory_used_decode(samples_in.shape, self.vae_dtype))
        pixels = self.first_stage_model.decode(samples_in)  # [B, 3, T, H, W] in [0, 1]
        # ComfyUI 视频 VAEDecode 标准输出格式：[B, T, H, W, 3]（或 B=1 时 [T, H, W, 3]）
        out = pixels.permute(0, 2, 3, 4, 1).contiguous()
        if out.shape[0] == 1:
            out = out.squeeze(0)
        return out.to(self.output_device)

    def decode_tiled(self, samples: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.decode(samples)


def load_livevae_from_path(
    file_path: str,
    auto_pair: bool = True,
    backend: str = "auto",
    dtype: str | torch.dtype = "auto",
) -> Optional[LiveVAEComfyWrapper]:
    """给定单个 safetensors 路径，若是 LiveVAE（二合一或官方拆分）则自动识别家族并加载，否则返回 None。"""
    info = inspect_livevae_safetensors(file_path)
    if info is None:
        return None
    family = info["family"]
    part = info["part"]
    if part == "both":
        enc_path = file_path
        dec_path = file_path
    else:
        enc_path = file_path if part == "encoder" else None
        dec_path = file_path if part == "decoder" else None
        if auto_pair:
            if enc_path is None:
                enc_path = find_paired_livevae_file(file_path, "encoder", family)
            if dec_path is None:
                dec_path = find_paired_livevae_file(file_path, "decoder", family)
    return LiveVAEComfyWrapper(
        family=family,
        encoder_path=enc_path,
        decoder_path=dec_path,
        backend=backend,
        dtype=dtype,
    )
