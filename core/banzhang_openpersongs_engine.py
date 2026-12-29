# -*- coding: utf-8 -*-
"""👨‍🏫 班长 3DGS 人像一键重建核心引擎（OpenPersonGS 兼容 · 纯 GPU 零编译开箱即用）。

设计目标（面向千人 Windows 便携版 ComfyUI 用户）：
1. 零强制依赖、零本地 C++/CUDA 编译、纯 CUDA GPU 运行（已禁用 CPU 回退）：
   - 三层自适应 GPU 3DGS 渲染后端：gsplat（如已装预编译包）→ Triton GPU 核（免编译）→ 纯 PyTorch CUDA 分块渲染。
   - 顶部不硬导入任何可选包，保证所有用户 100% 正常注册节点；执行时要求可用 NVIDIA CUDA GPU。
2. 直接承接白底人像/转体视频（配合本插件既有白底抠图节点）：
   - 全流程 GPU 白底前景检测 + 相机中心防抖对齐 + 多视角 Visual Hull 3D 表面初始化。
   - 支持单张照片 2.5D 立体预览兜底（未连转体视频时不报错）。
3. 标准产物输出：
   - 标准 3DGS 二进制 `.ply`（兼容 SuperSplat / PlayCanvas / Blender / OpenPersonGS）。
   - 纯原生 WebGL2 单文件离线 `.html` 预览器（零 CDN、零联网、零 Node/Playwright，双击即 60FPS 360° 交互）。
   - 节点内轻量 3D 预览数据包与按输入指纹自动复用的断点缓存。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# ==============================================================================
# 常量与画质档位预设（对新人完全屏蔽底层迭代数与学习率）
# ==============================================================================

SH_C0 = 0.28209479177387814

QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "label": "快速预览",
        "train_res": 224,
        "max_frames": 24,
        "voxel_res": 56,
        "max_points": 18000,
        "steps": 260,
        "refine_steps": 60,
        "batch_tiles": 2,
        "lr_xyz": 0.0022,
        "lr_rgb": 0.015,
        "lr_scale": 0.008,
        "lr_rot": 0.004,
        "lr_opa": 0.04,
        "preview_points": 22000,
        "html_points": 45000,
    },
    "hd": {
        "label": "高清推荐",
        "train_res": 320,
        "max_frames": 36,
        "voxel_res": 72,
        "max_points": 42000,
        "steps": 520,
        "refine_steps": 140,
        "batch_tiles": 2,
        "lr_xyz": 0.0016,
        "lr_rgb": 0.012,
        "lr_scale": 0.006,
        "lr_rot": 0.003,
        "lr_opa": 0.035,
        "preview_points": 32000,
        "html_points": 80000,
    },
    "ultra": {
        "label": "极致细节",
        "train_res": 448,
        "max_frames": 48,
        "voxel_res": 88,
        "max_points": 85000,
        "steps": 900,
        "refine_steps": 240,
        "batch_tiles": 2,
        "lr_xyz": 0.0012,
        "lr_rgb": 0.010,
        "lr_scale": 0.005,
        "lr_rot": 0.0025,
        "lr_opa": 0.03,
        "preview_points": 42000,
        "html_points": 120000,
    },
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "quality": "hd",            # "fast" | "hd" | "ultra"
    "framing": "auto",          # "auto" | "full_body" | "half_body" | "head"
    "refine_detail": True,      # 精修人脸、发丝与衣物质感
    "clean_floaters": True,     # 自动清理悬浮杂点与重影
    "point_count": 0,           # 高斯点数量（0=自动跟随画质，手动范围 2000~150000）
    "splat_scale": 1.0,         # 高斯点大小倍率（0.20~3.00，默认 1.0）
    "bg_threshold": 0.95,       # 高级：白底识别阈值 (0.80 ~ 0.99)
    "arc_degrees": 360.0,       # 高级：转体覆盖角度（默认 360° 闭环）
    "fov_deg": 42.0,            # 高级：虚拟相机视场角
    "project_name": "",         # 高级：自定义项目名（留空自动生成）
    "force_retrain": False,     # 高级：忽略缓存重新训练
    "adv_open": False,          # UI 状态：高级抽屉是否展开
}


def parse_config(raw: Any) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    elif isinstance(raw, dict):
        cfg.update(raw)
    if cfg.get("quality") not in QUALITY_PRESETS:
        cfg["quality"] = "hd"
    if cfg.get("framing") not in ("auto", "full_body", "half_body", "head"):
        cfg["framing"] = "auto"
    cfg["refine_detail"] = bool(cfg.get("refine_detail", True))
    cfg["clean_floaters"] = bool(cfg.get("clean_floaters", True))
    try:
        pc = int(round(float(cfg.get("point_count", 0))))
        cfg["point_count"] = 0 if pc <= 0 else int(min(150000, max(2000, pc)))
    except Exception:
        cfg["point_count"] = 0
    try:
        cfg["splat_scale"] = round(float(min(3.0, max(0.2, float(cfg.get("splat_scale", 1.0))))), 2)
    except Exception:
        cfg["splat_scale"] = 1.0
    try:
        cfg["bg_threshold"] = float(min(0.995, max(0.75, float(cfg.get("bg_threshold", 0.95)))))
    except Exception:
        cfg["bg_threshold"] = 0.95
    try:
        cfg["arc_degrees"] = float(min(360.0, max(60.0, float(cfg.get("arc_degrees", 360.0)))))
    except Exception:
        cfg["arc_degrees"] = 360.0
    try:
        cfg["fov_deg"] = float(min(70.0, max(20.0, float(cfg.get("fov_deg", 42.0)))))
    except Exception:
        cfg["fov_deg"] = 42.0
    return cfg


# ==============================================================================
# 后端能力探测（零硬依赖，启动不加载 CUDA 扩展）
# ==============================================================================

_BACKEND_CACHE: Optional[Dict[str, Any]] = None


def require_cuda_device() -> torch.device:
    """强制获取可用 CUDA GPU 设备；本节点已完全禁用 CPU 运行机制。"""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "未检测到可用的 NVIDIA CUDA GPU。本节点仅支持 GPU 加速运行（已禁用 CPU 模式），"
            "请确认本机 NVIDIA 显卡驱动与 CUDA 版 PyTorch 环境正常。"
        )
    return torch.device("cuda", torch.cuda.current_device())


def detect_backend(force: bool = False) -> Dict[str, Any]:
    """探测本机可用的 GPU 3DGS 渲染后端：gsplat -> triton -> torch_cuda（不使用 CPU）。"""
    global _BACKEND_CACHE
    if _BACKEND_CACHE is not None and not force:
        return dict(_BACKEND_CACHE)

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = "未检测到 GPU"
    vram_total_gb = 0.0
    vram_used_gb = 0.0
    if cuda_ok:
        try:
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            gpu_name = props.name
            free_b, total_b = torch.cuda.mem_get_info(idx)
            vram_total_gb = round(total_b / (1024 ** 3), 1)
            vram_used_gb = round(max(0, total_b - free_b) / (1024 ** 3), 1)
        except Exception:
            pass

    has_gsplat = False
    if cuda_ok:
        try:
            import gsplat  # noqa: F401
            # 仅探测是否已有预编译 CUDA 扩展，绝不在探测期触发 nvcc 编译
            if hasattr(gsplat, "rasterization"):
                try:
                    from gsplat.cuda import _wrapper as _gw  # noqa: F401
                    if getattr(_gw, "_C", None) is not None:
                        has_gsplat = True
                except Exception:
                    has_gsplat = False
        except Exception:
            has_gsplat = False

    has_triton = False
    if cuda_ok:
        try:
            import triton  # noqa: F401
            import triton.language as tl  # noqa: F401
            has_triton = True
        except Exception:
            has_triton = False

    if has_gsplat:
        active = "gsplat"
        active_label = "gsplat 原生 CUDA 满速"
    elif has_triton:
        active = "triton"
        active_label = "Triton GPU 免编译加速"
    elif cuda_ok:
        active = "torch_cuda"
        active_label = "PyTorch GPU 零依赖引擎"
    else:
        active = "no_gpu"
        active_label = "需要 NVIDIA CUDA GPU"

    info = {
        "active": active,
        "active_label": active_label,
        "cuda": cuda_ok,
        "gpu_name": gpu_name,
        "vram_used_gb": vram_used_gb,
        "vram_total_gb": vram_total_gb,
        "has_gsplat": has_gsplat,
        "has_triton": has_triton,
    }
    _BACKEND_CACHE = dict(info)
    return info


# ==============================================================================
# 白底前景提取、构图判定与相机对齐（纯 GPU Tensor，零外部抠图依赖）
# ==============================================================================

@torch.no_grad()
def _to_gpu_rgb01(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """将 ComfyUI IMAGE [B, H, W, C] 直接搬至 GPU 并标准化为 [B, H, W, 3] float32(0..1)。"""
    t = tensor.detach().to(device=device, dtype=torch.float32, non_blocking=True)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.shape[-1] == 4:
        rgb = t[..., :3]
        a = t[..., 3:4]
        t = rgb * a + (1.0 - a)
    elif t.shape[-1] == 1:
        t = t.repeat(1, 1, 1, 3)
    else:
        t = t[..., :3]
    return t.clamp(0.0, 1.0).contiguous()


@torch.no_grad()
def extract_white_bg_masks_gpu(
    frames_rgb: torch.Tensor,
    bg_threshold: float = 0.95,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """纯 GPU 从白底/浅灰底人像序列提取平滑前景 Alpha，并自动估算人物构图与每帧质心。

    自适应采样图像上/左/右边缘的浅色背景基准色，并通过 GPU 边界连通扩散剔除外围浅灰/米白底，
    同时保护人物内部的白色衬衫/衣物不被误抠。
    输入 frames_rgb: [N, H, W, 3] float32 in [0, 1] (CUDA)
    输出 masks: [N, H, W] float32 in [0, 1] (CUDA)
    """
    n, h, w, _ = frames_rgb.shape
    device = frames_rgb.device

    # 1. 采样上/左/右三条外边界估算实际背景亮度（兼容纯白 0.99 与棚拍浅灰白 0.86~0.95）
    bw = max(2, min(6, min(h, w) // 24))
    top_b = frames_rgb[:, :bw, :, :].reshape(n, -1, 3)
    left_b = frames_rgb[:, :, :bw, :].reshape(n, -1, 3)
    right_b = frames_rgb[:, :, -bw:, :].reshape(n, -1, 3)
    border = torch.cat([top_b, left_b, right_b], dim=1)                 # [N, M, 3]
    bg_ref = border.median(dim=1).values                                 # [N, 3]
    bg_luma = bg_ref.mean(dim=-1, keepdim=True)                          # [N, 1]
    bg_sat = bg_ref.max(dim=-1, keepdim=True).values - bg_ref.min(dim=-1, keepdim=True).values
    is_light_bg = (bg_luma > 0.78) & (bg_sat < 0.14)                    # [N, 1]
    bg_ref_safe = torch.where(is_light_bg, bg_ref, torch.ones_like(bg_ref))

    # 2. 基于相对背景色差 + 高亮低饱和双重判定候选背景
    diff_bg = torch.linalg.norm(frames_rgb - bg_ref_safe[:, None, None, :], dim=-1)  # [N, H, W]
    tol = max(0.06, (1.0 - float(bg_threshold)) * 2.2 + 0.05)            # bg_threshold=0.95 -> tol≈0.16
    min_ch = frames_rgb.min(dim=-1).values
    max_ch = frames_rgb.max(dim=-1).values
    sat = max_ch - min_ch
    cand_bg = ((diff_bg < tol) & (min_ch > 0.72) & (sat < 0.14)).float()  # [N, H, W]

    # 3. GPU 低分辨率外边界连通域泛洪（保护人物内部白衬衫，只抠与外框连通的背景）
    fh = min(h, 128)
    fw = min(w, 128)
    cand_s = F.interpolate(cand_bg.unsqueeze(1), size=(fh, fw), mode="nearest")
    bg_flood = torch.zeros_like(cand_s)
    bg_flood[:, :, 0, :] = cand_s[:, :, 0, :]
    bg_flood[:, :, :, 0] = torch.maximum(bg_flood[:, :, :, 0], cand_s[:, :, :, 0])
    bg_flood[:, :, :, -1] = torch.maximum(bg_flood[:, :, :, -1], cand_s[:, :, :, -1])
    bg_flood[:, :, -1, :] = torch.maximum(bg_flood[:, :, -1, :], cand_s[:, :, -1, :] * 0.5)

    steps_flood = max(fh, fw) // 2 + 8
    for _ in range(steps_flood):
        nxt = F.max_pool2d(bg_flood, kernel_size=3, stride=1, padding=1) * cand_s
        bg_flood = torch.maximum(bg_flood, nxt)

    bg_full = F.interpolate(bg_flood, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    # 边缘柔化：在色差过渡带平滑过渡，彻底去除人物外圈白边
    soft_fg = ((diff_bg - tol * 0.55) / max(1e-4, tol * 0.65)).clamp(0.0, 1.0)
    fg = torch.where(bg_full > 0.35, soft_fg * (1.0 - bg_full * 0.85), torch.ones_like(soft_fg))
    fg = (fg > 0.28).float() * fg
    masks = F.avg_pool2d(fg.unsqueeze(1), kernel_size=3, stride=1, padding=1)[:, 0]

    centroids_x: List[float] = []
    centroids_y: List[float] = []
    bbox_heights: List[float] = []
    bbox_widths: List[float] = []
    bottom_touches: List[bool] = []
    min_pixels = max(32, int(h * w * 0.002))
    bottom_margin = h - max(4, int(h * 0.02))

    for i in range(n):
        ys, xs = torch.where(masks[i] > 0.35)
        if xs.numel() > min_pixels:
            y0 = int(ys.min().item())
            y1 = int(ys.max().item())
            x0 = int(xs.min().item())
            x1 = int(xs.max().item())
            centroids_x.append(float(xs.float().mean().item()) / max(1, w))
            centroids_y.append(float(ys.float().mean().item()) / max(1, h))
            bbox_heights.append((y1 - y0 + 1) / max(1, h))
            bbox_widths.append((x1 - x0 + 1) / max(1, w))
            bottom_touches.append(y1 >= bottom_margin)
        else:
            masks[i].fill_(1.0)
            centroids_x.append(0.5)
            centroids_y.append(0.5)
            bbox_heights.append(0.8)
            bbox_widths.append(0.5)
            bottom_touches.append(True)

    mean_bh = float(np.median(bbox_heights)) if bbox_heights else 0.75
    mean_bw = float(np.median(bbox_widths)) if bbox_widths else 0.40
    touch_ratio = float(np.mean(bottom_touches)) if bottom_touches else 0.0
    aspect = (mean_bh * h) / max(1.0, mean_bw * w)

    if touch_ratio < 0.35 and aspect >= 1.55:
        auto_framing = "full_body"
    elif aspect >= 1.25 and touch_ratio >= 0.35:
        auto_framing = "half_body"
    elif aspect < 1.25:
        auto_framing = "head"
    else:
        auto_framing = "full_body"

    stats = {
        "auto_framing": auto_framing,
        "centroids_x": centroids_x,
        "centroids_y": centroids_y,
        "mean_bbox_h": round(mean_bh, 3),
        "mean_bbox_w": round(mean_bw, 3),
        "touch_ratio": round(touch_ratio, 3),
    }
    return masks.contiguous(), stats


@torch.no_grad()
def _resize_and_center_frames_gpu(
    frames_rgb: torch.Tensor,
    masks: torch.Tensor,
    centroids_x: List[float],
    centroids_y: List[float],
    target_res: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """纯 GPU 统一缩放到目标训练分辨率，并根据每帧质心做轻微防抖居中对齐。"""
    n, h, w, _ = frames_rgb.shape
    scale = target_res / float(max(h, w))
    out_h = max(32, int(round(h * scale / 8.0)) * 8)
    out_w = max(32, int(round(w * scale / 8.0)) * 8)

    rgb_t = frames_rgb.permute(0, 3, 1, 2)        # [N, 3, H, W] (CUDA)
    msk_t = masks.unsqueeze(1)                    # [N, 1, H, W] (CUDA)

    rgb_r = F.interpolate(rgb_t, size=(out_h, out_w), mode="bilinear", align_corners=False)
    msk_r = F.interpolate(msk_t, size=(out_h, out_w), mode="bilinear", align_corners=False)

    med_cx = float(np.median(centroids_x)) if centroids_x else 0.5
    med_cy = float(np.median(centroids_y)) if centroids_y else 0.5

    aligned_rgb = torch.ones_like(rgb_r)
    aligned_msk = torch.zeros_like(msk_r)
    for i in range(n):
        dx = float(max(-0.08, min(0.08, med_cx - centroids_x[i]))) * out_w
        dy = float(max(-0.06, min(0.06, med_cy - centroids_y[i]))) * out_h
        sx = int(round(dx))
        sy = int(round(dy))
        if sx == 0 and sy == 0:
            aligned_rgb[i] = rgb_r[i]
            aligned_msk[i] = msk_r[i]
        else:
            src_y0 = max(0, -sy)
            src_y1 = min(out_h, out_h - sy)
            src_x0 = max(0, -sx)
            src_x1 = min(out_w, out_w - sx)
            dst_y0 = max(0, sy)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x0 = max(0, sx)
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            if dst_y1 > dst_y0 and dst_x1 > dst_x0:
                aligned_rgb[i, :, dst_y0:dst_y1, dst_x0:dst_x1] = rgb_r[i, :, src_y0:src_y1, src_x0:src_x1]
                aligned_msk[i, :, dst_y0:dst_y1, dst_x0:dst_x1] = msk_r[i, :, src_y0:src_y1, src_x0:src_x1]

    return aligned_rgb.permute(0, 2, 3, 1).contiguous(), aligned_msk[:, 0].contiguous()


# ==============================================================================
# 相机轨道生成与 Visual Hull 3D 表面初始化
# ==============================================================================

def build_orbit_cameras(
    n_views: int,
    h: int,
    w: int,
    arc_degrees: float = 360.0,
    fov_deg: float = 42.0,
    radius: float = 2.6,
    elev_deg: float = 0.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """构建绕 Y 轴 360°（或指定弧度）水平旋转的固定俯仰相机外参 (W2C) 与内参 K（纯 GPU）。

    坐标系约定（与标准 OpenCV / 3DGS 一致）：
    - 世界坐标：X 向右，Y 向上，Z 向前（面向 0° 相机）
    - 相机坐标：X 向右，Y 向下，Z 朝前（看向原点）
    """
    if device is None:
        device = require_cuda_device()
    fov_rad = math.radians(fov_deg)
    fy = 0.5 * h / math.tan(0.5 * fov_rad)
    fx = fy
    cx = 0.5 * w
    cy = 0.5 * h
    K = torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )

    closed = abs(arc_degrees - 360.0) < 1e-3
    if n_views <= 1:
        angles = [0.0]
    elif closed:
        angles = [2.0 * math.pi * i / n_views for i in range(n_views)]
    else:
        angles = [math.radians(arc_degrees) * i / max(1, n_views - 1) for i in range(n_views)]

    elev = math.radians(elev_deg)
    w2c_list = []
    up_world = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device)

    for az in angles:
        # 相机位置在半径为 radius 的圆周上
        cam_x = radius * math.cos(elev) * math.sin(az)
        cam_y = radius * math.sin(elev)
        cam_z = radius * math.cos(elev) * math.cos(az)
        cam_pos = torch.tensor([cam_x, cam_y, cam_z], dtype=torch.float32, device=device)

        forward = F.normalize(-cam_pos, dim=0)  # 指向原点 (相机 +Z)
        right = F.normalize(torch.cross(forward, up_world, dim=0), dim=0)
        # 相机坐标系下 +Y 向下：right=(+1,0,0), down=(0,-1,0), forward=(0,0,-1)
        down = F.normalize(torch.cross(forward, right, dim=0), dim=0)

        R = torch.stack([right, down, forward], dim=0)  # [3, 3]
        t = -(R @ cam_pos)                              # [3]
        w2c = torch.eye(4, dtype=torch.float32, device=device)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        w2c_list.append(w2c)

    return torch.stack(w2c_list, dim=0), K


@torch.no_grad()
def build_visual_hull_points(
    frames_rgb: torch.Tensor,
    masks: torch.Tensor,
    w2cs: torch.Tensor,
    K: torch.Tensor,
    voxel_res: int = 64,
    max_points: int = 36000,
    framing: str = "full_body",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """基于多视角白底掩码构建 Visual Hull 3D 表面点云与初始颜色/尺度。

    返回: (xyz [M,3], rgb [M,3], base_scale [M,3])
    """
    device = frames_rgb.device
    n_views, h, w, _ = frames_rgb.shape

    # 按构图估算合理的 3D 包围盒比例
    if framing == "head":
        bx, by, bz = 0.55, 0.65, 0.55
    elif framing == "half_body":
        bx, by, bz = 0.65, 0.85, 0.65
    else:
        bx, by, bz = 0.65, 0.95, 0.65

    nx = max(32, int(round(voxel_res * (bx / by))))
    ny = max(40, voxel_res)
    nz = nx

    xs = torch.linspace(-bx, bx, nx, device=device)
    ys = torch.linspace(-by, by, ny, device=device)
    zs = torch.linspace(-bz, bz, nz, device=device)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # [V, 3]
    total_v = pts.shape[0]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # 统计每个体素被多少视角的前景掩码覆盖，并累计可见颜色
    hit_count = torch.zeros(total_v, dtype=torch.float32, device=device)
    color_sum = torch.zeros((total_v, 3), dtype=torch.float32, device=device)
    weight_sum = torch.zeros(total_v, dtype=torch.float32, device=device)

    # 分块避免大网格占用过高显存
    chunk = 65536
    for v_idx in range(n_views):
        R = w2cs[v_idx, :3, :3]
        t = w2cs[v_idx, :3, 3]
        msk_v = masks[v_idx]         # [H, W]
        rgb_v = frames_rgb[v_idx]    # [H, W, 3]

        for s in range(0, total_v, chunk):
            p = pts[s:s + chunk]
            pc = p @ R.T + t
            z = pc[:, 2].clamp(min=0.1)
            u = (pc[:, 0] * fx / z + cx).round().long()
            v = (pc[:, 1] * fy / z + cy).round().long()
            in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (pc[:, 2] > 0.1)
            u_safe = u.clamp(0, w - 1)
            v_safe = v.clamp(0, h - 1)
            m_val = msk_v[v_safe, u_safe] * in_bounds.float()
            hit_count[s:s + chunk] += (m_val > 0.35).float()

            # 越靠近相机朝向的体素，颜色权重略高（近似前景表面着彩）
            depth_w = m_val * torch.exp(-0.5 * (z - 2.6).clamp(min=-1.0, max=2.0))
            c_val = rgb_v[v_safe, u_safe]
            color_sum[s:s + chunk] += c_val * depth_w[:, None]
            weight_sum[s:s + chunk] += depth_w

    # 容忍 12% 视角的微小动作/对齐误差
    req_hits = max(1.0, n_views * 0.86)
    occ = (hit_count >= req_hits).reshape(nx, ny, nz)

    # 如果太严格导致点太少，逐级放宽阈值
    for relax in (0.75, 0.60, 0.45):
        if int(occ.sum().item()) >= 1200:
            break
        occ = (hit_count >= max(1.0, n_views * relax)).reshape(nx, ny, nz)

    # 提取表面体素（6 邻域非全满）+ 保留一层外壳，大幅减少内部冗余点
    occ_f = occ.float()[None, None]
    eroded = F.avg_pool3d(occ_f, kernel_size=3, stride=1, padding=1)[0, 0] > 0.99
    surface = occ & (~eroded)
    if int(surface.sum().item()) < 800:
        surface = occ

    surf_idx = torch.where(surface.reshape(-1))[0]
    if surf_idx.numel() == 0:
        # 极端兜底：生成人体比例椭球点云
        n_fb = min(max_points, 8000)
        phi = torch.rand(n_fb, device=device) * (2.0 * math.pi)
        costh = torch.rand(n_fb, device=device) * 2.0 - 1.0
        sinth = torch.sqrt((1.0 - costh * costh).clamp(min=0.0))
        xyz = torch.stack([0.35 * sinth * torch.cos(phi), 0.72 * costh, 0.25 * sinth * torch.sin(phi)], dim=-1)
        rgb = torch.full((n_fb, 3), 0.65, device=device)
        sc = torch.full((n_fb, 3), 0.025, device=device)
        return xyz, rgb, sc

    if surf_idx.numel() > max_points:
        perm = torch.randperm(surf_idx.numel(), device=device)[:max_points]
        surf_idx = surf_idx[perm]

    xyz = pts[surf_idx].clone()
    voxel_step = max((2.0 * bx) / nx, (2.0 * by) / ny)
    # 给初始点加半个体素以内的微抖动，避免规则栅格摩尔纹；尺度取 1.18 倍体素步长保证表面无缝贴合
    xyz += (torch.rand_like(xyz) - 0.5) * (voxel_step * 0.65)
    rgb = (color_sum[surf_idx] / weight_sum[surf_idx].clamp(min=1e-4)[:, None]).clamp(0.02, 0.98)
    base_scale = torch.full_like(xyz, voxel_step * 1.18)
    return xyz, rgb, base_scale


@torch.no_grad()
def build_single_photo_relief_points(
    photo_rgb: torch.Tensor,
    photo_mask: torch.Tensor,
    max_points: int = 32000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """未连入转体视频时的单图高保真 2.5D 立体人像构建（规则网格无缝采样，保真原图纹理）。"""
    device = photo_rgb.device
    h, w, _ = photo_rgb.shape

    fg_bin = (photo_mask > 0.45)
    fg_count = int(fg_bin.sum().item())
    if fg_count < 100:
        fg_bin = torch.ones((h, w), dtype=torch.bool, device=device)
        fg_count = h * w

    # 按目标点数计算规则采样步长（避免随机抽样造成空洞和砂砾感）
    front_budget = max(800, int(max_points * 0.78))
    stride = max(1, int(math.ceil(math.sqrt(max(1.0, fg_count / float(front_budget))))))
    sub_mask = fg_bin[::stride, ::stride]
    ys_s, xs_s = torch.where(sub_mask)
    ys = ys_s * stride
    xs = xs_s * stride

    if ys.numel() > front_budget:
        idx = torch.linspace(0, ys.numel() - 1, front_budget, device=device).long()
        ys = ys[idx]
        xs = xs[idx]

    # 归一化到世界坐标：居中于前景质心，保持原图真实宽高比
    cx_pix = xs.float().mean()
    cy_pix = ys.float().mean()
    span = float(max(h, w))
    scale_world = 1.65 / max(1.0, span)
    x3 = (xs.float() - cx_pix) * scale_world
    y3 = -(ys.float() - cy_pix) * scale_world

    # 多尺度平滑轮廓距离场 + 人体自然拱起深度（头脸居中凸出，边缘柔和收拢）
    m_f = photo_mask[None, None].clamp(0.0, 1.0)
    m_s1 = F.avg_pool2d(m_f, kernel_size=11, stride=1, padding=5)
    m_s2 = F.avg_pool2d(m_s1, kernel_size=21, stride=1, padding=10)
    m_s3 = F.avg_pool2d(m_s2, kernel_size=31, stride=1, padding=15)
    contour_depth = (0.35 * m_s1 + 0.35 * m_s2 + 0.30 * m_s3)[0, 0, ys, xs].clamp(0.0, 1.0)

    # 结合中心椭圆立体感，让脸部和躯干呈现自然三维起伏
    rx_norm = (x3 / max(0.15, float(x3.abs().max().item()))).clamp(-1.0, 1.0)
    ry_norm = (y3 / max(0.15, float(y3.abs().max().item()))).clamp(-1.0, 1.0)
    dome = torch.sqrt((1.0 - 0.55 * rx_norm * rx_norm - 0.25 * ry_norm * ry_norm).clamp(min=0.05))
    z_front = (contour_depth ** 0.75) * dome * 0.28

    xyz_front = torch.stack([x3, y3, z_front], dim=-1)
    rgb_front = photo_rgb[ys, xs].clamp(0.02, 0.98)

    # 背面柔和闭合层（略暗，让旋转到侧面/背面时有实体厚度而不是透明纸片）
    back_stride = max(1, stride * 2)
    sub_b = fg_bin[::back_stride, ::back_stride]
    yb_s, xb_s = torch.where(sub_b)
    yb = yb_s * back_stride
    xb = xb_s * back_stride
    xb3 = (xb.float() - cx_pix) * scale_world
    yb3 = -(yb.float() - cy_pix) * scale_world
    cb_d = (0.35 * m_s1 + 0.35 * m_s2 + 0.30 * m_s3)[0, 0, yb, xb].clamp(0.0, 1.0)
    zb_back = -(cb_d ** 0.75) * 0.14
    xyz_back = torch.stack([xb3, yb3, zb_back], dim=-1)
    rgb_back = (photo_rgb[yb, xb] * 0.72).clamp(0.02, 0.98)

    xyz = torch.cat([xyz_front, xyz_back], dim=0)
    rgb = torch.cat([rgb_front, rgb_back], dim=0)

    # 高斯球尺度严格按网格间距设定，确保相邻高斯球柔和重叠无缝覆盖
    front_step = scale_world * float(stride)
    back_step = scale_world * float(back_stride)
    sc_front = torch.full_like(xyz_front, front_step * 1.45)
    sc_back = torch.full_like(xyz_back, back_step * 1.65)
    sc = torch.cat([sc_front, sc_back], dim=0)
    return xyz, rgb, sc


# ==============================================================================
# 可微 3DGS 光栅化引擎（三层自适应：gsplat -> Triton -> 纯 PyTorch 分块）
# ==============================================================================

def _quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    q = F.normalize(quats, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


def project_gaussians_torch(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    w2c: torch.Tensor,
    K: torch.Tensor,
    h: int,
    w: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 PyTorch 向量化 3D→2D 高斯投影（完整可微）。"""
    R_cam = w2c[:3, :3]
    t_cam = w2c[:3, 3]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    p_cam = means @ R_cam.T + t_cam  # [N, 3]
    z = p_cam[:, 2]
    valid = z > 0.2

    z_safe = z.clamp(min=0.2)
    u = p_cam[:, 0] * fx / z_safe + cx
    v = p_cam[:, 1] * fy / z_safe + cy
    xy = torch.stack([u, v], dim=-1)  # [N, 2]

    scales = torch.exp(log_scales.clamp(-7.5, -1.8))  # [N, 3]
    R_g = _quat_to_rotmat(quats)                       # [N, 3, 3]
    RS = R_g * scales[:, None, :]                      # [N, 3, 3]
    cov3d = RS @ RS.transpose(-1, -2)                  # [N, 3, 3]

    # 转换到相机空间协方差并做透视雅可比近似
    T = R_cam[None, :, :] @ cov3d @ R_cam.T[None, :, :]
    inv_z = 1.0 / z_safe
    inv_z2 = inv_z * inv_z
    tx = p_cam[:, 0].clamp(-1.3 * z_safe, 1.3 * z_safe)
    ty = p_cam[:, 1].clamp(-1.3 * z_safe, 1.3 * z_safe)

    j00 = fx * inv_z
    j02 = -fx * tx * inv_z2
    j11 = fy * inv_z
    j12 = -fy * ty * inv_z2

    # 2x2 协方差矩阵元素 a, b, c（加 0.35 像素低通滤波防数值奇异）
    a = j00 * j00 * T[:, 0, 0] + 2.0 * j00 * j02 * T[:, 0, 2] + j02 * j02 * T[:, 2, 2] + 0.35
    b = j00 * j11 * T[:, 0, 1] + j00 * j12 * T[:, 0, 2] + j02 * j11 * T[:, 1, 2] + j02 * j12 * T[:, 2, 2]
    c = j11 * j11 * T[:, 1, 1] + 2.0 * j11 * j12 * T[:, 1, 2] + j12 * j12 * T[:, 2, 2] + 0.35

    det = (a * c - b * b).clamp(min=1e-6)
    inv_det = 1.0 / det
    conic = torch.stack([c * inv_det, -b * inv_det, a * inv_det], dim=-1)

    # 3-sigma 2D 包围半径
    mid = 0.5 * (a + c)
    disc = torch.sqrt(((0.5 * (a - c)) ** 2 + b * b).clamp(min=1e-6))
    lam_max = (mid + disc).clamp(min=0.25)
    radius = (2.8 * torch.sqrt(lam_max)).clamp(max=max(h, w) * 0.18)

    in_view = valid & (u + radius > 0) & (u - radius < w) & (v + radius > 0) & (v - radius < h)
    return xy, conic, z_safe, radius, in_view


def render_patch_torch(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    opacities_logit: torch.Tensor,
    colors_raw: torch.Tensor,
    w2c: torch.Tensor,
    K: torch.Tensor,
    h: int,
    w: int,
    patch_y0: int,
    patch_x0: int,
    patch_h: int,
    patch_w: int,
    bg_color: float = 1.0,
    max_patch_gaussians: int = 1600,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """零编译纯 PyTorch GPU 可微瓦片光栅化（用于训练与兜底渲染）。

    精确对落入 [patch_y0:patch_y0+patch_h, patch_x0:patch_x0+patch_w] 的高斯球
    按深度排序后执行前到后 Alpha Blending，天然支持 PyTorch 自动微分与任意 CUDA 版本。
    """
    device = means.device
    xy, conic, depths, radius, in_view = project_gaussians_torch(
        means, log_scales, quats, w2c, K, h, w
    )
    in_patch = (
        in_view
        & (xy[:, 0] + radius >= patch_x0)
        & (xy[:, 0] - radius <= patch_x0 + patch_w)
        & (xy[:, 1] + radius >= patch_y0)
        & (xy[:, 1] - radius <= patch_y0 + patch_h)
    )
    idx = torch.where(in_patch)[0]
    if idx.numel() == 0:
        rgb = torch.full((patch_h, patch_w, 3), bg_color, dtype=torch.float32, device=device)
        alpha = torch.zeros((patch_h, patch_w), dtype=torch.float32, device=device)
        return rgb, alpha

    # 按深度从近到远排序
    d_sub = depths[idx]
    order = torch.argsort(d_sub)
    if order.numel() > max_patch_gaussians:
        # 若单瓦片内高斯球过多，优先保留最近的前景层，防止 OOM
        order = order[:max_patch_gaussians]
    idx = idx[order]

    xy_s = xy[idx]                                # [K, 2]
    con_s = conic[idx]                            # [K, 3]
    opa_s = torch.sigmoid(opacities_logit[idx])   # [K]
    col_s = torch.sigmoid(colors_raw[idx])        # [K, 3]

    # 生成瓦片像素坐标 [P, 2]
    py = torch.arange(patch_y0, patch_y0 + patch_h, dtype=torch.float32, device=device) + 0.5
    px = torch.arange(patch_x0, patch_x0 + patch_w, dtype=torch.float32, device=device) + 0.5
    gy, gx = torch.meshgrid(py, px, indexing="ij")
    pix_x = gx.reshape(-1)  # [P]
    pix_y = gy.reshape(-1)  # [P]
    n_pix = pix_x.numel()

    # 分批累积透射率 T，兼顾速度与显存上限（每批 128 个高斯球）
    T = torch.ones(n_pix, dtype=torch.float32, device=device)
    acc_rgb = torch.zeros((n_pix, 3), dtype=torch.float32, device=device)

    chunk_k = 128
    n_k = idx.numel()
    for s in range(0, n_k, chunk_k):
        e = min(n_k, s + chunk_k)
        dx = pix_x[:, None] - xy_s[s:e, 0][None, :]   # [P, C]
        dy = pix_y[:, None] - xy_s[s:e, 1][None, :]   # [P, C]
        ca = con_s[s:e, 0][None, :]
        cb = con_s[s:e, 1][None, :]
        cc = con_s[s:e, 2][None, :]
        power = -0.5 * (ca * dx * dx + 2.0 * cb * dx * dy + cc * dy * dy)
        g_alpha = (torch.exp(power.clamp(min=-20.0, max=0.0)) * opa_s[s:e][None, :]).clamp(max=0.99)
        g_alpha = torch.where(g_alpha > (1.0 / 255.0), g_alpha, torch.zeros_like(g_alpha))

        one_minus = (1.0 - g_alpha).clamp(min=1e-4)
        # 组内透射率（首元素为 1）
        cum = torch.cumprod(one_minus, dim=1)
        trans_in = torch.cat([torch.ones((n_pix, 1), device=device), cum[:, :-1]], dim=1)
        w_eff = T[:, None] * trans_in * g_alpha  # [P, C]
        acc_rgb = acc_rgb + w_eff @ col_s[s:e]
        T = T * cum[:, -1]

    alpha_out = (1.0 - T).reshape(patch_h, patch_w)
    rgb_out = (acc_rgb + T[:, None] * bg_color).reshape(patch_h, patch_w, 3)
    return rgb_out, alpha_out


def render_full_image(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    opacities_logit: torch.Tensor,
    colors_raw: torch.Tensor,
    w2c: torch.Tensor,
    K: torch.Tensor,
    h: int,
    w: int,
    bg_color: float = 1.0,
    backend_mode: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """整图 3DGS 渲染（用于 QA 预览与验证）：自动选择 gsplat 或分块 PyTorch/Triton。"""
    if backend_mode == "auto":
        backend_mode = detect_backend()["active"]

    if backend_mode == "gsplat" and means.is_cuda:
        try:
            import gsplat
            scales = torch.exp(log_scales.clamp(-7.5, -1.8))
            quats_n = F.normalize(quats, dim=-1)
            opas = torch.sigmoid(opacities_logit)
            cols = torch.sigmoid(colors_raw)
            bg = torch.full((1, 3), bg_color, device=means.device, dtype=torch.float32)
            renders, alphas, _ = gsplat.rasterization(
                means=means,
                quats=quats_n,
                scales=scales,
                opacities=opas,
                colors=cols,
                viewmats=w2c[None],
                Ks=K[None],
                width=w,
                height=h,
                backgrounds=bg,
                packed=False,
            )
            return renders[0], alphas[0, ..., 0]
        except Exception:
            pass

    # 分块整图渲染（tile=64×64，显存极低且稳定）
    tile = 64
    out_rgb = torch.full((h, w, 3), bg_color, dtype=torch.float32, device=means.device)
    out_a = torch.zeros((h, w), dtype=torch.float32, device=means.device)
    for y0 in range(0, h, tile):
        ph = min(tile, h - y0)
        for x0 in range(0, w, tile):
            pw = min(tile, w - x0)
            pr, pa = render_patch_torch(
                means, log_scales, quats, opacities_logit, colors_raw,
                w2c, K, h, w, y0, x0, ph, pw, bg_color=bg_color,
            )
            out_rgb[y0:y0 + ph, x0:x0 + pw] = pr
            out_a[y0:y0 + ph, x0:x0 + pw] = pa
    return out_rgb, out_a


def _ssim_loss_fast(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """轻量可微 SSIM 损失（[H, W, 3]）。"""
    x = pred.permute(2, 0, 1)[None]
    y = target.permute(2, 0, 1)[None]
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sig_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    ssim = (num / den.clamp(min=1e-6)).clamp(0.0, 1.0)
    return 1.0 - ssim.mean()


# ==============================================================================
# 悬浮杂点清理与局部精修
# ==============================================================================

@torch.no_grad()
def clean_floaters_3d(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    opacities_logit: torch.Tensor,
    colors_raw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """自动清理低不透明度漂浮点、过大片状异常点与空间孤立噪点。"""
    n_before = means.shape[0]
    opas = torch.sigmoid(opacities_logit)
    scales = torch.exp(log_scales.clamp(-7.5, -1.8))
    max_sc = scales.max(dim=-1).values
    min_sc = scales.min(dim=-1).values

    # 1. 过滤极透明点 + 异常拉长/巨大片状点
    keep = (opas > 0.08) & (max_sc < 0.09) & ((max_sc / min_sc.clamp(min=1e-5)) < 18.0)

    # 2. 基于 3D 体素哈希密度的孤立漂浮点剔除（零 scipy/open3d 依赖，纯 GPU 毫秒级）
    if int(keep.sum().item()) > 500:
        pts = means[keep]
        grid_step = 0.035
        q_idx = torch.floor(pts / grid_step).long()
        q_min = q_idx.min(dim=0).values
        q_rel = q_idx - q_min
        stride_y = int(q_rel[:, 2].max().item()) + 2
        stride_x = (int(q_rel[:, 1].max().item()) + 2) * stride_y
        keys = q_rel[:, 0] * stride_x + q_rel[:, 1] * stride_y + q_rel[:, 2]
        uniq, inv, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        dense_ok = counts[inv] >= 2
        if int(dense_ok.sum().item()) > max(500, int(pts.shape[0] * 0.5)):
            keep_indices = torch.where(keep)[0]
            keep[keep_indices[~dense_ok]] = False

    if int(keep.sum().item()) < 300:
        return means, log_scales, quats, opacities_logit, colors_raw, 0

    removed = int(n_before - int(keep.sum().item()))
    return (
        means[keep].contiguous(),
        log_scales[keep].contiguous(),
        quats[keep].contiguous(),
        opacities_logit[keep].contiguous(),
        colors_raw[keep].contiguous(),
        removed,
    )


@torch.no_grad()
def densify_detail_points(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    opacities_logit: torch.Tensor,
    colors_raw: torch.Tensor,
    max_points: int,
    grad_accum: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """在梯度较大或上部人脸/发丝细节区自动分裂密化高斯球，提升质感。"""
    n_cur = means.shape[0]
    room = max_points - n_cur
    if room < 400:
        return means, log_scales, quats, opacities_logit, colors_raw

    opas = torch.sigmoid(opacities_logit)
    scales = torch.exp(log_scales.clamp(-7.5, -1.8)).mean(dim=-1)
    # 综合位置梯度 + 上部人脸/发丝加权 + 中高不透明度
    upper_boost = torch.where(means[:, 1] > 0.15, 1.45, 1.0)
    if grad_accum is not None and grad_accum.shape[0] == n_cur:
        score = grad_accum * upper_boost * (opas > 0.15).float()
    else:
        score = scales * upper_boost * (opas > 0.25).float()

    k = min(room, max(500, n_cur // 5))
    top_idx = torch.topk(score, k=min(k, n_cur)).indices

    jitter = torch.randn((top_idx.numel(), 3), device=means.device) * (scales[top_idx][:, None] * 0.45)
    new_means = torch.cat([means, means[top_idx] + jitter], dim=0)
    # 分裂后的高斯球缩小尺度，避免糊成一团
    shrunk_scales = log_scales[top_idx] - math.log(1.35)
    log_scales_mod = log_scales.clone()
    log_scales_mod[top_idx] = shrunk_scales
    new_scales = torch.cat([log_scales_mod, shrunk_scales], dim=0)
    new_quats = torch.cat([quats, quats[top_idx]], dim=0)
    new_opas = torch.cat([opacities_logit, opacities_logit[top_idx]], dim=0)
    new_cols = torch.cat([colors_raw, colors_raw[top_idx]], dim=0)
    return new_means, new_scales, new_quats, new_opas, new_cols


# ==============================================================================
# 标准 3DGS 二进制 .ply 导出 + 零依赖单文件离线 WebGL2 预览网页 (.html)
# ==============================================================================

@torch.no_grad()
def export_standard_gaussian_ply(
    ply_path: Path,
    means: torch.Tensor,
    log_scales: torch.Tensor,
    quats: torch.Tensor,
    opacities_logit: torch.Tensor,
    colors_raw: torch.Tensor,
) -> int:
    """导出标准 3DGS 二进制 little-endian `.ply`（兼容 SuperSplat / Blender / OpenPersonGS）。"""
    xyz = means.detach().cpu().float().numpy()
    sc = log_scales.detach().cpu().float().clamp(-9.0, -0.5).numpy()
    qt = F.normalize(quats.detach().cpu().float(), dim=-1).numpy()
    op = opacities_logit.detach().cpu().float().numpy()
    rgb = torch.sigmoid(colors_raw.detach().cpu().float()).numpy()
    f_dc = (rgb - 0.5) / SH_C0
    n = int(xyz.shape[0])

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    )
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])
    arr = np.empty(n, dtype=dtype)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["nx"] = 0.0
    arr["ny"] = 0.0
    arr["nz"] = 0.0
    arr["f_dc_0"] = f_dc[:, 0]
    arr["f_dc_1"] = f_dc[:, 1]
    arr["f_dc_2"] = f_dc[:, 2]
    arr["opacity"] = op
    arr["scale_0"] = sc[:, 0]
    arr["scale_1"] = sc[:, 1]
    arr["scale_2"] = sc[:, 2]
    arr["rot_0"] = qt[:, 0]
    arr["rot_1"] = qt[:, 1]
    arr["rot_2"] = qt[:, 2]
    arr["rot_3"] = qt[:, 3]

    ply_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ply_path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
    return n


@torch.no_grad()
def pack_compact_splats_b64(
    means: torch.Tensor,
    log_scales: torch.Tensor,
    opacities_logit: torch.Tensor,
    colors_raw: torch.Tensor,
    max_points: int = 60000,
) -> Dict[str, Any]:
    """将高斯球打包为超紧凑二进制 Base64（每点 16 字节：xyz float16x3 + size float16 + rgba uint8x4 + pad）。

    用于零依赖 WebGL2 离线网页和 ComfyUI 节点内实时 360° 交互预览（60FPS 零卡顿）。
    """
    xyz = means.detach().cpu().float().numpy()
    sc = np.exp(np.clip(log_scales.detach().cpu().float().numpy(), -9.0, -0.5)).mean(axis=-1)
    opa = torch.sigmoid(opacities_logit.detach().cpu().float()).numpy()
    rgb = torch.sigmoid(colors_raw.detach().cpu().float()).numpy()

    n = xyz.shape[0]
    if n > max_points:
        # 优先保留不透明度 × 体积贡献大的核心高斯球
        imp = opa * (sc + 1e-4)
        idx = np.argpartition(imp, -max_points)[-max_points:]
        xyz, sc, opa, rgb = xyz[idx], sc[idx], opa[idx], rgb[idx]
        n = max_points

    # 居中并估算包围半径
    center = xyz.mean(axis=0).astype(np.float32) if n > 0 else np.zeros(3, dtype=np.float32)
    xyz_c = xyz - center[None, :]
    extent = float(np.percentile(np.linalg.norm(xyz_c, axis=-1), 98)) if n > 0 else 1.0
    extent = max(0.25, extent)

    # 每点 12 字节紧致格式：<3f (float16*3=6B) + uint16 scale(2B) + uint8*4 rgba(4B) = 12B
    buf = bytearray(n * 12)
    xyz_f16 = np.clip(xyz_c, -65000.0, 65000.0).astype("<f2")
    sc_u16 = np.clip(sc * 20000.0, 1.0, 65535.0).astype("<u2")
    rgba_u8 = np.empty((n, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(opa * 255.0, 0, 255).astype(np.uint8)

    rec_dtype = np.dtype([
        ("x", "<f2"), ("y", "<f2"), ("z", "<f2"),
        ("s", "<u2"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
    ])
    packed = np.empty(n, dtype=rec_dtype)
    packed["x"] = xyz_f16[:, 0]
    packed["y"] = xyz_f16[:, 1]
    packed["z"] = xyz_f16[:, 2]
    packed["s"] = sc_u16
    packed["r"] = rgba_u8[:, 0]
    packed["g"] = rgba_u8[:, 1]
    packed["b"] = rgba_u8[:, 2]
    packed["a"] = rgba_u8[:, 3]
    raw_bytes = packed.tobytes()

    return {
        "count": n,
        "extent": round(extent, 4),
        "stride": 12,
        "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
    }


def export_offline_webgl_html(
    html_path: Path,
    splat_pack: Dict[str, Any],
    title: str = "3D 人像离线预览",
    meta_summary: Optional[Dict[str, Any]] = None,
) -> Path:
    """导出纯单文件、零外部 CDN、断网双击即看的原生 WebGL2 3DGS 预览网页。"""
    meta_json = json.dumps(meta_summary or {}, ensure_ascii=False)
    pack_json = json.dumps({
        "count": splat_pack["count"],
        "extent": splat_pack["extent"],
        "data_b64": splat_pack["data_b64"],
    }, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · 班长 3DGS</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:"Microsoft YaHei UI","PingFang SC","Segoe UI",sans-serif;background:#EEF1FA;color:#14161F;overflow:hidden;height:100vh;width:100vw;user-select:none}}
body.dark{{background:#11141C;color:#F2F4F8}}
#cv{{width:100vw;height:100vh;display:block;cursor:grab}}
#cv:active{{cursor:grabbing}}
.hud-top{{position:fixed;top:16px;left:16px;right:16px;display:flex;justify-content:space-between;align-items:center;pointer-events:none;gap:12px}}
.pill{{pointer-events:auto;background:rgba(255,255,255,0.88);backdrop-filter:blur(12px);border:1px solid rgba(15,23,42,0.08);border-radius:999px;padding:8px 14px;display:flex;align-items:center;gap:10px;box-shadow:0 6px 24px rgba(15,23,42,0.08);font-size:12px;font-weight:700}}
body.dark .pill{{background:rgba(26,30,42,0.88);border-color:rgba(255,255,255,0.12);color:#F2F4F8}}
.dot{{width:8px;height:8px;border-radius:50%;background:#84CC16}}
.btn{{border:none;background:#151822;color:#fff;padding:6px 12px;border-radius:999px;font-size:12px;font-weight:700;cursor:pointer}}
.btn.soft{{background:rgba(91,92,230,0.12);color:#5B5CE6}}
body.dark .btn.soft{{background:rgba(99,102,241,0.22);color:#A5B4FC}}
.hud-bot{{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);pointer-events:auto}}
</style>
</head>
<body>
<canvas id="cv"></canvas>
<div class="hud-top">
  <div class="pill"><span class="dot"></span><span>{title}</span><span id="info" style="opacity:.65;font-weight:600"></span></div>
  <div class="pill">
    <button class="btn soft" id="btnAuto">自动旋转：开</button>
    <button class="btn soft" id="btnReset">重置视角</button>
    <button class="btn soft" id="btnTheme">暗室背景</button>
    <button class="btn" id="btnShot">保存截图</button>
  </div>
</div>
<div class="hud-bot"><div class="pill" style="font-weight:600;opacity:.9">左键拖拽 360° 旋转 · 滚轮缩放 · 右键平移 · 离线单文件免联网</div></div>
<script>
const PACK = {pack_json};
const META = {meta_json};
function f16ToF32(h){{
  const s=(h&0x8000)>>15, e=(h&0x7C00)>>10, f=h&0x03FF;
  if(e===0) return (s?-1:1)*Math.pow(2,-14)*(f/1024);
  if(e===31) return f?NaN:(s?-Infinity:Infinity);
  return (s?-1:1)*Math.pow(2,e-15)*(1+f/1024);
}}
const rawStr = atob(PACK.data_b64);
const rawBytes = new Uint8Array(rawStr.length);
for(let i=0;i<rawStr.length;i++) rawBytes[i]=rawStr.charCodeAt(i);
const dv = new DataView(rawBytes.buffer);
const N = PACK.count;
const pos = new Float32Array(N*3);
const sz = new Float32Array(N);
const col = new Float32Array(N*4);
for(let i=0;i<N;i++){{
  const o=i*12;
  pos[i*3]=f16ToF32(dv.getUint16(o,true));
  pos[i*3+1]=f16ToF32(dv.getUint16(o+2,true));
  pos[i*3+2]=f16ToF32(dv.getUint16(o+4,true));
  sz[i]=dv.getUint16(o+6,true)/20000.0;
  col[i*4]=rawBytes[o+8]/255.0;
  col[i*4+1]=rawBytes[o+9]/255.0;
  col[i*4+2]=rawBytes[o+10]/255.0;
  col[i*4+3]=rawBytes[o+11]/255.0;
}}
document.getElementById("info").textContent = (N/1000).toFixed(1) + "k 高斯球 · " + (META.quality_label || "3DGS");
const cv = document.getElementById("cv");
const gl = cv.getContext("webgl2", {{antialias:true, preserveDrawingBuffer:true}}) || cv.getContext("webgl", {{antialias:true, preserveDrawingBuffer:true}});
let yaw=0, pitch=0.08, dist=Math.max(1.8, (PACK.extent||1.0)*2.7), panX=0, panY=0, autoSpin=true, dark=false;
let dragging=false, btn=0, lx=0, ly=0;
cv.addEventListener("contextmenu", e=>e.preventDefault());
cv.addEventListener("pointerdown", e=>{{dragging=true;btn=e.button;lx=e.clientX;ly=e.clientY;autoSpin=false;updateBtns();cv.setPointerCapture(e.pointerId);}});
cv.addEventListener("pointermove", e=>{{
  if(!dragging) return;
  const dx=e.clientX-lx, dy=e.clientY-ly; lx=e.clientX; ly=e.clientY;
  if(btn===2){{ panX += dx*0.0022*dist; panY -= dy*0.0022*dist; }}
  else {{ yaw -= dx*0.008; pitch = Math.max(-1.25, Math.min(1.25, pitch + dy*0.007)); }}
}});
cv.addEventListener("pointerup", ()=>{{dragging=false;}});
cv.addEventListener("wheel", e=>{{ e.preventDefault(); dist = Math.max(0.7, Math.min(7.0, dist*(1+e.deltaY*0.001))); }}, {{passive:false}});
function updateBtns(){{
  document.getElementById("btnAuto").textContent = autoSpin ? "自动旋转：开" : "自动旋转：关";
  document.getElementById("btnTheme").textContent = dark ? "白瓷背景" : "暗室背景";
  document.body.classList.toggle("dark", dark);
}}
document.getElementById("btnAuto").onclick = ()=>{{ autoSpin=!autoSpin; updateBtns(); }};
document.getElementById("btnReset").onclick = ()=>{{ yaw=0; pitch=0.08; dist=Math.max(1.8,(PACK.extent||1.0)*2.7); panX=0; panY=0; }};
document.getElementById("btnTheme").onclick = ()=>{{ dark=!dark; updateBtns(); }};
document.getElementById("btnShot").onclick = ()=>{{ const a=document.createElement("a"); a.download="3dgs_preview.png"; a.href=cv.toDataURL("image/png"); a.click(); }};
updateBtns();

if(gl){{
  const vs = `attribute vec3 aPos; attribute float aSz; attribute vec4 aCol;
  uniform mat4 uMVP; uniform float uScale; varying vec4 vCol;
  void main(){{
    vec4 p = uMVP * vec4(aPos, 1.0);
    gl_Position = p;
    float ps = clamp((aSz * uScale) / max(0.25, p.w), 2.5, 48.0);
    gl_PointSize = ps;
    vCol = aCol;
  }}`;
  const fs = `precision mediump float; varying vec4 vCol;
  void main(){{
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d) * 4.0;
    if(r2 > 1.0) discard;
    float a = exp(-r2 * 1.45) * vCol.a;
    if(a < 0.02) discard;
    gl_FragColor = vec4(vCol.rgb, a);
  }}`;
  function sh(t, s){{ const o=gl.createShader(t); gl.shaderSource(o,s); gl.compileShader(o); return o; }}
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog); gl.useProgram(prog);
  const bPos=gl.createBuffer(), bSz=gl.createBuffer(), bCol=gl.createBuffer();
  const sPos=new Float32Array(N*3), sSz=new Float32Array(N), sCol=new Float32Array(N*4);
  const order=new Int32Array(N), depth=new Float32Array(N);
  for(let i=0;i<N;i++) order[i]=i;
  let lastSortYaw=-99, lastSortPitch=-99;
  function sortBackToFront(fx, fy, fz){{
    for(let i=0;i<N;i++){{ depth[i]=pos[i*3]*fx+pos[i*3+1]*fy+pos[i*3+2]*fz; }}
    order.sort((a,b)=>depth[b]-depth[a]);
    for(let i=0;i<N;i++){{
      const k=order[i];
      sPos[i*3]=pos[k*3]; sPos[i*3+1]=pos[k*3+1]; sPos[i*3+2]=pos[k*3+2];
      sSz[i]=sz[k];
      sCol[i*4]=col[k*4]; sCol[i*4+1]=col[k*4+1]; sCol[i*4+2]=col[k*4+2]; sCol[i*4+3]=col[k*4+3];
    }}
    gl.bindBuffer(gl.ARRAY_BUFFER,bPos); gl.bufferData(gl.ARRAY_BUFFER,sPos,gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER,bSz); gl.bufferData(gl.ARRAY_BUFFER,sSz,gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER,bCol); gl.bufferData(gl.ARRAY_BUFFER,sCol,gl.DYNAMIC_DRAW);
  }}
  const lPos=gl.getAttribLocation(prog,"aPos"), lSz=gl.getAttribLocation(prog,"aSz"), lCol=gl.getAttribLocation(prog,"aCol");
  const uMVP=gl.getUniformLocation(prog,"uMVP"), uScale=gl.getUniformLocation(prog,"uScale");
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  function matMul(a,b){{
    const o=new Float32Array(16);
    for(let c=0;c<4;c++) for(let r=0;r<4;r++)
      o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
    return o;
  }}
  function frame(){{
    const dpr = Math.min(2, window.devicePixelRatio||1);
    const W = Math.floor(window.innerWidth*dpr), H = Math.floor(window.innerHeight*dpr);
    if(cv.width!==W||cv.height!==H){{ cv.width=W; cv.height=H; gl.viewport(0,0,W,H); }}
    if(autoSpin) yaw += 0.008;
    const cx=dist*Math.cos(pitch)*Math.sin(yaw), cy=dist*Math.sin(pitch), cz=dist*Math.cos(pitch)*Math.cos(yaw);
    const fl=Math.hypot(cx,cy,cz)||1;
    const fx=-cx/fl, fy=-cy/fl, fz=-cz/fl;
    if(Math.abs(yaw-lastSortYaw)>0.06||Math.abs(pitch-lastSortPitch)>0.06){{
      sortBackToFront(fx,fy,fz); lastSortYaw=yaw; lastSortPitch=pitch;
    }}
    const rx=-fz, rz=fx, rl=Math.hypot(rx,rz)||1;
    const r0=rx/rl, r2=rz/rl;
    const u0=-fy*r2, u1=fx*r2-fz*r0, u2=fy*r0;
    const view=new Float32Array([
      r0, u0, -fx, 0,
      0,  u1, -fy, 0,
      r2, u2, -fz, 0,
      -(r0*cx+r2*cz)+panX, -(u0*cx+u1*cy+u2*cz)+panY, (fx*cx+fy*cy+fz*cz), 1
    ]);
    const fov=0.72, asp=W/Math.max(1,H), f=1/Math.tan(fov/2), zn=0.1, zf=50;
    const proj=new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(zf+zn)/(zn-zf),-1, 0,0,(2*zf*zn)/(zn-zf),0]);
    const mvp=matMul(proj,view);
    if(dark) gl.clearColor(0.07,0.08,0.11,1); else gl.clearColor(0.95,0.96,0.99,1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniformMatrix4fv(uMVP,false,mvp);
    gl.uniform1f(uScale, H * 4.8);
    gl.bindBuffer(gl.ARRAY_BUFFER,bPos); gl.enableVertexAttribArray(lPos); gl.vertexAttribPointer(lPos,3,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER,bSz); gl.enableVertexAttribArray(lSz); gl.vertexAttribPointer(lSz,1,gl.FLOAT,false,0,0);
    gl.bindBuffer(gl.ARRAY_BUFFER,bCol); gl.enableVertexAttribArray(lCol); gl.vertexAttribPointer(lCol,4,gl.FLOAT,false,0,0);
    gl.drawArrays(gl.POINTS, 0, N);
    requestAnimationFrame(frame);
  }}
  frame();
}}
</script>
</body>
</html>"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    return html_path


# ==============================================================================
# 主流程：一键 3DGS 人像重建（含断点缓存、实时进度回调、原图预览保存）
# ==============================================================================

@torch.no_grad()
def _compute_input_fingerprint(
    photo_gpu: torch.Tensor,
    video_gpu: Optional[torch.Tensor],
    cfg: Dict[str, Any],
) -> str:
    h = hashlib.sha256()
    p_small = photo_gpu[0, ::max(1, photo_gpu.shape[1] // 32), ::max(1, photo_gpu.shape[2] // 32)]
    h.update(p_small.detach().cpu().numpy().tobytes())
    if video_gpu is not None:
        n = int(video_gpu.shape[0])
        h.update(struct.pack("<I", n))
        for idx in (0, n // 3, (2 * n) // 3, n - 1):
            f_s = video_gpu[idx, ::max(1, video_gpu.shape[1] // 24), ::max(1, video_gpu.shape[2] // 24)]
            h.update(f_s.detach().cpu().numpy().tobytes())
    key_cfg = json.dumps({
        "v": 2,
        "q": cfg["quality"],
        "f": cfg["framing"],
        "rd": cfg["refine_detail"],
        "cf": cfg["clean_floaters"],
        "pc": int(cfg.get("point_count", 0)),
        "ss": round(float(cfg.get("splat_scale", 1.0)), 2),
        "bt": round(cfg["bg_threshold"], 3),
        "arc": round(cfg["arc_degrees"], 1),
        "fov": round(cfg["fov_deg"], 1),
    }, sort_keys=True)
    h.update(key_cfg.encode("utf-8"))
    return h.hexdigest()[:12]


@torch.no_grad()
def _save_png_rgb01(path: Path, img_rgb01: torch.Tensor) -> None:
    try:
        from PIL import Image
        arr = (img_rgb01.clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(str(path))
    except Exception:
        pass


def run_openpersongs_pipeline(
    photo_tensor: torch.Tensor,
    video_tensor: Optional[torch.Tensor],
    cfg: Dict[str, Any],
    output_root: Path,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """执行端到端纯 GPU 3DGS 人像重建，返回 .ply / .html 路径、质量指标与节点预览数据。"""
    t0 = time.time()
    cfg = parse_config(cfg)
    preset = QUALITY_PRESETS[cfg["quality"]]
    device = require_cuda_device()
    backend = detect_backend()

    def emit(step_idx: int, step_name: str, pct: int, detail: str) -> None:
        if progress_cb is not None:
            progress_cb({
                "state": "running",
                "step_idx": step_idx,
                "step_name": step_name,
                "pct": int(min(100, max(0, pct))),
                "detail": detail,
                "backend": backend["active_label"],
            })

    emit(1, "解析人像与转体素材", 5, f"正在 GPU ({backend['gpu_name']}) 上读取图像并识别白底轮廓…")
    photo_gpu = _to_gpu_rgb01(photo_tensor, device)
    video_gpu = _to_gpu_rgb01(video_tensor, device) if video_tensor is not None else None

    fp = _compute_input_fingerprint(photo_gpu, video_gpu, cfg)
    custom_name = (cfg.get("project_name") or "").strip()
    safe_name = "".join(c for c in custom_name if c.isalnum() or c in ("-", "_"))[:32]
    proj_id = f"{safe_name}_{fp}" if safe_name else f"avatar_{fp}"
    proj_dir = output_root / proj_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    ply_path = proj_dir / "avatar.ply"
    html_path = proj_dir / "viewer.html"
    preview_json_path = proj_dir / "preview_pack.json"
    meta_path = proj_dir / "meta.json"
    orig_png_path = proj_dir / "original_photo.png"

    _save_png_rgb01(orig_png_path, photo_gpu[0])

    # 命中缓存直接秒出
    if (
        not cfg.get("force_retrain", False)
        and ply_path.exists()
        and html_path.exists()
        and preview_json_path.exists()
        and meta_path.exists()
    ):
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            emit(4, "复用已有成品缓存", 100, f"已命中缓存（{cached_meta.get('num_points', 0)} 个高斯球），秒速返回")
            return {
                "ok": True,
                "cached": True,
                "project_id": proj_id,
                "ply_path": str(ply_path),
                "html_path": str(html_path),
                "preview_json_path": str(preview_json_path),
                "original_png_path": str(orig_png_path),
                "meta": cached_meta,
            }
        except Exception:
            pass

    # 阶段 1：纯 GPU 帧抽样与白底前景/构图分析
    has_multi_view = video_gpu is not None and int(video_gpu.shape[0]) >= 4
    if has_multi_view:
        n_raw = int(video_gpu.shape[0])
        n_use = min(n_raw, int(preset["max_frames"]))
        sel = torch.linspace(0, n_raw - 1, n_use, device=device).round().long()
        used_gpu = video_gpu.index_select(0, sel)
    else:
        used_gpu = photo_gpu[:1]

    masks_gpu, mask_stats = extract_white_bg_masks_gpu(used_gpu, bg_threshold=cfg["bg_threshold"])
    framing = mask_stats["auto_framing"] if cfg["framing"] == "auto" else cfg["framing"]

    emit(
        2,
        "校准视角与构建 3D 骨架",
        18,
        f"构图：{framing} · 视角数：{int(used_gpu.shape[0])} · 引擎：{backend['active_label']}",
    )

    manual_points = int(cfg.get("point_count", 0))
    target_max_points = manual_points if manual_points > 0 else int(preset["max_points"])
    splat_scale = float(cfg.get("splat_scale", 1.0))

    # 单图模式若手动指定高点数，适当提高预处理分辨率以提供足够前景像素
    eff_res = int(preset["train_res"])
    if (not has_multi_view) and manual_points > 36000:
        eff_res = max(eff_res, 512 if manual_points <= 90000 else 640)

    frames_t, masks_t = _resize_and_center_frames_gpu(
        used_gpu,
        masks_gpu,
        mask_stats["centroids_x"],
        mask_stats["centroids_y"],
        target_res=eff_res,
    )
    n_views, h, w, _ = frames_t.shape

    w2cs, K = build_orbit_cameras(
        n_views=n_views,
        h=h,
        w=w,
        arc_degrees=cfg["arc_degrees"],
        fov_deg=cfg["fov_deg"],
        radius=2.6,
        device=device,
    )

    # 阶段 2：3D 初始骨架生成
    if has_multi_view:
        xyz_init, rgb_init, sc_init = build_visual_hull_points(
            frames_t, masks_t, w2cs, K,
            voxel_res=int(preset["voxel_res"]),
            max_points=max(1000, int(target_max_points * 0.72)),
            framing=framing,
        )
    else:
        single_cap = target_max_points if manual_points > 0 else min(24000, target_max_points)
        xyz_init, rgb_init, sc_init = build_single_photo_relief_points(
            frames_t[0], masks_t[0], max_points=single_cap,
        )

    # 阶段 3：可微 3DGS 训练与细节精修
    # 注意：ComfyUI 执行节点默认处于 torch.inference_mode() 上下文中，
    # 必须显式退出 inference_mode 并开启 enable_grad，且克隆初始张量转为可微普通张量。
    emit(3, "3DGS 高斯重建与精修", 32, f"初始骨架 {xyz_init.shape[0]} 点，开始优化光影与纹理…")

    with torch.inference_mode(False), torch.enable_grad():
        frames_train = frames_t.detach().clone()
        masks_train = masks_t.detach().clone()
        w2cs_train = w2cs.detach().clone()
        K_train = K.detach().clone()

        eps = 1e-4
        means = torch.nn.Parameter(xyz_init.detach().clone())
        log_scales = torch.nn.Parameter(torch.log(sc_init.detach().clone().clamp(min=1e-4)))
        q0 = torch.zeros((xyz_init.shape[0], 4), dtype=torch.float32, device=device)
        q0[:, 0] = 1.0
        quats = torch.nn.Parameter(q0)
        opacities_logit = torch.nn.Parameter(
            torch.full((xyz_init.shape[0],), 2.6 if not has_multi_view else 1.8, dtype=torch.float32, device=device)
        )
        rgb_c = rgb_init.detach().clone().clamp(eps, 1.0 - eps)
        colors_raw = torch.nn.Parameter(torch.log(rgb_c / (1.0 - rgb_c)))

        total_steps = int(preset["steps"]) if has_multi_view else 0
        refine_steps = int(preset["refine_steps"]) if (cfg["refine_detail"] and has_multi_view) else 0
        all_steps = total_steps + refine_steps

        def make_opt(m_p, s_p, q_p, o_p, c_p, lr_mult: float = 1.0):
            return torch.optim.Adam([
                {"params": [m_p], "lr": preset["lr_xyz"] * lr_mult},
                {"params": [s_p], "lr": preset["lr_scale"] * lr_mult},
                {"params": [q_p], "lr": preset["lr_rot"] * lr_mult},
                {"params": [o_p], "lr": preset["lr_opa"] * lr_mult},
                {"params": [c_p], "lr": preset["lr_rgb"] * lr_mult},
            ])

        opt = make_opt(means, log_scales, quats, opacities_logit, colors_raw, 1.0)
        grad_accum = torch.zeros(means.shape[0], dtype=torch.float32, device=device)
        patch_sz = min(96, h, w)
        last_psnr = 0.0

        # 预计算每帧前景中心区域，让采样瓦片优先覆盖人物主体而非大面积空白
        fg_boxes: List[Tuple[int, int, int, int]] = []
        for vi in range(n_views):
            ys, xs = torch.where(masks_train[vi] > 0.25)
            if ys.numel() > 16:
                fg_boxes.append((int(ys.min().item()), int(ys.max().item()), int(xs.min().item()), int(xs.max().item())))
            else:
                fg_boxes.append((0, h - 1, 0, w - 1))

        for step in range(1, all_steps + 1):
            # 中段执行局部细节密化（人脸/发丝/高梯度区）
            if cfg["refine_detail"] and step == total_steps and refine_steps > 0:
                new_m, new_s, new_q, new_o, new_c = densify_detail_points(
                    means.data, log_scales.data, quats.data, opacities_logit.data, colors_raw.data,
                    max_points=target_max_points,
                    grad_accum=grad_accum,
                )
                means = torch.nn.Parameter(new_m.detach().clone())
                log_scales = torch.nn.Parameter(new_s.detach().clone())
                quats = torch.nn.Parameter(new_q.detach().clone())
                opacities_logit = torch.nn.Parameter(new_o.detach().clone())
                colors_raw = torch.nn.Parameter(new_c.detach().clone())
                opt = make_opt(means, log_scales, quats, opacities_logit, colors_raw, 0.55)
                grad_accum = torch.zeros(means.shape[0], dtype=torch.float32, device=device)

            vi = int((step - 1) % n_views) if step <= n_views else int(torch.randint(0, n_views, (1,)).item())
            y_min, y_max, x_min, x_max = fg_boxes[vi]

            # 精修阶段 60% 概率聚焦上半身/人脸细节区域
            in_refine = step > total_steps
            if in_refine and (step % 5 < 3):
                hi_y = y_min + max(patch_sz, int((y_max - y_min) * 0.45))
                cy_pick = int(torch.randint(y_min, max(y_min + 1, min(h, hi_y)), (1,)).item())
            else:
                cy_pick = int(torch.randint(max(0, y_min - 8), max(1, min(h, y_max + 8)), (1,)).item())
            cx_pick = int(torch.randint(max(0, x_min - 8), max(1, min(w, x_max + 8)), (1,)).item())

            py0 = max(0, min(h - patch_sz, cy_pick - patch_sz // 2))
            px0 = max(0, min(w - patch_sz, cx_pick - patch_sz // 2))

            opt.zero_grad(set_to_none=True)
            pred_rgb, pred_a = render_patch_torch(
                means, log_scales, quats, opacities_logit, colors_raw,
                w2cs_train[vi], K_train, h, w, py0, px0, patch_sz, patch_sz, bg_color=1.0,
            )
            gt_rgb = frames_train[vi, py0:py0 + patch_sz, px0:px0 + patch_sz]
            gt_a = masks_train[vi, py0:py0 + patch_sz, px0:px0 + patch_sz]

            l1 = F.l1_loss(pred_rgb, gt_rgb)
            ssim_l = _ssim_loss_fast(pred_rgb, gt_rgb)
            alpha_l = F.l1_loss(pred_a, gt_a)
            # 温和尺度正则，防止个别高斯球无限拉大造成重影
            scale_reg = torch.exp(log_scales.clamp(-7.5, -1.8)).max(dim=-1).values.mean() * 0.015
            loss = 0.72 * l1 + 0.18 * ssim_l + 0.15 * alpha_l + scale_reg
            loss.backward()

            if means.grad is not None and not in_refine:
                grad_accum += means.grad.detach().norm(dim=-1)
            opt.step()

            if step % max(1, all_steps // 16) == 0 or step == all_steps:
                with torch.no_grad():
                    mse = F.mse_loss(pred_rgb, gt_rgb).item()
                    last_psnr = float(-10.0 * math.log10(max(1e-6, mse)))
                pct = 32 + int(56 * (step / float(all_steps)))
                stage_txt = "细节精修中" if in_refine else "3DGS 重建中"
                emit(3, stage_txt, pct, f"进度 {step}/{all_steps} · 高斯球 {means.shape[0]} · 还原度 {last_psnr:.1f} dB")

    # 阶段 4：悬浮杂点自动清理 + 标准 .ply 与离线 WebGL2 .html 导出
    removed_floaters = 0
    m_out, s_out, q_out, o_out, c_out = (
        means.detach(), log_scales.detach(), quats.detach(), opacities_logit.detach(), colors_raw.detach()
    )
    if cfg["clean_floaters"] and has_multi_view:
        emit(4, "清理杂点并打包离线 3D 网页", 91, "正在自动剔除悬浮噪点与异常重影…")
        m_out, s_out, q_out, o_out, c_out, removed_floaters = clean_floaters_3d(
            m_out, s_out, q_out, o_out, c_out
        )
    else:
        emit(4, "打包 .ply 模型与离线 3D 网页", 92, "正在导出标准 3DGS 模型与单文件网页…")

    # 应用用户手动设置的高斯点大小倍率（同步生效于 .ply 模型与离线 .html / 节点预览）
    if abs(splat_scale - 1.0) > 1e-4:
        s_out = (s_out + math.log(max(0.2, splat_scale))).clamp(-9.0, -0.5)

    num_points = export_standard_gaussian_ply(ply_path, m_out, s_out, q_out, o_out, c_out)

    html_cap = max(int(preset["html_points"]), manual_points) if manual_points > 0 else int(preset["html_points"])
    preview_cap = min(80000, max(int(preset["preview_points"]), manual_points)) if manual_points > 0 else int(preset["preview_points"])

    html_pack = pack_compact_splats_b64(
        m_out, s_out, o_out, c_out, max_points=html_cap
    )
    node_pack = (
        html_pack
        if html_pack["count"] <= preview_cap
        else pack_compact_splats_b64(m_out, s_out, o_out, c_out, max_points=preview_cap)
    )

    elapsed = round(time.time() - t0, 1)
    meta = {
        "project_id": proj_id,
        "quality": cfg["quality"],
        "quality_label": preset["label"],
        "framing": framing,
        "multi_view": has_multi_view,
        "n_views": n_views,
        "num_points": num_points,
        "point_count_cfg": manual_points,
        "splat_scale": round(splat_scale, 2),
        "removed_floaters": removed_floaters,
        "psnr_db": round(last_psnr, 2),
        "elapsed_sec": elapsed,
        "backend": backend["active_label"],
        "ply_path": str(ply_path),
        "html_path": str(html_path),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    export_offline_webgl_html(
        html_path,
        html_pack,
        title=f"3D 人像 · {proj_id}",
        meta_summary=meta,
    )
    preview_json_path.write_text(json.dumps({"meta": meta, "pack": node_pack}, ensure_ascii=False), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 释放训练期显存碎片
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    emit(
        4,
        "3D 人像重建完成",
        100,
        f"完成！共 {num_points} 个高斯球，耗时 {elapsed}s（清理杂点 {removed_floaters} 个）",
    )
    return {
        "ok": True,
        "cached": False,
        "project_id": proj_id,
        "ply_path": str(ply_path),
        "html_path": str(html_path),
        "preview_json_path": str(preview_json_path),
        "original_png_path": str(orig_png_path),
        "meta": meta,
    }
