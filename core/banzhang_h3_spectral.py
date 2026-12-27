# -*- coding: utf-8 -*-
"""
MiniMax-H3 Spectral Tracing（2D-DCT 粗到细频域采样加速）核心引擎。

第一性原理：
  扩散采样前段处于极高噪声状态，高频空间纹理被噪声完全淹没，全分辨率计算
  相当于把大量 O(N^2) 注意力算力浪费在纯高斯白噪声上。
  本模块在 WrappersMP.DIFFUSION_MODEL 层拦截 MiniMaxH3Model._forward：
    1. 仅在高噪声前段（可配比例 + 物理 sigma_v 红线保护）对视频潜变量 video_x
       做幅值保持正交 2D-DCT 频域降采样：(H, W) -> (h_s, w_s)（2x2 patch 对齐）。
    2. 按精确 Flow Matching 恒等式换算等效视频时间步 sigma_eff 与缩放因子 s：
         x_amp = alpha * IDCT2D(DCT2D(x_t)[:h_s, :w_s]),  alpha = sqrt((h_s*w_s)/(H*W))
         s = (1 - sigma_v) + sigma_v * alpha,  sigma_eff = (sigma_v * alpha) / s
         x_dit = x_amp / s = (1 - sigma_eff) * x0_low + sigma_eff * eps_low
       通过内层常量 denoise_mask = sigma_eff / sigma_v 精确仅调制视频流时间步，
       音频流 audio_x 与 sigma_a 保持 0.0000 绝对零偏移，一步不跳、零音质劣化。
    3. DiT 输出低分辨率速度场 v_dit 后，解出 x0_low = x_dit - sigma_eff * v_dit，
       经正交 2D-DCT 零填充升维回 (H, W) 得到 x0_full，再合成全分辨率速度场：
         v_full = (x_t - x0_full) / sigma_v
       高频补集在每步更新中自动按 sigma_next / sigma_v 精确衰减，切回全分辨率时
       高频区天然携带精确匹配 sigma_next 的独立高斯噪声，兼容所有采样器
       （euler / res_multistep / dpmpp_2m / lcm）。
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, Optional, Tuple

import torch

log = logging.getLogger("banzhang.h3_spectral")

# ==============================================================================
# 档位预设（全中文，与 BanZhang_H3MemoryOptimizer / 独立节点共享）
# ==============================================================================

SPECTRAL_PRESET_OFF = "🚫 关闭"

SPECTRAL_PRESETS: Dict[str, Optional[Dict[str, Any]]] = {
    SPECTRAL_PRESET_OFF: None,
    "🛡️ 稳画质（前22%步·0.72×）": {
        "scale": 0.72,
        "coarse_ratio": 0.22,
        "min_sigma": 0.78,
        "shrink_refs": False,
    },
    "⚖️ 均衡推荐（前30%步·0.65×）": {
        "scale": 0.65,
        "coarse_ratio": 0.30,
        "min_sigma": 0.72,
        "shrink_refs": False,
    },
    "⚡ 极速含参考图（前35%步·0.65×）": {
        "scale": 0.65,
        "coarse_ratio": 0.35,
        "min_sigma": 0.68,
        "shrink_refs": True,
    },
}

# ==============================================================================
# 正交 2D-DCT-II / IDCT-II 矩阵缓存
# ==============================================================================

_DCT_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_DCT_CACHE_MAX = 64


def get_dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    """返回标准正交 DCT-II 矩阵 C (n, n) float32，满足 C.T @ C == I。"""
    key = (int(n), str(device))
    mat = _DCT_CACHE.get(key)
    if mat is not None:
        return mat

    k = torch.arange(n, dtype=torch.float64, device="cpu").unsqueeze(1)
    j = torch.arange(n, dtype=torch.float64, device="cpu").unsqueeze(0)
    c = torch.cos(math.pi * (2.0 * j + 1.0) * k / (2.0 * float(n)))
    c[0, :] *= math.sqrt(1.0 / float(n))
    if n > 1:
        c[1:, :] *= math.sqrt(2.0 / float(n))
    mat = c.to(device=device, dtype=torch.float32).contiguous()

    if len(_DCT_CACHE) >= _DCT_CACHE_MAX:
        _DCT_CACHE.clear()
    _DCT_CACHE[key] = mat
    return mat


def dct2d_downsample_amp(x: torch.Tensor, h_s: int, w_s: int) -> Tuple[torch.Tensor, float]:
    """幅值保持正交 2D-DCT 降采样：(..., H, W) -> (..., h_s, w_s)。

    返回 (x_amp, alpha)，其中 alpha = sqrt((h_s * w_s) / (H * W))。
    对常数信号直流幅值精确守恒，对独立高斯白噪声输出标准差精确等于 alpha。
    """
    H, W = int(x.shape[-2]), int(x.shape[-1])
    orig_dtype = x.dtype
    dev = x.device
    xf = x.to(torch.float32)

    ch_low = get_dct_matrix(H, dev)[:h_s, :]   # (h_s, H)
    cw_low = get_dct_matrix(W, dev)[:w_s, :]   # (w_s, W)
    ch_s = get_dct_matrix(h_s, dev)            # (h_s, h_s)
    cw_s = get_dct_matrix(w_s, dev)            # (w_s, w_s)

    # 低频频谱：ch_low @ xf @ cw_low.T，再逆变换到 (h_s, w_s)
    spec_low = torch.matmul(torch.matmul(ch_low, xf), cw_low.transpose(0, 1))
    alpha = math.sqrt(float(h_s * w_s) / float(H * W))
    x_low = torch.matmul(torch.matmul(ch_s.transpose(0, 1), spec_low), cw_s) * alpha
    return x_low.to(orig_dtype), alpha


def dct2d_upsample_amp(x_low: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """幅值保持正交 2D-DCT 零填充升维：(..., h_s, w_s) -> (..., H, W)。"""
    h_s, w_s = int(x_low.shape[-2]), int(x_low.shape[-1])
    orig_dtype = x_low.dtype
    dev = x_low.device
    xf = x_low.to(torch.float32)

    ch_s = get_dct_matrix(h_s, dev)
    cw_s = get_dct_matrix(w_s, dev)
    ch_low = get_dct_matrix(H, dev)[:h_s, :]
    cw_low = get_dct_matrix(W, dev)[:w_s, :]

    alpha = math.sqrt(float(h_s * w_s) / float(H * W))
    spec_low = torch.matmul(torch.matmul(ch_s, xf), cw_s.transpose(0, 1)) * (1.0 / alpha)
    x_full = torch.matmul(torch.matmul(ch_low.transpose(0, 1), spec_low), cw_low)
    return x_full.to(orig_dtype)


def _align_even_dim(size: int, scale: float, min_dim: int = 8) -> int:
    """按 2x2 patch 边界对齐到偶数潜空间尺寸。"""
    target = int(round(float(size) * float(scale) / 2.0)) * 2
    target = max(min_dim, target)
    if target >= size:
        return int(size)
    return target


def _infer_step_info(sigma_v: float, transformer_options: dict) -> Tuple[int, int, float]:
    """从 sample_sigmas 推断 (step_idx, total_steps, start_sigma)。"""
    sample_sigmas = transformer_options.get("sample_sigmas")
    if sample_sigmas is None:
        return -1, 0, 1.0
    try:
        sigs = sample_sigmas.detach().float().cpu().tolist()
    except Exception:
        return -1, 0, 1.0
    if len(sigs) < 2:
        return -1, 0, 1.0
    total_steps = len(sigs) - 1
    start_sigma = float(sigs[0])
    # 找最接近当前 sigma_v 的步号
    best_i = 0
    best_d = abs(float(sigs[0]) - sigma_v)
    for i in range(1, total_steps):
        d = abs(float(sigs[i]) - sigma_v)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i, total_steps, start_sigma


def _maybe_shrink_payload_refs(
    payload: Optional[dict],
    scale: float,
    video_tokens: int,
) -> Optional[dict]:
    """speed 模式下，当参考视觉 token 占比 >= 10% 时同步缩小 ref_img 潜变量。

    仅在无 keyframes、且 payload 结构与预期 100% 匹配时执行，否则原样返回。
    """
    if not payload or payload.get("keyframes"):
        return payload
    refs = payload.get("refs")
    cond_latents = payload.get("cond_video_latents")
    if not refs or not cond_latents:
        return payload

    # 仅处理标准 (kind, t, h, w) / dict 元组并核对数量一致
    video_ref_indices = []
    ref_tokens = 0
    for idx, item in enumerate(refs):
        if isinstance(item, (tuple, list)) and len(item) >= 4 and item[0] == "ref_img":
            _, rt, rh, rw = item[0], int(item[1]), int(item[2]), int(item[3])
            video_ref_indices.append(idx)
            ref_tokens += rt * (rh // 2) * (rw // 2)

    if not video_ref_indices or len(video_ref_indices) != len(cond_latents):
        return payload
    if ref_tokens < max(1, int(0.10 * (video_tokens + ref_tokens))):
        return payload

    new_refs = list(refs)
    new_latents = list(cond_latents)
    changed = False
    for latent_i, ref_idx in enumerate(video_ref_indices):
        lat = cond_latents[latent_i]
        if not isinstance(lat, torch.Tensor) or lat.ndim != 5:
            return payload
        rh, rw = int(lat.shape[3]), int(lat.shape[4])
        if rh < 10 or rw < 10 or (rh % 2) != 0 or (rw % 2) != 0:
            continue
        rhs = _align_even_dim(rh, scale, min_dim=8)
        rws = _align_even_dim(rw, scale, min_dim=8)
        if rhs == rh and rws == rw:
            continue
        lat_s, _ = dct2d_downsample_amp(lat, rhs, rws)
        new_latents[latent_i] = lat_s
        old_item = refs[ref_idx]
        new_refs[ref_idx] = (old_item[0], old_item[1], rhs, rws) + tuple(old_item[4:])
        changed = True

    if not changed:
        return payload

    new_payload = dict(payload)
    new_payload["refs"] = new_refs
    new_payload["cond_video_latents"] = new_latents
    # 清掉预建 layout 以便 _forward 按新尺寸自动重建对齐的 RoPE
    new_payload["layout"] = None
    return new_payload


# ==============================================================================
# 核心 ModelPatcher 挂载
# ==============================================================================

def patch_h3_spectral(
    model,
    scale: float = 0.65,
    coarse_ratio: float = 0.30,
    min_sigma: float = 0.72,
    shrink_refs: bool = False,
    preset_label: str = "",
):
    """给 MiniMax-H3 模型挂载 Spectral Tracing（2D-DCT 粗到细频域加速）补丁。"""
    import comfy.patcher_extension as pe

    scale = max(0.50, min(0.90, float(scale)))
    coarse_ratio = max(0.05, min(0.50, float(coarse_ratio)))
    min_sigma = max(0.50, min(0.95, float(min_sigma)))

    patched = model.clone()
    state: Dict[str, Any] = {
        "run_sig": None,
        "coarse_steps": 0,
        "full_steps": 0,
        "coarse_time": 0.0,
        "full_time": 0.0,
        "last_reported": None,
        "skip_reason": "",
    }

    def _reset_run(sig):
        state["run_sig"] = sig
        state["coarse_steps"] = 0
        state["full_steps"] = 0
        state["coarse_time"] = 0.0
        state["full_time"] = 0.0
        state["last_reported"] = None
        state["skip_reason"] = ""

    def spectral_wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        # 非 MiniMax-H3 双流列表输入（或静图单张量不在此列）：原样透传
        if not isinstance(x, (list, tuple)) or len(x) < 2:
            return executor(x, timestep, context, transformer_options=transformer_options, **kwargs)

        video_x, audio_x = x[0], x[1]
        if not isinstance(video_x, torch.Tensor) or video_x.ndim != 5:
            return executor(x, timestep, context, transformer_options=transformer_options, **kwargs)

        to = transformer_options if isinstance(transformer_options, dict) else {}
        minimax_payload = kwargs.get("minimax_payload")
        denoise_mask = kwargs.get("denoise_mask")
        audio_denoise_mask = kwargs.get("audio_denoise_mask")

        sigma_v = float((timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6).item())
        step_idx, total_steps, start_sigma = _infer_step_info(sigma_v, to)

        # 新一轮采样检测
        run_sig = (total_steps, round(start_sigma, 4), tuple(video_x.shape))
        if state["run_sig"] != run_sig or step_idx == 0:
            _reset_run(run_sig)

        orig_t, orig_h, orig_w = int(video_x.shape[2]), int(video_x.shape[3]), int(video_x.shape[4])
        coarse_limit = max(1, int(math.floor(total_steps * coarse_ratio))) if total_steps > 0 else 0

        # ---- 安全红线守卫（不满足则 100% 无损直通）----
        skip_reason = ""
        if total_steps < 4:
            skip_reason = "总步数<4（短步精修自动完整算）"
        elif start_sigma < 0.985:
            skip_reason = "检测到降噪<1.0（二三采重绘自动完整算）"
        elif denoise_mask is not None or audio_denoise_mask is not None:
            skip_reason = "存在钉帧/局部遮罩（自动完整算）"
        elif minimax_payload and minimax_payload.get("keyframes"):
            skip_reason = "存在首尾帧/关键帧绑定（自动完整算）"
        elif kwargs.get("control") is not None:
            skip_reason = "存在 ControlNet（自动完整算）"
        elif orig_h < 10 or orig_w < 10 or (orig_h % 2) != 0 or (orig_w % 2) != 0:
            skip_reason = "潜空间尺寸过小或非偶数（自动完整算）"

        h_s = _align_even_dim(orig_h, scale, min_dim=8)
        w_s = _align_even_dim(orig_w, scale, min_dim=8)
        if not skip_reason and (h_s >= orig_h and w_s >= orig_w):
            skip_reason = "缩放后尺寸未变（自动完整算）"

        use_coarse = (
            not skip_reason
            and step_idx >= 0
            and step_idx < coarse_limit
            and sigma_v >= min_sigma
            and step_idx < total_steps - 1
        )

        if step_idx == 0:
            if skip_reason:
                state["skip_reason"] = skip_reason
                log.info("[班长 H3 频域加速] 本轮自动完整算：%s", skip_reason)
            else:
                tok_full = orig_t * (orig_h // 2) * (orig_w // 2)
                tok_low = orig_t * (h_s // 2) * (w_s // 2)
                pct = 100.0 * (1.0 - float(tok_low) / max(1.0, float(tok_full)))
                log.info(
                    "[班长 H3 频域加速] 启动 %s｜总 %d 步，前 %d 步（σ≥%.2f）频域降维 %dx%d→%dx%d（省 %.1f%% 视频Token，音频 0 损）",
                    preset_label or f"scale={scale:.2f}",
                    total_steps, coarse_limit, min_sigma,
                    orig_w, orig_h, w_s, h_s, pct,
                )

        t0 = time.time()
        if not use_coarse:
            out = executor(x, timestep, context, transformer_options=transformer_options, **kwargs)
            dt = time.time() - t0
            state["full_steps"] += 1
            state["full_time"] += dt
        else:
            # 1) 幅值保持正交 2D-DCT 降采样
            x_amp, alpha = dct2d_downsample_amp(video_x, h_s, w_s)
            # 2) Flow Matching 等效噪声比缩放：保持低分辨率信号幅值=1 且噪声方差=1
            s = (1.0 - sigma_v) + sigma_v * alpha
            sigma_eff = (sigma_v * alpha) / max(1e-6, s)
            x_dit = (x_amp / max(1e-6, s)).to(video_x.dtype)

            # 3) 通过内层常量 denoise_mask 精确只调制视频流时间步为 sigma_eff，
            #    保持 timestep 原样不变，从而音频流 sigma_a 0.0000 零偏移！
            ratio_m = max(1e-4, min(1.0, sigma_eff / max(1e-6, sigma_v)))
            inner_mask = torch.full(
                (1, 1, orig_t, h_s, w_s),
                ratio_m,
                device=video_x.device,
                dtype=torch.float32,
            )

            inner_kwargs = dict(kwargs)
            inner_kwargs["denoise_mask"] = inner_mask
            if shrink_refs and minimax_payload is not None:
                v_tok = orig_t * (h_s // 2) * (w_s // 2)
                inner_kwargs["minimax_payload"] = _maybe_shrink_payload_refs(
                    minimax_payload, scale, v_tok
                )
            elif minimax_payload is not None and minimax_payload.get("layout") is not None:
                # 浅拷贝清除缓存 layout，让 _forward 按 (h_s, w_s) 重建精确 RoPE
                p_copy = dict(minimax_payload)
                p_copy["layout"] = None
                inner_kwargs["minimax_payload"] = p_copy

            out_low = executor(
                [x_dit, audio_x],
                timestep,
                context,
                transformer_options=transformer_options,
                **inner_kwargs,
            )

            # 4) 从低分辨率速度场还原干净预测 x0_low，正交 2D-DCT 升维回全分辨率
            v_dit = out_low[0]
            x0_low = x_dit.to(torch.float32) - sigma_eff * v_dit.to(torch.float32)
            x0_full = dct2d_upsample_amp(x0_low, orig_h, orig_w)

            # 5) 合成全分辨率 Flow Matching 速度场（高频补集自然按 sigma_next/sigma_v 衰减）
            v_full = ((video_x.to(torch.float32) - x0_full) / max(1e-6, sigma_v)).to(video_x.dtype)
            out = [v_full, out_low[1]]

            dt = time.time() - t0
            state["coarse_steps"] += 1
            state["coarse_time"] += dt

        # 采样结束汇总日志
        if total_steps > 0 and step_idx == total_steps - 1 and state["last_reported"] != run_sig:
            state["last_reported"] = run_sig
            cs = state["coarse_steps"]
            fs = state["full_steps"]
            if cs > 0 and fs > 0:
                avg_c = state["coarse_time"] / cs
                avg_f = state["full_time"] / fs
                saved = max(0.0, (avg_f - avg_c) * cs)
                log.info(
                    "[班长 H3 频域加速] 本轮完成：频域粗步 %d 步(均 %.2fs) + 全分辨 %d 步(均 %.2fs)｜单步提速 %.1f%%，约省 %.1f 秒（音频全程全算 0 损）",
                    cs, avg_c, fs, avg_f,
                    100.0 * max(0.0, 1.0 - avg_c / max(1e-4, avg_f)),
                    saved,
                )
        return out

    patched.add_wrapper_with_key(
        pe.WrappersMP.DIFFUSION_MODEL,
        "h3_spectral_tracing",
        spectral_wrapper,
    )
    log.info(
        "[班长 H3 频域加速] 已挂载：%s（缩放=%.2f，前段比例=%.0f%%，最低σ=%.2f，同步缩参考图=%s）",
        preset_label or "自定义",
        scale,
        coarse_ratio * 100.0,
        min_sigma,
        "开" if shrink_refs else "关",
    )
    return patched


def apply_spectral_preset(model, preset_name: str):
    """按中文档位名应用 Spectral Tracing 频域加速。"""
    cfg = SPECTRAL_PRESETS.get(preset_name)
    if not cfg:
        return model
    return patch_h3_spectral(
        model,
        scale=cfg["scale"],
        coarse_ratio=cfg["coarse_ratio"],
        min_sigma=cfg["min_sigma"],
        shrink_refs=cfg["shrink_refs"],
        preset_label=preset_name,
    )
