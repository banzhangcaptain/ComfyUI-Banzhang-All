# -*- coding: utf-8 -*-
"""
⚡ 班长全家桶 — LiveVAE 流式视频 VAE 加载器（MiniMax-H3 / Wan2.2）
================================================================================
将 MeiGen-AI/LiveVAE 权重加载为 ComfyUI 标准 VAE 对象：
  - 可直接连入「🎬 H3 VAE 快速解码」、官方 VAEDecode / VAEEncode、导演台等所有 VAE 端口；
  - 自动探测 H3 / Wan2.2 家族，无需额外 JSON 配置；
  - 内置 NATTEN → 通用 Triton → 纯 PyTorch 三层自适应窗口注意力，Windows 零编译开箱即用；
  - 自动接入 ComfyUI ModelPatcher，兼容「🛡️ 显存守卫」与「🧹 系统净化」。
================================================================================
"""

from __future__ import annotations

import os
import torch
import folder_paths

from ..core.banzhang_livevae_engine import (
    LiveVAEComfyWrapper,
    inspect_livevae_safetensors,
    find_paired_livevae_file,
    resolve_window_backend,
    resolve_livevae_dtype,
)

_NONE_OPTION = "（不加载）"
_AUTO_PAIR_OPTION = "（自动配对同目录）"


def _list_vae_safetensors() -> list[str]:
    """列出 models/vae 下所有 safetensors，并把疑似 LiveVAE 文件排在前面方便选择。"""
    try:
        raw = list(folder_paths.get_filename_list("vae"))
    except Exception:
        raw = []
    st_files = [f for f in raw if f.lower().endswith(".safetensors")]

    def _sort_key(name: str):
        low = name.lower()
        is_live = 0 if ("livevae" in low or "极速" in name or "encoder.safetensors" in low or "decoder.safetensors" in low) else 1
        return (is_live, low)

    st_files.sort(key=_sort_key)
    return st_files


def _resolve_vae_path(name: str) -> str | None:
    if not name or name in (_NONE_OPTION, _AUTO_PAIR_OPTION):
        return None
    full = folder_paths.get_full_path("vae", name)
    if full and os.path.isfile(full):
        return full
    raise FileNotFoundError(f"找不到指定的 LiveVAE 权重文件：{name}")


class BanZhangLiveVAELoader:
    """⚡ LiveVAE 流式视频 VAE 加载器（支持 MiniMax-H3 与 Wan2.2，输出标准 VAE 端口）。"""

    @classmethod
    def INPUT_TYPES(cls):
        files = _list_vae_safetensors()
        dec_list = [_NONE_OPTION] + files
        enc_list = [_AUTO_PAIR_OPTION, _NONE_OPTION] + files
        return {
            "required": {
                "decoder_name": (
                    dec_list,
                    {
                        "default": dec_list[0],
                        "tooltip": "选择 LiveVAE 二合一单文件，或官方解码器权重（decoder.safetensors）。仅做编码时可选「（不加载）」。",
                    },
                ),
                "encoder_name": (
                    enc_list,
                    {
                        "default": _AUTO_PAIR_OPTION,
                        "tooltip": "选择 LiveVAE 编码器权重。若上面已选二合一单文件，保持默认「自动配对」即可自动共用；仅做解码时可选「（不加载）」省显存。",
                    },
                ),
                "backend": (
                    ["auto", "triton", "natten", "pytorch"],
                    {
                        "default": "auto",
                        "tooltip": "窗口注意力计算后端：auto 自动按 NATTEN → 通用 Triton → 纯 PyTorch 降级，Windows 用户保持 auto 即可。",
                    },
                ),
                "dtype": (
                    ["auto", "bf16", "fp16"],
                    {
                        "default": "auto",
                        "tooltip": "运行精度：auto 按显卡自动选择（RTX 2050/30/40/50 系自动 bf16；RTX 2060~2080/GTX 16/10 系自动 fp16）。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("VAE", "STRING")
    RETURN_NAMES = ("vae", "状态说明")
    FUNCTION = "load_livevae"
    CATEGORY = "👨‍🏫班长/MiniMax H3"
    DESCRIPTION = (
        "加载 MeiGen-AI/LiveVAE 流式高速视频 VAE（支持 MiniMax-H3 与 Wan2.2），输出标准 VAE 端口，"
        "可直接接入「🎬 H3 VAE 快速解码」、导演台及官方编解码节点。"
        "支持 Windows 零编译开箱即用（自动优先通用 Triton 加速，兜底纯 PyTorch），长视频显存恒定不暴涨。"
    )

    def load_livevae(self, decoder_name, encoder_name, backend="auto", dtype="auto"):
        dec_path = _resolve_vae_path(decoder_name)
        enc_path = _resolve_vae_path(encoder_name)

        dec_info = inspect_livevae_safetensors(dec_path) if dec_path else None
        enc_info = inspect_livevae_safetensors(enc_path) if enc_path else None

        if dec_path and dec_info is None:
            raise ValueError(
                f"所选解码器文件不是有效的 LiveVAE safetensors 权重：{decoder_name}。"
                "请从 MeiGen-AI/LiveVAE 下载 h3 或 wan2.2 目录下的 decoder.safetensors。"
            )
        if enc_path and enc_info is None:
            raise ValueError(
                f"所选编码器文件不是有效的 LiveVAE safetensors 权重：{encoder_name}。"
                "请从 MeiGen-AI/LiveVAE 下载 h3 或 wan2.2 目录下的 encoder.safetensors。"
            )

        if dec_info and dec_info["part"] not in ("decoder", "both"):
            raise ValueError(f"「解码器」槽位选入了纯编码器文件：{decoder_name}，请核对文件选择。")
        if enc_info and enc_info["part"] not in ("encoder", "both"):
            raise ValueError(f"「编码器」槽位选入了纯解码器文件：{encoder_name}，请核对文件选择。")

        # 自动配对：若解码器本身是二合一单文件则直接复用；否则在同目录找 encoder
        if encoder_name == _AUTO_PAIR_OPTION and dec_path and dec_info:
            if dec_info["part"] == "both":
                enc_path = dec_path
                enc_info = dec_info
            else:
                paired = find_paired_livevae_file(dec_path, "encoder", dec_info["family"])
                if paired:
                    enc_path = paired
                    enc_info = inspect_livevae_safetensors(paired)

        if not dec_path and not enc_path:
            raise ValueError("请至少在「解码器」或「编码器」中选择一个 LiveVAE 权重文件。")

        if dec_info and enc_info and dec_info["family"] != enc_info["family"]:
            raise ValueError(
                f"编码器（{enc_info['family']}）与解码器（{dec_info['family']}）不属于同一个模型家族，不能混用。"
            )

        family = (dec_info or enc_info)["family"]
        torch_dtype = resolve_livevae_dtype(dtype)
        resolved_backend = resolve_window_backend(backend)
        dtype_name = "fp16" if torch_dtype == torch.float16 else "bf16"

        vae = LiveVAEComfyWrapper(
            family=family,
            encoder_path=enc_path,
            decoder_path=dec_path,
            backend=resolved_backend,
            dtype=torch_dtype,
        )

        parts = []
        if enc_path:
            parts.append("编码器")
        if dec_path:
            parts.append("解码器")
        info_text = f"LiveVAE-{family.upper()} | {'+'.join(parts)} | 后端:{resolved_backend} | 精度:{dtype_name}"
        return (vae, info_text)


NODE_CLASS_MAPPINGS = {
    "BanZhang_LiveVAELoader": BanZhangLiveVAELoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_LiveVAELoader": "⚡ LiveVAE 流式加载器 (H3/Wan2.2)",
}
