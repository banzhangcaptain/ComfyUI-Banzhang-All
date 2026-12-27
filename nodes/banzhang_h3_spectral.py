# -*- coding: utf-8 -*-
"""
MiniMax-H3 频域加速（Spectral Tracing 2D-DCT 粗到细采样加速）独立节点。
"""

from __future__ import annotations

from ..core.banzhang_h3_spectral import (
    SPECTRAL_PRESET_OFF,
    SPECTRAL_PRESETS,
    apply_spectral_preset,
    patch_h3_spectral,
)


class BanZhang_H3SpectralTracing:
    """🌊 H3 频域加速（Spectral Tracing）：高噪声前段 2D-DCT 频域降维，零跳步、音频零损伤。"""

    DESCRIPTION = (
        "基于 Spectral Tracing（2D-DCT 正交频域粗到细扩散）加速 MiniMax-H3 视频采样：\n"
        "· 只在前段高噪声步缩小视频潜空间分辨率，中后期在 2D-DCT 频域无损升维画细节；\n"
        "· 一步不跳、音频流时间步 0 偏移，不损口型和人声，可直接叠加在 SLA 稀疏注意力上；\n"
        "· 二三采重绘（降噪<1）、钉帧/首尾帧/ControlNet 时自动直通，安全无副作用。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        presets = list(SPECTRAL_PRESETS.keys()) + ["🎛️ 自定义参数"]
        return {
            "required": {
                "模型": ("MODEL", {
                    "tooltip": "接 MiniMax H3 的 MODEL 线，可与「💾 H3 显存优化 / SLA」任意串联叠加。",
                }),
                "加速档位": (presets, {
                    "default": "⚖️ 均衡推荐（前30%步·0.65×）",
                    "tooltip": (
                        "选择频域加速档位：\n"
                        "· 关闭：直通不加速\n"
                        "· 稳画质：前 22% 步按 0.72× 算，几乎肉眼无差\n"
                        "· 均衡推荐：前 30% 步按 0.65× 算，省约 58% 视频 Token，画质稳\n"
                        "· 极速含参考图：前 35% 步连参考图一起按 0.65× 算，参考图多时更快\n"
                        "· 自定义参数：使用下方自定义滑块"
                    ),
                }),
            },
            "optional": {
                "粗步缩放比": ("FLOAT", {
                    "default": 0.65,
                    "min": 0.50,
                    "max": 0.90,
                    "step": 0.01,
                    "tooltip": "仅「自定义参数」生效：前段高噪声步的视频潜空间缩放比例（推荐 0.65）。",
                }),
                "粗步占比": ("FLOAT", {
                    "default": 0.30,
                    "min": 0.05,
                    "max": 0.50,
                    "step": 0.02,
                    "tooltip": "仅「自定义参数」生效：前多少比例的步数启用频域缩放（如 18 步 × 0.30 = 前 5 步）。",
                }),
                "最低噪声阈值": ("FLOAT", {
                    "default": 0.72,
                    "min": 0.50,
                    "max": 0.95,
                    "step": 0.02,
                    "tooltip": "仅「自定义参数」生效：σ 低于此值强制全分辨率保护细节（推荐 0.72）。",
                }),
                "同步缩参考图": (["关", "开"], {
                    "default": "关",
                    "tooltip": "仅「自定义参数」生效：粗步阶段是否同步缩小参考图 Token（参考图占比≥10%时生效）。",
                }),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("模型",)
    FUNCTION = "apply"
    CATEGORY = "👨‍🏫班长/MiniMax H3"

    def apply(
        self,
        模型,
        加速档位="⚖️ 均衡推荐（前30%步·0.65×）",
        粗步缩放比=0.65,
        粗步占比=0.30,
        最低噪声阈值=0.72,
        同步缩参考图="关",
    ):
        if 加速档位 == SPECTRAL_PRESET_OFF:
            return (模型,)
        if 加速档位 in SPECTRAL_PRESETS:
            return (apply_spectral_preset(模型, 加速档位),)
        out = patch_h3_spectral(
            模型,
            scale=float(粗步缩放比),
            coarse_ratio=float(粗步占比),
            min_sigma=float(最低噪声阈值),
            shrink_refs=(同步缩参考图 == "开"),
            preset_label="🎛️ 自定义参数",
        )
        return (out,)


NODE_CLASS_MAPPINGS = {
    "BanZhang_H3SpectralTracing": BanZhang_H3SpectralTracing,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_H3SpectralTracing": "🌊 H3 频域加速(Spectral)",
}
