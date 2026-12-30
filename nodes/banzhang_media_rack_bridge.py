# -*- coding: utf-8 -*-
"""
🔌 媒体架音视频转接器（BanZhang_MediaRackBridge）
零侵入对接「🗂️ H3 媒体架」与「✍️ H3 文案台」，把 H3_REFS + 提示词拆解为标准 ComfyUI
首帧图像 (IMAGE) / 参考图像 (IMAGE) / 引导音频 (AUDIO) / 提示词 (STRING)，
既可直接连「🎬 MAGI-2 全能音视频引擎」，也可通用于 Wan / LTX 等其他标准视频节点。
"""

import json

from ..core.magi2_rack_bridge import resolve_rack_bindings

DEFAULT_BRIDGE_CFG = {
    "first_frame_slot": "auto",
    "ref_image_slot": "auto",
    "guide_audio_slot": "auto",
    "strip_tags": True,
    "max_audio_seconds": 30.0,
}


def _parse_bridge_cfg(raw_json):
    cfg = dict(DEFAULT_BRIDGE_CFG)
    if raw_json:
        try:
            d = json.loads(raw_json)
            if isinstance(d, dict):
                cfg.update(d)
        except Exception:
            pass
    return cfg


class BanZhang_MediaRackBridge:
    """🔌 媒体架音视频转接器（H3 媒体架 / 文案台 → 通用音视频端口）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bridge_cfg": (
                    "STRING",
                    {
                        "default": json.dumps(DEFAULT_BRIDGE_CFG, ensure_ascii=False),
                        "multiline": False,
                    },
                ),
            },
            "optional": {
                "refs": ("H3_REFS",),
                "prompt_text": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("first_frame", "ref_image", "guide_audio", "prompt", "summary")
    FUNCTION = "bridge"
    CATEGORY = "👨‍🏫班长/视频处理"
    DESCRIPTION = (
        "把 H3 媒体架 / 文案台的参考素材(H3_REFS)与提示词转接为标准 首帧图像 / 参考图像 / 引导音频 / 清洗提示词，"
        "零改动原节点，可直接对接 MAGI-2 全能引擎或任意标准视频节点。"
    )

    def bridge(self, bridge_cfg, refs=None, prompt_text=""):
        cfg = _parse_bridge_cfg(bridge_cfg)
        res = resolve_rack_bindings(
            refs=refs,
            prompt_text=prompt_text or "",
            first_frame_slot=cfg.get("first_frame_slot", "auto"),
            ref_image_slot=cfg.get("ref_image_slot", "auto"),
            guide_audio_slot=cfg.get("guide_audio_slot", "auto"),
            strip_tags=bool(cfg.get("strip_tags", True)),
            mode="bridge",
            max_audio_seconds=float(cfg.get("max_audio_seconds") or 30.0),
        )
        print("🔌 [班长·媒体架转接器] {}".format(res["summary"]))
        return (
            res["first_frame"],
            res["ref_image"],
            res["guide_audio"],
            res["prompt"],
            res["summary"],
        )


NODE_CLASS_MAPPINGS = {
    "BanZhang_MediaRackBridge": BanZhang_MediaRackBridge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_MediaRackBridge": "🔌 媒体架音视频转接器",
}
