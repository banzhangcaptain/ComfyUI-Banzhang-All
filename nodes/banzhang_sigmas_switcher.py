# -*- coding: utf-8 -*-
"""
🎚️ 多 Sigmas 方案切换器 (BanZhang_SigmasSwitcher)
================================================================================
参考「🛡️ 多 LoRA 管理器 (实时融合)」的紧凑卡片列表交互风格，提供多套自定义
Sigmas 方案的管理、实时预览与一键单选切换能力。

核心能力：
    1. 面板内保存多套命名 Sigmas 方案，单选高亮一键切换，支持增删、复制、排序与快捷生成
    2. 容错解析：兼容 JSON 数组、中英文逗号、分号、空格、换行混合分隔
    3. 专业边界处理：「末尾补0」开启时，仅在末值 > 1e-6 时自动追加 0.0（不覆盖已有正末值）
    4. 输出：SIGMAS（1D float32 张量）
================================================================================
"""

import json
import math
import re

import torch

MAX_PROFILES = 16

DEFAULT_CONFIG = {
    "active_id": "p1",
    "ensure_zero": True,
    "items": [
        {
            "id": "p1",
            "name": "流匹配 8步 (Shift 2.0)",
            "sigmas": "1.0, 0.933, 0.857, 0.769, 0.667, 0.545, 0.4, 0.222, 0.0",
        },
        {
            "id": "p2",
            "name": "极速 4步",
            "sigmas": "1.0, 0.72, 0.42, 0.16, 0.0",
        },
        {
            "id": "p3",
            "name": "二采精修 2步",
            "sigmas": "0.45, 0.18, 0.0",
        },
    ],
}

_SPLIT_RE = re.compile(r"[\s,;，；]+")


def parse_sigmas_text(raw):
    """将用户输入解析为非负有限浮点列表。

    支持：
    - list / tuple
    - JSON 数组字符串（如 "[1.0, 0.5, 0.0]"）
    - 逗号 / 中文逗号 / 分号 / 空格 / 换行分隔字符串
    """
    if isinstance(raw, (list, tuple)):
        tokens = list(raw)
    else:
        text = str(raw or "").strip()
        if not text:
            raise ValueError("Sigmas 数值为空，请至少填写 2 个有效数字")
        tokens = None
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    tokens = parsed
            except Exception:
                tokens = None
        if tokens is None:
            cleaned = text.strip("[]()")
            tokens = [t for t in _SPLIT_RE.split(cleaned) if t]

    if not tokens:
        raise ValueError("Sigmas 数值为空，请至少填写 2 个有效数字")

    out = []
    for idx, tok in enumerate(tokens):
        try:
            val = float(tok)
        except Exception:
            raise ValueError(f"第 {idx + 1} 项「{tok}」不是有效数字")
        if not math.isfinite(val):
            raise ValueError(f"第 {idx + 1} 项「{tok}」不是有限数值")
        if val < 0.0:
            raise ValueError(f"第 {idx + 1} 项「{val}」不能为负数")
        out.append(val)
    return out


def _normalize_config(raw_config):
    """解析并归一化前端传来的方案配置 JSON。"""
    if isinstance(raw_config, dict):
        data = raw_config
    else:
        text = str(raw_config or "").strip()
        if not text:
            return json.loads(json.dumps(DEFAULT_CONFIG))
        try:
            data = json.loads(text)
        except Exception:
            # 容错：若用户直接把纯数字序列填进配置框，自动包装为单方案
            return {
                "active_id": "raw",
                "ensure_zero": True,
                "items": [{"id": "raw", "name": "自定义方案", "sigmas": text}],
            }

    if isinstance(data, list):
        # 容错：纯数组列表
        if data and isinstance(data[0], dict):
            items = data
            active_id = str(items[0].get("id") or "p1")
            ensure_zero = True
        else:
            return {
                "active_id": "raw",
                "ensure_zero": True,
                "items": [{"id": "raw", "name": "自定义方案", "sigmas": data}],
            }
    elif isinstance(data, dict):
        items = data.get("items")
        if not isinstance(items, list) or not items:
            items = DEFAULT_CONFIG["items"]
        active_id = str(data.get("active_id") or "")
        ensure_zero = bool(data.get("ensure_zero", True))
    else:
        return json.loads(json.dumps(DEFAULT_CONFIG))

    norm_items = []
    for i, item in enumerate(items[:MAX_PROFILES]):
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or f"p{i + 1}")
        name = str(item.get("name") or f"方案 {i + 1}").strip() or f"方案 {i + 1}"
        sigmas = item.get("sigmas", "")
        norm_items.append({"id": pid, "name": name, "sigmas": sigmas})

    if not norm_items:
        norm_items = json.loads(json.dumps(DEFAULT_CONFIG["items"]))

    return {
        "active_id": active_id,
        "ensure_zero": ensure_zero,
        "items": norm_items,
    }


def _format_preview(values, max_show=10):
    def _fmt(x):
        if abs(x) < 1e-6:
            return "0"
        return f"{x:.4f}".rstrip("0").rstrip(".")

    if len(values) <= max_show:
        return ", ".join(_fmt(x) for x in values)
    head = ", ".join(_fmt(x) for x in values[: max_show - 2])
    tail = _fmt(values[-1])
    return f"{head}, ..., {tail}"


class BanZhang_SigmasSwitcher:
    """🎚️ 多 Sigmas 方案切换器：多套自定义 Sigmas 卡片式管理与一键切换"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "方案配置": (
                    "STRING",
                    {
                        "default": json.dumps(DEFAULT_CONFIG, ensure_ascii=False),
                        "multiline": False,
                    },
                ),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("SIGMAS",)
    FUNCTION = "execute"
    CATEGORY = "👨‍🏫班长/采样"

    def execute(self, 方案配置):
        cfg = _normalize_config(方案配置)
        items = cfg["items"]
        ensure_zero = cfg["ensure_zero"]

        # 1. 确定生效方案
        chosen_idx = 0
        active_id = cfg.get("active_id")
        for idx, it in enumerate(items):
            if it["id"] == active_id:
                chosen_idx = idx
                break

        chosen = items[chosen_idx]
        name = chosen["name"]

        # 2. 解析 Sigmas 数值
        try:
            values = parse_sigmas_text(chosen["sigmas"])
        except ValueError as err:
            raise ValueError(f"[多Sigmas切换器] 方案「{name}」(#{chosen_idx}) 无效：{err}")

        # 3. 末尾补 0 保护：仅末值 > 1e-6 时追加 0.0，不篡改已有正末值
        if ensure_zero and values[-1] > 1e-6:
            values.append(0.0)

        if len(values) < 2:
            raise ValueError(
                f"[多Sigmas切换器] 方案「{name}」(#{chosen_idx}) 至少需要 2 个数值（当前 {len(values)} 个）"
            )

        steps = len(values) - 1
        tensor = torch.tensor(values, dtype=torch.float32)
        preview = _format_preview(values)

        print(
            f"🎚️ [多Sigmas切换器] 生效「{name}」(面板#{chosen_idx} · {steps}步): "
            f"[{preview}]"
        )
        return (tensor,)


NODE_CLASS_MAPPINGS = {
    "BanZhang_SigmasSwitcher": BanZhang_SigmasSwitcher,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_SigmasSwitcher": "🎚️ 多 Sigmas 方案切换器",
}
