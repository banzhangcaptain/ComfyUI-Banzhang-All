# -*- coding: utf-8 -*-
"""
媒体架（H3_REFS）与文案台（STRING）通用解析桥接库。
- 零修改现有「H3 媒体架」与「H3 文案台」节点，直接复用 core/csglide_assets.py 与 nodes/csglide_cast.py。
- 同时服务于独立转接器节点（BanZhang_MediaRackBridge）与 MAGI-2 全能引擎（BanZhang_MAGI2Studio）。
"""

import json
import os
import re

_TAG_PAT = re.compile(r"@(图片|视频|音频)(\d+)")


def parse_h3_refs(refs):
    """解析 H3_REFS（JSON 字符串或 dict），返回规范化的有效槽位字典。"""
    if refs is None:
        return {"images": [], "videos": [], "audios": [], "raw": None}
    if isinstance(refs, str):
        s = refs.strip()
        if not s:
            return {"images": [], "videos": [], "audios": [], "raw": None}
        try:
            data = json.loads(s)
        except Exception:
            return {"images": [], "videos": [], "audios": [], "raw": None}
    elif isinstance(refs, dict):
        data = refs
    else:
        return {"images": [], "videos": [], "audios": [], "raw": None}

    slots = data.get("slots") if isinstance(data, dict) else None
    if not isinstance(slots, dict):
        return {"images": [], "videos": [], "audios": [], "raw": data}

    images = []
    for idx, item in enumerate(slots.get("images") or [], start=1):
        if isinstance(item, dict) and item.get("file"):
            images.append({
                "kind": "img",
                "idx": idx,
                "key": "img:{}".format(idx),
                "tag": "@图片{}".format(idx),
                "file": str(item.get("file")),
                "alias": list(item.get("alias") or []),
            })

    videos = []
    for idx, item in enumerate(slots.get("videos") or [], start=1):
        if isinstance(item, dict) and item.get("file"):
            videos.append({
                "kind": "vid",
                "idx": idx,
                "key": "vid:{}".format(idx),
                "tag": "@视频{}".format(idx),
                "file": str(item.get("file")),
                "alias": list(item.get("alias") or []),
                "start": float(item.get("start") or 0.0),
                "end": item.get("end"),
                "audio": bool(item.get("audio", True)),
            })

    audios = []
    for idx, item in enumerate(slots.get("audios") or [], start=1):
        if isinstance(item, dict) and item.get("file"):
            audios.append({
                "kind": "aud",
                "idx": idx,
                "key": "aud:{}".format(idx),
                "tag": "@音频{}".format(idx),
                "file": str(item.get("file")),
                "alias": list(item.get("alias") or []),
                "start": float(item.get("start") or 0.0),
                "end": item.get("end"),
            })

    return {"images": images, "videos": videos, "audios": audios, "raw": data}


def extract_prompt_mentions(prompt):
    """提取提示词里按出现顺序点名的媒体架槽位键（如 ['img:1', 'aud:1']）。"""
    if not prompt or not isinstance(prompt, str):
        return []
    kind_map = {"图片": "img", "视频": "vid", "音频": "aud"}
    seen = set()
    out = []
    for m in _TAG_PAT.finditer(prompt):
        key = "{}:{}".format(kind_map[m.group(1)], int(m.group(2)))
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def clean_prompt_tags(prompt, strip_tags=True, translate_r2v=False):
    """按需清理或转译媒体架 @图片N / @视频N / @音频N 标签。
    - strip_tags=True: 移除标签，防止非 R2V 模型把标签当画面文字绘制。
    - strip_tags=False 且 translate_r2v=True: 无损转译为 MAGI-2 原生识别的英文 @imageN / @videoN / @audioN。
    """
    if not prompt or not isinstance(prompt, str):
        return ""
    if not strip_tags:
        if translate_r2v:
            en_map = {"图片": "image", "视频": "video", "音频": "audio"}
            translated = _TAG_PAT.sub(lambda m: "@{}{}".format(en_map[m.group(1)], int(m.group(2))), prompt)
            return translated.strip()
        return prompt.strip()
    cleaned = _TAG_PAT.sub("", prompt)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _find_slot(parsed, slot_key):
    if not slot_key or slot_key in ("auto", "none"):
        return None
    for group in ("images", "videos", "audios"):
        for item in parsed[group]:
            if item["key"] == slot_key:
                return item
    return None


def _load_visual_tensor(slot):
    """把图片槽或视频槽解码为 [1, H, W, 3] IMAGE 张量。"""
    if not slot:
        return None
    if slot["kind"] == "img":
        from .csglide_assets import load_image
        return load_image(slot["file"])
    if slot["kind"] == "vid":
        from ..nodes.csglide_cast import _load_video_frames
        frames = _load_video_frames(slot["file"], float(slot.get("start") or 0.0), slot.get("end"), 1)
        return frames[:1]
    return None


def _load_audio_dict(slot, max_seconds=30.0):
    """把音频槽或带音轨的视频槽解码为 ComfyUI AUDIO dict。"""
    if not slot:
        return None
    if slot["kind"] in ("aud", "vid"):
        from ..nodes.csglide_cast import _load_audio
        return _load_audio(
            slot["file"],
            float(slot.get("start") or 0.0),
            slot.get("end"),
            max_seconds=max_seconds,
        )
    return None


def resolve_rack_bindings(
    refs,
    prompt_text="",
    first_frame_slot="auto",
    ref_image_slot="auto",
    guide_audio_slot="auto",
    strip_tags=True,
    mode="bridge",
    max_audio_seconds=30.0,
):
    """
    从媒体架 H3_REFS + 文案台 prompt_text 解析并加载首帧图、参考图、引导音频与清洗后提示词。
    mode:
      - "bridge": 独立转接器模式（尽量填满首帧/参考/音频三路供下游按需连线）
      - "t2v" / "i2v" / "a2v": MAGI-2 引擎直连模式（按当前创作模式自动分配首帧或参考图）
    """
    parsed = parse_h3_refs(refs)
    raw_prompt = str(prompt_text or "")
    mentions = extract_prompt_mentions(raw_prompt)
    final_prompt = clean_prompt_tags(raw_prompt, strip_tags=strip_tags, translate_r2v=(mode != "bridge"))

    # 收集候选视觉槽位（提示词点名优先，其次媒体架顺序）
    visual_by_key = {}
    visual_all = []
    for item in parsed["images"] + parsed["videos"]:
        visual_by_key[item["key"]] = item
        visual_all.append(item)

    visual_ordered = []
    used_v = set()
    for mk in mentions:
        if mk in visual_by_key and mk not in used_v:
            visual_ordered.append(visual_by_key[mk])
            used_v.add(mk)
    for item in visual_all:
        if item["key"] not in used_v:
            visual_ordered.append(item)
            used_v.add(item["key"])

    # 提示词明确点名的视觉槽位（用于 t2v / a2v 的 auto 模式，未点名时不自动抓取媒体架图片）
    mentioned_visual = []
    used_mv = set()
    for mk in mentions:
        if mk in visual_by_key and mk not in used_mv:
            mentioned_visual.append(visual_by_key[mk])
            used_mv.add(mk)

    # 收集候选音频槽位（提示词点名优先，其次独立音频，再其次带音轨视频）
    audio_by_key = {}
    audio_all = []
    for item in parsed["audios"]:
        audio_by_key[item["key"]] = item
        audio_all.append(item)
    for item in parsed["videos"]:
        if item.get("audio", True):
            audio_by_key[item["key"]] = item
            audio_all.append(item)

    audio_ordered = []
    used_a = set()
    for mk in mentions:
        if mk in audio_by_key and mk not in used_a:
            audio_ordered.append(audio_by_key[mk])
            used_a.add(mk)
    for item in audio_all:
        if item["key"] not in used_a:
            audio_ordered.append(item)
            used_a.add(item["key"])

    # 1. 决定首帧槽位
    ff_sel = str(first_frame_slot or "auto").strip()
    if ff_sel == "none":
        ff_slot = None
    elif ff_sel == "auto":
        if mode in ("bridge", "i2v"):
            ff_slot = visual_ordered[0] if visual_ordered else None
        else:
            ff_slot = None
    else:
        ff_slot = _find_slot(parsed, ff_sel)

    # 2. 决定参考图槽位
    ref_sel = str(ref_image_slot or "auto").strip()
    if ref_sel == "none":
        ref_slot = None
    elif ref_sel == "auto":
        if mode == "bridge":
            ref_slot = visual_ordered[1] if len(visual_ordered) >= 2 else None
        elif mode == "i2v":
            ref_slot = visual_ordered[1] if len(visual_ordered) >= 2 else None
        else:
            # t2v / a2v 模式下只绑定提示词明确 @图片N/@视频N 点名的素材，绝不把媒体架上
            # 未被引用的第一张图片擅自当参考图（否则会误触发 R2V 并拖慢文本编码）。
            ref_slot = mentioned_visual[0] if mentioned_visual else None
    else:
        ref_slot = _find_slot(parsed, ref_sel)

    # 3. 决定引导音频槽位（仅 bridge / a2v 模式下自动绑定，避免 t2v / i2v 被意外劫持或单帧报错）
    aud_sel = str(guide_audio_slot or "auto").strip()
    if aud_sel == "none":
        aud_slot = None
    elif aud_sel == "auto":
        if mode in ("bridge", "a2v"):
            aud_slot = audio_ordered[0] if audio_ordered else None
        else:
            aud_slot = None
    else:
        aud_slot = _find_slot(parsed, aud_sel)

    # 4. 实际解码加载（同槽位复用避免重复读盘）
    notes = []
    cache_vis = {}

    def _get_vis(slot, role_label):
        if not slot:
            return None
        k = slot["key"]
        if k in cache_vis:
            return cache_vis[k]
        try:
            t = _load_visual_tensor(slot)
            cache_vis[k] = t
            notes.append("{}: {} ({})".format(role_label, slot["tag"], os.path.basename(slot["file"])))
            return t
        except Exception as e:
            notes.append("{} 加载失败({}): {}".format(role_label, slot["tag"], e))
            return None

    first_frame_tensor = _get_vis(ff_slot, "首帧")
    ref_image_tensor = _get_vis(ref_slot, "参考图")

    guide_audio_obj = None
    if aud_slot:
        try:
            guide_audio_obj = _load_audio_dict(aud_slot, max_seconds=max_audio_seconds)
            notes.append("引导音: {} ({})".format(aud_slot["tag"], os.path.basename(aud_slot["file"])))
        except Exception as e:
            notes.append("引导音 加载失败({}): {}".format(aud_slot["tag"], e))

    if raw_prompt.strip():
        tag_mode_txt = "（已剥离@标签）" if strip_tags else ("（已转译英文R2V标签）" if mode != "bridge" else "（保留原标签）")
        notes.append("提示词: {} 字{}".format(len(final_prompt), tag_mode_txt))

    summary = " | ".join(notes) if notes else "未绑定媒体架素材"
    return {
        "first_frame": first_frame_tensor,
        "ref_image": ref_image_tensor,
        "guide_audio": guide_audio_obj,
        "prompt": final_prompt,
        "summary": summary,
    }
