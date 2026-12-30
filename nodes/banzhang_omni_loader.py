# -*- coding: utf-8 -*-
"""
📦 万能模型中枢（Omni Model Hub）
================================================================================
将 ComfyUI 原生「UNet加载器」「加载CLIP」「视频VAE」「音频VAE」「Checkpoint加载器（简易）」
五合一：
  - 不限制模型是否齐全，任意单模型可独立运行，未启用或未选文件的槽位零显存跳过；
  - 固定 4 个核心输出口（模型 / CLIP / 视频VAE / 音频VAE），增删扩展槽不破坏既有连线；
  - 支持动态追加最多 12 个扩展输出口（UNet / CLIP / VAE 各占 1 口，Checkpoint 整包独占 3 口：模型 / CLIP / VAE，不与独立槽争抢核心口；同时兼容旧工作流中的核心口补齐模式）；
  - CLIP 架构支持自动识别（覆盖当前 ComfyUI 全部 CLIPType）与手动覆写；
  - 底层 100% 委托 ComfyUI 原生加载器与显存管理，兼容 W6A8 / INT8 / FP8 / BF16 / TAESD。
================================================================================
"""

import json
import os

import comfy.sd
import folder_paths
import nodes as comfy_nodes

from ..core.banzhang_fast_terminate import (
    _check_interrupt,
    _safe_force_clear_vram,
    attach_fast_interrupt,
)
from ..core.banzhang_omni_engine import (
    apply_vram_offload,
    find_linked_output_ports,
    has_gguf_support,
    is_gguf_file,
    list_gguf_files,
    load_gguf_clip,
    load_gguf_unet,
    load_merged_model,
)

try:
    from aiohttp import web
    from server import PromptServer
except Exception:
    web = None
    PromptServer = None


MAX_EXTRA_SLOTS = 12
TOTAL_OUTPUTS = 4 + MAX_EXTRA_SLOTS

WEIGHT_DTYPES = ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")
CLIP_DEVICES = ("default", "cpu")

DEFAULT_SLOTS_CONFIG = json.dumps(
    [
        {"id": "core_unet", "port": 0, "kind": "unet", "on": True, "file": "", "dtype": "default"},
        {"id": "core_clip", "port": 1, "kind": "clip", "on": True, "file": "", "clip_type": "auto", "device": "default"},
        {"id": "core_vae1", "port": 2, "kind": "vae", "on": True, "file": "", "label": "视频VAE"},
        {"id": "core_vae2", "port": 3, "kind": "vae", "on": True, "file": "", "label": "音频VAE"},
    ],
    ensure_ascii=False,
)


class _AnyType(str):
    """ComfyUI 标准通配端口类型：允许动态扩展槽位接入任意下游端口类型。"""

    def __ne__(self, _other):
        return False


ANY_TYPE = _AnyType("*")


def get_available_clip_types():
    """读取当前 ComfyUI 运行时支持的全部 CLIPType（小写名称列表）。"""
    try:
        types = [e.name.lower() for e in comfy.sd.CLIPType]
        if types:
            return types
    except Exception:
        pass
    return [
        "stable_diffusion", "stable_cascade", "sd3", "stable_audio",
        "flux", "mochi", "ltxv", "hunyuan_video", "pixart", "cosmos",
        "lumina2", "wan", "hidream", "chroma", "ace", "omnigen2",
        "qwen_image", "hunyuan_image", "flux2", "minimax",
    ]


def infer_clip_type(filename, available_types=None):
    """根据 CLIP 文件名智能推断 ComfyUI CLIPType。"""
    avail = set(available_types or get_available_clip_types())
    low = os.path.basename(str(filename or "")).lower()
    full_low = str(filename or "").replace("\\", "/").lower()

    def _pick(name):
        return name if name in avail else None

    # 优先匹配强特征架构
    if "minimax" in full_low or ("qwen3" in low and "h3" in low) or ("h3" in full_low and "qwen" in low):
        hit = _pick("minimax")
        if hit:
            return hit
    if "umt5" in low or "/wan" in full_low or "wan2" in low or "wan_" in low:
        hit = _pick("wan")
        if hit:
            return hit
    if "flux3" in full_low:
        hit = _pick("flux3")
        if hit:
            return hit
    if "flux2" in full_low:
        hit = _pick("flux2")
        if hit:
            return hit
    if "fibo2" in full_low:
        hit = _pick("fibo2")
        if hit:
            return hit
    if "joyimage" in full_low:
        hit = _pick("joyimage")
        if hit:
            return hit
    if "omnigen2" in full_low:
        hit = _pick("omnigen2")
        if hit:
            return hit
    if "qwen" in low and ("image" in full_low or "2.5" in low or "25" in low or "vl" in low):
        hit = _pick("qwen_image")
        if hit:
            return hit
    if "ltx" in full_low:
        hit = _pick("ltxv")
        if hit:
            return hit
    if "hunyuan" in full_low:
        if "15" in full_low or "1.5" in full_low:
            hit = _pick("hunyuan_video_15")
            if hit:
                return hit
        if "image" in full_low:
            hit = _pick("hunyuan_image")
            if hit:
                return hit
        if "video" in full_low:
            hit = _pick("hunyuan_video")
            if hit:
                return hit
        hit = _pick("hunyuan_dit")
        if hit:
            return hit
    if "lumina" in full_low:
        hit = _pick("lumina2")
        if hit:
            return hit
    if "pixeldit" in full_low:
        hit = _pick("pixeldit")
        if hit:
            return hit
    if "gemma" in low:
        hit = _pick("lumina2")
        if hit:
            return hit
    if "chroma" in full_low:
        hit = _pick("chroma")
        if hit:
            return hit
    if "hidream" in full_low or "llama" in low:
        hit = _pick("hidream")
        if hit:
            return hit
    if "cosmos" in full_low:
        hit = _pick("cosmos")
        if hit:
            return hit
    if "cogvideo" in full_low:
        hit = _pick("cogvideox")
        if hit:
            return hit
    if "mochi" in full_low:
        hit = _pick("mochi")
        if hit:
            return hit
    if "pixart" in full_low:
        hit = _pick("pixart")
        if hit:
            return hit
    if "flux" in full_low:
        hit = _pick("flux")
        if hit:
            return hit
    if "sd3" in full_low or "t5xxl" in low or "t5_xxl" in low:
        hit = _pick("sd3")
        if hit:
            return hit
    if "stable_audio" in full_low or "t5_base" in low or "t5-base" in low:
        hit = _pick("stable_audio")
        if hit:
            return hit
    if "cascade" in full_low:
        hit = _pick("stable_cascade")
        if hit:
            return hit
    if "ace" in full_low and ("step" in full_low or "audio" in full_low):
        hit = _pick("ace")
        if hit:
            return hit

    return "stable_diffusion" if "stable_diffusion" in avail else next(iter(avail), "stable_diffusion")


def _safe_file_list(folder_name):
    try:
        items = folder_paths.get_filename_list(folder_name)
        return list(items) if isinstance(items, (list, tuple)) else []
    except Exception:
        return []


def _safe_vae_list():
    try:
        return list(comfy_nodes.VAELoader.vae_list(comfy_nodes.VAELoader))
    except Exception:
        return _safe_file_list("vae")


def _merge_unique_sorted(*lists):
    seen = set()
    out = []
    for lst in lists:
        for item in lst or ():
            if item not in seen:
                seen.add(item)
                out.append(item)
    return sorted(out)


def build_catalog():
    """汇总前端选模弹窗所需的全部模型清单与选项枚举（含 GGUF 与融合模型清单）。"""
    unets = _merge_unique_sorted(_safe_file_list("diffusion_models"), list_gguf_files("unet"))
    clips = _merge_unique_sorted(_safe_file_list("text_encoders"), list_gguf_files("clip"))
    vaes = _safe_vae_list()
    ckpts = _safe_file_list("checkpoints")
    merge_list = list(unets) + [f"[CKPT] {c}" for c in ckpts]
    return {
        "unet": unets,
        "clip": clips,
        "vae": vaes,
        "checkpoint": ckpts,
        "merge": merge_list,
        "clip_types": get_available_clip_types(),
        "weight_dtypes": list(WEIGHT_DTYPES),
        "clip_devices": list(CLIP_DEVICES),
        "gguf_available": has_gguf_support(),
    }


def _parse_config(raw):
    """解析 slots_config，同时兼容旧版数组格式与新版 {slots, only_linked} 对象格式。"""
    if isinstance(raw, list):
        return [s for s in raw if isinstance(s, dict)], True
    if isinstance(raw, dict):
        arr = raw.get("slots")
        slots = [s for s in arr if isinstance(s, dict)] if isinstance(arr, list) else json.loads(DEFAULT_SLOTS_CONFIG)
        return slots, bool(raw.get("only_linked", True))
    if not raw or not isinstance(raw, str):
        return json.loads(DEFAULT_SLOTS_CONFIG), True
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [s for s in data if isinstance(s, dict)], True
        if isinstance(data, dict):
            arr = data.get("slots")
            slots = [s for s in arr if isinstance(s, dict)] if isinstance(arr, list) else json.loads(DEFAULT_SLOTS_CONFIG)
            return slots, bool(data.get("only_linked", True))
    except Exception:
        pass
    return json.loads(DEFAULT_SLOTS_CONFIG), True


def _parse_slots(raw):
    slots, _ = _parse_config(raw)
    return slots


def _is_empty_file(name):
    s = str(name or "").strip()
    return (not s) or s.lower() in ("none", "未选择", "关闭")


def _safe_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _load_unet(file_name, dtype="default", offload_gb=0.0):
    if is_gguf_file(file_name):
        model = load_gguf_unet(file_name)
    else:
        dtype_val = dtype if dtype in WEIGHT_DTYPES else "default"
        loader = comfy_nodes.UNETLoader()
        model = loader.load_unet(file_name, dtype_val)[0]
    return apply_vram_offload(model, offload_gb)


def _load_clip(file_name, clip_type="auto", device="default"):
    avail = get_available_clip_types()
    resolved_type = infer_clip_type(file_name, avail) if (not clip_type or clip_type == "auto") else str(clip_type).lower()
    if resolved_type not in avail:
        resolved_type = infer_clip_type(file_name, avail)
    dev = device if device in CLIP_DEVICES else "default"
    if is_gguf_file(file_name):
        return load_gguf_clip(file_name, clip_type=resolved_type, device=dev), resolved_type
    loader = comfy_nodes.CLIPLoader()
    return loader.load_clip(file_name, type=resolved_type, device=dev)[0], resolved_type


def _load_vae(file_name):
    # 若选中的是 LiveVAE 权重（H3/Wan2.2），自动走流式引擎并配对同目录 encoder/decoder
    try:
        full_path = folder_paths.get_full_path("vae", file_name)
        if full_path:
            from ..core.banzhang_livevae_engine import load_livevae_from_path
            lv = load_livevae_from_path(full_path, auto_pair=True, backend="auto")
            if lv is not None:
                return lv
    except Exception as exc:
        print(f"⚠️ [万能模型中枢] LiveVAE 探测/加载失败，回退官方 VAELoader: {exc}")
    loader = comfy_nodes.VAELoader()
    return loader.load_vae(file_name)[0]


def _load_checkpoint(file_name, offload_gb=0.0):
    loader = comfy_nodes.CheckpointLoaderSimple()
    ckpt_model, ckpt_clip, ckpt_vae = loader.load_checkpoint(file_name)
    ckpt_model = apply_vram_offload(ckpt_model, offload_gb)
    return ckpt_model, ckpt_clip, ckpt_vae


def _load_merge(file_a, file_b, ratio=0.5, mode="stream", dtype="default", offload_gb=0.0):
    dtype_val = dtype if dtype in WEIGHT_DTYPES else "default"
    return load_merged_model(
        file_a=file_a,
        file_b=file_b,
        ratio=ratio,
        mode="stream",
        dtype=dtype_val,
        offload_gb=offload_gb,
    )


def _call_loader_compat(fn, *args, **kwargs):
    """兼容外部单元测试注入的旧版简化 loader 签名。"""
    try:
        return fn(*args, **kwargs)
    except TypeError:
        return fn(*args)


def _check_omni_interrupt():
    """槽位加载前检测中断信号，触发时立即轻量回收显存并截断后续模型加载。"""
    try:
        _check_interrupt()
    except Exception:
        _safe_force_clear_vram()
        raise


def _attach_omni_fast_interrupt(model):
    """为中枢输出的 MODEL 幂等挂载块级快速截断停止（与显存守卫/多LoRA管理器共享去重标记）。"""
    return attach_fast_interrupt(model, clone=True, check_entry=True)


def execute_omni_slots(slots, loaders=None, linked_ports=None, only_linked=True):
    """按槽位配置路由并加载模型，返回长度为 TOTAL_OUTPUTS 的输出元组。

    规则：
    - 索引 0..3 为固定核心输出口：模型(MODEL)、CLIP(CLIP)、视频/主VAE(VAE)、音频/副VAE(VAE)。
    - 索引 4..15 为动态扩展输出口（支持 UNet / CLIP / VAE / Checkpoint 专用3口 / 模型融合）。
    - 关闭开关或未选文件的槽位零显存跳过，输出 None。
    - 开启 only_linked 且存在连线拓扑信息时，未连接下游的输出口自动零显存跳过。
    - 带专用 ports([p_model, p_clip, p_vae]) 的 Checkpoint 槽直接输出到这 3 个独立端口，不与核心槽争抢。
    - 兼容旧工作流：无 ports 的旧 Checkpoint 槽（port=-1）仍按「独立槽优先、补齐 0/1/2 空缺」写入。
    """
    fn_unet = (loaders or {}).get("unet", _load_unet)
    fn_clip = (loaders or {}).get("clip", _load_clip)
    fn_vae = (loaders or {}).get("vae", _load_vae)
    fn_ckpt = (loaders or {}).get("checkpoint", _load_checkpoint)
    fn_merge = (loaders or {}).get("merge", _load_merge)

    check_links = bool(only_linked) and (linked_ports is not None)
    outputs = [None] * TOTAL_OUTPUTS
    occupied = set()
    active_ckpts = []
    next_extra = 4
    skipped_unlinked = 0
    fast_interrupt_kinds = []

    _check_omni_interrupt()

    # 第一遍：加载所有启用的独立模型槽（UNet / CLIP / VAE / 模型融合），记录实际占用的核心端口
    for slot in slots:
        if not slot.get("on", True):
            continue
        kind = str(slot.get("kind", "")).strip().lower()
        file_name = str(slot.get("file", "")).strip()
        file_b = str(slot.get("file_b", "")).strip()

        if kind == "merge":
            if _is_empty_file(file_name) and _is_empty_file(file_b):
                continue
        else:
            if _is_empty_file(file_name):
                continue

        if kind == "checkpoint":
            active_ckpts.append(slot)
            continue

        raw_port = slot.get("port", None)
        if isinstance(raw_port, int) and 0 <= raw_port < TOTAL_OUTPUTS:
            port = raw_port
        else:
            # 兼容未显式指定 port 的旧/手写配置
            if kind == "unet" and 0 not in occupied:
                port = 0
            elif kind == "clip" and 1 not in occupied:
                port = 1
            elif kind == "vae" and 2 not in occupied:
                port = 2
            elif kind == "vae" and 3 not in occupied:
                port = 3
            else:
                port = next_extra
                while port in occupied and port < TOTAL_OUTPUTS:
                    port += 1

        if port < 0 or port >= TOTAL_OUTPUTS:
            continue

        if check_links and port not in linked_ports:
            occupied.add(port)
            skipped_unlinked += 1
            if port >= next_extra:
                next_extra = port + 1
            continue

        _check_omni_interrupt()
        offload_gb = _safe_float(slot.get("vram_offload_gb", 0.0), 0.0)

        if kind == "unet":
            model_obj = _call_loader_compat(
                fn_unet, file_name, slot.get("dtype", "default"), offload_gb=offload_gb
            )
            model_obj, fi_kind = _attach_omni_fast_interrupt(model_obj)
            if fi_kind in ("unet", "h3"):
                fast_interrupt_kinds.append(fi_kind)
            outputs[port] = model_obj
            occupied.add(port)
        elif kind == "clip":
            clip_res = fn_clip(file_name, slot.get("clip_type", "auto"), slot.get("device", "default"))
            outputs[port] = clip_res[0] if isinstance(clip_res, tuple) else clip_res
            occupied.add(port)
        elif kind == "vae":
            outputs[port] = fn_vae(file_name)
            occupied.add(port)
        elif kind == "merge":
            ratio = _safe_float(slot.get("merge_ratio", 0.5), 0.5)
            mode = str(slot.get("merge_mode", "stream") or "stream").strip().lower()
            model_obj = _call_loader_compat(
                fn_merge,
                "" if _is_empty_file(file_name) else file_name,
                "" if _is_empty_file(file_b) else file_b,
                ratio=ratio,
                mode=mode,
                dtype=slot.get("dtype", "default"),
                offload_gb=offload_gb,
            )
            model_obj, fi_kind = _attach_omni_fast_interrupt(model_obj)
            if fi_kind in ("unet", "h3"):
                fast_interrupt_kinds.append(fi_kind)
            outputs[port] = model_obj
            occupied.add(port)

        if port >= next_extra:
            next_extra = port + 1

    # 第二遍：加载启用的 Checkpoint 整包
    # - 新版带专用 ports=[p_model, p_clip, p_vae]：独立输出到专用 3 口，不与核心槽冲突
    # - 兼容旧版无 ports（port=-1）：按「独立槽优先、Checkpoint 补齐空缺」写入 0/1/2
    for slot in active_ckpts:
        file_name = str(slot.get("file", "")).strip()
        if _is_empty_file(file_name):
            continue
        raw_ports = slot.get("ports")
        has_dedicated = (
            isinstance(raw_ports, (list, tuple))
            and len(raw_ports) == 3
            and all(isinstance(p, int) and 0 <= p < TOTAL_OUTPUTS for p in raw_ports)
        )
        if has_dedicated:
            target_ports = list(raw_ports)
        else:
            target_ports = [p for p in (0, 1, 2) if p not in occupied]

        if not target_ports:
            continue
        if check_links and not any(p in linked_ports for p in target_ports):
            occupied.update(target_ports)
            skipped_unlinked += 1
            continue

        _check_omni_interrupt()
        offload_gb = _safe_float(slot.get("vram_offload_gb", 0.0), 0.0)
        ckpt_model, ckpt_clip, ckpt_vae = _call_loader_compat(fn_ckpt, file_name, offload_gb=offload_gb)
        ckpt_model, fi_kind = _attach_omni_fast_interrupt(ckpt_model)
        if fi_kind in ("unet", "h3"):
            fast_interrupt_kinds.append(fi_kind)
        if has_dedicated:
            p_model, p_clip, p_vae = raw_ports
            outputs[p_model] = ckpt_model
            outputs[p_clip] = ckpt_clip
            outputs[p_vae] = ckpt_vae
            occupied.update((p_model, p_clip, p_vae))
        else:
            if 0 not in occupied:
                outputs[0] = ckpt_model
                occupied.add(0)
            if 1 not in occupied:
                outputs[1] = ckpt_clip
                occupied.add(1)
            if 2 not in occupied:
                outputs[2] = ckpt_vae
                occupied.add(2)

    if fast_interrupt_kinds:
        label_map = {"unet": "UNet 块级", "h3": "H3 块级"}
        desc = " / ".join(sorted({label_map.get(k, k) for k in fast_interrupt_kinds}))
        print(f"[万能模型中枢] ⚡ 已内置快速截断停止（{desc}，共 {len(fast_interrupt_kinds)} 个模型）")

    if skipped_unlinked > 0:
        print(f"[万能模型中枢] ⚡ 仅连线加载模式：已自动跳过 {skipped_unlinked} 个未连线槽位（零显存/零内存）")

    return tuple(outputs)


class BanzhangOmniModelLoader:
    """📦 万能模型中枢（UNet / CLIP / 视频VAE / 音频VAE / Checkpoint / 融合 六合一）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "slots_config": (
                    "STRING",
                    {
                        "default": DEFAULT_SLOTS_CONFIG,
                        "multiline": False,
                        "tooltip": "由前端万能模型中枢面板自动维护的 JSON 槽位配置",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE") + (ANY_TYPE,) * MAX_EXTRA_SLOTS
    RETURN_NAMES = ("模型", "CLIP", "视频 VAE", "音频 VAE") + tuple(
        f"扩展 {i}" for i in range(1, MAX_EXTRA_SLOTS + 1)
    )
    FUNCTION = "load_models"
    CATEGORY = "👨‍🏫班长/模型优化"
    DESCRIPTION = (
        "万能模型中枢：整合 UNet（自动兼容 GGUF）、CLIP（自动兼容 GGUF 与全架构识别）、视频 VAE、"
        "音频 VAE、Checkpoint 整包与大模型融合。"
        "内置全自动防爆显存护航、块级快速截断停止、自动跳过未连线槽位、自动流式低内存融合，零额外开关。"
    )

    def load_models(self, slots_config, prompt=None, unique_id=None):
        slots, _ = _parse_config(slots_config)
        linked_ports = find_linked_output_ports(prompt, unique_id)
        return execute_omni_slots(slots, linked_ports=linked_ports, only_linked=True)


# ── 单读 HTTP 目录接口（单路径单 method，符合路由冲突铁律） ──
if PromptServer is not None and web is not None:
    _routes = getattr(getattr(PromptServer, "instance", None), "routes", None)
    if _routes is not None and not getattr(_routes, "_bz_omni_loader_registered", False):
        @_routes.get("/banzhang/omni_loader/catalog")
        async def _bz_omni_loader_catalog(_request):
            try:
                return web.json_response(build_catalog())
            except Exception as err:
                return web.json_response({"error": str(err)}, status=500)

        try:
            _routes._bz_omni_loader_registered = True
        except Exception:
            pass


NODE_CLASS_MAPPINGS = {
    "BanzhangOmniModelLoader": BanzhangOmniModelLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanzhangOmniModelLoader": "📦 万能模型中枢 (UNet/CLIP/VAE/CKPT)",
}
