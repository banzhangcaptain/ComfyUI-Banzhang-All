"""👨‍🏫 班长 终极流式超分（RelayVSR × ReCaVSR 一体化超级节点）。

将原有的 RelayVSR 3 节点（模型加载 / 图像超分 / 视频流式超分）与 ReCaVSR
（Wan2.2 TI2V-5B 单步流式超分 + FlashDecoder）整合为单一新手友好节点：
- 免连模型线：内置双引擎权重管理、热缓存与一键释放显存
- 双入口自动路由：接「视频」流式直出并保留音轨帧率；接「图像」自动单图或零拷贝惰性帧流
- 配套方案 A 单栏极简「胶囊流」前端面板（js/banzhang_ultravsr.js）
"""

import json
import os
import time

import torch
import comfy.model_management as mm
import folder_paths

try:
    from comfy_api.latest import VideoFromFile, io, ui
except Exception as _api_err:  # noqa: BLE001
    VideoFromFile, io, ui = None, None, None
    _api_err_msg = str(_api_err)
else:
    _api_err_msg = None

from . import banzhang_relayvsr as _relay
from ..core import ultravsr_recavsr as _reca
from .._relayvsr.streaming import iter_upscaled_chunks, open_image_source, stream_upscale

_类别 = "👨‍🏫班长/RelayVSR"

# 默认配置（与前端方案 A 胶囊流面板一一对应）
DEFAULT_CONFIG = {
    "engine": "relayvsr",              # "relayvsr" | "recavsr"
    "preset": "balanced",              # "vram8g" | "balanced" | "ultra4k" | "custom"
    "scale": 2,                        # RelayVSR: 2/4; ReCaVSR: 1.5/2/4
    "relay_weight": "",                # 空字符串表示自动选第一个可用原版权重
    "relay_precision": "bf16（推荐）",  # "bf16（推荐）" | "fp16"
    "relay_accel": True,               # int8 注意力 + KV int8
    "relay_chunk": 24,                 # 时间块帧数 2..64
    "relay_tile": "2×2",               # "不分块（最快，吃显存）" | "2×2" | "3×3（推荐，8G 卡）" | "4×4"
    "reca_weight": "",                 # 空字符串表示自动选第一个可用权重
    "reca_decoder": "flashdecoder",    # "flashdecoder" | "vae"
    "reca_vae": "",                    # 内置手动选择的 Wan VAE 文件名（models/vae/）
    "reca_color_fix": "wavelet",       # "none" | "adain" | "wavelet"
    "reca_sharpness": 0.8,             # 0.50~1.00：细节锐度（<1.0 与原图柔合去黑边）
    "reca_kernels": "fast",            # "fast" | "exact"
    "reca_tile": "自动",               # "自动" | "不分块（最快，吃显存）" | "2×2" | "3×3（推荐，8G 卡）" | "4×4"
    "reca_kv_offload": False,
    "reca_seed": 42,
    "encoder": "auto",                 # ReCaVSR 默认 auto(NVENC 优先)；RelayVSR 自动映射为 h264
    "fps": 24.0,
    "adv_open": False,
}


def _parse_config(raw):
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
    return cfg


def _下游连线情况(prompt, node_id):
    """返回 (has_video_down, has_image_down, image_down_all_stream)。"""
    if not prompt or node_id is None:
        return False, False, False
    me = str(node_id)
    has_vid = False
    has_img = False
    img_all_stream = True
    try:
        for nid, node in prompt.items():
            if str(nid) == me or not isinstance(node, dict):
                continue
            ctype = node.get("class_type", "")
            for v in (node.get("inputs") or {}).values():
                if isinstance(v, list) and len(v) == 2 and str(v[0]) == me:
                    slot = v[1]
                    if slot == 0:
                        has_vid = True
                    elif slot == 1:
                        has_img = True
                        if ctype not in _relay._流式下游类型:
                            img_all_stream = False
    except Exception:
        return False, False, False
    return has_vid, has_img, (has_img and img_all_stream)


def _取GPU信息():
    info = {
        "name": "CPU 模式",
        "used_gb": 0.0,
        "total_gb": 0.0,
        "pct": 0,
        "cuda": False,
    }
    try:
        if torch.cuda.is_available():
            dev = mm.get_torch_device()
            idx = dev.index if dev.index is not None else 0
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            used_b = max(0, total_b - free_b)
            total_gb = total_b / (1024 ** 3)
            used_gb = used_b / (1024 ** 3)
            info["name"] = props.name
            info["used_gb"] = round(used_gb, 1)
            info["total_gb"] = round(total_gb, 1)
            info["pct"] = int(round((used_gb / total_gb) * 100)) if total_gb > 0 else 0
            info["cuda"] = True
    except Exception:
        pass
    return info


def _取状态摘要():
    relay_items = []
    try:
        relay_map = _relay._权重列表()
        for key, winfo in relay_map.items():
            try:
                sz = (winfo.wan_path.stat().st_size + winfo.flash_path.stat().st_size) / (1024 ** 3)
            except OSError:
                sz = 0.0
            relay_items.append({
                "id": key,
                "label": f"{key} · {sz:.1f}G",
                "scale": int(winfo.scale),
                "size_gb": round(sz, 1),
                "quantized": ("W4A8" in key.upper()) or ("INT8" in key.upper()),
            })
    except Exception:
        pass
    try:
        reca_items = _reca.list_recavsr_weights()
    except Exception:
        reca_items = []
    try:
        vae_items = _reca.list_vae_files()
    except Exception:
        vae_items = []
    return {
        "gpu": _取GPU信息(),
        "relay_weights": relay_items,
        "reca_weights": reca_items,
        "vae_list": vae_items,
        "relay_loaded": len(_relay._模型缓存) > 0,
        "reca_loaded": _reca.is_loaded(),
    }


def _注册路由():
    """注册方案 A 面板所需的两个单 method HTTP 路由（严格遵守一路径一 method 铁律）。"""
    try:
        from aiohttp import web
        from server import PromptServer
        if getattr(PromptServer, "instance", None) is None:
            return
        routes = PromptServer.instance.routes

        @routes.get("/banzhang/ultravsr/status")
        async def _ultravsr_status(request):
            return web.json_response({"ok": True, **_取状态摘要()})

        @routes.post("/banzhang/ultravsr/unload")
        async def _ultravsr_unload(request):
            try:
                _relay.unload_all()
            except Exception as e:
                print(f"⚠️ [班长终极超分] 释放 RelayVSR 缓存异常：{e}")
            try:
                _reca.unload()
            except Exception as e:
                print(f"⚠️ [班长终极超分] 释放 ReCaVSR 缓存异常：{e}")
            return web.json_response({"ok": True, **_取状态摘要()})
    except Exception:
        # 脱离 ComfyUI server 环境（如单元测试）时静默跳过路由注册
        pass


_注册路由()


class BanZhangUltraVSR:
    """👨‍🏫 班长 终极流式超分（RelayVSR × ReCaVSR 一体化节点）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "视频": ("VIDEO", {
                    "tooltip": "接「加载视频」或任意 VIDEO 输出。带音轨、自动继承原帧率，优先于「图像」。",
                }),
                "图像": ("IMAGE", {
                    "tooltip": "接单张图或连续帧序列（兼容 H3 帧流）。无音轨，帧率按专业参数中的设置。",
                }),
                "超分配置": ("STRING", {
                    "default": json.dumps(DEFAULT_CONFIG, ensure_ascii=False),
                    "multiline": False,
                }),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VIDEO", "IMAGE")
    RETURN_NAMES = ("📹 视频对象", "🖼️ 超分图像")
    FUNCTION = "执行超分"
    OUTPUT_NODE = True
    CATEGORY = _类别

    def 执行超分(self, 视频=None, 图像=None, 超分配置="", prompt=None, unique_id=None):
        has_vid_down, has_img_down, img_all_stream = _下游连线情况(prompt, unique_id)

        # 未接帧源时安全跳过，不炸整轮队列（沿用 RelayVSR 宽容跳过契约）
        if 视频 is None and 图像 is None:
            if has_vid_down or has_img_down:
                print("⚠️ [班长终极超分] 帧源为空（视频/图像均未接入）但有下游 → 跳过本轮，请检查帧源连线。")
            else:
                print("⏭️ [班长终极超分] 未接帧源且无下游 → 跳过。")
            return {"ui": {}, "result": (None, None)}

        cfg = _parse_config(超分配置)
        engine_type = str(cfg.get("engine", "relayvsr")).lower()

        if engine_type == "recavsr":
            return self._执行_recavsr(cfg, 视频, 图像, has_vid_down, has_img_down)
        return self._执行_relayvsr(cfg, 视频, 图像, has_vid_down, has_img_down, img_all_stream)

    def _执行_relayvsr(self, cfg, 视频, 图像, has_vid_down, has_img_down, img_all_stream):
        # 切换引擎前释放另一引擎缓存，避免双引擎同时占显存
        if _reca.is_loaded():
            _reca.unload()

        weights = list(_relay._权重列表().keys())
        if not weights:
            raise ValueError(
                "未找到 RelayVSR 权重。请将配对的 wan / flash .safetensors 放入 ComfyUI/models/relayvsr/ 子目录。"
            )
        w_name = cfg.get("relay_weight") or weights[0]
        if w_name not in weights:
            w_name = weights[0]

        precision = cfg.get("relay_precision") or "bf16（推荐）"
        accel = bool(cfg.get("relay_accel", True))
        scale = 4 if int(round(float(cfg.get("scale", 2)))) >= 4 else 2
        chunk_len = max(2, min(64, int(cfg.get("relay_chunk", 24))))
        tile_name = cfg.get("relay_tile") or "2×2"
        if tile_name not in _relay._空间分块:
            tile_name = "3×3（推荐，8G 卡）"
        grid = _relay._空间分块[tile_name]
        encoder = cfg.get("encoder") or "h264"
        if encoder not in _relay.CODECS:
            encoder = "h264"
        fps = float(cfg.get("fps", 24.0))

        # 复用 RelayVSRLoader 的缓存与句柄机制
        loader = _relay.BanZhangRelayVSRLoader()
        (model_handle,) = loader.加载(w_name, precision, accel)

        # 若选的是 2 倍权重但用户选了 4 倍，自动降为 2 倍并友好提示（新手不炸）
        if model_handle.scale == 2 and scale != 2:
            print("⚠️ [班长终极超分] 当前权重为 2 倍原生权重，自动按 2× 执行（要 4× 请切换 RelayVSR_X4 权重）。")
            scale = 2

        # 场景 1：仅接入图像且下游只连了「超分图像」（或单帧图像）→ 走图像超分 / 零拷贝帧流
        if 视频 is None and 图像 is not None:
            total_frames, src_h, src_w = _relay._探知帧源尺寸(图像)
            is_single_image = (total_frames <= 1)
            if is_single_image or (has_img_down and not has_vid_down):
                if total_frames > 1 and src_h > 0 and src_w > 0 and img_all_stream:
                    print(
                        f"🚀 [班长终极超分/RelayVSR] 启用零拷贝惰性帧流"
                        f"（{total_frames} 帧 {src_w * scale}×{src_h * scale}）"
                    )
                    stream_obj = _relay.RelayVSRFrameStream(
                        model_handle, 图像, scale, chunk_len, grid, total_frames, src_h, src_w
                    )
                    return {"ui": {}, "result": (None, stream_obj)}

                engine = model_handle.取引擎()
                reader = open_image_source(图像, fps)
                chunks = iter_upscaled_chunks(
                    engine, reader, scale, chunk_len, _relay._固定种子,
                    _relay._固定时间重叠, grid, grid, _relay._固定空间重叠,
                    mm.throw_exception_if_processing_interrupted,
                    show_progress=True,
                )
                out_tensor = None
                written = 0
                try:
                    for ready, _ in chunks:
                        for idx in range(len(ready)):
                            pixel = ready[idx]
                            ready[idx] = None
                            if out_tensor is None:
                                h, w = pixel.shape[0], pixel.shape[1]
                                out_tensor = torch.empty((max(total_frames, 1), h, w, 3), dtype=torch.float32)
                            if written >= out_tensor.shape[0]:
                                extra = torch.empty(
                                    (out_tensor.shape[0] * 2, out_tensor.shape[1], out_tensor.shape[2], 3),
                                    dtype=torch.float32,
                                )
                                extra[:written].copy_(out_tensor[:written])
                                out_tensor = extra
                            out_tensor[written].copy_(torch.from_numpy(pixel)).div_(255.0)
                            written += 1
                finally:
                    chunks.close()
                if out_tensor is None:
                    out_tensor = torch.empty((0, max(1, src_h * scale), max(1, src_w * scale), 3), dtype=torch.float32)
                else:
                    out_tensor = out_tensor[:written]
                return {"ui": {}, "result": (None, out_tensor)}

        # 场景 2：流式视频直出（支持 VIDEO 输入或 IMAGE 序列直出 MP4）
        _relay._需要视频对象API()
        reader = _relay._打开帧源(视频, 图像, fps, encoder)
        prefix = "UltraVSR/relay_" + time.strftime("%Y%m%d_%H%M%S")
        out_path, file_name, subfolder = stream_upscale(
            model_handle.取引擎(), reader, _relay._固定输出宽度, scale, chunk_len, _relay._固定种子,
            _relay._固定时间重叠, grid, grid, _relay._固定空间重叠, encoder, _relay._固定CRF,
            _relay._编码预设, prefix, mm.throw_exception_if_processing_interrupted,
        )
        vid_obj = VideoFromFile(out_path)
        img_out = None
        if has_img_down:
            # 极少数同时接了视频口与图像口的情况，按需从输出文件读帧，避免流式主路径占双份内存
            try:
                img_out = vid_obj.get_components().images
            except Exception:
                img_out = None
        return {"ui": {}, "result": (vid_obj, img_out)}

    def _执行_recavsr(self, cfg, 视频, 图像, has_vid_down, has_img_down):
        # 切换引擎前释放 RelayVSR 缓存，防双份大模型 OOM
        if len(_relay._模型缓存) > 0:
            _relay.unload_all()

        weight_id = str(cfg.get("reca_weight") or "")
        scale = float(cfg.get("scale", 4.0))
        decoder = str(cfg.get("reca_decoder") or "flashdecoder")
        vae_name = str(cfg.get("reca_vae") or "")
        color_fix = str(cfg.get("reca_color_fix") or "wavelet")
        sharpness = max(0.0, min(1.0, float(cfg.get("reca_sharpness", 0.8))))
        kernels = str(cfg.get("reca_kernels") or "fast")
        tile = str(cfg.get("reca_tile") or "自动")
        kv_offload = bool(cfg.get("reca_kv_offload", False))
        seed = int(cfg.get("reca_seed", 42))
        encoder = str(cfg.get("encoder") or "auto")
        fps = float(cfg.get("fps", 24.0))

        # 仅当接入单图且未连视频口时，只输出图像不写多余 mp4；否则默认写流式视频+预览
        only_img_mode = (视频 is None and 图像 is not None and has_img_down and not has_vid_down)
        write_video = not only_img_mode
        collect_images = bool(has_img_down or only_img_mode)

        if write_video and VideoFromFile is None:
            raise RuntimeError(
                f"当前 ComfyUI 缺少 comfy_api.latest.VideoFromFile，无法输出视频对象（{_api_err_msg}）。"
            )

        out_path, file_name, subfolder, img_tensor = _reca.run_recavsr_upscale(
            weight_id=weight_id,
            video=视频,
            images=图像,
            scale=scale,
            color_fix=color_fix,
            sharpness=sharpness,
            seed=seed,
            decoder=decoder,
            kernels=kernels,
            kv_offload=kv_offload,
            encoder=encoder,
            fps=fps,
            vae=None,
            vae_name=vae_name,
            tile=tile,
            collect_images=collect_images,
            write_video=write_video,
        )

        if write_video and out_path:
            return {
                "ui": {},
                "result": (VideoFromFile(out_path), img_tensor),
            }
        return {"ui": {}, "result": (None, img_tensor)}


NODE_CLASS_MAPPINGS = {
    "BanZhangUltraVSR": BanZhangUltraVSR,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhangUltraVSR": "👨‍🏫 班长 终极流式超分",
}
