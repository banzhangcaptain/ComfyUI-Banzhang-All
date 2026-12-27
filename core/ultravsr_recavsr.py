"""ReCaVSR 引擎适配层（自包含，算法在 _recavsr/）。

提供：
1. models/recavsr 权重目录注册与主权重扫描（自动配对 prompt.safetensors / flashdecoder.safetensors）
2. 模块级模型缓存（支持全能净化与面板一键释放显存）
3. 统一的流式超分执行入口，兼容 VIDEO / IMAGE 双输入与可选图像帧输出
"""

import gc
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import comfy.model_management as mm
import comfy.sd
import comfy.utils
import folder_paths

try:
    from comfy_api.latest import InputImpl, VideoFromFile
except Exception:  # noqa: BLE001
    InputImpl, VideoFromFile = None, None

# ReCaVSR 运行时依赖（PyAV / _recavsr / comfy.quant_ops / ComfyAttention）采用懒加载：
# 启动期绝不硬导入，避免用户环境缺 av、缺 triton 或 ComfyUI 版本稍旧时导致整个 BanZhangUltraVSR 节点静默消失。
av = None
_recavsr_loader = None
DecoderStream = VideoStream = None
adain_color_fix = block_schedule = padded_size = prepare_block = None
scaled_size = upscale_frames = wavelet_color_fix = None
ENCODERS = ArrayFrames = FileFrames = Writer = pick_encoder = None
_RECAVSR_RUNTIME_READY = False


def _ensure_recavsr_runtime():
    """按需加载 ReCaVSR 算法包与 PyAV；缺失时给出明确中文提示而非启动期炸节点。"""
    global av, _recavsr_loader, _RECAVSR_RUNTIME_READY
    global DecoderStream, VideoStream, adain_color_fix, block_schedule
    global padded_size, prepare_block, scaled_size, upscale_frames, wavelet_color_fix
    global ENCODERS, ArrayFrames, FileFrames, Writer, pick_encoder
    if _RECAVSR_RUNTIME_READY:
        return
    try:
        import av as _av
    except Exception as e:
        raise RuntimeError(
            "ReCaVSR 需要 PyAV（av>=12）以读写流式视频。请在 ComfyUI 的 Python 环境中运行 "
            f"`python -m pip install av` 后重启（原始错误：{e}）。"
        ) from e
    try:
        from .._recavsr import loader as _loader
        from .._recavsr.session import (
            DecoderStream as _DecoderStream,
            VideoStream as _VideoStream,
            adain_color_fix as _adain_color_fix,
            block_schedule as _block_schedule,
            padded_size as _padded_size,
            prepare_block as _prepare_block,
            scaled_size as _scaled_size,
            upscale_frames as _upscale_frames,
            wavelet_color_fix as _wavelet_color_fix,
        )
        from .._recavsr.video_io import (
            ENCODERS as _ENCODERS,
            ArrayFrames as _ArrayFrames,
            FileFrames as _FileFrames,
            Writer as _Writer,
            pick_encoder as _pick_encoder,
        )
    except Exception as e:
        raise RuntimeError(
            "ReCaVSR 引擎加载失败：请确认插件包完整包含 `_recavsr/` 目录（请重新拉取完整插件包），"
            f"若只需普通超分可切换至 RelayVSR 引擎（原始错误：{e}）。"
        ) from e
    av = _av
    _recavsr_loader = _loader
    DecoderStream, VideoStream = _DecoderStream, _VideoStream
    adain_color_fix, block_schedule = _adain_color_fix, _block_schedule
    padded_size, prepare_block = _padded_size, _prepare_block
    scaled_size, upscale_frames, wavelet_color_fix = _scaled_size, _upscale_frames, _wavelet_color_fix
    ENCODERS, ArrayFrames, FileFrames, Writer, pick_encoder = (
        _ENCODERS, _ArrayFrames, _FileFrames, _Writer, _pick_encoder
    )
    _RECAVSR_RUNTIME_READY = True

FOLDER = "recavsr"
# 在 torch.inference_mode() 下 RTX 3090 实测为 1.68~1.78 MB/token，取 2.0 MB/token 留约 15% 安全余量
ACTIVATION_BYTES_PER_TOKEN = int(2.0 * 1024 * 1024)
KV_BYTES_PER_TOKEN = 66 * 2 * 3072 * 2
LQ_CHUNK_SAVING_PER_TOKEN = int(0.66 * 1024 * 1024)
LQ_CHUNK_FRAMES = 4

_AUX_FILES = frozenset({"prompt.safetensors", "flashdecoder.safetensors"})
_PKG_MODELS_DIR = str(Path(__file__).resolve().parents[3] / "models" / FOLDER)
folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER))


class _ReleasableCache(dict):
    """清空时同步释放模型引用并触发显存回收，兼容全能净化。"""

    def clear(self):
        super().clear()
        _RECAVSR_VAE_CACHE.clear()
        gc.collect()
        try:
            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception:
            pass


_RECAVSR_VAE_CACHE = {}
_RECAVSR_CACHE = _ReleasableCache()


def list_vae_files():
    """扫描 ComfyUI/models/vae/ 下的 VAE 文件，优先把名称含 wan 的排在前面。"""
    try:
        names = list(folder_paths.get_filename_list("vae") or [])
    except Exception:
        names = []
    wan_first = sorted(
        names,
        key=lambda n: (0 if "wan" in n.lower() else 1, n.lower()),
    )
    items = []
    for name in wan_first:
        is_wan = "wan" in name.lower()
        items.append({
            "id": name,
            "label": f"★ {name}" if is_wan else name,
            "is_wan": is_wan,
        })
    return items


def get_wan_vae(vae_name=""):
    """按文件名从 ComfyUI models/vae/ 加载并缓存 VAE，无需外接端口。"""
    name = str(vae_name or "").strip()
    if not name:
        raise ValueError(
            "ReCaVSR 已选择「Wan VAE 精细解码」，请在节点面板中手动选择一个 Wan VAE 文件"
            "（或改回「FlashDecoder 极速解码」免选 VAE）。"
        )
    vae_path = folder_paths.get_full_path_or_raise("vae", name)
    st = os.stat(vae_path)
    key = (vae_path, st.st_size, st.st_mtime_ns)
    if key not in _RECAVSR_VAE_CACHE:
        _RECAVSR_VAE_CACHE.clear()
        sd, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata)
        vae.throw_exception_if_invalid()
        vae.patcher.cached_patcher_init = (comfy.sd.load_vae_patcher, (vae_path, metadata, None))
        _RECAVSR_VAE_CACHE[key] = vae
    return _RECAVSR_VAE_CACHE[key]


def _candidate_roots():
    roots = list(folder_paths.get_folder_paths(FOLDER))
    for cand in (_PKG_MODELS_DIR, os.path.join(folder_paths.models_dir, FOLDER)):
        if cand not in roots:
            roots.append(cand)
    return roots


def list_recavsr_weights():
    """扫描 models/recavsr/ 下的 transformer 主权重文件（排除辅助文件）。"""
    items = []
    seen = set()
    for root_str in _candidate_roots():
        root = Path(root_str)
        if not root.is_dir():
            continue
        candidates = list(sorted(root.glob("*.safetensors"))) + list(sorted(root.glob("*/*.safetensors")))
        for path in candidates:
            name_lower = path.name.lower()
            if name_lower in _AUX_FILES:
                continue
            rel = str(path.relative_to(root)).replace("\\", "/")
            if rel in seen:
                continue
            seen.add(rel)
            try:
                size_gb = path.stat().st_size / (1024 ** 3)
            except OSError:
                size_gb = 0.0
            folder = path.parent
            has_prompt = (folder / "prompt.safetensors").is_file()
            has_flash = (folder / "flashdecoder.safetensors").is_file()
            is_int8 = "int8" in name_lower
            tag = "INT8" if is_int8 else "BF16"
            items.append({
                "id": rel,
                "label": f"{path.name}（{tag} · {size_gb:.1f}G）",
                "path": str(path),
                "size_gb": round(size_gb, 2),
                "is_int8": is_int8,
                "ready": bool(has_prompt and has_flash),
                "missing": [
                    n for n, ok in (("prompt.safetensors", has_prompt), ("flashdecoder.safetensors", has_flash))
                    if not ok
                ],
            })
    # int8 体积小更适合多数显卡，按文件名排序保持稳定；原版与 int8 都清晰可见
    return items


def _resolve_weight_path(weight_id):
    items = list_recavsr_weights()
    if not items:
        raise FileNotFoundError(
            "未找到 ReCaVSR 权重。请将 transformer.safetensors（或 transformer_int8_convrot.safetensors）、"
            "prompt.safetensors 与 flashdecoder.safetensors 放入 ComfyUI/models/recavsr/ 目录。"
        )
    if weight_id:
        for it in items:
            if it["id"] == weight_id or os.path.basename(it["path"]) == weight_id:
                return it
    return items[0]


def get_recavsr_model(weight_id=""):
    """带缓存加载 ReCaVSR 模型组，切权重时自动清旧缓存防双份占显存。"""
    _ensure_recavsr_runtime()
    item = _resolve_weight_path(weight_id)
    if not item["ready"]:
        miss_str = "、".join(item["missing"])
        raise FileNotFoundError(
            f"ReCaVSR 权重目录缺少配套文件：{miss_str}（位于 {os.path.dirname(item['path'])}）。"
        )
    path = item["path"]
    folder = os.path.dirname(path)
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _RECAVSR_CACHE:
        _RECAVSR_CACHE.clear()
        model = _recavsr_loader.load(
            path,
            os.path.join(folder, "flashdecoder.safetensors"),
            os.path.join(folder, "prompt.safetensors"),
        )
        _RECAVSR_CACHE[key] = model
    return _RECAVSR_CACHE[key], item


def is_loaded():
    return len(_RECAVSR_CACHE) > 0


def unload():
    _RECAVSR_CACHE.clear()


def _activation_bytes(height, width, kv_offload=False, lq_chunk=False):
    per_token = (
        ACTIVATION_BYTES_PER_TOKEN
        - (KV_BYTES_PER_TOKEN if kv_offload else 0)
        - (LQ_CHUNK_SAVING_PER_TOKEN if lq_chunk else 0)
    )
    return (height // 32) * (width // 32) * per_token


TILE_OVERLAP = 64  # 空间分块重叠像素（2 × STRIDE，覆盖 wavelet 感受野并提供平滑线性羽化带）


def _parse_tile_grid(tile_cfg):
    """解析空间分块选项，返回 None(自动) 或 (rows, cols) 元组。支持 1×2 / 2×1 等矩形分块。"""
    s = str(tile_cfg or "自动").strip().lower()
    if not s or "自动" in s or s == "auto":
        return None
    if "不分" in s or "关闭" in s or s in ("1", "1x1", "1×1", "off", "none"):
        return (1, 1)
    m = re.search(r"([1-6])\s*[×x]\s*([1-6])", s)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    if s in ("2", "3", "4"):
        g = int(s)
        return (g, g)
    return None


def _compute_tiles(total_h, total_w, grid, overlap=TILE_OVERLAP):
    """把 (total_h, total_w) 划分为 rows×cols 个带重叠区的空间块。
    同轴所有分块强制对齐为完全相同的偶数尺寸，使第 2 块起 100% 复用第 1 块的 Triton JIT 缓存（0 秒重编译）。"""
    rows, cols = (grid, grid) if isinstance(grid, int) else grid
    if rows <= 1 and cols <= 1:
        return [(0, total_h, 0, total_w)]

    def _split_axis(length, parts):
        if parts <= 1 or length <= overlap * 2:
            return [(0, length)]
        # 计算统一块长：至少满足 (parts - 1) * (tile_len - overlap) + tile_len >= length，且为偶数
        raw_len = (length + (parts - 1) * overlap + parts - 1) // parts
        tile_len = min(length, max(32, (raw_len + 1) & ~1))
        if tile_len % 2 == 1 and tile_len > 2:
            tile_len -= 1
        max_start = max(0, length - tile_len)
        spans = []
        for i in range(parts):
            if i == 0:
                a = 0
            elif i == parts - 1:
                a = max_start
            else:
                a = round(i * max_start / (parts - 1))
                a = min(max_start, a & ~1)
            b = a + tile_len
            if b > length:
                b = length
                a = max(0, b - tile_len)
            spans.append((a, b))
        return spans

    ys = _split_axis(total_h, rows)
    xs = _split_axis(total_w, cols)
    return [(y0, y1, x0, x1) for (y0, y1) in ys for (x0, x1) in xs]


def _choose_tile_plan(size, tile_cfg, budget_bytes, kv_offload=False):
    """根据显存预算选择块数最少的纯 GPU 空间分块方案（横屏优先 1×2，竖屏优先 2×1）。
    返回 ((rows, cols), tiles, max_need, lq_chunk)。"""
    req_grid = _parse_tile_grid(tile_cfg)

    def _eval_grid(rc):
        tiles = _compute_tiles(size[0], size[1], rc)
        max_need_no_chunk = 0
        max_need_chunk = 0
        for (y0, y1, x0, x1) in tiles:
            ph, pw = padded_size(y1 - y0, x1 - x0)
            max_need_no_chunk = max(max_need_no_chunk, _activation_bytes(ph, pw, kv_offload, False))
            max_need_chunk = max(max_need_chunk, _activation_bytes(ph, pw, kv_offload, True))
        use_chunk = max_need_no_chunk > budget_bytes
        return tiles, (max_need_chunk if use_chunk else max_need_no_chunk), use_chunk

    if req_grid is not None:
        tiles, need, use_chunk = _eval_grid(req_grid)
        return req_grid, tiles, need, use_chunk

    # 自动模式：按总块数最少递增，优先沿长边切分（横屏 1×2 只需 2 块，比 2×2 省一半推理和编解码）
    is_landscape = size[1] >= size[0]
    candidates = (
        [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (5, 5), (6, 6)]
        if is_landscape
        else [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 5), (6, 6)]
    )
    last_plan = None
    for rc in candidates:
        tiles, need, use_chunk = _eval_grid(rc)
        last_plan = (rc, tiles, need, use_chunk)
        if need <= budget_bytes:
            return last_plan
    return last_plan


def _prepare_tile_block(frames, valid, block, full_size, tile_box, device):
    """在 GPU 上将原始低分帧缩放到整图尺寸并精确切片出当前空间块，保证重叠区亚像素 100% 对齐。"""
    y0, y1, x0, x1 = tile_box
    th, tw = y1 - y0, x1 - x0
    parts = []
    # 每批最多 8 帧在 GPU 上整图缩放后立刻切片释放，避免首块 21 帧整图 5K 占过高瞬时显存
    for s in range(0, valid, 8):
        full_up = upscale_frames(frames[s:s + 8], full_size, device=device)
        parts.append(full_up[:, :, y0:y1, x0:x1].contiguous())
        del full_up
    x = torch.cat(parts, dim=0).permute(1, 0, 2, 3).unsqueeze(0)  # [1, 3, valid, th, tw]
    if valid < block:
        x = torch.cat((x, x[:, :, -1:].expand(-1, -1, block - valid, -1, -1)), 2)
    ph, pw = (-th) % 32, (-tw) % 32
    if pw:
        x = F.pad(x, (0, pw, 0, 0, 0, 0), mode="reflect" if pw < tw else "replicate")
    if ph:
        x = F.pad(x, (0, 0, 0, ph, 0, 0), mode="reflect" if ph < th else "replicate")
    return x


def _wavelet_color_fix_ref(decoded, reference_01, sharpness=1.0):
    """使用已精确切片的 [T, 3, H, W] (float32 in [0, 1]) 参考图做小波防偏色校正。
    使用数学恒等式 (c0 - c5) + r5 + 批处理 fp16 卷积，速度提升 ~1.5× 且像素误差均值 < 0.06/255；
    sharpness < 1.0 时在 GPU 上与原图参考做线性融合，收柔过锐黑边且不发雾。"""
    t = decoded.shape[0]
    work_dtype = torch.float16 if decoded.is_cuda else torch.float32
    content = decoded.to(work_dtype).add(1.0).mul_(0.5).clamp_(0, 1)
    reference = reference_01.to(device=decoded.device, dtype=work_dtype).clamp_(0, 1)
    taps = content.new_tensor([1.0, 2.0, 1.0])
    kernel = (torch.outer(taps, taps) / 16).expand(3, 1, 3, 3).contiguous()
    orig_c = content
    pair = torch.cat((content, reference), dim=0)
    for radius in (1, 2, 4, 8, 16):
        padding = (radius,) * 4
        pair = F.conv2d(F.pad(pair, padding, mode="replicate"), kernel, dilation=radius, groups=3)
    out = (orig_c - pair[:t] + pair[t:]).clamp_(0, 1)
    s = float(sharpness)
    if s < 0.999:
        out = torch.lerp(reference, out, max(0.0, s)).clamp_(0, 1)
    return out


class _AsyncTileReader:
    """后台线程预解码分块临时 MP4 并装入 pinned memory 队列，消除拼接阶段的 CPU 单线程解码等待。"""

    def __init__(self, path, batch_size, use_pinned=True, prefetch=2):
        self.path = path
        self.batch_size = batch_size
        self.use_pinned = use_pinned
        self.q = queue.Queue(maxsize=prefetch)
        self.stop_evt = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        container = None
        try:
            container = av.open(self.path)
            st = container.streams.video[0]
            st.thread_type = "AUTO"
            buf = []
            for frame in container.decode(st):
                if self.stop_evt.is_set():
                    break
                buf.append(frame.to_ndarray(format="rgb24"))
                if len(buf) >= self.batch_size:
                    arr = np.stack(buf)
                    buf.clear()
                    t = torch.from_numpy(arr)
                    if self.use_pinned:
                        t = t.pin_memory()
                    while not self.stop_evt.is_set():
                        try:
                            self.q.put(t, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            if buf and not self.stop_evt.is_set():
                t = torch.from_numpy(np.stack(buf))
                if self.use_pinned:
                    t = t.pin_memory()
                while not self.stop_evt.is_set():
                    try:
                        self.q.put(t, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            self.error = e
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
            try:
                self.q.put(None, timeout=0.5)
            except Exception:
                pass

    def next_batch(self):
        item = self.q.get()
        if self.error is not None:
            raise self.error
        return item

    def close(self):
        self.stop_evt.set()
        try:
            while not self.q.empty():
                self.q.get_nowait()
        except Exception:
            pass
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


def _finish_tile_frame(rgb, lq_slice, color_fix, sharpness=1.0):
    """单块后处理：wavelet 直接用同块精确切片 LQ 完成；adain 留到整帧拼接后统一做防块间色差。"""
    s = max(0.0, min(1.0, float(sharpness)))
    if color_fix == "wavelet":
        ref_01 = lq_slice.float().add(1.0).mul_(0.5)
        x = _wavelet_color_fix_ref(rgb, ref_01, sharpness=s)
    else:
        x = (rgb.float().clamp(-1, 1) + 1.0) * 0.5
        if color_fix != "adain" and s < 0.999 and lq_slice is not None:
            ref_01 = lq_slice.float().add(1.0).mul_(0.5).clamp_(0, 1)
            x = torch.lerp(ref_01, x, s)
    return x.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def _build_feather_weights(tiles, total_h, total_w, device, overlap=TILE_OVERLAP):
    """预计算各空间块在 GPU 上的二维线性羽化权重及整图归一化倒数权重。"""
    masks = []
    weight_sum = torch.zeros((1, total_h, total_w, 1), dtype=torch.float32, device=device)
    for (y0, y1, x0, x1) in tiles:
        th, tw = y1 - y0, x1 - x0
        wy = torch.ones(th, dtype=torch.float32, device=device)
        wx = torch.ones(tw, dtype=torch.float32, device=device)
        fade_y = min(overlap, th // 2)
        fade_x = min(overlap, tw // 2)
        if y0 > 0 and fade_y > 0:
            wy[:fade_y] = torch.linspace(1e-3, 1.0, fade_y, device=device)
        if y1 < total_h and fade_y > 0:
            wy[-fade_y:] = torch.linspace(1.0, 1e-3, fade_y, device=device)
        if x0 > 0 and fade_x > 0:
            wx[:fade_x] = torch.linspace(1e-3, 1.0, fade_x, device=device)
        if x1 < total_w and fade_x > 0:
            wx[-fade_x:] = torch.linspace(1.0, 1e-3, fade_x, device=device)
        w2d = (wy[:, None] * wx[None, :])[None, :, :, None].contiguous()
        masks.append(w2d)
        weight_sum[:, y0:y1, x0:x1, :].add_(w2d)
    inv_sum = 1.0 / weight_sum.clamp_min_(1e-6)
    return masks, inv_sum


def _finish_frame(rgb, frames, color_fix, sharpness=1.0):
    _ensure_recavsr_runtime()
    s = max(0.0, min(1.0, float(sharpness)))
    if color_fix == "wavelet":
        x = wavelet_color_fix(rgb, frames, sharpness=s)
    else:
        ref_m11 = None
        if color_fix == "adain":
            ref_m11 = upscale_frames(frames, rgb.shape[-2:], device=rgb.device)
            rgb = adain_color_fix(rgb, ref_m11)
        x = (rgb.float().clamp(-1, 1) + 1) * 0.5
        if s < 0.999:
            if ref_m11 is None:
                ref_m11 = upscale_frames(frames, rgb.shape[-2:], device=rgb.device)
            ref_01 = (ref_m11.float() + 1.0).mul_(0.5).clamp_(0, 1)
            x = torch.lerp(ref_01, x, s)
    return x.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def _open_source(video, images, fps):
    if video is not None:
        if isinstance(video, str):
            if VideoFromFile is None:
                raise RuntimeError("当前 ComfyUI 缺少 comfy_api.latest.VideoFromFile，无法读取视频对象。")
            video = VideoFromFile(video)
        if InputImpl is not None and isinstance(video, InputImpl.VideoFromFile):
            return FileFrames(video)
        if hasattr(video, "get_stream_source"):
            return FileFrames(video)
        parts = video.get_components()
        src = ArrayFrames(parts.images, parts.frame_rate)
        if parts.audio is not None:
            src.audio = (parts.audio["waveform"][0].float().numpy(), parts.audio["sample_rate"])
        return src
    if images is not None:
        # 兼容 H3 帧流：如果是惰性帧流对象，先解出 Tensor
        if hasattr(images, "pull_all"):
            images = images.pull_all()
        return ArrayFrames(images, float(fps))
    raise ValueError("ReCaVSR：「视频」和「图像」至少连接一个。")


def _map_encoder(enc):
    """映射到 _recavsr/video_io.py ENCODERS 真实键名，默认走显卡 NVENC 硬编。"""
    enc = str(enc or "auto").lower().strip()
    if enc == "auto":
        return "auto"
    if enc in ("hevc_nvenc", "hevc nvenc", "h265"):
        return "hevc nvenc"
    if enc in ("h264_nvenc", "h264 nvenc"):
        return "h264 nvenc"
    if enc == "h264":
        return "h264"
    return "auto"


def run_recavsr_upscale(
    weight_id="",
    video=None,
    images=None,
    scale=4.0,
    color_fix="wavelet",
    sharpness=0.8,
    seed=42,
    decoder="flashdecoder",
    kernels="fast",
    kv_offload=False,
    encoder="auto",
    fps=24.0,
    vae=None,
    vae_name="",
    tile="自动",
    collect_images=False,
    write_video=True,
):
    """执行 ReCaVSR 单步流式超分（支持纯 GPU 自动空间分块 + 时间分块流式）。

    返回 (out_path_or_none, file_name_or_none, subfolder_or_none, image_tensor_or_none)
    """
    _ensure_recavsr_runtime()
    if decoder == "vae" and vae is None:
        vae = get_wan_vae(vae_name)

    model, _ = get_recavsr_model(weight_id)
    source = _open_source(video, images, fps)
    total = source.total
    in_h, in_w = source.get(0, 1).shape[1:3]
    size = scaled_size(in_h, in_w, float(scale))
    # 写视频时 yuv420p 要求宽高为偶数；确保全链路尺寸一致
    if write_video:
        size = (max(2, size[0] & ~1), max(2, size[1] & ~1))
    blocks = list(block_schedule(total))

    load_dev = model.transformer.load_device
    total_vram = mm.get_total_memory(load_dev)
    model_bytes = model.transformer.model_size() + (model.decoder.model_size() if decoder == "flashdecoder" else 0)
    # Windows WDDM 在显存占用超过 ~80% 时会静默触发共享内存换页导致速度暴跌 2~3 倍；
    # 锁定 72% 物理显存为纯 GPU 高速甜点预算（24G 卡约 17.3G），确保全程 100% 留在 GDDR 显存满速跑
    budget = max(2 * (1024 ** 3), int(total_vram * 0.72) - int(model_bytes))

    grid_rc, tiles, need, lq_chunk = _choose_tile_plan(size, tile, budget, kv_offload=kv_offload)
    grid_rows, grid_cols = grid_rc
    grid_label = f"{grid_rows}×{grid_cols}"
    if need > budget:
        req_grid = _parse_tile_grid(tile)
        if req_grid == (1, 1):
            raise ValueError(
                f"ReCaVSR 整图输出 {size[1]}×{size[0]} 所需纯 GPU 激活显存约 {need / 2**30:.1f} GB，"
                f"超过当前显卡可用激活预算（约 {budget / 2**30:.1f} GB）。"
                f"请将「空间分块」改为「自动」或「1×2 / 2×2」，系统会自动纯 GPU 分块无缝超分。"
            )
        print(
            f"⚠️ [ReCaVSR] 输出 {size[1]}×{size[0]} 已启用 {grid_label} 纯 GPU 空间分块"
            f"（单块估算 {need / 2**30:.1f} GB / 预算 {budget / 2**30:.1f} GB），继续尝试运行。"
        )
    elif len(tiles) > 1:
        print(
            f"🧩 [ReCaVSR] 输出 {size[1]}×{size[0]} 自动启用 {grid_label}（共 {len(tiles)} 块等尺寸）纯 GPU 空间分块 + 时间流式"
            f"（单块显存约 {need / 2**30:.1f} GB，第 2 块起复用 Triton 缓存，0 CPU 推理参与）"
        )

    enc_req = _map_encoder(encoder)
    chosen_enc = pick_encoder(enc_req, size[1], size[0], source.fps)
    model.transformer.model.lq_proj.chunk = LQ_CHUNK_FRAMES if lq_chunk else 0
    patchers = model.patchers() if decoder == "flashdecoder" else [model.transformer]
    mm.load_models_gpu(patchers, memory_required=need)
    device = model.transformer.load_device

    out_path = None
    file_name = None
    subfolder = "UltraVSR"
    if write_video:
        out_dir = os.path.join(folder_paths.get_output_directory(), subfolder)
        os.makedirs(out_dir, exist_ok=True)
        file_name = "recavsr_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4"
        out_path = os.path.join(out_dir, file_name)

    # ── 路径 A：整图直通流式（len(tiles) == 1，零临时文件、零羽化开销） ────────────
    if len(tiles) <= 1:
        height, width = padded_size(*size)
        writer = Writer(out_path, size[1], size[0], source.fps, chosen_enc, device, source.audio) if write_video else None
        collected = []
        latents = []
        progress = comfy.utils.ProgressBar(len(blocks))
        try:
            with mm.cuda_device_context(device), torch.inference_mode():
                stream = VideoStream(
                    model.transformer.model,
                    model.prompt,
                    height,
                    width,
                    int(seed),
                    device,
                    kernels,
                    torch.device("cpu") if kv_offload else None,
                )
                decode = (
                    DecoderStream(model.decoder.model, model.latent_format, device, torch.bfloat16, kernels)
                    if decoder == "flashdecoder"
                    else None
                )

                for start, valid, block in blocks:
                    mm.throw_exception_if_processing_interrupted()
                    lq = prepare_block(source.get(start, start + valid), 0, valid, block, size, device)
                    latent = stream.step(lq)
                    if decode is None:
                        latents.append(latent.cpu())
                    else:
                        offset, remaining = start, valid
                        for rgb in decode.step(latent, lq):
                            take = min(remaining, rgb.shape[2])
                            if take:
                                u8_batch = _finish_frame(
                                    rgb[0, :, :take, :size[0], :size[1]].transpose(0, 1),
                                    source.get(offset, offset + take),
                                    color_fix,
                                    sharpness=sharpness,
                                )
                                if writer is not None:
                                    writer.put(u8_batch)
                                if collect_images:
                                    collected.append(u8_batch.cpu().float().div_(255.0))
                                offset += take
                                remaining -= take
                    progress.update(1)

                if decode is None:
                    rgb = vae.decode(model.latent_format.process_out(torch.cat(latents, 2)))
                    rgb = rgb.reshape(-1, *rgb.shape[-3:])[:total, :size[0], :size[1]].permute(0, 3, 1, 2)
                    for start in range(0, total, 4):
                        mm.throw_exception_if_processing_interrupted()
                        u8_batch = _finish_frame(
                            rgb[start:start + 4].to(device) * 2 - 1,
                            source.get(start, start + 4),
                            color_fix,
                            sharpness=sharpness,
                        )
                        if writer is not None:
                            writer.put(u8_batch)
                        if collect_images:
                            collected.append(u8_batch.cpu().float().div_(255.0))
        finally:
            if writer is not None:
                writer.close()
            if isinstance(source, FileFrames):
                source.close()

        img_tensor = torch.cat(collected, dim=0) if collected else None
        return out_path, file_name, subfolder, img_tensor

    # ── 路径 B：纯 GPU 空间分块 + 时间分块流式（显存只占单块，长视频 0 内存积压） ─
    fps_val = source.fps
    audio_data = source.audio if write_video else None
    if isinstance(source, FileFrames):
        source.close()
        source = None

    use_disk_tiles = total > 12
    tmp_dir = tempfile.mkdtemp(prefix="bz_recavsr_tiles_") if use_disk_tiles else None
    tile_paths = []
    tile_ram_frames = [] if not use_disk_tiles else None
    fuse_batch = 4
    fuse_steps = (total + fuse_batch - 1) // fuse_batch
    progress = comfy.utils.ProgressBar(len(tiles) * len(blocks) + fuse_steps)

    writer = None
    collected = []
    tile_readers = []
    fuse_src = None
    try:
        with mm.cuda_device_context(device), torch.inference_mode():
            # 阶段 1：逐空间块执行纯 GPU 时间流式推理（同一时刻显存只驻留 1 块的 KV 与激活）
            for ti, tile_box in enumerate(tiles):
                y0, y1, x0, x1 = tile_box
                th, tw = y1 - y0, x1 - x0
                pad_h, pad_w = padded_size(th, tw)
                tile_src = _open_source(video, images, fps)
                tile_writer = None
                tile_chunks = []
                try:
                    if use_disk_tiles:
                        t_path = os.path.join(tmp_dir, f"tile_{ti:02d}.mp4")
                        t_enc = pick_encoder("auto", tw, th, fps_val)
                        tile_writer = Writer(t_path, tw, th, fps_val, t_enc, device, audio=None, fast_temp=True)
                        tile_paths.append(t_path)

                    stream = VideoStream(
                        model.transformer.model,
                        model.prompt,
                        pad_h,
                        pad_w,
                        int(seed),
                        device,
                        kernels,
                        torch.device("cpu") if kv_offload else None,
                    )
                    decode = (
                        DecoderStream(model.decoder.model, model.latent_format, device, torch.bfloat16, kernels)
                        if decoder == "flashdecoder"
                        else None
                    )
                    latents = []
                    for start, valid, block in blocks:
                        mm.throw_exception_if_processing_interrupted()
                        lq = _prepare_tile_block(tile_src.get(start, start + valid), valid, block, size, tile_box, device)
                        latent = stream.step(lq)
                        if decode is None:
                            latents.append(latent.cpu())
                        else:
                            lq_off, remaining = 0, valid
                            for rgb in decode.step(latent, lq):
                                take = min(remaining, rgb.shape[2])
                                if take:
                                    lq_sl = lq[0, :, lq_off:lq_off + take, :th, :tw].transpose(0, 1)
                                    u8_batch = _finish_tile_frame(
                                        rgb[0, :, :take, :th, :tw].transpose(0, 1),
                                        lq_sl,
                                        color_fix,
                                        sharpness=sharpness,
                                    )
                                    if tile_writer is not None:
                                        tile_writer.put(u8_batch)
                                    else:
                                        tile_chunks.append(u8_batch.cpu())
                                    lq_off += take
                                    remaining -= take
                        progress.update(1)

                    if decode is None:
                        rgb_all = vae.decode(model.latent_format.process_out(torch.cat(latents, 2)))
                        rgb_all = rgb_all.reshape(-1, *rgb_all.shape[-3:])[:total, :th, :tw].permute(0, 3, 1, 2)
                        for start in range(0, total, 4):
                            mm.throw_exception_if_processing_interrupted()
                            take = min(4, total - start)
                            if color_fix == "wavelet" or (color_fix != "adain" and float(sharpness) < 0.999):
                                raw_f = tile_src.get(start, start + take)
                                full_up = upscale_frames(raw_f, size, device=device)
                                lq_sl = full_up[:, :, y0:y1, x0:x1]
                                del full_up
                            else:
                                lq_sl = None
                            u8_batch = _finish_tile_frame(
                                rgb_all[start:start + take].to(device) * 2.0 - 1.0,
                                lq_sl,
                                color_fix,
                                sharpness=sharpness,
                            )
                            if tile_writer is not None:
                                tile_writer.put(u8_batch)
                            else:
                                tile_chunks.append(u8_batch.cpu())
                    if not use_disk_tiles:
                        tile_ram_frames.append(torch.cat(tile_chunks, dim=0))
                finally:
                    if tile_writer is not None:
                        tile_writer.close()
                    if isinstance(tile_src, FileFrames):
                        tile_src.close()
                    # 立即释放当前块的 KV 缓存与解码状态，确保下一块显存从零起算
                    stream = None
                    decode = None
                    latents = None
                    mm.soft_empty_cache()

            # 阶段 2：多线程异步预解码 + 纯 GPU 羽化拼接 + NVENC 流式出片
            masks, inv_sum = _build_feather_weights(tiles, size[0], size[1], device)
            if write_video:
                writer = Writer(out_path, size[1], size[0], fps_val, chosen_enc, device, audio_data)

            use_pinned = device.type == "cuda"
            if use_disk_tiles:
                for p in tile_paths:
                    tile_readers.append(_AsyncTileReader(p, fuse_batch, use_pinned=use_pinned, prefetch=2))

            if color_fix == "adain":
                fuse_src = _open_source(video, images, fps)

            acc = torch.empty((fuse_batch, size[0], size[1], 3), dtype=torch.float32, device=device)
            for start in range(0, total, fuse_batch):
                mm.throw_exception_if_processing_interrupted()
                take = min(fuse_batch, total - start)
                cur_acc = acc[:take]
                cur_acc.zero_()

                for ti, (y0, y1, x0, x1) in enumerate(tiles):
                    if use_disk_tiles:
                        batch_cpu = tile_readers[ti].next_batch()
                        t_gpu = batch_cpu[:take].to(device=device, dtype=torch.float32, non_blocking=True)
                    else:
                        t_gpu = tile_ram_frames[ti][start:start + take].to(device=device, dtype=torch.float32, non_blocking=True)
                    cur_acc[:, y0:y1, x0:x1, :].add_(t_gpu.mul_(masks[ti]))
                    del t_gpu

                cur_acc.mul_(inv_sum)
                if color_fix == "adain" and fuse_src is not None:
                    rgb_m11 = cur_acc.permute(0, 3, 1, 2).div(127.5).sub(1.0)
                    ref_m11 = upscale_frames(fuse_src.get(start, start + take), size, device=device)
                    rgb_fix = adain_color_fix(rgb_m11, ref_m11)
                    s_val = max(0.0, min(1.0, float(sharpness)))
                    if s_val < 0.999:
                        rgb_fix = torch.lerp(ref_m11, rgb_fix, s_val)
                    u8_out = (rgb_fix.clamp(-1, 1) + 1.0).mul_(127.5).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
                else:
                    u8_out = cur_acc.clamp_(0, 255).round_().to(torch.uint8).contiguous()

                if writer is not None:
                    writer.put(u8_out)
                if collect_images:
                    collected.append(u8_out.cpu().float().div_(255.0))
                progress.update(1)
    finally:
        if writer is not None:
            writer.close()
        for r in tile_readers:
            try:
                r.close()
            except Exception:
                pass
        if isinstance(fuse_src, FileFrames):
            fuse_src.close()
        if isinstance(source, FileFrames):
            source.close()
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    img_tensor = torch.cat(collected, dim=0) if collected else None
    return out_path, file_name, subfolder, img_tensor
