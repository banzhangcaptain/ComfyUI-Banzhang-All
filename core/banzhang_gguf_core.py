# -*- coding: utf-8 -*-
"""
📦 内置全架构 GGUF 加载与实时反量化核心（core/banzhang_gguf_core.py）
================================================================================
让「班长全家桶」无需安装第三方 ComfyUI-GGUF 插件即可直接加载所有架构的 .gguf 模型：
  - 自主扫描 diffusion_models / unet / text_encoders / clip 目录下的 .gguf 文件；
  - 纯 PyTorch 实时反量化全部主流 GGML 量化格式（Q2_K~Q8_0 / IQ4_NL / IQ4_XS / BF16 等）；
  - 取消过时架构白名单拦截：通吃 MiniMax-H3 / Flux / Flux2 / Wan / LTXV / Hunyuan /
    Qwen-Image / SDXL / SD3 / Chroma / Lumina2 / HiDream / Cosmos 及未来新架构；
  - 补全 RMSNorm / Conv1d / Conv3d 等算子与 MiniMax-H3 高精度 Buffer（adaln_t_table /
    inv_freq）float32 保护；
  - 顶层零可选第三方依赖（延迟导入 gguf），即使环境未装 gguf 也不会影响插件启动。

GGML 反量化与算子核心借鉴自 City96/ComfyUI-GGUF（Apache-2.0 License），
在此基础上扩展了无白名单全架构支持、RMSNorm/Conv3d 与 MiniMax-H3 保护。
================================================================================
"""

import collections
import inspect
import logging
import os
import re
import warnings

import torch
import comfy.float
import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.utils
import folder_paths

from .banzhang_gguf_triton import try_triton_dequantize


# ==============================================================================
# 0. 延迟导入 gguf（保持顶层零可选依赖，符合 Python 兼容自检）
# ==============================================================================
_GGUF_MOD = None


def _get_gguf():
    global _GGUF_MOD
    if _GGUF_MOD is not None:
        return _GGUF_MOD
    try:
        import gguf as _mod
        _GGUF_MOD = _mod
        return _mod
    except ImportError:
        return None


def _require_gguf():
    mod = _get_gguf()
    if mod is None:
        raise RuntimeError(
            "当前 Python 环境缺少基础依赖包 `gguf`，无法解析 .gguf 模型文件。\n"
            "请在 ComfyUI 的 Python 环境中执行：python -m pip install gguf 后重启 ComfyUI。"
        )
    return mod


def has_builtin_gguf_support():
    return _get_gguf() is not None


# ==============================================================================
# 1. 自主目录发现与路径解析（不依赖 ComfyUI-GGUF 注册的 folder_key）
# ==============================================================================
def _collect_folder_dirs(kind):
    keys = ("diffusion_models", "unet", "unet_gguf") if kind == "unet" else ("text_encoders", "clip", "clip_gguf")
    dirs = []
    seen = set()
    for key in keys:
        if key not in folder_paths.folder_names_and_paths:
            continue
        try:
            paths = folder_paths.get_folder_paths(key)
        except Exception:
            continue
        for p in paths or ():
            if not p:
                continue
            norm = os.path.normcase(os.path.abspath(p))
            if norm not in seen and os.path.isdir(p):
                seen.add(norm)
                dirs.append(p)
    return dirs


def list_builtin_gguf_files(kind):
    """自主扫描标准模型目录下的所有 .gguf 文件（无需 ComfyUI-GGUF 插件）。"""
    found = set()
    for base_dir in _collect_folder_dirs(kind):
        for root, _dirs, files in os.walk(base_dir, followlinks=True):
            for fn in files:
                if fn.lower().endswith(".gguf"):
                    rel = os.path.relpath(os.path.join(root, fn), base_dir)
                    found.add(rel)
    return sorted(found)


def resolve_builtin_gguf_path(kind, file_name):
    """根据相对路径在标准模型目录中定位 .gguf 文件的绝对路径。"""
    raw = str(file_name or "").strip()
    if not raw:
        return None
    if os.path.isabs(raw) and os.path.isfile(raw):
        return raw
    rel_norm = raw.replace("/", os.sep).replace("\\", os.sep)
    for base_dir in _collect_folder_dirs(kind):
        cand = os.path.join(base_dir, rel_norm)
        if os.path.isfile(cand):
            return cand
    # 兜底尝试 folder_paths 原生查找
    fallback_keys = ("unet_gguf", "diffusion_models", "unet") if kind == "unet" else ("clip_gguf", "text_encoders", "clip")
    for k in fallback_keys:
        if k in folder_paths.folder_names_and_paths:
            try:
                p = folder_paths.get_full_path(k, raw)
                if p and os.path.isfile(p):
                    return p
            except Exception:
                pass
    return None


# ==============================================================================
# 2. 纯 PyTorch GGML 实时反量化引擎（Apache-2.0, City96）
# ==============================================================================
QK_K = 256
K_SCALE_SIZE = 12
_KVALUES = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.int8,
)
_TORCH_COMPAT_QTYPES = None
_DEQUANT_FNS = None


def _get_torch_compat_qtypes():
    global _TORCH_COMPAT_QTYPES
    if _TORCH_COMPAT_QTYPES is None:
        gguf = _require_gguf()
        _TORCH_COMPAT_QTYPES = (
            None,
            gguf.GGMLQuantizationType.F32,
            gguf.GGMLQuantizationType.F16,
            gguf.GGMLQuantizationType.BF16,
        )
    return _TORCH_COMPAT_QTYPES


def is_torch_compatible(tensor):
    if tensor is None:
        return True
    qtype = getattr(tensor, "tensor_type", None)
    if qtype is None:
        return True
    return qtype in _get_torch_compat_qtypes()


def is_quantized(tensor):
    return not is_torch_compatible(tensor)


def _to_uint32(x):
    x = x.view(torch.uint8).to(torch.int32)
    return (x[:, 0] | x[:, 1] << 8 | x[:, 2] << 16 | x[:, 3] << 24).unsqueeze(1)


def _to_uint16(x):
    x = x.view(torch.uint8).to(torch.int32)
    return (x[:, 0] | x[:, 1] << 8).unsqueeze(1)


def _split_block_dims(blocks, *args):
    n_max = blocks.shape[1]
    dims = list(args) + [n_max - sum(args)]
    return torch.split(blocks, dims, dim=1)


def _dequantize_blocks_BF16(blocks, block_size, type_size, dtype=None):
    return (blocks.view(torch.int16).to(torch.int32) << 16).view(torch.float32)


def _dequantize_blocks_Q8_0(blocks, block_size, type_size, dtype=None):
    d, x = _split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(dtype)
    x = x.view(torch.int8)
    return d * x


def _dequantize_blocks_Q5_1(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, m, qh, qs = _split_block_dims(blocks, 2, 2, 4)
    d = d.view(torch.float16).to(dtype)
    m = m.view(torch.float16).to(dtype)
    qh = _to_uint32(qh)
    qh = qh.reshape((n_blocks, 1)) >> torch.arange(32, device=d.device, dtype=torch.int32).reshape(1, 32)
    ql = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    qh = (qh & 1).to(torch.uint8)
    ql = (ql & 0x0F).reshape((n_blocks, -1))
    qs = ql | (qh << 4)
    return (d * qs) + m


def _dequantize_blocks_Q5_0(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, qh, qs = _split_block_dims(blocks, 2, 4)
    d = d.view(torch.float16).to(dtype)
    qh = _to_uint32(qh)
    qh = qh.reshape(n_blocks, 1) >> torch.arange(32, device=d.device, dtype=torch.int32).reshape(1, 32)
    ql = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    qh = (qh & 1).to(torch.uint8)
    ql = (ql & 0x0F).reshape((n_blocks, -1))
    qs = (ql | (qh << 4)).to(torch.int8) - 16
    return d * qs


def _dequantize_blocks_Q4_1(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, m, qs = _split_block_dims(blocks, 2, 2)
    d = d.view(torch.float16).to(dtype)
    m = m.view(torch.float16).to(dtype)
    qs = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    qs = (qs & 0x0F).reshape((n_blocks, -1))
    return (d * qs) + m


def _dequantize_blocks_Q4_0(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, qs = _split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(dtype)
    qs = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1)).to(torch.int8) - 8
    return d * qs


def _get_scale_min(scales):
    n_blocks = scales.shape[0]
    scales = scales.view(torch.uint8).reshape((n_blocks, 3, 4))
    d, m, m_d = torch.split(scales, scales.shape[-2] // 3, dim=-2)
    sc = torch.cat([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    mn = torch.cat([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], dim=-1)
    return sc.reshape((n_blocks, 8)), mn.reshape((n_blocks, 8))


def _dequantize_blocks_Q6_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    ql, qh, scales, d = _split_block_dims(blocks, QK_K // 2, QK_K // 4, QK_K // 16)
    scales = scales.view(torch.int8).to(dtype)
    d = d.view(torch.float16).to(dtype)
    d = (d * scales).reshape((n_blocks, QK_K // 16, 1))
    ql = ql.reshape((n_blocks, -1, 1, 64)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    ql = (ql & 0x0F).reshape((n_blocks, -1, 32))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))
    qh = (qh & 0x03).reshape((n_blocks, -1, 32))
    q = (ql | (qh << 4)).to(torch.int8) - 32
    q = q.reshape((n_blocks, QK_K // 16, -1))
    return (d * q).reshape((n_blocks, QK_K))


def _dequantize_blocks_Q5_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, dmin, scales, qh, qs = _split_block_dims(blocks, 2, 2, K_SCALE_SIZE, QK_K // 8)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)
    sc, m = _get_scale_min(scales)
    d = (d * sc).reshape((n_blocks, -1, 1))
    dm = (dmin * m).reshape((n_blocks, -1, 1))
    ql = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qh = qh.reshape((n_blocks, -1, 1, 32)) >> torch.tensor(list(range(8)), device=d.device, dtype=torch.uint8).reshape((1, 1, 8, 1))
    ql = (ql & 0x0F).reshape((n_blocks, -1, 32))
    qh = (qh & 0x01).reshape((n_blocks, -1, 32))
    q = ql | (qh << 4)
    return (d * q - dm).reshape((n_blocks, QK_K))


def _dequantize_blocks_Q4_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, dmin, scales, qs = _split_block_dims(blocks, 2, 2, K_SCALE_SIZE)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)
    sc, m = _get_scale_min(scales)
    d = (d * sc).reshape((n_blocks, -1, 1))
    dm = (dmin * m).reshape((n_blocks, -1, 1))
    qs = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1, 32))
    return (d * qs - dm).reshape((n_blocks, QK_K))


def _dequantize_blocks_Q3_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    hmask, qs, scales, d = _split_block_dims(blocks, QK_K // 8, QK_K // 4, 12)
    d = d.view(torch.float16).to(dtype)
    lscales, hscales = scales[:, :8], scales[:, 8:]
    lscales = lscales.reshape((n_blocks, 1, 8)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 2, 1))
    lscales = lscales.reshape((n_blocks, 16))
    hscales = hscales.reshape((n_blocks, 1, 4)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 4, 1))
    hscales = hscales.reshape((n_blocks, 16))
    scales = (lscales & 0x0F) | ((hscales & 0x03) << 4)
    scales = scales.to(torch.int8) - 32
    dl = (d * scales).reshape((n_blocks, 16, 1))
    ql = qs.reshape((n_blocks, -1, 1, 32)) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))
    qh = hmask.reshape(n_blocks, -1, 1, 32) >> torch.tensor(list(range(8)), device=d.device, dtype=torch.uint8).reshape((1, 1, 8, 1))
    ql = ql.reshape((n_blocks, 16, QK_K // 16)) & 3
    qh = (qh.reshape((n_blocks, 16, QK_K // 16)) & 1) ^ 1
    q = ql.to(torch.int8) - (qh << 2).to(torch.int8)
    return (dl * q).reshape((n_blocks, QK_K))


def _dequantize_blocks_Q2_K(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    scales, qs, d, dmin = _split_block_dims(blocks, QK_K // 16, QK_K // 4, 2)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)
    dl = (d * (scales & 0xF)).reshape((n_blocks, QK_K // 16, 1))
    ml = (dmin * (scales >> 4)).reshape((n_blocks, QK_K // 16, 1))
    shift = torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape((1, 1, 4, 1))
    qs = (qs.reshape((n_blocks, -1, 1, 32)) >> shift) & 3
    qs = qs.reshape((n_blocks, QK_K // 16, 16))
    qs = dl * qs - ml
    return qs.reshape((n_blocks, -1))


def _dequantize_blocks_IQ4_NL(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, qs = _split_block_dims(blocks, 2)
    d = d.view(torch.float16).to(dtype)
    qs = qs.reshape((n_blocks, -1, 1, block_size // 2)) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2, 1))
    qs = (qs & 0x0F).reshape((n_blocks, -1, 1)).to(torch.int64)
    kvalues = _KVALUES.to(qs.device).expand(*qs.shape[:-1], 16)
    qs = torch.gather(kvalues, dim=-1, index=qs).reshape((n_blocks, -1))
    del kvalues
    return d * qs


def _dequantize_blocks_IQ4_XS(blocks, block_size, type_size, dtype=None):
    n_blocks = blocks.shape[0]
    d, scales_h, scales_l, qs = _split_block_dims(blocks, 2, 2, QK_K // 64)
    d = d.view(torch.float16).to(dtype)
    scales_h = _to_uint16(scales_h)
    shift_a = torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape((1, 1, 2))
    shift_b = torch.tensor([2 * i for i in range(QK_K // 32)], device=d.device, dtype=torch.uint8).reshape((1, -1, 1))
    scales_l = (scales_l.reshape((n_blocks, -1, 1)) >> shift_a.reshape((1, 1, 2))).reshape((n_blocks, -1)) & 0x0F
    scales_h = (scales_h.reshape((n_blocks, -1, 1)) >> shift_b.reshape((1, -1, 1))).reshape((n_blocks, -1)).to(torch.uint8) & 0x03
    scales = (scales_l | (scales_h << 4)).to(torch.int8) - 32
    dl = (d * scales.to(dtype)).reshape((n_blocks, -1, 1))
    qs = (qs.reshape((n_blocks, -1, 1, 16)) >> shift_a.reshape((1, 1, 2, 1))).reshape((n_blocks, -1, 32, 1)) & 0x0F
    kvalues = _KVALUES.to(qs.device).expand(*qs.shape[:-1], 16)
    qs = torch.gather(kvalues, dim=-1, index=qs.to(torch.int64)).reshape((n_blocks, -1, 32))
    del kvalues, shift_a, shift_b
    return (dl * qs).reshape((n_blocks, -1))


def _get_dequant_fns():
    global _DEQUANT_FNS
    if _DEQUANT_FNS is None:
        gguf = _require_gguf()
        qt = gguf.GGMLQuantizationType
        _DEQUANT_FNS = {
            qt.BF16: _dequantize_blocks_BF16,
            qt.Q8_0: _dequantize_blocks_Q8_0,
            qt.Q5_1: _dequantize_blocks_Q5_1,
            qt.Q5_0: _dequantize_blocks_Q5_0,
            qt.Q4_1: _dequantize_blocks_Q4_1,
            qt.Q4_0: _dequantize_blocks_Q4_0,
            qt.Q6_K: _dequantize_blocks_Q6_K,
            qt.Q5_K: _dequantize_blocks_Q5_K,
            qt.Q4_K: _dequantize_blocks_Q4_K,
            qt.Q3_K: _dequantize_blocks_Q3_K,
            qt.Q2_K: _dequantize_blocks_Q2_K,
            qt.IQ4_NL: _dequantize_blocks_IQ4_NL,
            qt.IQ4_XS: _dequantize_blocks_IQ4_XS,
        }
    return _DEQUANT_FNS


def dequantize_tensor(tensor, dtype=None, dequant_dtype=None):
    qtype = getattr(tensor, "tensor_type", None)
    oshape = getattr(tensor, "tensor_shape", tensor.shape)
    if qtype in _get_torch_compat_qtypes():
        return tensor.to(dtype)

    fns = _get_dequant_fns()
    gguf = _require_gguf()
    if qtype in fns:
        deq_dt = dtype if dequant_dtype == "target" else dequant_dtype
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        rows = tensor.data.reshape((-1, tensor.data.shape[-1])).view(torch.uint8)
        n_blocks = rows.numel() // type_size
        blocks = rows.reshape((n_blocks, type_size))
        if blocks.is_cuda:
            triton_out = try_triton_dequantize(
                blocks,
                getattr(qtype, "name", ""),
                n_blocks,
                block_size,
                oshape,
                dtype if dtype is not None else deq_dt,
            )
            if triton_out is not None:
                return triton_out
        out = fns[qtype](blocks, block_size, type_size, deq_dt).reshape(oshape)
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype)
        return out

    # 冷门量化类型兜底使用 gguf.quants.dequantize
    new = gguf.quants.dequantize(tensor.cpu().numpy(), qtype)
    return torch.from_numpy(new).to(tensor.device, dtype=dtype)


# ==============================================================================
# 3. GGMLTensor、全算子 BuiltinGGMLOps（含 RMSNorm / Conv1d / Conv3d）与 Patcher
# ==============================================================================
def _chained_hasattr(obj, path):
    cur = obj
    for part in path.split("."):
        if hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return False
    return True


def _get_torch_compiler_disable():
    def _noop_dec(*_a, **_kw):
        def _wrap(fn):
            return fn
        return _wrap

    if not _chained_hasattr(torch, "compiler.disable"):
        return _noop_dec
    try:
        from packaging import version
        if version.parse(torch.__version__) >= version.parse("2.8"):
            return _noop_dec
    except Exception:
        pass
    if _chained_hasattr(torch, "_dynamo.config.nontraceable_tensor_subclasses"):
        return _noop_dec
    return torch.compiler.disable


_torch_compiler_disable = _get_torch_compiler_disable()


def _move_patch_to_device(item, device):
    if isinstance(item, torch.Tensor):
        return item.to(device, non_blocking=True)
    if isinstance(item, tuple):
        return tuple(_move_patch_to_device(x, device) for x in item)
    if isinstance(item, list):
        return [_move_patch_to_device(x, device) for x in item]
    return item


class BuiltinGGMLTensor(torch.Tensor):
    """存储量化权重的轻量张量子类，保留量化类型、逻辑形状与 LoRA 补丁列表。"""

    def __init__(self, *args, tensor_type, tensor_shape, patches=None, **kwargs):
        super().__init__()
        self.tensor_type = tensor_type
        self.tensor_shape = tensor_shape
        self.patches = [] if patches is None else patches

    def __new__(cls, *args, tensor_type, tensor_shape, patches=None, **kwargs):
        return super().__new__(cls, *args, **kwargs)

    def to(self, *args, **kwargs):
        new = super().to(*args, **kwargs)
        new.tensor_type = getattr(self, "tensor_type", None)
        new.tensor_shape = getattr(self, "tensor_shape", new.data.shape)
        new.patches = list(getattr(self, "patches", []))
        return new

    def clone(self, *args, **kwargs):
        return self

    def detach(self, *args, **kwargs):
        return self

    def copy_(self, *args, **kwargs):
        try:
            return super().copy_(*args, **kwargs)
        except Exception as exc:
            logging.warning(f"[万能模型中枢·GGUF] ignoring copy_ on quantized tensor: {exc}")
            return self

    def new_empty(self, size, *args, **kwargs):
        new_tensor = super().new_empty(size, *args, **kwargs)
        return BuiltinGGMLTensor(
            new_tensor,
            tensor_type=getattr(self, "tensor_type", None),
            tensor_shape=size,
            patches=list(getattr(self, "patches", [])),
        )

    @property
    def shape(self):
        if not hasattr(self, "tensor_shape"):
            self.tensor_shape = self.size()
        return self.tensor_shape


class _BuiltinGGMLLayer(torch.nn.Module):
    comfy_cast_weights = True
    dequant_dtype = "target"
    patch_dtype = None
    largest_layer = False

    def is_ggml_quantized(self, *, weight=None, bias=None):
        if weight is None:
            weight = getattr(self, "weight", None)
        if bias is None:
            bias = getattr(self, "bias", None)
        return is_quantized(weight) or is_quantized(bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        weight = state_dict.get(f"{prefix}weight")
        bias = state_dict.get(f"{prefix}bias")
        if self.is_ggml_quantized(weight=weight, bias=bias) or isinstance(self, torch.nn.Linear):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if isinstance(self, torch.nn.Embedding) and getattr(self, "weight", None) is not None and self.weight.shape[0] >= (64 * 1024):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def ggml_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        prefix_len = len(prefix)
        for k, v in state_dict.items():
            sub = k[prefix_len:]
            if sub == "weight":
                self.weight = torch.nn.Parameter(v, requires_grad=False)
            elif sub == "bias" and v is not None:
                self.bias = torch.nn.Parameter(v, requires_grad=False)
            else:
                unexpected_keys.append(k)

        if getattr(self, "weight", None) is None and isinstance(self, torch.nn.Linear):
            v = torch.zeros(self.out_features, self.in_features)
            self.weight = torch.nn.Parameter(v, requires_grad=False)
            missing_keys.append(prefix + "weight")

        if getattr(getattr(self, "weight", None), "is_largest_weight", False):
            self.largest_layer = True

    def _save_to_state_dict(self, *args, **kwargs):
        if self.is_ggml_quantized():
            return self.ggml_save_to_state_dict(*args, **kwargs)
        return super()._save_to_state_dict(*args, **kwargs)

    def ggml_save_to_state_dict(self, destination, prefix, keep_vars):
        weight = torch.zeros_like(self.weight, device=torch.device("meta"))
        destination[prefix + "weight"] = weight
        if getattr(self, "bias", None) is not None:
            destination[prefix + "bias"] = torch.zeros_like(self.bias, device=torch.device("meta"))
        if self.largest_layer:
            shape = getattr(self.weight, "tensor_shape", self.weight.shape)
            dtype = self.dequant_dtype if self.dequant_dtype and self.dequant_dtype != "target" else torch.float16
            destination[prefix + "temp.weight"] = torch.empty(*shape, device=torch.device("meta"), dtype=dtype)

    def get_weight(self, tensor, dtype):
        if tensor is None:
            return None
        patch_list = []
        last_key = ""
        device = tensor.device
        for patches, key in getattr(tensor, "patches", []):
            patch_list += _move_patch_to_device(patches, device)
            last_key = key

        weight = dequantize_tensor(tensor, dtype, self.dequant_dtype)
        if isinstance(weight, BuiltinGGMLTensor):
            weight = torch.Tensor(weight)

        if patch_list:
            if self.patch_dtype is None:
                weight = comfy.lora.calculate_weight(patch_list, weight, last_key)
            else:
                patch_dt = dtype if self.patch_dtype == "target" else self.patch_dtype
                weight = comfy.lora.calculate_weight(patch_list, weight, last_key, patch_dt)
        return weight

    @_torch_compiler_disable()
    def cast_bias_weight(self, input=None, dtype=None, device=None, bias_dtype=None):
        if input is not None:
            if dtype is None:
                dtype = getattr(input, "dtype", torch.float32)
            if bias_dtype is None:
                bias_dtype = dtype
            if device is None:
                device = input.device

        bias = None
        non_blocking = comfy.model_management.device_supports_non_blocking(device)
        if getattr(self, "bias", None) is not None:
            bias_src = self.bias if self.bias.device == device else self.bias.to(device)
            bias = self.get_weight(bias_src, dtype)
            if bias.dtype != bias_dtype or bias.device != device:
                bias = comfy.ops.cast_to(bias, bias_dtype, device, non_blocking=non_blocking, copy=False)

        weight_src = self.weight if self.weight.device == device else self.weight.to(device)
        weight = self.get_weight(weight_src, dtype)
        if weight.dtype != dtype or weight.device != device:
            weight = comfy.ops.cast_to(weight, dtype, device, non_blocking=non_blocking, copy=False)
        return weight, bias

    def forward_comfy_cast_weights(self, input, *args, **kwargs):
        if self.is_ggml_quantized():
            out = self.forward_ggml_cast_weights(input, *args, **kwargs)
        else:
            out = super().forward_comfy_cast_weights(input, *args, **kwargs)
        if isinstance(out, BuiltinGGMLTensor):
            out = torch.Tensor(out)
        return out

    def forward_ggml_cast_weights(self, input, *args, **kwargs):
        raise NotImplementedError


class BuiltinGGMLOps(comfy.ops.manual_cast):
    """全算子实时反量化 Ops（支持 Linear / Conv1d~3d / Embedding / LayerNorm / GroupNorm / RMSNorm）。"""

    class Linear(_BuiltinGGMLLayer, comfy.ops.manual_cast.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            torch.nn.Module.__init__(self)
            self.in_features = in_features
            self.out_features = out_features
            self.weight = None
            self.bias = None

        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.linear(input, weight, bias)

    class Conv1d(_BuiltinGGMLLayer, comfy.ops.manual_cast.Conv1d):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return self._conv_forward(input, weight, bias)

    class Conv2d(_BuiltinGGMLLayer, comfy.ops.manual_cast.Conv2d):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return self._conv_forward(input, weight, bias)

    class Conv3d(_BuiltinGGMLLayer, comfy.ops.manual_cast.Conv3d):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return self._conv_forward(input, weight, bias)

    class ConvTranspose1d(_BuiltinGGMLLayer, comfy.ops.manual_cast.ConvTranspose1d):
        def forward_ggml_cast_weights(self, input, output_size=None):
            num_spatial_dims = 1
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size, num_spatial_dims, self.dilation
            )
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.conv_transpose1d(
                input, weight, bias, self.stride, self.padding, output_padding, self.groups, self.dilation
            )

    class ConvTranspose2d(_BuiltinGGMLLayer, comfy.ops.manual_cast.ConvTranspose2d):
        def forward_ggml_cast_weights(self, input, output_size=None):
            num_spatial_dims = 2
            output_padding = self._output_padding(
                input, output_size, self.stride, self.padding, self.kernel_size, num_spatial_dims, self.dilation
            )
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.conv_transpose2d(
                input, weight, bias, self.stride, self.padding, output_padding, self.groups, self.dilation
            )

    class Embedding(_BuiltinGGMLLayer, comfy.ops.manual_cast.Embedding):
        def forward_ggml_cast_weights(self, input, out_dtype=None):
            output_dtype = out_dtype
            if self.weight.dtype in (torch.float16, torch.bfloat16):
                out_dtype = None
            weight, _bias = self.cast_bias_weight(device=input.device, dtype=out_dtype)
            return torch.nn.functional.embedding(
                input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
            ).to(dtype=output_dtype)

    class LayerNorm(_BuiltinGGMLLayer, comfy.ops.manual_cast.LayerNorm):
        def forward_ggml_cast_weights(self, input):
            if self.weight is None:
                return super().forward_comfy_cast_weights(input)
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.layer_norm(input, self.normalized_shape, weight, bias, self.eps)

    class GroupNorm(_BuiltinGGMLLayer, comfy.ops.manual_cast.GroupNorm):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.group_norm(input, self.num_groups, weight, bias, self.eps)


if hasattr(comfy.ops.manual_cast, "RMSNorm"):
    class _BuiltinRMSNorm(_BuiltinGGMLLayer, comfy.ops.manual_cast.RMSNorm):
        def forward_ggml_cast_weights(self, input):
            if self.weight is None:
                return super().forward_comfy_cast_weights(input)
            weight, _bias = self.cast_bias_weight(input)
            return torch.nn.functional.rms_norm(input, self.normalized_shape, weight, self.eps)

    BuiltinGGMLOps.RMSNorm = _BuiltinRMSNorm


class BuiltinGGUFModelPatcher(comfy.model_patcher.ModelPatcher):
    """兼容量化权重的 ModelPatcher：支持 LoRA 实时补丁叠加、按层低显存加载与 mmap 释放。"""

    patch_on_device = False
    mmap_released = False
    named_modules_to_munmap = {}

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False):
        if key not in self.patches:
            return
        weight = comfy.utils.get_attr(self.model, key)
        patches = self.patches[key]
        if is_quantized(weight):
            out_weight = weight.to(device_to)
            patches = _move_patch_to_device(patches, self.load_device if self.patch_on_device else self.offload_device)
            out_weight.patches = [(patches, key)]
        else:
            inplace_update = self.weight_inplace_update or inplace_update
            if key not in self.backup:
                self.backup[key] = collections.namedtuple("Dimension", ["weight", "inplace_update"])(
                    weight.to(device=self.offload_device, copy=inplace_update), inplace_update
                )
            if device_to is not None:
                temp_weight = comfy.model_management.cast_to_device(weight, device_to, torch.float32, copy=True)
            else:
                temp_weight = weight.to(torch.float32, copy=True)
            out_weight = comfy.lora.calculate_weight(patches, temp_weight, key)
            out_weight = comfy.float.stochastic_rounding(out_weight, weight.dtype)

        if inplace_update:
            comfy.utils.copy_to_param(self.model, key, out_weight)
        else:
            comfy.utils.set_attr_param(self.model, key, out_weight)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            for p in self.model.parameters():
                if is_torch_compatible(p):
                    continue
                if len(getattr(p, "patches", [])) > 0:
                    p.patches = []
        return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)

    def pin_weight_to_device(self, key):
        op_key = key.rsplit(".", 1)[0]
        if not self.mmap_released and op_key in self.named_modules_to_munmap:
            self.named_modules_to_munmap[op_key].to(self.load_device).to(self.offload_device)
            del self.named_modules_to_munmap[op_key]
        super().pin_weight_to_device(key)

    def load(self, *args, force_patch_weights=False, **kwargs):
        if not self.mmap_released:
            self.named_modules_to_munmap = dict(self.model.named_modules())
        super().load(*args, force_patch_weights=True, **kwargs)
        if not self.mmap_released:
            linked = []
            if kwargs.get("lowvram_model_memory", 0) > 0:
                for n, m in self.named_modules_to_munmap.items():
                    if hasattr(m, "weight") and getattr(m.weight, "device", None) == self.offload_device:
                        linked.append((n, m))
                        continue
                    if hasattr(m, "bias") and getattr(m.bias, "device", None) == self.offload_device:
                        linked.append((n, m))
                        continue
            if linked and self.load_device != self.offload_device:
                for _n, m in linked:
                    m.to(self.load_device).to(self.offload_device)
            self.mmap_released = True
            self.named_modules_to_munmap = {}

    def clone(self, *args, **kwargs):
        src_cls = self.__class__
        self.__class__ = BuiltinGGUFModelPatcher
        n = super().clone(*args, **kwargs)
        n.__class__ = BuiltinGGUFModelPatcher
        self.__class__ = src_cls
        n.patch_on_device = getattr(self, "patch_on_device", False)
        n.mmap_released = getattr(self, "mmap_released", False)
        if src_cls != BuiltinGGUFModelPatcher:
            n.size = 0
        return n


# ==============================================================================
# 4. 全架构 GGUF 读取器（无白名单封杀 + MiniMax-H3 Buffer 保护 + CLIP 重映射）
# ==============================================================================
_FP32_BUFFER_SUFFIXES = (
    "adaln_t_table",
    "inv_freq",
    ".freqs_cis",
    "rope.freqs",
)

_T5_SD_MAP = {
    "enc.": "encoder.",
    ".blk.": ".block.",
    "token_embd": "shared",
    "output_norm": "final_layer_norm",
    "attn_q": "layer.0.SelfAttention.q",
    "attn_k": "layer.0.SelfAttention.k",
    "attn_v": "layer.0.SelfAttention.v",
    "attn_o": "layer.0.SelfAttention.o",
    "attn_norm": "layer.0.layer_norm",
    "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
    "ffn_up": "layer.1.DenseReluDense.wi_1",
    "ffn_down": "layer.1.DenseReluDense.wo",
    "ffn_gate": "layer.1.DenseReluDense.wi_0",
    "ffn_norm": "layer.1.layer_norm",
}

_LLAMA_SD_MAP = {
    "blk.": "model.layers.",
    "attn_norm": "input_layernorm",
    "attn_q_norm.": "self_attn.q_norm.",
    "attn_k_norm.": "self_attn.k_norm.",
    "attn_v_norm.": "self_attn.v_norm.",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_norm": "post_attention_layernorm",
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output.weight": "lm_head.weight",
}

_GEMMA3_SD_MAP = dict(_LLAMA_SD_MAP)
_GEMMA3_SD_MAP.update({
    "ffn_norm": "pre_feedforward_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "post_attention_norm": "post_attention_layernorm",
})

_CLIP_VISION_SD_MAP = {
    "mm.": "visual.merger.mlp.",
    "v.post_ln.": "visual.merger.ln_q.",
    "v.patch_embd": "visual.patch_embed.proj",
    "v.blk.": "visual.blocks.",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "attn_out.": "attn.proj.",
    "ln1.": "norm1.",
    "ln2.": "norm2.",
}


def _get_orig_shape(reader, tensor_name, gguf):
    field = reader.get_field(f"comfy.gguf.orig_shape.{tensor_name}")
    if field is None:
        return None
    if len(field.types) != 2 or field.types[0] != gguf.GGUFValueType.ARRAY or field.types[1] != gguf.GGUFValueType.INT32:
        return None
    return torch.Size(tuple(int(field.parts[part_idx][0]) for part_idx in field.data))


def _get_field(reader, field_name, field_type, gguf):
    field = reader.get_field(field_name)
    if field is None:
        return None
    if field_type is str:
        if len(field.types) != 1 or field.types[0] != gguf.GGUFValueType.STRING:
            return None
        return str(field.parts[field.data[-1]], encoding="utf-8")
    if field_type in (int, float, bool):
        return field_type(field.parts[field.data[-1]].item())
    return None


def _get_list_field(reader, field_name, field_type):
    field = reader.get_field(field_name)
    if field is None:
        return None
    if field_type is str:
        return tuple(str(field.parts[part_idx], encoding="utf-8") for part_idx in field.data)
    if field_type in (int, float, bool):
        return tuple(field_type(field.parts[part_idx][0]) for part_idx in field.data)
    return None


def _get_gguf_metadata(reader, gguf):
    metadata = {}
    for field_name in reader.fields:
        try:
            field = reader.get_field(field_name)
            if len(field.types) == 1:
                t0 = field.types[0]
                if t0 == gguf.GGUFValueType.STRING:
                    metadata[field_name] = str(field.parts[field.data[-1]], "utf-8")
                elif t0 == gguf.GGUFValueType.INT32:
                    metadata[field_name] = int(field.parts[field.data[-1]])
                elif t0 == gguf.GGUFValueType.F32:
                    metadata[field_name] = float(field.parts[field.data[-1]])
                elif t0 == gguf.GGUFValueType.BOOL:
                    metadata[field_name] = bool(field.parts[field.data[-1]])
        except Exception:
            continue
    return metadata


def _needs_fp32_buffer(key):
    low = key.lower()
    return any(low == s or low.endswith("." + s) or low.endswith(s) for s in _FP32_BUFFER_SUFFIXES)


def read_gguf_state_dict(path, handle_prefix="model.diffusion_model."):
    """无架构白名单拦截地读取任意 .gguf 文件的 state_dict 与元数据。"""
    gguf = _require_gguf()
    reader = gguf.GGUFReader(path)

    has_prefix = False
    if handle_prefix is not None:
        prefix_len = len(handle_prefix)
        tensor_names = {t.name for t in reader.tensors}
        has_prefix = any(s.startswith(handle_prefix) for s in tensor_names)

    tensors = []
    for tensor in reader.tensors:
        sd_key = tensor.name
        if has_prefix:
            if not sd_key.startswith(handle_prefix):
                continue
            sd_key = sd_key[prefix_len:]
        tensors.append((sd_key, tensor))

    arch_str = _get_field(reader, "general.architecture", str, gguf)
    compat = "sd.cpp" if arch_str is None else (arch_str if arch_str in ("pig", "cow") else None)

    state_dict = {}
    qtype_dict = {}
    f_types = {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}
    bf16_type = gguf.GGMLQuantizationType.BF16

    for sd_key, tensor in tensors:
        tensor_name = tensor.name
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            torch_tensor = torch.from_numpy(tensor.data)

        shape = _get_orig_shape(reader, tensor_name, gguf)
        if shape is None:
            shape = torch.Size(tuple(int(v) for v in reversed(tensor.shape)))
            if compat == "sd.cpp" and any(tensor_name.endswith(x) for x in (".proj_in.weight", ".proj_out.weight")):
                while len(shape) > 2 and shape[-1] == 1:
                    shape = shape[:-1]

        if tensor.tensor_type in f_types:
            torch_tensor = torch_tensor.view(*shape)
        elif tensor.tensor_type == bf16_type:
            # GGUF 的 BF16 字节布局与 PyTorch 原生 bfloat16 完全一致，直接零拷贝视图
            torch_tensor = torch_tensor.view(torch.bfloat16).view(*shape)

        gt = BuiltinGGMLTensor(torch_tensor, tensor_type=tensor.tensor_type, tensor_shape=shape)

        # 关键保护：
        # 1) MiniMax-H3 等模型的 adaln_t_table / inv_freq 等 buffer 必须是原生 float32 Tensor
        # 2) 所有 1D 及以下张量（如 norm/bias）遇到 BF16 或量化类型直接解为原生 float32 Tensor
        # 3) 2D 及以上原生 BF16 权重直接存为原生 torch.bfloat16，推理时零反量化开销
        if _needs_fp32_buffer(sd_key):
            state_dict[sd_key] = torch.Tensor(dequantize_tensor(gt, dtype=torch.float32))
        elif len(shape) <= 1 and tensor.tensor_type not in f_types:
            state_dict[sd_key] = torch.Tensor(dequantize_tensor(gt, dtype=torch.float32))
        elif tensor.tensor_type == bf16_type:
            state_dict[sd_key] = torch_tensor
        else:
            state_dict[sd_key] = gt

        t_str = getattr(tensor.tensor_type, "name", repr(tensor.tensor_type))
        qtype_dict[t_str] = qtype_dict.get(t_str, 0) + 1

    qsd = {k: v for k, v in state_dict.items() if is_quantized(v)}
    if qsd:
        max_key = max(qsd.keys(), key=lambda k: qsd[k].numel())
        state_dict[max_key].is_largest_weight = True

    metadata = _get_gguf_metadata(reader, gguf)
    print(
        f"[万能模型中枢] 📦 内置 GGUF 解析完成（架构={arch_str or 'auto'}）："
        + ", ".join(f"{k}({v})" for k, v in qtype_dict.items())
    )
    return state_dict, {"arch_str": arch_str, "metadata": metadata}


def _sd_map_replace(raw_sd, key_map):
    out = {}
    for k, v in raw_sd.items():
        nk = k
        for s, d in key_map.items():
            nk = nk.replace(s, d)
        out[nk] = v
    return out


def _llama_permute(raw_sd, n_head, n_head_kv):
    def _perm(x, h):
        return x.reshape(h, x.shape[0] // h // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)
    out = {}
    for k, v in raw_sd.items():
        if k.endswith(("q_proj.weight", "q_proj.bias")):
            v.data = _perm(v.data, n_head)
        elif k.endswith(("k_proj.weight", "k_proj.bias")):
            v.data = _perm(v.data, n_head_kv)
        out[k] = v
    return out


def _gemma3_norm_corrections(sd):
    patterns = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "model.norm.weight",
    )
    for key in list(sd.keys()):
        if any(p in key for p in patterns):
            if is_quantized(sd[key]):
                sd[key] = dequantize_tensor(sd[key], dtype=torch.float32) - 1.0
            else:
                sd[key] = sd[key].float() - 1.0
    return sd


def _strip_quant_suffix(name):
    match = re.search(r"[-_]?(?:ud-)?i?q[0-9]_[a-z0-9_\-]{1,8}$", name, re.IGNORECASE)
    return name[:match.start()] if match else name


def _load_matching_mmproj(path):
    tenc_fname = os.path.basename(path)
    tenc = _strip_quant_suffix(os.path.splitext(tenc_fname)[0].lower())
    root = os.path.dirname(path)
    targets = []
    try:
        for fn in os.listdir(root):
            name, ext = os.path.splitext(fn)
            if ext.lower() == ".gguf" and "mmproj" in name.lower() and tenc in name.lower():
                targets.append(fn)
    except Exception:
        return {}
    if not targets:
        return {}

    vsd, _ = read_gguf_state_dict(os.path.join(root, targets[0]), handle_prefix=None)
    if "v.patch_embd.weight.1" in vsd:
        w1 = dequantize_tensor(vsd.pop("v.patch_embd.weight"), dtype=torch.float32)
        w2 = dequantize_tensor(vsd.pop("v.patch_embd.weight.1"), dtype=torch.float32)
        vsd["v.patch_embd.weight"] = torch.stack([w1, w2], dim=2)
    vsd = _sd_map_replace(vsd, _CLIP_VISION_SD_MAP)

    if "visual.blocks.0.attn_q.weight" in vsd:
        attns = {}
        for k, v in list(vsd.items()):
            if any(x in k for x in ("attn_q", "attn_k", "attn_v")):
                k_attn, k_name = k.rsplit(".attn_", 1)
                k_attn += ".attn.qkv." + k_name.split(".")[-1]
                attns.setdefault(k_attn, {})[k_name] = dequantize_tensor(
                    v, dtype=(torch.bfloat16 if is_quantized(v) else torch.float16)
                )
        for k, v in attns.items():
            suffix = k.split(".")[-1]
            if f"q.{suffix}" in v and f"k.{suffix}" in v and f"v.{suffix}" in v:
                vsd[k] = torch.cat([v[f"q.{suffix}"], v[f"k.{suffix}"], v[f"v.{suffix}"]], dim=0)
    return vsd


def _build_spiece_t5_tokenizer(path, temb_shape, gguf):
    from sentencepiece import sentencepiece_model_pb2 as spm_model
    spm = spm_model.ModelProto()
    reader = gguf.GGUFReader(path)
    if _get_field(reader, "tokenizer.ggml.model", str, gguf) != "t5" or temb_shape != (256384, 4096):
        return None
    spm.normalizer_spec.add_dummy_prefix = bool(_get_field(reader, "tokenizer.ggml.add_space_prefix", bool, gguf))
    spm.normalizer_spec.remove_extra_whitespaces = bool(_get_field(reader, "tokenizer.ggml.remove_extra_whitespaces", bool, gguf))
    tokens = _get_list_field(reader, "tokenizer.ggml.tokens", str) or ()
    scores = _get_list_field(reader, "tokenizer.ggml.scores", float) or ()
    toktypes = _get_list_field(reader, "tokenizer.ggml.token_type", int) or ()
    for token, score, toktype in zip(tokens, scores, toktypes):
        piece = spm.SentencePiece()
        piece.piece = token
        piece.score = score
        piece.type = toktype
        spm.pieces.append(piece)
    spm.trainer_spec.byte_fallback = True
    spm.trainer_spec.vocab_size = len(tokens)
    spm.trainer_spec.max_sentence_length = 4096
    spm.trainer_spec.eos_id = _get_field(reader, "tokenizer.ggml.eos_token_id", int, gguf) or 1
    spm.trainer_spec.pad_id = _get_field(reader, "tokenizer.ggml.padding_token_id", int, gguf) or 0
    return torch.ByteTensor(list(spm.SerializeToString()))


def _build_spiece_gemma3_tokenizer(path, gguf):
    from sentencepiece import sentencepiece_model_pb2 as spm_model
    spm = spm_model.ModelProto()
    reader = gguf.GGUFReader(path)
    spm.normalizer_spec.name = "identity"
    spm.normalizer_spec.add_dummy_prefix = False
    spm.trainer_spec.model_type = 2
    spm.trainer_spec.input_format = "tsv"
    spm.trainer_spec.byte_fallback = True
    spm.trainer_spec.max_sentence_length = 4192
    spm.trainer_spec.bos_piece = "<bos>"
    tokens = _get_list_field(reader, "tokenizer.ggml.tokens", str)
    scores = _get_list_field(reader, "tokenizer.ggml.scores", float)
    toktypes = _get_list_field(reader, "tokenizer.ggml.token_type", int)
    if not tokens or not scores or not toktypes:
        return None
    for idx in range(len(tokens)):
        piece = spm.SentencePiece()
        piece.piece = tokens[idx]
        if idx == 3:
            piece.type = 2
            piece.score = 0.0
        else:
            piece.type = toktypes[idx]
            piece.score = scores[idx]
        spm.pieces.append(piece)
    spm.trainer_spec.vocab_size = len(spm.pieces)
    return torch.ByteTensor(list(spm.SerializeToString()))


def _build_tekken_tokenizer(path, temb_shape, gguf):
    import base64
    import json
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    reader = gguf.GGUFReader(path)
    if _get_field(reader, "tokenizer.ggml.model", str, gguf) != "gpt2" or temb_shape != (131072, 5120):
        return None
    data = {
        "config": {"num_vocab_tokens": 150000, "default_vocab_size": 131072},
        "vocab": [],
        "special_tokens": [],
    }
    tokens = _get_list_field(reader, "tokenizer.ggml.tokens", str) or ()
    toktypes = _get_list_field(reader, "tokenizer.ggml.token_type", int) or ()
    decoder = {v: k for k, v in bytes_to_unicode().items()}
    for idx, (token, toktype) in enumerate(zip(tokens, toktypes)):
        if toktype == 3:
            data["special_tokens"].append({"rank": idx, "token_str": token, "is_control": True})
        else:
            raw_bytes = bytes([decoder[ch] for ch in token])
            data["vocab"].append({
                "rank": len(data["vocab"]),
                "token_bytes": base64.b64encode(raw_bytes).decode("ascii"),
                "token_str": raw_bytes.decode("utf-8", errors="replace"),
            })
    return torch.ByteTensor(list(json.dumps(data).encode("utf-8")))


def read_gguf_clip_state_dict(path):
    """读取任意文本编码器 .gguf（支持 T5 / LLaMA / Mistral / Qwen2 / Qwen3 / Qwen3VL / Gemma3 / MiniMax）。"""
    gguf = _require_gguf()
    sd, extra = read_gguf_state_dict(path, handle_prefix=None)
    arch = str(extra.get("arch_str") or "").lower()

    if arch in ("t5", "t5encoder"):
        temb_key = "token_embd.weight"
        if temb_key in sd and sd[temb_key].shape == (256384, 4096):
            try:
                tok = _build_spiece_t5_tokenizer(path, sd[temb_key].shape, gguf)
                if tok is not None:
                    sd["spiece_model"] = tok
            except Exception as exc:
                logging.warning(f"[万能模型中枢·GGUF] T5 tokenizer 重建跳过: {exc}")
            sd[temb_key] = dequantize_tensor(sd[temb_key], dtype=torch.float16)
        sd = _sd_map_replace(sd, _T5_SD_MAP)
    elif arch in ("llama", "mistral", "qwen2", "qwen2vl", "qwen3", "qwen3vl", "gemma2", "gemma3", "minimax"):
        temb_key = "token_embd.weight"
        if temb_key in sd and sd[temb_key].shape[0] >= (64 * 1024):
            try:
                if arch in ("llama", "mistral") and sd[temb_key].shape == (131072, 5120):
                    tok = _build_tekken_tokenizer(path, sd[temb_key].shape, gguf)
                    if tok is not None:
                        sd["tekken_model"] = tok
                elif arch == "gemma3":
                    tok = _build_spiece_gemma3_tokenizer(path, gguf)
                    if tok is not None:
                        sd["spiece_model"] = tok
            except Exception as exc:
                logging.warning(f"[万能模型中枢·GGUF] tokenizer 重建跳过: {exc}")
            sd[temb_key] = dequantize_tensor(sd[temb_key], dtype=torch.float16)
        if arch == "gemma3":
            sd = _sd_map_replace(sd, _GEMMA3_SD_MAP)
            sd = _gemma3_norm_corrections(sd)
        else:
            sd = _sd_map_replace(sd, _LLAMA_SD_MAP)
        if arch == "llama":
            sd = _llama_permute(sd, 32, 8)
        if arch in ("qwen2vl", "qwen3vl"):
            vsd = _load_matching_mmproj(path)
            if vsd:
                sd.update(vsd)
    return sd


# ==============================================================================
# 5. 对外主入口：加载任意架构 GGUF UNet/DiT 与 GGUF CLIP
# ==============================================================================
def load_builtin_gguf_unet(file_name):
    """独立加载任意架构的 .gguf UNet / DiT（含 MiniMax-H3），无需 ComfyUI-GGUF 插件。"""
    unet_path = resolve_builtin_gguf_path("unet", file_name)
    if not unet_path:
        raise FileNotFoundError(f"未找到 GGUF 底模文件：{file_name}")

    sd, extra = read_gguf_state_dict(unet_path, handle_prefix="model.diffusion_model.")
    ops = BuiltinGGMLOps()

    kwargs = {}
    valid_params = inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters
    if "metadata" in valid_params and extra.get("metadata"):
        kwargs["metadata"] = extra["metadata"]

    model = comfy.sd.load_diffusion_model_state_dict(
        sd,
        model_options={"custom_operations": ops},
        **kwargs,
    )
    if model is None:
        raise RuntimeError(
            f"ComfyUI 未能识别该 GGUF 模型的网络架构：{file_name}。\n"
            "请确认您的 ComfyUI 内核版本已支持该模型架构，或检查文件是否下载完整。"
        )
    model = BuiltinGGUFModelPatcher.clone(model)
    model.patch_on_device = False
    return model


def load_builtin_gguf_clip(file_name, clip_type="stable_diffusion", device="default"):
    """独立加载任意架构的 .gguf CLIP / 文本编码器，无需 ComfyUI-GGUF 插件。"""
    clip_path = resolve_builtin_gguf_path("clip", file_name)
    if not clip_path:
        raise FileNotFoundError(f"未找到 GGUF 文本编码器文件：{file_name}")

    sd = read_gguf_clip_state_dict(clip_path)
    resolved_enum = getattr(
        comfy.sd.CLIPType,
        str(clip_type or "stable_diffusion").upper(),
        comfy.sd.CLIPType.STABLE_DIFFUSION,
    )
    model_options = {
        "custom_operations": BuiltinGGMLOps,
        "initial_device": (
            torch.device("cpu")
            if device == "cpu"
            else comfy.model_management.text_encoder_offload_device()
        ),
    }
    if device == "cpu":
        model_options["load_device"] = torch.device("cpu")
        model_options["offload_device"] = torch.device("cpu")

    clip = comfy.sd.load_text_encoder_state_dicts(
        clip_type=resolved_enum,
        state_dicts=[sd],
        model_options=model_options,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    if clip is not None and getattr(clip, "patcher", None) is not None:
        clip.patcher = BuiltinGGUFModelPatcher.clone(clip.patcher)
        if device == "cpu":
            clip.patcher.load_device = torch.device("cpu")
            clip.patcher.offload_device = torch.device("cpu")
    return clip
