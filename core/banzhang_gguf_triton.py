# -*- coding: utf-8 -*-
"""
⚡ 内置 Triton 融合 GGUF 反量化加速核（core/banzhang_gguf_triton.py）
================================================================================
零 C++ 编译、按需懒加载的 Triton GPU 融合反量化引擎：
  - 支持最高频的 4 种 GGML 量化格式：Q8_0 / Q6_K / Q5_K / Q4_K；
  - 单次 GPU 核完成字节解包 + 缩放反量化 + 目标精度（BF16/FP16/FP32）直出，
    免除纯 PyTorch 路径的多次切片、移位与中间显存读写；
  - 顶层零 triton 硬导入（符合 Python 兼容自检），未安装 triton 或非 CUDA 设备
    时自动静默回退至纯 PyTorch 反量化路径，绝不报错中断。
================================================================================
"""

import logging
import torch


_TRITON_STATE = None  # None=未探测, False=不可用, dict=可用核表
tl = None  # 延迟填充，供 @triton.jit 编译期在模块全局命名空间解析 tl.constexpr


def _init_triton_kernels():
    """延迟探测 Triton 并构建 Q8_0 / Q6_K / Q5_K / Q4_K 融合反量化核。"""
    global _TRITON_STATE, tl
    if _TRITON_STATE is not None:
        return _TRITON_STATE if _TRITON_STATE is not False else None

    try:
        import triton
        import triton.language as _tl
        tl = _tl
    except Exception:
        _TRITON_STATE = False
        return None

    @triton.jit
    def _dequant_q8_0_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks

        # 每个 Q8_0 块占 34 字节：[0..1] fp16 scale, [2..33] 32 个 int8
        base = blk_ids.to(tl.int64) * 34
        b0 = tl.load(src_ptr + base, mask=blk_mask, other=0).to(tl.uint16)
        b1 = tl.load(src_ptr + base + 1, mask=blk_mask, other=0).to(tl.uint16)
        d = (b0 | (b1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem_offs = tl.arange(0, 32)
        src_offs = base[:, None] + 2 + elem_offs[None, :]
        q_u8 = tl.load(src_ptr + src_offs, mask=blk_mask[:, None], other=0)
        q_f32 = q_u8.to(tl.int8, bitcast=True).to(tl.float32)

        out = d[:, None] * q_f32
        dst_offs = blk_ids.to(tl.int64)[:, None] * 32 + elem_offs[None, :]
        tl.store(dst_ptr + dst_offs, out, mask=blk_mask[:, None])

    @triton.jit
    def _dequant_q4_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
    ):
        # 每个 program 处理 1 个 Q4_K 块（144 字节 -> 256 个元素）
        pid = tl.program_id(0)
        if pid >= n_blocks:
            return
        base = pid.to(tl.int64) * 144

        # 读取 fp16 d 和 dmin
        d0 = tl.load(src_ptr + base).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 1).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        m0 = tl.load(src_ptr + base + 2).to(tl.uint16)
        m1 = tl.load(src_ptr + base + 3).to(tl.uint16)
        dmin = (m0 | (m1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        # 256 个输出元素并行计算
        elem = tl.arange(0, 256)
        sb = elem >> 5  # sub-block index: 0..7
        pos = elem & 31  # sub-block 内偏移: 0..31

        # 12 字节 scales 解码（前 4 个 sub-block 与后 4 个 sub-block 位打包不同）
        sb_lo = sb & 3
        s_d = tl.load(src_ptr + base + 4 + sb_lo).to(tl.int32)
        s_m = tl.load(src_ptr + base + 8 + sb_lo).to(tl.int32)
        s_md = tl.load(src_ptr + base + 12 + sb_lo).to(tl.int32)

        is_hi = sb >= 4
        sc = tl.where(is_hi, (s_md & 0x0F) | ((s_d >> 2) & 0x30), s_d & 0x3F).to(tl.float32)
        mn = tl.where(is_hi, (s_md >> 4) | ((s_m >> 2) & 0x30), s_m & 0x3F).to(tl.float32)

        # qs 128 字节：每 32 字节存相邻两个 sub-block 的低 4 位与高 4 位
        qs_idx = (sb >> 1) * 32 + pos
        qs_byte = tl.load(src_ptr + base + 16 + qs_idx).to(tl.int32)
        q_shift = (sb & 1) * 4
        q_val = ((qs_byte >> q_shift) & 0x0F).to(tl.float32)

        out = (d * sc) * q_val - (dmin * mn)
        tl.store(dst_ptr + pid.to(tl.int64) * 256 + elem, out)

    @triton.jit
    def _dequant_q5_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
    ):
        # 每个 program 处理 1 个 Q5_K 块（176 字节 -> 256 个元素）
        pid = tl.program_id(0)
        if pid >= n_blocks:
            return
        base = pid.to(tl.int64) * 176

        d0 = tl.load(src_ptr + base).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 1).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        m0 = tl.load(src_ptr + base + 2).to(tl.uint16)
        m1 = tl.load(src_ptr + base + 3).to(tl.uint16)
        dmin = (m0 | (m1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 256)
        sb = elem >> 5
        pos = elem & 31

        sb_lo = sb & 3
        s_d = tl.load(src_ptr + base + 4 + sb_lo).to(tl.int32)
        s_m = tl.load(src_ptr + base + 8 + sb_lo).to(tl.int32)
        s_md = tl.load(src_ptr + base + 12 + sb_lo).to(tl.int32)

        is_hi = sb >= 4
        sc = tl.where(is_hi, (s_md & 0x0F) | ((s_d >> 2) & 0x30), s_d & 0x3F).to(tl.float32)
        mn = tl.where(is_hi, (s_md >> 4) | ((s_m >> 2) & 0x30), s_m & 0x3F).to(tl.float32)

        # qh: [16..47] 32 字节，每字节第 sb 位为对应 sub-block 的第 5 位
        qh_byte = tl.load(src_ptr + base + 16 + pos).to(tl.int32)
        qh_bit = (qh_byte >> sb) & 1

        # qs: [48..175] 128 字节
        qs_idx = (sb >> 1) * 32 + pos
        qs_byte = tl.load(src_ptr + base + 48 + qs_idx).to(tl.int32)
        q_shift = (sb & 1) * 4
        ql_val = (qs_byte >> q_shift) & 0x0F

        q_val = (ql_val | (qh_bit << 4)).to(tl.float32)
        out = (d * sc) * q_val - (dmin * mn)
        tl.store(dst_ptr + pid.to(tl.int64) * 256 + elem, out)

    @triton.jit
    def _dequant_q6_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
    ):
        # 每个 program 处理 1 个 Q6_K 块（210 字节 -> 256 个元素）
        pid = tl.program_id(0)
        if pid >= n_blocks:
            return
        base = pid.to(tl.int64) * 210

        # d 在块末尾 [208..209]
        d0 = tl.load(src_ptr + base + 208).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 209).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 256)
        half = elem >> 7
        rem = elem & 127

        # ql: [0..127]
        ql_idx = half * 64 + (rem & 63)
        ql_shift = (rem >> 6) * 4
        ql_byte = tl.load(src_ptr + base + ql_idx).to(tl.int32)
        ql_val = (ql_byte >> ql_shift) & 0x0F

        # qh: [128..191]
        qh_idx = half * 32 + (rem & 31)
        qh_shift = (rem >> 5) * 2
        qh_byte = tl.load(src_ptr + base + 128 + qh_idx).to(tl.int32)
        qh_val = (qh_byte >> qh_shift) & 0x03

        q_val = ((ql_val | (qh_val << 4)) - 32).to(tl.float32)

        # scales: [192..207] 16 个有符号 int8
        sc_u8 = tl.load(src_ptr + base + 192 + (elem >> 4))
        sc_f32 = sc_u8.to(tl.int8, bitcast=True).to(tl.float32)

        out = (d * sc_f32) * q_val
        tl.store(dst_ptr + pid.to(tl.int64) * 256 + elem, out)

    _TRITON_STATE = {
        "triton": triton,
        "Q8_0": _dequant_q8_0_kernel,
        "Q4_K": _dequant_q4_k_kernel,
        "Q5_K": _dequant_q5_k_kernel,
        "Q6_K": _dequant_q6_k_kernel,
    }
    return _TRITON_STATE


def has_triton_dequant():
    return _init_triton_kernels() is not None


def try_triton_dequantize(blocks_u8, qtype_name, n_blocks, block_size, oshape, out_dtype):
    """尝试使用 Triton 融合核反量化；不可用或失败时返回 None 以自动回退纯 PyTorch。"""
    global _TRITON_STATE
    if not blocks_u8.is_cuda:
        return None
    kernels = _init_triton_kernels()
    if kernels is None or qtype_name not in kernels:
        return None

    target_dt = out_dtype if out_dtype is not None else torch.float16
    if target_dt not in (torch.float16, torch.bfloat16, torch.float32):
        return None

    try:
        src = blocks_u8.contiguous().view(-1)
        out = torch.empty(n_blocks * block_size, device=src.device, dtype=target_dt)
        kernel = kernels[qtype_name]
        if qtype_name == "Q8_0":
            b_per_prog = 16
            grid = ((n_blocks + b_per_prog - 1) // b_per_prog,)
            kernel[grid](src, out, n_blocks, BLOCKS_PER_PROG=b_per_prog, num_warps=4)
        else:
            grid = (n_blocks,)
            kernel[grid](src, out, n_blocks, num_warps=4)
        return out.view(oshape)
    except Exception as exc:
        logging.warning(f"[万能模型中枢·GGUF] Triton 融合反量化降级回纯 PyTorch（{qtype_name}）: {exc}")
        _TRITON_STATE = False
        return None
