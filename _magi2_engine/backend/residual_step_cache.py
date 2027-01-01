# -*- coding: utf-8 -*-
"""
EntroPack 全层残差跳步缓存（CPU BF16 分块卸载版，0 额外显存）。

按 TeaCache / MagCache 公开算法思路独立实现：
- 实算步记录 hidden_out - hidden_in 到单块 CPU BF16 缓冲（复用同一块内存，峰值仅 1x BF16）
- 命中跳步时直接分块累加回 GPU hidden，跳过全部 40 层计算与 SSD 读盘（0 读盘增量）
- 默认关闭（Off (Exact)），仅在用户显式开启且满足条件（>=8 步、免 LoRA、单段、关闭 Grow）时生效
"""

from __future__ import annotations

import math
import torch

MODE_CONSERVATIVE = "Step Cache Conservative"
MODE_FAST = "Step Cache Fast"
VALID_MODES = (MODE_CONSERVATIVE, MODE_FAST)


def build_skip_steps(total_steps: int, mode: str) -> frozenset[int]:
    """返回 0-indexed 的跳步集合。保证首尾关键步始终实算，且 Conservative 绝不连跳。"""
    n = int(total_steps)
    if n < 8:
        return frozenset()

    if mode == MODE_CONSERVATIVE:
        if n == 8:
            # 1-indexed: 跳过第 4、6 步（实算 6/8，省 25%，不连跳）
            return frozenset((3, 5))
        if n < 16:
            # 保持前 3 步与最后 2 步实算，中间隔步跳过（max_skip=1）
            return frozenset(range(3, n - 2, 2))
        # 16 步及以上：保持前 6 步与最后 3 步实算，中间隔步跳过
        # 16 步时为 {6, 8, 10, 12}（1-indexed: 7, 9, 11, 13，实算 12/16）
        return frozenset(range(6, n - 3, 2))

    if mode == MODE_FAST:
        if n == 8:
            # 1-indexed: 跳过第 3、5、6 步（实算 5/8，省 37.5%，max_skip=2）
            return frozenset((2, 4, 5))
        if n < 16:
            # 保持前 3 步与最后 2 步实算，按「跳 2 算 1」调度（max_skip=2）
            skips = []
            i = 3
            while i < n - 2:
                skips.append(i)
                if i + 1 < n - 2:
                    skips.append(i + 1)
                i += 3
            return frozenset(skips)
        # 16 步及以上：保持前 6 步与最后 2 步实算，按「跳 2 算 1」调度（max_skip=2）
        # 16 步时为 {6, 7, 9, 10, 12, 13}（1-indexed: 7, 8, 10, 11, 13, 14，实算 10/16）
        skips = []
        i = 6
        while i < n - 2:
            skips.append(i)
            if i + 1 < n - 2:
                skips.append(i + 1)
            i += 3
        return frozenset(skips)

    return frozenset()


def estimated_ram_bytes(tokens: int, hidden_width: int = 24576) -> int:
    """估算单块 CPU BF16 残差缓冲占用字节数（1x，原地复用不翻倍）。"""
    return max(0, int(tokens)) * int(hidden_width) * 2


def estimated_ram_gb(tokens: int, hidden_width: int = 24576) -> float:
    return estimated_ram_bytes(tokens, hidden_width) / float(1024**3)


def check_eligibility(
    *,
    is_entropack: bool,
    steps: int,
    batch_n: int,
    grow: bool,
    has_lora: bool,
    tokens: int,
    free_ram_gb: float | None = None,
) -> tuple[bool, str]:
    """校验当前任务是否适合启用残差跳步；不适合时返回 (False, 中文原因) 以便温和回退 Exact。"""
    if not is_entropack:
        return False, "残差跳步开关仅面向 EntroPack 模型，已自动切回 Exact 全算模式。"
    if int(steps) < 8:
        return False, f"当前步数 {steps} < 8（如 6 步极速蒸馏 LoRA），不适合跳步，已自动切回 Exact 全算模式。"
    if has_lora:
        return False, "当前已挂载加速 LoRA，不适合跳步（易损画质与口型），已自动切回 Exact 全算模式。"
    if int(batch_n) != 1:
        return False, "残差跳步暂不支持多段并发（batch > 1），已自动切回 Exact 全算模式。"
    if grow:
        return False, "开启「低分起手加速(Grow)」时分辨率中途变化，不适合残差跳步，已自动切回 Exact 全算模式。"
    need_gb = estimated_ram_gb(tokens)
    if free_ram_gb is not None and free_ram_gb < need_gb + 4.5:
        return (
            False,
            f"当前可用内存 {free_ram_gb:.1f} GiB 不足（残差缓冲需 {need_gb:.2f} GiB + 4.5 GiB 安全余量），"
            "已自动切回 Exact 全算模式。",
        )
    return True, ""


class ResidualStepCache:
    """EntroPack 全层（40 层）CPU BF16 残差跳步缓存。"""

    def __init__(self, total_steps: int, mode: str, chunk_rows: int = 2048):
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported residual step cache mode: {mode}")
        self.total_steps = int(total_steps)
        self.mode = mode
        self.chunk_rows = max(256, int(chunk_rows))
        self.skip_steps = build_skip_steps(self.total_steps, self.mode)
        self._buf_cpu: torch.Tensor | None = None
        self._anchor_step: int = -1
        self._capturing_step: int = -1
        self._skipping_step: int = -1
        self._last_norm: float | None = None
        self.skipped_count: int = 0
        self.evaluated_count: int = 0
        self.ratio_history: list[tuple[int, float, float | None]] = []

    def label_cn(self) -> str:
        return "保守保真" if self.mode == MODE_CONSERVATIVE else "均衡提速"

    def will_skip(self, step_idx: int) -> bool:
        """判断是否计划跳过指定 0-indexed 步（仅作上一步预取提示）。"""
        return step_idx in self.skip_steps and (
            self._capturing_step >= 0 or self._anchor_step >= 0
        )

    def plan_summary(self) -> str:
        skip_human = [s + 1 for s in sorted(self.skip_steps)]
        eval_n = self.total_steps - len(skip_human)
        return f"{self.label_cn()}（实算 {eval_n}/{self.total_steps} 步，跳过第 {skip_human} 步）"

    def clear(self) -> None:
        self._buf_cpu = None
        self._anchor_step = -1
        self._capturing_step = -1
        self._skipping_step = -1
        self._last_norm = None

    def is_skipping(self, step_idx: int) -> bool:
        return self._skipping_step == step_idx

    def _ensure_buf(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._buf_cpu is None
            or self._buf_cpu.shape != x.shape
            or self._buf_cpu.dtype != torch.bfloat16
        ):
            self._buf_cpu = torch.empty(x.shape, dtype=torch.bfloat16, device="cpu")
        return self._buf_cpu

    def begin_step(self, step_idx: int, hidden: torch.Tensor) -> bool:
        """在第 0 层进入前调用。返回 True 表示本步跳过全部 40 层（已完成残差累加）。"""
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
            self._skipping_step = -1
            self._capturing_step = -1
            return False

        can_skip = (
            step_idx in self.skip_steps
            and self._buf_cpu is not None
            and self._buf_cpu.shape == hidden.shape
            and self._anchor_step >= 0
        )
        if can_skip:
            self._skipping_step = step_idx
            self._capturing_step = -1
            self.skipped_count += 1
            self._apply_residual_inplace(hidden)
            print(
                f"[MAGI2-EntroPack] 残差跳步 第 {step_idx + 1}/{self.total_steps} 步："
                "跳过全部 40 层（0 读盘，已复用缓存残差）",
                flush=True,
            )
            return True

        self._skipping_step = -1
        # 仅在紧邻跳过步之前的实算步记录 input -> output 残差（省去无关步搬运开销）
        need_capture = (step_idx + 1) in self.skip_steps
        if need_capture:
            # 覆写前先失效锚点，确保若中途 OOM 重试不会误用半写入缓冲
            self._anchor_step = -1
            self._capturing_step = step_idx
            buf = self._ensure_buf(hidden)
            rows = hidden.shape[0]
            for s in range(0, rows, self.chunk_rows):
                e = min(rows, s + self.chunk_rows)
                buf[s:e].copy_(hidden[s:e].detach().to(dtype=torch.bfloat16, device="cpu"))
        else:
            self._capturing_step = -1
        return False

    def end_step(self, step_idx: int, hidden_out: torch.Tensor) -> None:
        """在最后一层输出后调用。原地计算 resid = out - inp 并统计 L2 范数比值。"""
        if self._capturing_step != step_idx or not isinstance(hidden_out, torch.Tensor):
            self.evaluated_count += 1
            return
        self._capturing_step = -1
        buf = self._buf_cpu
        if buf is None or buf.shape != hidden_out.shape:
            self.evaluated_count += 1
            return

        rows = hidden_out.shape[0]
        sq_sum = 0.0
        for s in range(0, rows, self.chunk_rows):
            e = min(rows, s + self.chunk_rows)
            out_cpu = hidden_out[s:e].detach().to(dtype=torch.bfloat16, device="cpu")
            diff = out_cpu.float()
            diff.sub_(buf[s:e].float())
            sq_sum += float((diff * diff).sum().item())
            buf[s:e].copy_(diff.to(dtype=torch.bfloat16))

        norm = math.sqrt(max(0.0, sq_sum))
        ratio = None if (self._last_norm is None or self._last_norm <= 1e-8) else (norm / self._last_norm)
        self._last_norm = norm
        self._anchor_step = step_idx
        self.evaluated_count += 1
        self.ratio_history.append((step_idx + 1, norm, ratio))
        ratio_txt = f"比值={ratio:.3f}" if ratio is not None else "基准步"
        print(
            f"[MAGI2-EntroPack] 残差跳步校准 · 第 {step_idx + 1}/{self.total_steps} 步实算 | "
            f"||Δh||={norm:.2f} ({ratio_txt})",
            flush=True,
        )

    def _apply_residual_inplace(self, hidden: torch.Tensor) -> None:
        """分块把 CPU BF16 残差加回 GPU hidden，峰值额外显存 < 0.1 GiB。"""
        buf = self._buf_cpu
        if buf is None:
            return
        rows = hidden.shape[0]
        dev = hidden.device
        dt = hidden.dtype
        for s in range(0, rows, self.chunk_rows):
            e = min(rows, s + self.chunk_rows)
            delta = buf[s:e].to(device=dev, dtype=dt, non_blocking=False)
            hidden[s:e].add_(delta)
            del delta
