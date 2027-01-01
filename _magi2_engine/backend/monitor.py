"""Lightweight WebSocket events for the embedded MAGI-2 live monitor (zero torch import)."""

from __future__ import annotations

import sys
import threading

_TLS = threading.local()


def set_interceptor(fn) -> None:
    """为当前执行线程挂载监控事件增强器（如全流程剩余时长计算），传 None 解除。"""
    _TLS.interceptor = fn


def gpu_vram_gb() -> tuple[float, float] | tuple[None, None]:
    """Read current/peak CUDA VRAM in GiB only if ``torch`` is already imported."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None, None
    try:
        if not torch.cuda.is_available():
            return None, None
        gib = float(1024**3)
        return (
            round(torch.cuda.memory_allocated() / gib, 2),
            round(torch.cuda.max_memory_allocated() / gib, 2),
        )
    except Exception:
        return None, None


def notify(node_id, **data) -> None:
    """Send one monitor event to the ComfyUI browser that started the run."""
    payload = dict(data, node=str(node_id))
    fn = getattr(_TLS, "interceptor", None)
    if fn is not None and not payload.get("is_studio"):
        try:
            enriched = fn(payload)
            if enriched is None:
                return
            payload = enriched
        except Exception:
            pass
    try:
        from server import PromptServer  # type: ignore

        server = PromptServer.instance
        if server is not None and server.client_id:
            server.send_sync("magi2-live-monitor", payload, server.client_id)
    except Exception:
        return  # disconnected browser or headless test must never interrupt sampling
