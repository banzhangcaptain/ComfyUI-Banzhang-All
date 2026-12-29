# -*- coding: utf-8 -*-
"""👨‍🏫 班长 3DGS 人像一键重建节点（OpenPersonGS 兼容 · 零编译开箱即用）。

单节点单页极简体验：
- 输入：人像照片（必填，支持本插件白底抠图输出）+ 转体视频（可选，连入 360° 白底转体帧序列）
- 输出：标准 3DGS `.ply` 模型路径 + 零依赖离线 WebGL2 `.html` 预览网页路径
- 配套前端面板：js/banzhang_openpersongs.js
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict

import folder_paths

from ..core import banzhang_openpersongs_engine as _eng

_CATEGORY = "👨‍🏫班长/3DGS重建"
_SAFE_PROJ_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

# 节点运行态缓存（按 node_id 存储实时进度与最新成品 project_id）
_STATE_LOCK = threading.Lock()
_NODE_STATES: Dict[str, Dict[str, Any]] = {}


def _get_output_root() -> Path:
    base = Path(folder_paths.get_output_directory())
    root = base / "banzhang_3dgs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_safe_project_dir(project_id: str) -> Path | None:
    pid = (project_id or "").strip()
    if not pid or not _SAFE_PROJ_RE.match(pid):
        return None
    root = _get_output_root().resolve()
    target = (root / pid).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target


def _set_node_state(node_id: str, payload: Dict[str, Any]) -> None:
    nid = str(node_id or "default")
    with _STATE_LOCK:
        cur = dict(_NODE_STATES.get(nid) or {})
        cur.update(payload)
        cur["ts"] = time.time()
        _NODE_STATES[nid] = cur


def _get_node_state(node_id: str) -> Dict[str, Any]:
    nid = str(node_id or "default")
    with _STATE_LOCK:
        st = _NODE_STATES.get(nid)
        if st:
            return dict(st)
    return {
        "state": "idle",
        "step_idx": 0,
        "step_name": "等待生成",
        "pct": 0,
        "detail": "连接白底人像或 360° 转体视频，点击执行即可一键生成",
        "project_id": "",
        "ply_path": "",
        "html_path": "",
    }


def _find_latest_project_id() -> str:
    root = _get_output_root()
    latest_pid = ""
    latest_mtime = -1.0
    try:
        for p in root.iterdir():
            if not p.is_dir():
                continue
            meta_f = p / "meta.json"
            if meta_f.exists():
                mt = meta_f.stat().st_mtime
                if mt > latest_mtime:
                    latest_mtime = mt
                    latest_pid = p.name
    except Exception:
        pass
    return latest_pid


class BanZhang_OpenPersonGS:
    """🧊 3DGS 人像一键重建（单节点极简版）。"""

    CATEGORY = _CATEGORY
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("3D 模型 (.ply)", "离线 3D 网页 (.html)")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "portrait_image": ("IMAGE",),
                "config_json": (
                    "STRING",
                    {
                        "default": json.dumps(_eng.DEFAULT_CONFIG, ensure_ascii=False),
                        "multiline": False,
                    },
                ),
            },
            "optional": {
                "turnaround_video": ("IMAGE",),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    def reconstruct(
        self,
        portrait_image,
        config_json: str = "",
        turnaround_video=None,
        unique_id=None,
    ):
        nid = str(unique_id or "default")
        cfg = _eng.parse_config(config_json)
        out_root = _get_output_root()

        def on_progress(info: Dict[str, Any]) -> None:
            _set_node_state(nid, info)

        _set_node_state(nid, {
            "state": "running",
            "step_idx": 1,
            "step_name": "启动 3DGS 重建",
            "pct": 2,
            "detail": "正在初始化重建流水线…",
        })

        try:
            res = _eng.run_openpersongs_pipeline(
                photo_tensor=portrait_image,
                video_tensor=turnaround_video,
                cfg=cfg,
                output_root=out_root,
                progress_cb=on_progress,
            )
            meta = res.get("meta") or {}
            _set_node_state(nid, {
                "state": "done",
                "step_idx": 4,
                "step_name": "生成完成",
                "pct": 100,
                "detail": (
                    f"{'缓存复用' if res.get('cached') else '重建完成'} · "
                    f"{meta.get('num_points', 0)} 个高斯球 · 耗时 {meta.get('elapsed_sec', 0)}s"
                ),
                "project_id": res.get("project_id", ""),
                "ply_path": res.get("ply_path", ""),
                "html_path": res.get("html_path", ""),
                "meta": meta,
            })
            return {
                "ui": {
                    "bz_3dgs_result": [{
                        "project_id": res.get("project_id", ""),
                        "ply_path": res.get("ply_path", ""),
                        "html_path": res.get("html_path", ""),
                        "cached": bool(res.get("cached", False)),
                        "meta": meta,
                    }],
                },
                "result": (res.get("ply_path", ""), res.get("html_path", "")),
            }
        except Exception as e:
            err_msg = str(e)
            _set_node_state(nid, {
                "state": "error",
                "step_idx": 0,
                "step_name": "重建失败",
                "pct": 0,
                "detail": f"执行出错：{err_msg}",
            })
            raise


# ==============================================================================
# 独立单 method HTTP 路由（严守 AGENTS.md：一条路径只挂一个 method）
# ==============================================================================

_ROUTES_REGISTERED = False


def _register_routes() -> None:
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    try:
        from aiohttp import web
        from server import PromptServer
        if getattr(PromptServer, "instance", None) is None:
            return
        routes = PromptServer.instance.routes

        @routes.get("/banzhang/openpersongs/status")
        async def _opgs_status(request):
            nid = request.query.get("node_id", "default")
            st = _get_node_state(nid)
            backend = _eng.detect_backend()
            latest_pid = st.get("project_id") or _find_latest_project_id()
            return web.json_response({
                "ok": True,
                "backend": backend,
                "node": st,
                "latest_project_id": latest_pid,
            })

        @routes.get("/banzhang/openpersongs/preview")
        async def _opgs_preview(request):
            pid = request.query.get("project_id", "") or _find_latest_project_id()
            pdir = _resolve_safe_project_dir(pid)
            if pdir is None:
                return web.json_response({"ok": False, "error": "暂无可预览的 3D 人像"})
            pf = pdir / "preview_pack.json"
            if not pf.exists():
                return web.json_response({"ok": False, "error": "预览数据包不存在"})
            try:
                data = json.loads(pf.read_text(encoding="utf-8"))
                return web.json_response({"ok": True, "project_id": pid, **data})
            except Exception as e:
                return web.json_response({"ok": False, "error": str(e)}, status=500)

        @routes.get("/banzhang/openpersongs/orig_photo")
        async def _opgs_orig_photo(request):
            pid = request.query.get("project_id", "")
            pdir = _resolve_safe_project_dir(pid)
            if pdir is None:
                return web.Response(status=404, text="not found")
            img_f = pdir / "original_photo.png"
            if not img_f.exists():
                return web.Response(status=404, text="not found")
            return web.FileResponse(path=str(img_f))

        @routes.get("/banzhang/openpersongs/viewer")
        async def _opgs_viewer(request):
            pid = request.query.get("project_id", "") or _find_latest_project_id()
            pdir = _resolve_safe_project_dir(pid)
            if pdir is None:
                return web.Response(status=404, text="暂无已生成的离线 3D 网页，请先点击执行生成。")
            hf = pdir / "viewer.html"
            if not hf.exists():
                return web.Response(status=404, text="viewer.html 不存在，请重新生成。")
            return web.FileResponse(path=str(hf))

        @routes.post("/banzhang/openpersongs/clear_cache")
        async def _opgs_clear_cache(request):
            try:
                body = await request.json()
            except Exception:
                body = {}
            pid = (body or {}).get("project_id", "")
            removed = 0
            if pid:
                pdir = _resolve_safe_project_dir(pid)
                if pdir is not None and pdir.exists():
                    shutil.rmtree(pdir, ignore_errors=True)
                    removed = 1
            else:
                root = _get_output_root()
                for child in root.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                        removed += 1
            return web.json_response({"ok": True, "removed": removed})

        _ROUTES_REGISTERED = True
    except Exception as e:
        print(f"⚠️ [班长 3DGS] 注册 HTTP 路由失败：{e}")


_register_routes()

NODE_CLASS_MAPPINGS = {
    "BanZhang_OpenPersonGS": BanZhang_OpenPersonGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_OpenPersonGS": "🧊 3DGS 人像一键重建",
}
