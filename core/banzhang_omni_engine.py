# -*- coding: utf-8 -*-
"""
📦 万能模型中枢核心防爆显存与融合引擎（core/banzhang_omni_engine.py）
================================================================================
提供四大底层能力（零路径假设，供 nodes/banzhang_omni_loader.py 调用）：
  1. 仅加载已连线槽位：解析 ComfyUI prompt 拓扑，识别哪些输出口被下游连接；
  2. GGUF 无缝加载：自动对接已安装的 ComfyUI-GGUF 插件（UNet / CLIP）；
  3. 分层卸载 / 虚拟显存（借鉴 DisTorch 思路）：
     在 ModelPatcher 上施加可跨 clone() 继承的显存驻留预算限额，
     将超出预算的 N GB 权重留在系统内存，推理时按层流式搬进显存、算完即释放；
     同时兼容标准 ModelPatcher、Dynamic VRAM 与 GGUFModelPatcher；
  4. 大模型双模式实时融合：
     - stream（流式低内存，默认）：用 safetensors.safe_open 按层逐张量线性合并，
       内存峰值约 1 个模型 + 单层张量，大幅防爆内存；
     - patch（原生实时补丁）：走 ComfyUI ModelPatcher.add_patches 实时叠加。
================================================================================
"""

import gc
import inspect
import types

import torch
import comfy.sd
import comfy.utils
import folder_paths
import nodes as comfy_nodes


MIN_RESIDENT_VRAM_BYTES = 256 * 1024 * 1024  # 至少保留 256 MB 显存预算，避免极端卡死


# ==============================================================================
# 1. 拓扑解析：找出哪些输出口实际被下游连接
# ==============================================================================
def find_linked_output_ports(prompt, unique_id):
    """扫描 ComfyUI prompt 字典，返回当前节点被下游连线引用的输出端口索引集合。

    当 prompt 或 unique_id 不可用（如外部脚本/单元测试直接调用）时返回 None，
    调用方应兜底按“全量加载”处理，避免误跳过。
    """
    if not isinstance(prompt, dict) or unique_id is None:
        return None
    target_id = str(unique_id)
    linked = set()
    for _nid, node_info in prompt.items():
        if not isinstance(node_info, dict):
            continue
        inputs = node_info.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for val in inputs.values():
            if (
                isinstance(val, (list, tuple))
                and len(val) == 2
                and str(val[0]) == target_id
            ):
                try:
                    linked.add(int(val[1]))
                except (TypeError, ValueError):
                    pass
    return linked


# ==============================================================================
# 2. GGUF 探测与加载路由
# ==============================================================================
def is_gguf_file(file_name):
    return str(file_name or "").strip().lower().endswith(".gguf")


def has_gguf_support():
    mapping = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}) or {}
    return ("UnetLoaderGGUF" in mapping) or ("CLIPLoaderGGUF" in mapping)


def list_gguf_files(kind):
    """列出 GGUF 目录下的模型文件（兼容 unet_gguf / clip_gguf，未装插件时返回空列表）。"""
    folder_key = "unet_gguf" if kind == "unet" else "clip_gguf"
    if folder_key not in folder_paths.folder_names_and_paths:
        return []
    try:
        items = folder_paths.get_filename_list(folder_key)
        return list(items) if isinstance(items, (list, tuple)) else []
    except Exception:
        return []


def load_gguf_unet(file_name):
    """通过已安装的 ComfyUI-GGUF 插件加载 .gguf UNet/DiT 模型。"""
    mapping = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}) or {}
    loader_cls = mapping.get("UnetLoaderGGUF")
    if loader_cls is None:
        raise RuntimeError(
            f"检测到 GGUF 模型「{file_name}」，但当前环境未加载 ComfyUI-GGUF 插件。\n"
            "请先安装并启用 ComfyUI-GGUF 插件后重启 ComfyUI。"
        )
    loader = loader_cls()
    res = loader.load_unet(file_name)
    return res[0] if isinstance(res, (list, tuple)) else res


def load_gguf_clip(file_name, clip_type="stable_diffusion", device="default"):
    """通过已安装的 ComfyUI-GGUF 插件加载 .gguf CLIP 模型，并尊重 CPU 卸载选项。"""
    mapping = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}) or {}
    loader_cls = mapping.get("CLIPLoaderGGUF")
    if loader_cls is None:
        raise RuntimeError(
            f"检测到 GGUF 文本编码器「{file_name}」，但当前环境未加载 ComfyUI-GGUF 插件。\n"
            "请先安装并启用 ComfyUI-GGUF 插件后重启 ComfyUI。"
        )
    loader = loader_cls()
    sig = inspect.signature(loader.load_clip)
    if "device" in sig.parameters:
        res = loader.load_clip(file_name, type=clip_type, device=device)
    else:
        res = loader.load_clip(file_name, type=clip_type)
    clip = res[0] if isinstance(res, (list, tuple)) else res
    if device == "cpu" and clip is not None:
        patcher = getattr(clip, "patcher", None)
        if patcher is not None:
            patcher.load_device = torch.device("cpu")
            patcher.offload_device = torch.device("cpu")
    return clip


# ==============================================================================
# 3. 自动防爆显存护航（按显卡显存自动留安全余量，超限时自动按层流式卸载）
# ==============================================================================
def _get_device_total_vram(device):
    """安全获取目标设备总显存字节数；CPU 或无法探测时返回 0。"""
    if device is None:
        return 0
    dev_type = getattr(device, "type", str(device)).lower()
    if dev_type == "cpu":
        return 0
    try:
        import comfy.model_management as mm
        return int(mm.get_total_memory(device) or 0)
    except Exception:
        pass
    try:
        if dev_type == "cuda" and torch.cuda.is_available():
            idx = device.index if device.index is not None else torch.cuda.current_device()
            return int(torch.cuda.get_device_properties(idx).total_memory)
    except Exception:
        pass
    return 0


def _compute_auto_safe_budget(patcher, device_to=None):
    """计算自动防爆显存安全驻留上限；显存充裕时返回 0 表示不干预、全速运行。"""
    dev = device_to if device_to is not None else getattr(patcher, "load_device", None)
    total_vram = _get_device_total_vram(dev)
    if total_vram <= 0:
        return 0
    try:
        model_size = int(patcher.model_size())
    except Exception:
        model_size = 0
    if model_size <= 0:
        return 0

    gb = 1024 ** 3
    if total_vram <= 12 * gb:
        reserve = min(int(1.5 * gb), int(total_vram * 0.20))
    elif total_vram <= 24 * gb:
        reserve = min(int(2.0 * gb), int(total_vram * 0.15))
    else:
        reserve = min(int(2.5 * gb), int(total_vram * 0.12))

    safe_budget = max(MIN_RESIDENT_VRAM_BYTES, total_vram - reserve)
    # 显存充裕（放得下整个模型且仍留有安全余量）时不干预，保持全速加载
    if model_size <= safe_budget:
        return 0
    return safe_budget


def _compute_vram_budget(patcher, offload_bytes):
    try:
        total_bytes = int(patcher.model_size())
    except Exception:
        total_bytes = 0
    if total_bytes <= 0:
        return MIN_RESIDENT_VRAM_BYTES
    return max(MIN_RESIDENT_VRAM_BYTES, total_bytes - offload_bytes)


def _install_offload_hooks(patcher, offload_gb=0.0, auto_guard=True):
    """在单个 ModelPatcher 实例上挂接显存防爆护航钩子，并在 clone() 时自动继承。"""
    offload_bytes = int(float(offload_gb or 0.0) * (1024 ** 3))
    if offload_bytes <= 0 and not auto_guard:
        return patcher

    # 保存原始未包装方法，避免重复套娃
    orig_load = getattr(patcher, "_bz_orig_load", patcher.load)
    orig_partial = getattr(patcher, "_bz_orig_partially_load", patcher.partially_load)
    orig_clone = getattr(patcher, "_bz_orig_clone", patcher.clone)

    patcher._bz_orig_load = orig_load
    patcher._bz_orig_partially_load = orig_partial
    patcher._bz_orig_clone = orig_clone
    patcher._bz_vram_offload_gb = float(offload_gb or 0.0)
    patcher._bz_auto_vram_guard = bool(auto_guard)

    def _resolve_budget(self, device_to=None):
        if offload_bytes > 0:
            return _compute_vram_budget(self, offload_bytes)
        if auto_guard:
            return _compute_auto_safe_budget(self, device_to=device_to)
        return 0

    def _wrapped_load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False, **kwargs):
        budget = _resolve_budget(self, device_to=device_to)
        if budget > 0:
            if lowvram_model_memory <= 0 or lowvram_model_memory > budget:
                lowvram_model_memory = budget
            # 关闭 full_load，让 ComfyUI 原生逐层流式引擎把超出安全上限的层留在系统内存
            full_load = False
        return orig_load(
            device_to=device_to,
            lowvram_model_memory=lowvram_model_memory,
            force_patch_weights=force_patch_weights,
            full_load=full_load,
            **kwargs,
        )

    def _wrapped_partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        budget = _resolve_budget(self, device_to=device_to)
        if budget > 0:
            try:
                current_used = int(self.loaded_size())
            except Exception:
                current_used = 0
            allowed_extra = max(0, budget - current_used)
            if extra_memory > allowed_extra:
                extra_memory = allowed_extra
        return orig_partial(
            device_to,
            extra_memory=extra_memory,
            force_patch_weights=force_patch_weights,
        )

    def _wrapped_clone(self, *args, **kwargs):
        cloned = orig_clone(*args, **kwargs)
        return _install_offload_hooks(cloned, offload_gb=float(offload_gb or 0.0), auto_guard=bool(auto_guard))

    patcher.load = types.MethodType(_wrapped_load, patcher)
    patcher.partially_load = types.MethodType(_wrapped_partially_load, patcher)
    patcher.clone = types.MethodType(_wrapped_clone, patcher)
    return patcher


def apply_auto_vram_guard(model):
    """对 MODEL（ModelPatcher）默认启用自动防爆显存护航（显存充裕时不干预，吃紧时自动按层卸载）。"""
    if model is None or not hasattr(model, "clone") or not hasattr(model, "load"):
        return model
    cloned = model.clone()
    _install_offload_hooks(cloned, offload_gb=0.0, auto_guard=True)
    return cloned


def apply_vram_offload(model, offload_gb=0.0, auto_guard=True):
    """对 MODEL（ModelPatcher）应用显存护航；手动指定 offload_gb > 0 时按指定量卸载，否则走全自动防爆护航。"""
    try:
        gb = float(offload_gb or 0.0)
    except (TypeError, ValueError):
        gb = 0.0
    if model is None or not hasattr(model, "clone") or not hasattr(model, "load"):
        return model
    if gb > 0.0:
        cloned = model.clone()
        _install_offload_hooks(cloned, offload_gb=gb, auto_guard=False)
        print(f"[万能模型中枢] 🛡️ 已启用分层卸载：预设卸载 {gb:.1f} GB 权重至内存按层流式调用")
        return cloned
    if auto_guard:
        return apply_auto_vram_guard(model)
    return model


# ==============================================================================
# 4. 大模型双模式融合（流式低内存 safetensors 融合 / 原生实时补丁融合）
# ==============================================================================
def resolve_merge_model_path(file_name):
    """解析融合模型路径，支持 diffusion_models、unet_gguf 与 checkpoints 目录。

    返回 (abs_path, source_kind)，其中 source_kind 为 'unet' | 'gguf' | 'checkpoint'。
    """
    raw = str(file_name or "").strip()
    if not raw:
        return None, None
    # 前端融合选择器可能带前缀 "[CKPT] " 以区分来源
    if raw.startswith("[CKPT] "):
        clean = raw[len("[CKPT] "):].strip()
        p = folder_paths.get_full_path("checkpoints", clean)
        return p, "checkpoint"
    if is_gguf_file(raw):
        p = folder_paths.get_full_path("unet_gguf", raw) if "unet_gguf" in folder_paths.folder_names_and_paths else None
        if not p:
            p = folder_paths.get_full_path("diffusion_models", raw)
        return p, "gguf"
    p = folder_paths.get_full_path("diffusion_models", raw)
    if p:
        return p, "unet"
    p = folder_paths.get_full_path("checkpoints", raw)
    if p:
        return p, "checkpoint"
    return None, None


def _build_unet_model_options(dtype="default"):
    model_options = {}
    if dtype == "fp8_e4m3fn":
        model_options["dtype"] = torch.float8_e4m3fn
    elif dtype == "fp8_e4m3fn_fast":
        model_options["dtype"] = torch.float8_e4m3fn
        model_options["fp8_optimizations"] = True
    elif dtype == "fp8_e5m2":
        model_options["dtype"] = torch.float8_e5m2
    return model_options


def _extract_unet_key_map(keys):
    """将 checkpoint 里的 model.diffusion_model.* 键与纯 UNet 键归一到统一的逻辑键空间。"""
    has_ckpt_prefix = any(k.startswith("model.diffusion_model.") for k in keys)
    mapping = {}
    for k in keys:
        if has_ckpt_prefix:
            if k.startswith("model.diffusion_model."):
                mapping[k[len("model.diffusion_model."):]] = k
        else:
            mapping[k] = k
    return mapping


def _stream_merge_safetensors(path_a, path_b, ratio, dtype="default"):
    """逐层流式线性融合两个 .safetensors 模型（仅常驻 1 份目标权重 + 单层临时张量）。"""
    from safetensors import safe_open

    w_a = 1.0 - float(ratio)
    w_b = float(ratio)
    merged_sd = {}
    matched = 0
    skipped = 0

    with safe_open(path_a, framework="pt", device="cpu") as fa, safe_open(path_b, framework="pt", device="cpu") as fb:
        keys_a = _extract_unet_key_map(fa.keys())
        keys_b = _extract_unet_key_map(fb.keys())
        metadata = fa.metadata() or {}

        for norm_k, raw_ka in keys_a.items():
            ta = fa.get_tensor(raw_ka)
            raw_kb = keys_b.get(norm_k)
            if raw_kb is None:
                merged_sd[norm_k] = ta
                skipped += 1
                continue

            tb = fb.get_tensor(raw_kb)
            if ta.shape == tb.shape and ta.is_floating_point() and tb.is_floating_point():
                orig_dtype = ta.dtype
                # 在 float32 下做单层线性插值再转回原精度，避免 fp16/bf16/fp8 舍入炸裂
                out = (ta.to(torch.float32) * w_a + tb.to(torch.float32) * w_b).to(orig_dtype)
                merged_sd[norm_k] = out
                matched += 1
            else:
                merged_sd[norm_k] = ta
                skipped += 1
            del ta, tb

    gc.collect()
    if matched == 0:
        raise RuntimeError(
            "流式融合失败：两个模型没有任何可匹配的同名同形状权重层（可能架构不同，如 SDXL 与 Flux 混融）。"
        )

    model_options = _build_unet_model_options(dtype)
    kwargs = {}
    valid_params = inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters
    if "metadata" in valid_params and metadata:
        kwargs["metadata"] = metadata

    model = comfy.sd.load_diffusion_model_state_dict(
        merged_sd, model_options=model_options, **kwargs
    )
    del merged_sd
    gc.collect()
    if model is None:
        raise RuntimeError("流式融合后无法识别模型架构，请确认所选模型为有效的 UNet / DiT / Checkpoint。")
    print(
        f"[万能模型中枢] 🧬 流式低内存融合完成：比例 A={w_a:.2f} / B={w_b:.2f}，"
        f"匹配融合 {matched} 层，保留独有 {skipped} 层"
    )
    return model


def _load_single_model_for_merge(file_name, dtype="default"):
    """按文件名加载单个 MODEL（兼容 UNet / GGUF / Checkpoint）。"""
    raw = str(file_name or "").strip()
    if raw.startswith("[CKPT] "):
        clean = raw[len("[CKPT] "):].strip()
        return comfy_nodes.CheckpointLoaderSimple().load_checkpoint(clean)[0]
    if is_gguf_file(raw):
        return load_gguf_unet(raw)
    if folder_paths.get_full_path("diffusion_models", raw):
        return comfy_nodes.UNETLoader().load_unet(raw, dtype)[0]
    if folder_paths.get_full_path("checkpoints", raw):
        return comfy_nodes.CheckpointLoaderSimple().load_checkpoint(raw)[0]
    raise FileNotFoundError(f"未找到待融合模型文件：{file_name}")


def load_merged_model(file_a, file_b, ratio=0.5, mode="stream", dtype="default", offload_gb=0.0):
    """加载并融合两个大模型（MODEL），支持流式低内存与原生实时补丁两种模式。"""
    try:
        r = max(0.0, min(1.0, float(ratio)))
    except (TypeError, ValueError):
        r = 0.5

    has_a = bool(str(file_a or "").strip())
    has_b = bool(str(file_b or "").strip())
    if not has_a and not has_b:
        return None
    if has_a and (not has_b or r <= 0.0):
        m = _load_single_model_for_merge(file_a, dtype=dtype)
        return apply_vram_offload(m, offload_gb)
    if has_b and (not has_a or r >= 1.0):
        m = _load_single_model_for_merge(file_b, dtype=dtype)
        return apply_vram_offload(m, offload_gb)

    path_a, _kind_a = resolve_merge_model_path(file_a)
    path_b, _kind_b = resolve_merge_model_path(file_b)
    if not path_a:
        raise FileNotFoundError(f"未找到模型 A：{file_a}")
    if not path_b:
        raise FileNotFoundError(f"未找到模型 B：{file_b}")

    use_stream = (
        str(mode or "stream").lower() == "stream"
        and path_a.lower().endswith(".safetensors")
        and path_b.lower().endswith(".safetensors")
    )

    if use_stream:
        model = _stream_merge_safetensors(path_a, path_b, r, dtype=dtype)
    else:
        if str(mode or "stream").lower() == "stream":
            print("[万能模型中枢] ℹ️ 模型非 .safetensors 格式，自动回退至原生实时补丁融合模式")
        model_a = _load_single_model_for_merge(file_a, dtype=dtype)
        model_b = _load_single_model_for_merge(file_b, dtype=dtype)
        model = model_a.clone()
        kp = model_b.get_key_patches("diffusion_model.")
        for k in kp:
            model.add_patches({k: kp[k]}, 1.0 - r, r)
        print(f"[万能模型中枢] 🔗 原生实时补丁融合完成：比例 A={1.0 - r:.2f} / B={r:.2f}（{len(kp)} 层）")

    return apply_vram_offload(model, offload_gb)
