# -*- coding: utf-8 -*-
"""
🎬 MAGI-2 全能音视频引擎（BanZhang_MAGI2Studio）
面向 1000+ 不同 NVIDIA 显卡 / 内存 / 硬盘设备的傻瓜式一体化 MAGI-2 节点。
复用官方 MAGI-2-ComfyUI 引擎（不修改第三方插件），融合：
- 千卡自适应显存/内存/注意力/直读调度
- 全模型自定义选择 + 外部目录扫描
- 自定义时长滑块 + 帧率预设(12.5/25)与手动输入
- 完整保留官方 40 层实时进度、Shifted Euler 双曲线与 Live Preview 画面预览
"""

import gc
import json
import os
import random
import time
from pathlib import Path

import torch

from ..core.magi2_adaptive import (
    check_magi2_runtime_env,
    compute_adaptive_plan,
    import_official_magi2,
    probe_hardware,
    scan_all_models,
)
from ..core.magi2_rack_bridge import resolve_rack_bindings

DEFAULT_CONFIG = {
    "mode": "t2v",
    "prompt": "雨夜霓虹街头的赛博朋克咖啡馆，镜头缓缓推进，温暖灯光倒映在湿润地面，伴随细雨声与轻柔爵士钢琴。",
    "aspect": "16:9",
    "width": 640,
    "height": 352,
    "seconds": 5.0,
    "fps_mode": "12.5",
    "fps": 12.5,
    "speed_preset": "fast6",
    "steps": 6,
    "seed": -1,
    "strategy": "balanced",
    "extra_dir": "",
    "model": "",
    "lora": "auto",
    "lora_strength": 1.0,
    "skip_layers": "auto",
    "text_encoder": "auto",
    "video_decoder": "auto",
    "audio_decoder": "auto",
    "i2v_vae": "auto",
    "audio_stats": "auto",
    "manual_hw": False,
    "vram_preset": "Manual",
    "vram_cache_gb": 0.0,
    "ram_cache_gb": 0.0,
    "experts_per_batch": 64,
    "token_chunk": 1024,
    "tile_size": -1,
    "attention_backend": "Auto",
    "sampler_name": "euler",
    "scheduler": "magi2_shifted",
    "speed_mode": "Exact",
    "top_k": 8,
    "video_shift": 7.0,
    "audio_shift": 3.0,
    "preview_step": 0,
    "direct_io": True,
    "prefetch": True,
    "fast_grouped_mm": True,
    "save_resume_checkpoint": False,
    "batch_size": 1,
    "rack_first_frame_slot": "auto",
    "rack_ref_image_slot": "auto",
    "rack_guide_audio_slot": "auto",
    "rack_strip_tags": True,
}

# 注册 HTTP 接口（遵守单路径单 method 铁律）
try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/bz_magi2/probe")
    async def bz_magi2_probe(request):
        q = request.rel_url.query
        extra_dir = (q.get("extra_dir") or "").strip()
        strategy = (q.get("strategy") or "balanced").strip()
        try:
            width = int(float(q.get("width") or 640))
        except Exception:
            width = 640
        try:
            height = int(float(q.get("height") or 352))
        except Exception:
            height = 352
        try:
            seconds = float(q.get("seconds") or 5.0)
        except Exception:
            seconds = 5.0
        try:
            fps = float(q.get("fps") or 12.5)
        except Exception:
            fps = 12.5
        try:
            batch_size = max(1, int(float(q.get("batch_size") or 1)))
        except Exception:
            batch_size = 1

        hw = probe_hardware(extra_dir=extra_dir)
        plan = compute_adaptive_plan(
            hw,
            strategy=strategy,
            width=width,
            height=height,
            seconds=seconds,
            fps=fps,
            batch_size=batch_size,
        )
        models = scan_all_models(extra_dir=extra_dir)

        samplers = ["euler", "euler_ancestral", "heun", "dpm_2", "lms", "dpmpp_2m", "uni_pc"]
        schedulers = ["magi2_shifted", "simple", "normal", "karras", "sgm_uniform", "beta"]
        try:
            mods = import_official_magi2()
            sampler_cls = getattr(mods["nodes"], "MAGI2Sampler", None)
            if sampler_cls is not None:
                in_types = sampler_cls.INPUT_TYPES()
                req = in_types.get("required", {})
                if "sampler_name" in req and isinstance(req["sampler_name"][0], (list, tuple)):
                    samplers = list(req["sampler_name"][0])
                if "scheduler" in req and isinstance(req["scheduler"][0], (list, tuple)):
                    schedulers = list(req["scheduler"][0])
        except Exception:
            pass

        return web.json_response({
            "ok": True,
            "hw": hw,
            "plan": plan,
            "models": models,
            "samplers": samplers,
            "schedulers": schedulers,
        })

    @PromptServer.instance.routes.post("/bz_magi2/free_vram")
    async def bz_magi2_free_vram(request):
        try:
            import comfy.model_management as mm
            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
        hw = probe_hardware()
        return web.json_response({"ok": True, "hw": hw})

except Exception as _route_err:
    print("[班长·MAGI-2全能引擎] HTTP 路由注册跳过:", _route_err)


def _is_existing_path(val):
    if not val or val in ("auto", "none", "Auto", "None"):
        return False
    try:
        return Path(str(val)).expanduser().exists()
    except Exception:
        return False


def _resolve_component_sel(kind, raw_sel, models_info, paths_mod):
    """将 'auto' 在 ComfyUI 默认目录缺失时自动回退到用户外部目录中扫到的组件，并避免传裸 'auto' 给 resolve_asset。"""
    sel = str(raw_sel or "auto").strip() or "auto"
    if sel != "auto":
        return sel
    try:
        discovered = paths_mod.discover_models(kind)
        if discovered:
            if kind == "text_encoder":
                return "auto"
            choices = paths_mod.choices_for(kind)
            if choices:
                return choices[0]
    except Exception:
        pass
    ext_fb = (models_info.get("ext_fallbacks") or {}).get(kind, "")
    if ext_fb and _is_existing_path(ext_fb):
        return ext_fb
    return "auto"


def _merge_config(raw_json):
    cfg = dict(DEFAULT_CONFIG)
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                cfg.update(parsed)
        except Exception:
            pass
    return cfg


class BanZhang_MAGI2Studio:
    """🎬 MAGI-2 全能音视频引擎（千卡自适应 · 一体化 Bento 工作台）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config_json": (
                    "STRING",
                    {
                        "default": json.dumps(DEFAULT_CONFIG, ensure_ascii=False),
                        "multiline": False,
                    },
                ),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "guide_audio": ("AUDIO",),
                "ref_image": ("IMAGE",),
                "refs": ("H3_REFS",),
                "prompt_text": ("STRING", {"forceInput": True}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "report")
    FUNCTION = "generate"
    CATEGORY = "👨‍🏫班长/视频处理"
    DESCRIPTION = "MAGI-2 千卡自适应一体化音视频生成引擎：自动匹配不同 N 卡显存/内存/注意力后端，支持外部目录全模型选择、自定义时长与帧率、40 层实时进度与画面预览。"

    def generate(
        self,
        config_json,
        first_frame=None,
        guide_audio=None,
        ref_image=None,
        refs=None,
        prompt_text=None,
        unique_id=None,
    ):
        t0 = time.time()
        env_issues = check_magi2_runtime_env()
        if env_issues:
            raise RuntimeError(
                "当前 ComfyUI 环境缺少运行 MAGI-2 所需的依赖，请先补齐后重试：\n- "
                + "\n- ".join(env_issues)
            )
        cfg = _merge_config(config_json)
        mods = import_official_magi2()
        nodes_mod = mods["nodes"]
        pipeline_mod = mods["pipeline"]
        paths_mod = mods["paths"]

        # 0. 可选解析媒体架 (H3_REFS) 与文案台 (prompt_text)，独立端口优先级更高
        ext_prompt_clean = None
        rack_note = ""
        if refs is not None or (prompt_text is not None and str(prompt_text).strip()):
            raw_ext_prompt = str(prompt_text) if (prompt_text is not None and str(prompt_text).strip()) else str(cfg.get("prompt") or "")
            rack_res = resolve_rack_bindings(
                refs=refs,
                prompt_text=raw_ext_prompt,
                first_frame_slot=cfg.get("rack_first_frame_slot", "auto"),
                ref_image_slot=cfg.get("rack_ref_image_slot", "auto"),
                guide_audio_slot=cfg.get("rack_guide_audio_slot", "auto"),
                strip_tags=bool(cfg.get("rack_strip_tags", True)),
                mode=str(cfg.get("mode") or "t2v"),
                max_audio_seconds=max(5.0, float(cfg.get("seconds") or 5.0) + 2.0),
            )
            if first_frame is None and rack_res["first_frame"] is not None:
                first_frame = rack_res["first_frame"]
            if ref_image is None and rack_res["ref_image"] is not None:
                ref_image = rack_res["ref_image"]
            if guide_audio is None and rack_res["guide_audio"] is not None:
                guide_audio = rack_res["guide_audio"]
            if prompt_text is not None and str(prompt_text).strip():
                ext_prompt_clean = rack_res["prompt"]
            elif refs is not None and bool(cfg.get("rack_strip_tags", True)):
                ext_prompt_clean = rack_res["prompt"]
            rack_note = rack_res["summary"]
            print("🗂️ [班长·MAGI-2] 已接入媒体架/文案台 → {}".format(rack_note))

        extra_dir = str(cfg.get("extra_dir") or "").strip()
        width = max(64, int(cfg.get("width") or 640) // 16 * 16)
        height = max(64, int(cfg.get("height") or 352) // 16 * 16)
        seconds = max(0.0, min(30.0, float(cfg.get("seconds") if cfg.get("seconds") is not None else 5.0)))
        fps = max(1.0, min(60.0, float(cfg.get("fps") or 12.5)))
        batch_size = max(1, min(16, int(cfg.get("batch_size") or 1)))
        strategy = str(cfg.get("strategy") or "balanced")

        # 1. 实时硬件探测 + 千卡自适应计划
        hw = probe_hardware(extra_dir=extra_dir)
        plan = compute_adaptive_plan(
            hw,
            strategy=strategy,
            width=width,
            height=height,
            seconds=seconds,
            fps=fps,
            batch_size=batch_size,
        )
        models_info = scan_all_models(extra_dir=extra_dir)

        manual_hw = bool(cfg.get("manual_hw", False))
        if manual_hw:
            vram_preset = str(cfg.get("vram_preset") or "Manual")
            vram_cache_gb = float(cfg.get("vram_cache_gb") or 0.0)
            ram_cache_gb = float(cfg.get("ram_cache_gb") or 0.0)
            experts_per_batch = int(cfg.get("experts_per_batch") or 64)
            token_chunk = int(cfg.get("token_chunk") or 1024)
            tile_size = int(cfg.get("tile_size") if cfg.get("tile_size") is not None else -1)
            attn_raw = str(cfg.get("attention_backend") or "Auto")
            attention_backend = plan["attention_backend"] if attn_raw == "Auto" else attn_raw
            direct_io = bool(cfg.get("direct_io", True))
            prefetch = bool(cfg.get("prefetch", True))
            fast_grouped_mm = bool(cfg.get("fast_grouped_mm", True))
        else:
            vram_preset = plan["vram_preset"]
            vram_cache_gb = plan["vram_cache_gb"]
            ram_cache_gb = plan["ram_cache_gb"]
            experts_per_batch = plan["experts_per_batch"]
            token_chunk = plan["token_chunk"]
            tile_size = plan["tile_size"]
            attn_raw = str(cfg.get("attention_backend") or "Auto")
            attention_backend = plan["attention_backend"] if attn_raw == "Auto" else attn_raw
            direct_io = plan["direct_io"]
            prefetch = plan["prefetch"]
            fast_grouped_mm = plan["fast_grouped_mm"]

        # 2. 解析主模型路径
        model_sel = str(cfg.get("model") or "").strip()
        if not model_sel:
            model_sel = models_info["defaults"].get("model", "")
        if not model_sel:
            raise RuntimeError(
                "未找到任何 MAGI-2 视频主模型。请检查模型目录或在节点中填写「外部模型目录」并点击刷新扫描。"
            )

        model_override = model_sel if _is_existing_path(model_sel) else ""
        model_name_arg = model_sel

        print(
            "🎬 [班长·MAGI-2全能引擎] GPU: {} ({}) | 空闲显存 {:.1f}/{:.1f}G | 可用内存 {:.1f}/{:.1f}G".format(
                hw["gpu_name"],
                hw["arch_label"],
                hw["vram_free_gb"],
                hw["vram_total_gb"],
                hw["ram_free_gb"],
                hw["ram_total_gb"],
            )
        )
        print(
            "⚙️ [班长·MAGI-2调度] 策略={} | 显存缓存={}G | 内存缓存={}G | 专家批次={} | 分块={} | 注意力={}".format(
                "手动覆写" if manual_hw else strategy,
                vram_cache_gb,
                ram_cache_gb,
                experts_per_batch,
                token_chunk,
                attention_backend,
            )
        )
        print(
            "📐 [班长·MAGI-2规格] {}x{} | 时长 {:.1f}s | 帧率 {} fps | {} 步 | seed={}".format(
                width,
                height,
                seconds,
                fps,
                int(cfg.get("steps") or 6),
                int(cfg.get("seed") if cfg.get("seed") is not None else -1),
            )
        )

        # 3. 加载主模型（调用官方 MAGI2LoadModel）
        loader = nodes_mod.MAGI2LoadModel()
        (model_bundle,) = loader.load(
            model=model_name_arg,
            ram_gb=ram_cache_gb,
            vram_preset=vram_preset,
            vram_cache_gb=vram_cache_gb,
            experts_per_batch=experts_per_batch,
            token_chunk=token_chunk,
            prefetch=prefetch,
            fast_grouped_mm=fast_grouped_mm,
            direct_io=direct_io,
            model_path_override=model_override,
        )

        # 4. 挂载加速 LoRA（按用户选择或自动推荐）
        lora_sel = str(cfg.get("lora") or "auto").strip()
        if lora_sel == "auto":
            lora_sel = models_info["defaults"].get("lora", "none")

        lora_used_label = "未使用"
        if lora_sel and lora_sel.lower() != "none":
            lora_loader = nodes_mod.MAGI2W4A8LoadLoRA()
            lora_override = lora_sel if _is_existing_path(lora_sel) else ""
            lora_strength = float(cfg.get("lora_strength") if cfg.get("lora_strength") is not None else 1.0)
            skip_layers = str(cfg.get("skip_layers") or "auto")
            (model_bundle,) = lora_loader.load_lora(
                model=model_bundle,
                lora=lora_sel,
                strength=lora_strength,
                lora_path_override=lora_override,
                skip_layers=skip_layers,
            )
            lora_used_label = "{} (权重={}, skip={})".format(Path(lora_sel).name, lora_strength, skip_layers)

        # 5. 处理可选参考图 R2V
        prompt_str = ext_prompt_clean if (ext_prompt_clean is not None and ext_prompt_clean.strip()) else str(cfg.get("prompt") or "").strip()
        if not prompt_str:
            prompt_str = DEFAULT_CONFIG["prompt"]

        i2v_vae_sel = _resolve_component_sel("vae", cfg.get("i2v_vae"), models_info, paths_mod)
        audio_dec_sel = _resolve_component_sel("audio_decoder", cfg.get("audio_decoder"), models_info, paths_mod)
        video_dec_sel = _resolve_component_sel("video_decoder", cfg.get("video_decoder"), models_info, paths_mod)
        te_sel = _resolve_component_sel("text_encoder", cfg.get("text_encoder"), models_info, paths_mod)
        audio_stats_sel = str(cfg.get("audio_stats") or "auto").strip() or "auto"
        if audio_stats_sel == "auto":
            ext_stats = (models_info.get("ext_fallbacks") or {}).get("audio_stats", "")
            audio_stats_override = ext_stats if _is_existing_path(ext_stats) else ""
        else:
            audio_stats_override = audio_stats_sel if _is_existing_path(audio_stats_sel) else ""

        ref_spec = None
        ref_latents = None
        if ref_image is not None:
            if "@Image1" not in prompt_str:
                prompt_str = "@Image1 " + prompt_str
            ref_media_node = nodes_mod.MAGI2W4A8ReferenceMedia()
            (ref_spec,) = ref_media_node.build(images=ref_image)
            enc_ref_node = nodes_mod.MAGI2W4A8EncodeReferences()
            (ref_latents,) = enc_ref_node.encode(
                references=ref_spec,
                vae_name=i2v_vae_sel,
            )

        # 6. 文本编码（调用官方 MAGI2W4A8TextEncode）
        text_encoder_node = nodes_mod.MAGI2W4A8TextEncode()
        tokenizer_dir = ""
        if _is_existing_path(te_sel):
            te_p = Path(te_sel).expanduser()
            parent = te_p.parent if te_p.is_file() else te_p
            for cand in (parent / "Qwen3.5-27B", parent / "text_encoder", parent):
                if (cand / "config.json").is_file() and (
                    (cand / "tokenizer.json").is_file() or (cand / "tokenizer_config.json").is_file()
                ):
                    tokenizer_dir = str(cand)
                    break

        (positive_cond,) = text_encoder_node.encode(
            text_encoder=te_sel,
            prompt=prompt_str,
            clip=None,
            references=ref_spec,
            tokenizer_dir=tokenizer_dir,
        )

        # 7. 构建潜空间（支持 12.5 / 25.0 预设以及手动自定义 fps，兼容外部 VAE/EAR 路径）
        use_standard_empty = (fps in (12.5, 25.0)) and (
            guide_audio is None or not _is_existing_path(audio_dec_sel)
        )
        if use_standard_empty:
            empty_node = nodes_mod.MAGI2EmptyLatent()
            (latent_dict,) = empty_node.create(
                width=width,
                height=height,
                seconds=seconds,
                fps=fps,
                batch_size=batch_size,
                first_frame=first_frame,
                vae=None,
                vae_name=i2v_vae_sel,
                guide_audio=guide_audio,
            )
        else:
            # 自定义帧率或外部 EAR VAE 路径：按官方相同契约组装 latent_dict
            ff_lat = None
            if first_frame is not None:
                if _is_existing_path(i2v_vae_sel):
                    vae_path = Path(i2v_vae_sel).expanduser()
                else:
                    vae_name_eff = i2v_vae_sel
                    if vae_name_eff == "auto":
                        avail_v = paths_mod.choices_for("vae")
                        vae_name_eff = avail_v[0] if avail_v else "Wan2.2_VAE.pth"
                    vae_path = paths_mod.resolve_asset("vae", vae_name_eff)
                ff_lat = pipeline_mod.encode_first_frame(
                    first_frame, width, height, vae_path, model_bundle["code_dir"]
                )
            ga_dict = None
            if guide_audio is not None:
                if _is_existing_path(audio_dec_sel):
                    ear_path = Path(audio_dec_sel).expanduser()
                else:
                    aud_name_eff = audio_dec_sel
                    if aud_name_eff == "auto":
                        avail_a = paths_mod.choices_for("audio_decoder")
                        aud_name_eff = avail_a[0] if avail_a else "ear_vae"
                    ear_path = paths_mod.resolve_asset("audio_decoder", aud_name_eff)
                ga_dict = pipeline_mod.encode_guide_audio(
                    guide_audio,
                    ear_path,
                    model_bundle["code_dir"],
                    audio_stats_override=audio_stats_override,
                )
            latent_dict = {
                "width": width,
                "height": height,
                "seconds": seconds,
                "fps": float(fps),
                "batch_size": batch_size,
                "first_frame": ff_lat,
                "guide_audio": ga_dict,
            }

        # 8. 采样（保留官方 live_metrics=True + unique_id，直通 40 层进度 + 调度曲线 + Live Preview）
        raw_seed = int(cfg.get("seed") if cfg.get("seed") is not None else -1)
        seed = random.randint(0, 2 ** 31 - 1) if raw_seed < 0 else raw_seed
        steps = max(1, min(32, int(cfg.get("steps") or 6)))
        sampler_name = str(cfg.get("sampler_name") or "euler")
        scheduler = str(cfg.get("scheduler") or "magi2_shifted")
        speed_mode = str(cfg.get("speed_mode") or "Exact")
        top_k = max(1, min(16, int(cfg.get("top_k") or 8)))
        video_shift = float(cfg.get("video_shift") if cfg.get("video_shift") is not None else 7.0)
        audio_shift = float(cfg.get("audio_shift") if cfg.get("audio_shift") is not None else 3.0)
        # 面板已内置高清动态预览 (live_metrics / film_cb)，禁用底层潜空间伪彩 b_preview，避免节点底部出现花色叠图
        preview_step = 0
        save_resume = bool(cfg.get("save_resume_checkpoint", False))

        sampler_node = nodes_mod.MAGI2Sampler()
        samples_dict, sampler_report = sampler_node.sample(
            model=model_bundle,
            positive=positive_cond,
            latent_image=latent_dict,
            seed=seed,
            steps=steps,
            sampler_name=sampler_name,
            scheduler=scheduler,
            speed_mode=speed_mode,
            live_metrics=True,
            top_k=top_k,
            video_shift=video_shift,
            audio_shift=audio_shift,
            attention_backend=attention_backend,
            preview_step=preview_step,
            save_resume_checkpoint=save_resume,
            ref_latents=ref_latents,
            unique_id=unique_id,
        )

        # 9. 解码（调用官方 MAGI2Decode）
        decode_node = nodes_mod.MAGI2Decode()
        images, audio, fps_out = decode_node.decode(
            samples=samples_dict,
            vae=None,
            video_decoder=video_dec_sel,
            audio_decoder=audio_dec_sel,
            tile_size=tile_size,
            audio_stats_override=audio_stats_override,
            clip_index=0,
        )

        elapsed = time.time() - t0
        report_lines = [
            "=== 班长 · MAGI-2 全能音视频引擎报告 ===",
            "设备: {} ({}) | 显存 {:.1f}G | 内存 {:.1f}G".format(
                hw["gpu_name"], hw["arch_label"], hw["vram_total_gb"], hw["ram_total_gb"]
            ),
            "调度: {} | 显存缓存 {}G · 内存缓存 {}G · 专家批次 {} · 分块 {} · 注意力 {}".format(
                "手动" if manual_hw else strategy,
                vram_cache_gb,
                ram_cache_gb,
                experts_per_batch,
                token_chunk,
                attention_backend,
            ),
            "模型: {} | LoRA: {}".format(Path(model_sel).name, lora_used_label),
            "规格: {}x{} · {:.1f}s @ {} fps · {} 步 · seed={}".format(
                width, height, seconds, fps_out, steps, seed
            ),
            "总耗时: {:.1f} 秒".format(elapsed),
        ]
        if sampler_report:
            report_lines.append("")
            report_lines.append(str(sampler_report))

        return (images, audio, float(fps_out), "\n".join(report_lines))


NODE_CLASS_MAPPINGS = {
    "BanZhang_MAGI2Studio": BanZhang_MAGI2Studio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BanZhang_MAGI2Studio": "🎬 MAGI-2 全能音视频引擎",
}
