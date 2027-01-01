import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { readUpstreamRackSlots, buildSlotOptions, fillSelect } from "./banzhang_media_rack_bridge.js";

// ═══════════════════════════════════════════════════════════════════════
//  🎬 MAGI-2 全能音视频引擎 · 方案 A（纯净 Bento 工作台）
//  - 千卡自适应硬件探测与 10 格分段胶囊遥测
//  - 自定义时长滑块 / 12.5 & 25 帧率预设+手动输入 / 外部目录全模型选择
//  - 完整接入官方 40 层进度条 / Shifted Euler 双曲线 / Live Preview 预览
//  - 遵循双写持久化、不改 widget.type、onResize 防缩水、销毁清监听铁律
// ═══════════════════════════════════════════════════════════════════════

const NODE_TYPE = "BanZhang_MAGI2Studio";
const THEME_KEY = "bzMagi2Theme";
const DEFAULT_WIDTH = 740;
const DENSE_LAYERS = new Set([0, 1, 38, 39]);

const INPUT_LABELS = {
    first_frame: "首帧图像 (可选)",
    guide_audio: "引导音频 (可选)",
    ref_image: "参考图像 (可选)",
    refs: "参考素材 (媒体架/文案台)",
    prompt_text: "外接提示词 (文案台)",
};

const OUTPUT_LABELS = {
    images: "图像序列",
    audio: "立体声音频",
    fps: "帧率 FPS",
    report: "运行报告",
};

const CANVAS_PRESETS = {
    "16:9": {
        label: "16:9",
        desc: "横屏宽画幅",
        defaultIdx: 6,
        sizes: [
            { w: 1280, h: 720, tag: "720p 上限" },
            { w: 1120, h: 640, tag: "高清" },
            { w: 1024, h: 576, tag: "" },
            { w: 896, h: 512, tag: "540p" },
            { w: 800, h: 448, tag: "均衡" },
            { w: 736, h: 416, tag: "标清" },
            { w: 640, h: 352, tag: "推荐 · 精修起手" },
            { w: 576, h: 320, tag: "极速草图" },
        ],
    },
    "9:16": {
        label: "9:16",
        desc: "竖屏短视频",
        defaultIdx: 6,
        sizes: [
            { w: 720, h: 1280, tag: "720p 上限" },
            { w: 640, h: 1120, tag: "高清" },
            { w: 576, h: 1024, tag: "" },
            { w: 512, h: 896, tag: "540p" },
            { w: 448, h: 800, tag: "均衡" },
            { w: 416, h: 736, tag: "标清" },
            { w: 352, h: 640, tag: "推荐 · 精修起手" },
            { w: 320, h: 576, tag: "极速草图" },
        ],
    },
    "1:1": {
        label: "1:1",
        desc: "方形构图",
        defaultIdx: 3,
        sizes: [
            { w: 896, h: 896, tag: "高清" },
            { w: 768, h: 768, tag: "中清" },
            { w: 640, h: 640, tag: "均衡" },
            { w: 512, h: 512, tag: "推荐" },
            { w: 384, h: 384, tag: "极速草图" },
        ],
    },
    "4:3": {
        label: "4:3",
        desc: "经典横屏",
        defaultIdx: 3,
        sizes: [
            { w: 1024, h: 768, tag: "高清" },
            { w: 896, h: 672, tag: "中清" },
            { w: 768, h: 576, tag: "均衡" },
            { w: 640, h: 480, tag: "推荐" },
            { w: 512, h: 384, tag: "极速草图" },
        ],
    },
    "3:4": {
        label: "3:4",
        desc: "经典竖屏",
        defaultIdx: 3,
        sizes: [
            { w: 768, h: 1024, tag: "高清" },
            { w: 672, h: 896, tag: "中清" },
            { w: 576, h: 768, tag: "均衡" },
            { w: 480, h: 640, tag: "推荐" },
            { w: 384, h: 512, tag: "极速草图" },
        ],
    },
    "21:9": {
        label: "21:9",
        desc: "电影宽银幕",
        defaultIdx: 3,
        sizes: [
            { w: 1280, h: 544, tag: "720p 上限" },
            { w: 1120, h: 480, tag: "高清" },
            { w: 896, h: 384, tag: "均衡" },
            { w: 736, h: 320, tag: "推荐" },
        ],
    },
};

const CANVAS_ASPECT_KEYS = Object.keys(CANVAS_PRESETS);

function resolveCanvasAspect(cfg) {
    if (cfg.aspect && CANVAS_PRESETS[cfg.aspect]) return cfg.aspect;
    const w = Number(cfg.width) || 640;
    const h = Number(cfg.height) || 352;
    for (const key of CANVAS_ASPECT_KEYS) {
        if (CANVAS_PRESETS[key].sizes.some((s) => s.w === w && s.h === h)) {
            return key;
        }
    }
    const r = w / Math.max(1, h);
    let best = "16:9";
    let bestDiff = Infinity;
    for (const key of CANVAS_ASPECT_KEYS) {
        const [a, b] = key.split(":").map(Number);
        const diff = Math.abs(r - a / b);
        if (diff < bestDiff) {
            bestDiff = diff;
            best = key;
        }
    }
    return best;
}

const DEFAULT_CFG = {
    mode: "t2v",
    prompt: "雨夜霓虹街头的赛博朋克咖啡馆，镜头缓缓推进，温暖灯光倒映在湿润地面，伴随细雨声与轻柔爵士钢琴。",
    aspect: "16:9",
    width: 640,
    height: 352,
    seconds: 5,
    fps_mode: "12.5",
    fps: 12.5,
    speed_preset: "fast8",
    steps: 8,
    seed: -1,
    strategy: "balanced",
    extra_dir: "",
    model: "",
    lora: "none",
    lora_strength: 1.0,
    skip_layers: "auto",
    text_encoder: "auto",
    video_decoder: "auto",
    audio_decoder: "auto",
    i2v_vae: "auto",
    audio_stats: "auto",
    manual_hw: false,
    vram_preset: "Manual",
    vram_cache_gb: 0.0,
    ram_cache_gb: 0.0,
    experts_per_batch: 64,
    token_chunk: 1024,
    tile_size: -1,
    attention_backend: "Auto",
    entropack_compute: "Auto",
    sampler_name: "unipc2_bh2_logsnr",
    scheduler: "magi2_shifted",
    speed_mode: "Exact",
    top_k: 8,
    video_shift: 7.0,
    audio_shift: 3.0,
    preview_step: 0,
    direct_io: true,
    prefetch: true,
    fast_grouped_mm: true,
    save_resume_checkpoint: false,
    batch_size: 1,
    spark_keep_percent: 30.0,
    grow: "Off",
    refiner_enable: false,
    refiner_model: "auto",
    refiner_lora: "auto",
    refiner_size: "Trained size (about 2.1x)",
    refiner_noise: 220,
    rack_first_frame_slot: "auto",
    rack_ref_image_slot: "auto",
    rack_guide_audio_slot: "auto",
    rack_strip_tags: true,
};

// ── 注入局部作用域 CSS（白瓷 / 星夜暗室 双主题 Bento 工作台）────────────
(function injectCss() {
    const ID = "bz-magi2-studio-css";
    if (document.getElementById(ID)) return;
    const style = document.createElement("style");
    style.id = ID;
    style.textContent = `
.bzm-host{width:100%;box-sizing:border-box;display:block}
.bzm-root{
    --bm-bg:linear-gradient(155deg,#F5F6FC 0%,#ECEFF9 100%);
    --bm-border:#DFE3F0;
    --bm-inset:inset 0 1px 0 rgba(255,255,255,.85);
    --bm-card:#FFFFFF;
    --bm-card-bd:#E6E9F4;
    --bm-card-shadow:0 3px 12px rgba(15,23,42,.035);
    --bm-surf:#FAFBFD;
    --bm-surf2:#F8F9FD;
    --bm-seg-bg:#F1F3FA;
    --bm-ink:#18181B;
    --bm-ink-strong:#0F172A;
    --bm-ink2:#334155;
    --bm-ink3:#64748B;
    --bm-line:#DCE1EF;
    --bm-line-soft:#E2E6F2;
    --bm-accent:#5B5FEF;
    --bm-accent2:#6366F1;
    --bm-accent-hi:#4F46E5;
    --bm-accent-ink:#4338CA;
    --bm-accent-soft:#EEF2FF;
    --bm-accent-bd:#C7D2FE;
    --bm-btn-hover-bg:#F8F9FF;
    --bm-btn-dark:#18181B;
    --bm-btn-dark-hover:#27272A;
    --bm-pill-lime-bg:#D9F99D;
    --bm-pill-lime-bd:#BEF264;
    --bm-pill-lime-ink:#166534;
    --bm-pill-amber-bg:#FEF3C7;
    --bm-pill-amber-bd:#FDE68A;
    --bm-pill-amber-ink:#92400E;
    --bm-seg-off:#E8ECF5;
    --bm-lslot:#E2E8F0;
    --bm-lslot-cur:#18181B;
    --bm-chart-grid:#EDF0F7;
    --bm-chart-grid-b:#E2E8F0;
    --bm-chart-dot-v:#CBD5E1;
    --bm-chart-dot-a:#E2E8F0;
    --bm-ext-bg:#F1F5F9;
    --bm-film-bd:#CBD5E1;
    color-scheme:light;
    width:100%;box-sizing:border-box;
    background:var(--bm-bg);
    border:1px solid var(--bm-border);border-radius:16px;
    padding:12px;color:var(--bm-ink);
    font-family:'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif;
    font-size:12px;line-height:1.4;user-select:none;
    box-shadow:var(--bm-inset);
}
.bzm-root[data-theme="dark"]{
    --bm-bg:linear-gradient(155deg,#141722 0%,#10131C 100%);
    --bm-border:rgba(255,255,255,.10);
    --bm-inset:inset 0 1px 0 rgba(255,255,255,.06);
    --bm-card:#1B1F2B;
    --bm-card-bd:rgba(255,255,255,.08);
    --bm-card-shadow:0 4px 14px rgba(0,0,0,.28);
    --bm-surf:#222736;
    --bm-surf2:#262C3D;
    --bm-seg-bg:#141824;
    --bm-ink:#F1F5F9;
    --bm-ink-strong:#F8FAFC;
    --bm-ink2:#CBD5E1;
    --bm-ink3:#94A3B8;
    --bm-line:rgba(255,255,255,.14);
    --bm-line-soft:rgba(255,255,255,.09);
    --bm-accent:#6366F1;
    --bm-accent2:#818CF8;
    --bm-accent-hi:#A5B4FC;
    --bm-accent-ink:#C7D2FE;
    --bm-accent-soft:rgba(99,102,241,.20);
    --bm-accent-bd:rgba(129,140,248,.48);
    --bm-btn-hover-bg:rgba(99,102,241,.16);
    --bm-btn-dark:#6366F1;
    --bm-btn-dark-hover:#4F46E5;
    --bm-pill-lime-bg:rgba(163,230,53,.18);
    --bm-pill-lime-bd:rgba(163,230,53,.42);
    --bm-pill-lime-ink:#BEF264;
    --bm-pill-amber-bg:rgba(245,158,11,.18);
    --bm-pill-amber-bd:rgba(245,158,11,.42);
    --bm-pill-amber-ink:#FCD34D;
    --bm-seg-off:#2A3042;
    --bm-lslot:#2A3042;
    --bm-lslot-cur:#F8FAFC;
    --bm-chart-grid:rgba(255,255,255,.07);
    --bm-chart-grid-b:rgba(255,255,255,.13);
    --bm-chart-dot-v:#475569;
    --bm-chart-dot-a:#334155;
    --bm-ext-bg:#141824;
    --bm-film-bd:rgba(255,255,255,.14);
    color-scheme:dark;
}
.bzm-root *{box-sizing:border-box}
.bzm-header{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px}
.bzm-brand{display:flex;align-items:center;gap:9px;min-width:0}
.bzm-icon{
    width:32px;height:32px;border-radius:10px;flex-shrink:0;
    background:linear-gradient(135deg,#6366F1 0%,#4F46E5 100%);
    color:#fff;display:flex;align-items:center;justify-content:center;
    font-size:15px;font-weight:700;box-shadow:0 4px 12px rgba(99,102,241,.28);
}
.bzm-title-wrap{min-width:0}
.bzm-title{font-size:14.5px;font-weight:700;color:var(--bm-ink-strong);letter-spacing:-.2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-sub{font-size:11px;color:var(--bm-ink3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-actions{display:flex;align-items:center;gap:6px;flex-shrink:0;flex-wrap:wrap;justify-content:flex-end}
.bzm-pill{
    display:inline-flex;align-items:center;gap:5px;
    padding:4px 10px;border-radius:999px;font-size:11px;font-weight:600;
    background:var(--bm-card);border:1px solid var(--bm-line-soft);color:var(--bm-ink2);
    white-space:nowrap;
}
.bzm-pill-lime{background:var(--bm-pill-lime-bg);border-color:var(--bm-pill-lime-bd);color:var(--bm-pill-lime-ink)}
.bzm-pill-indigo{background:var(--bm-accent-soft);border-color:var(--bm-accent-bd);color:var(--bm-accent-ink)}
.bzm-pill-amber{background:var(--bm-pill-amber-bg);border-color:var(--bm-pill-amber-bd);color:var(--bm-pill-amber-ink)}
.bzm-pill-dot{width:7px;height:7px;border-radius:50%;background:#22C55E;flex-shrink:0}
.bzm-pill-dot.live{animation:bzmPulse 2.4s ease-in-out infinite}
@keyframes bzmPulse{0%,100%{opacity:1;box-shadow:0 0 0 0 rgba(34,197,94,.45)}50%{opacity:.65;box-shadow:0 0 0 4px rgba(34,197,94,0)}}
.bzm-btn{
    border:1px solid var(--bm-line);background:var(--bm-card);color:var(--bm-ink2);
    border-radius:999px;padding:4px 10px;font-size:11px;font-weight:600;
    cursor:pointer;transition:all .15s ease;font-family:inherit;white-space:nowrap;
}
.bzm-btn:hover{border-color:var(--bm-accent2);color:var(--bm-accent-hi);background:var(--bm-btn-hover-bg)}
.bzm-btn-dark{background:var(--bm-btn-dark);border-color:var(--bm-btn-dark);color:#FFFFFF}
.bzm-btn-dark:hover{background:var(--bm-btn-dark-hover);color:#FFFFFF;border-color:var(--bm-btn-dark-hover)}

.bzm-grid{display:grid;grid-template-columns:1.12fr 1fr;gap:10px;margin-bottom:10px;align-items:stretch}
.bzm-col{display:flex;flex-direction:column;gap:10px;min-width:0}
.bzm-card{
    background:var(--bm-card);border:1px solid var(--bm-card-bd);border-radius:14px;
    padding:10px 12px;box-shadow:var(--bm-card-shadow);
    min-width:0;
}
.bzm-create-card{flex:1;display:flex;flex-direction:column}
.bzm-card-hd{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px}
.bzm-card-title{font-size:12.5px;font-weight:700;color:var(--bm-ink-strong);display:flex;align-items:center;gap:6px}

.bzm-seg{
    display:flex;background:var(--bm-seg-bg);border-radius:10px;padding:3px;gap:3px;
}
.bzm-seg-btn{
    flex:1;border:none;background:transparent;color:var(--bm-ink3);
    border-radius:8px;padding:4px 6px;font-size:11px;font-weight:600;
    cursor:pointer;transition:all .15s ease;font-family:inherit;white-space:nowrap;
}
.bzm-seg-btn:hover{color:var(--bm-ink-strong)}
.bzm-seg-btn.active{background:var(--bm-accent);color:#FFFFFF;box-shadow:0 2px 6px rgba(91,95,239,.28)}
.bzm-seg-btn.active-dark{background:var(--bm-btn-dark);color:#FFFFFF;box-shadow:0 2px 6px rgba(24,24,27,.22)}

.bzm-textarea{
    width:100%;min-height:84px;flex:1;resize:none;border:1px solid var(--bm-line-soft);border-radius:10px;
    padding:8px 10px;font-size:12px;line-height:1.5;color:var(--bm-ink);
    background:var(--bm-surf);outline:none;font-family:inherit;user-select:text;
    margin-top:8px;transition:border-color .15s ease,background .15s ease;
}
.bzm-textarea:focus{border-color:var(--bm-accent);background:var(--bm-card)}

/* 创作控制台 · 专业 2×2 规格网格与统一控件语言 */
.bzm-mode-badge{font-size:10px;font-weight:600;color:var(--bm-ink3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-ctrl-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.bzm-ctrl-cell{
    background:var(--bm-surf);border:1px solid var(--bm-line-soft);border-radius:10px;
    padding:7px 9px;display:flex;flex-direction:column;gap:6px;min-width:0;
    transition:opacity .15s ease,border-color .15s ease;
}
.bzm-ctrl-cell:focus-within{border-color:var(--bm-accent2)}
.bzm-ctrl-cell.span-2{grid-column:1 / -1}
.bzm-ctrl-cell.is-muted{opacity:.48}
.bzm-ctrl-hd{display:flex;align-items:center;justify-content:space-between;gap:6px;min-height:18px}
.bzm-ctrl-lbl{font-size:10.5px;font-weight:700;color:var(--bm-ink2);white-space:nowrap}
.bzm-ctrl-tools{display:inline-flex;align-items:center;gap:3px;flex-wrap:nowrap}
.bzm-mini-pill{
    padding:1px 6px;font-size:10px;font-weight:600;border-radius:6px;
    border:1px solid var(--bm-line-soft);background:var(--bm-card);color:var(--bm-ink3);
    cursor:pointer;line-height:1.45;font-family:inherit;transition:all .12s ease;white-space:nowrap;
}
.bzm-mini-pill:hover{border-color:var(--bm-accent2);color:var(--bm-ink)}
.bzm-mini-pill.active{background:var(--bm-accent);border-color:var(--bm-accent);color:#fff}

.bzm-canvas-bar{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:6px}
.bzm-canvas-bar .bzm-dd{min-width:0}
.bzm-canvas-bar .bzm-dd-btn{height:26px;width:100%;justify-content:space-between;padding:0 8px}
.bzm-dim-pair{
    display:inline-flex;align-items:center;gap:2px;height:26px;padding:0 6px;
    background:var(--bm-card);border:1px solid var(--bm-line);border-radius:8px;
}
.bzm-dim-pair:focus-within{border-color:var(--bm-accent)}
.bzm-bare-num{
    border:none;background:transparent;color:var(--bm-ink);font-size:11.5px;font-weight:600;
    font-family:'Consolas','Segoe UI',monospace;text-align:center;outline:none;padding:0;
    user-select:text;-moz-appearance:textfield;
}
.bzm-bare-num::-webkit-outer-spin-button,.bzm-bare-num::-webkit-inner-spin-button{-webkit-appearance:none;margin:0}
.bzm-input-unit{
    display:flex;align-items:center;gap:4px;height:26px;padding:0 8px;
    background:var(--bm-card);border:1px solid var(--bm-line);border-radius:8px;
}
.bzm-input-unit:focus-within{border-color:var(--bm-accent)}
.bzm-input-unit .bzm-bare-num{flex:1;width:100%;text-align:left}
.bzm-unit-txt{font-size:10px;font-weight:600;color:var(--bm-ink3);white-space:nowrap;user-select:none}
.bzm-sec-val{
    display:inline-flex;align-items:center;gap:2px;height:20px;padding:0 6px;
    background:var(--bm-card);border:1px solid var(--bm-line);border-radius:6px;
}
.bzm-sec-val:focus-within{border-color:var(--bm-accent)}
.bzm-hw-strat{margin-top:8px;padding-top:8px;border-top:1px dashed var(--bm-line-soft)}
.bzm-hw-strat-hd{display:flex;align-items:center;justify-content:space-between;margin-bottom:5px}

.bzm-hint{font-size:10.5px;color:var(--bm-ink3);margin-top:4px}
.bzm-row{display:flex;align-items:center;gap:6px;margin-top:8px}
.bzm-label{font-size:11px;font-weight:600;color:var(--bm-ink2);white-space:nowrap;min-width:44px}
.bzm-chips{display:flex;flex-wrap:wrap;gap:4px;flex:1}
.bzm-chip{
    border:1px solid var(--bm-line-soft);background:var(--bm-surf2);color:var(--bm-ink2);
    border-radius:8px;padding:3px 7px;font-size:11px;font-weight:600;
    cursor:pointer;font-family:inherit;transition:all .12s ease;white-space:nowrap;
}
.bzm-chip:hover{border-color:var(--bm-accent2);color:var(--bm-accent-hi)}
.bzm-chip.active{background:var(--bm-accent-soft);border-color:var(--bm-accent2);color:var(--bm-accent-ink)}

.bzm-slider-wrap{display:flex;align-items:center;gap:6px;flex:1;min-width:0}
.bzm-range{
    flex:1;min-width:60px;height:5px;accent-color:var(--bm-accent);cursor:pointer;margin:0;
}
.bzm-num{
    width:56px;border:1px solid var(--bm-line);border-radius:7px;padding:3px 6px;
    font-size:11.5px;font-weight:600;color:var(--bm-ink);background:var(--bm-surf);
    text-align:center;outline:none;font-family:'Consolas','Segoe UI',monospace;user-select:text;
}
.bzm-num:focus{border-color:var(--bm-accent);background:var(--bm-card)}
.bzm-text{
    flex:1;min-width:0;border:1px solid var(--bm-line);border-radius:8px;padding:4px 8px;
    font-size:11.5px;color:var(--bm-ink);background:var(--bm-surf);outline:none;
    font-family:inherit;user-select:text;
}
.bzm-text:focus{border-color:var(--bm-accent);background:var(--bm-card)}
.bzm-select{
    flex:1;min-width:0;border:1px solid var(--bm-line);border-radius:8px;padding:4px 6px;
    font-size:11.5px;color:var(--bm-ink);background:var(--bm-surf);outline:none;
    font-family:inherit;cursor:pointer;text-overflow:ellipsis;
}
.bzm-select:focus{border-color:var(--bm-accent);background:var(--bm-card)}

/* 10 格分段胶囊条（参考图核心特征） */
.bzm-gpu-line{display:flex;align-items:baseline;justify-content:space-between;gap:6px;margin-bottom:6px}
.bzm-gpu-name{font-size:12.5px;font-weight:700;color:var(--bm-ink-strong);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-gpu-sub{font-size:10.5px;color:var(--bm-ink3);font-family:'Consolas',monospace;white-space:nowrap}
.bzm-meter-row{display:grid;grid-template-columns:54px 1fr 84px;align-items:center;gap:6px;margin-top:5px}
.bzm-meter-lbl{font-size:11px;color:var(--bm-ink3);font-weight:600}
.bzm-pills{display:grid;grid-template-columns:repeat(10,1fr);gap:3px}
.bzm-pseg{height:7px;border-radius:999px;background:var(--bm-seg-off);transition:background .2s ease}
.bzm-pseg.on-vram{background:#6366F1}
.bzm-pseg.on-ram{background:#22C55E}
.bzm-pseg.on-attn{background:#38BDF8}
.bzm-pseg.on-disk{background:#FB923C}
.bzm-meter-val{font-size:10.5px;font-weight:700;color:var(--bm-ink2);text-align:right;font-family:'Consolas',monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* 模型健康选择列表 */
.bzm-kv{display:grid;grid-template-columns:64px 1fr;align-items:center;gap:6px;margin-top:5px}
.bzm-k{font-size:11px;color:var(--bm-ink3);font-weight:600}
.bzm-ext-row{display:flex;gap:5px;margin-bottom:6px}

/* 实时监控与画面预览卡（40层 + Shifted Euler + Live Preview） */
.bzm-mon-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.bzm-mon-meta{font-size:11px;color:var(--bm-ink3);font-family:'Consolas',monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-layers-hd{display:flex;justify-content:space-between;font-size:10px;color:var(--bm-ink3);margin-bottom:4px}
.bzm-layers{display:grid;grid-template-columns:repeat(40,1fr);gap:2px;height:14px;margin-bottom:8px}
.bzm-lslot{border-radius:2px;background:var(--bm-lslot);transition:background .12s ease}
.bzm-lslot.dense-done{background:#6366F1}
.bzm-lslot.moe-done{background:#10B981}
.bzm-lslot.cur{background:var(--bm-lslot-cur);box-shadow:0 0 0 1px #6366F1}

.bzm-mon-body{display:grid;grid-template-columns:1fr 1fr;gap:10px;align-items:stretch}
.bzm-chart-box{
    background:var(--bm-surf);border:1px solid var(--bm-card-bd);border-radius:10px;padding:7px 9px;
    display:flex;flex-direction:column;justify-content:space-between;min-width:0;
}
.bzm-radar-hd{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:5px;flex-wrap:wrap}
.bzm-radar-title{display:inline-flex;align-items:center;gap:5px;font-size:10.5px;font-weight:700;color:var(--bm-ink2);white-space:nowrap}
.bzm-radar-badge{
    font-size:9.5px;font-weight:700;padding:1px 6px;border-radius:999px;
    background:var(--bm-accent-soft);color:var(--bm-accent-ink);border:1px solid var(--bm-accent-bd);
    font-family:'Consolas',monospace;
}
.bzm-radar-badge.live{background:var(--bm-lime-bg);color:var(--bm-lime-ink);border-color:var(--bm-lime-bd)}
.bzm-radar-filters{display:inline-flex;align-items:center;gap:3px;flex-wrap:nowrap}
.bzm-rf-btn{
    padding:1px 5px;font-size:9.5px;font-weight:600;border-radius:6px;
    border:1px solid var(--bm-line-soft);background:transparent;color:var(--bm-ink3);
    cursor:pointer;line-height:1.45;font-family:inherit;transition:all .12s ease;white-space:nowrap;
}
.bzm-rf-btn:hover{border-color:var(--bm-accent2);color:var(--bm-ink)}
.bzm-rf-btn.active{background:var(--bm-accent);color:#fff;border-color:var(--bm-accent)}
.bzm-rf-btn[data-rfilter="zero"].active{background:#F43F5E;border-color:#F43F5E;color:#fff}
.bzm-rf-btn[data-rfilter="vram"].active{background:#6366F1;border-color:#6366F1;color:#fff}
.bzm-rf-btn[data-rfilter="ram"].active{background:#10B981;border-color:#10B981;color:#fff}
.bzm-rf-btn[data-rfilter="active"].active{background:#0EA5E9;border-color:#0EA5E9;color:#fff}
.bzm-rf-clear{
    padding:1px 5px;font-size:10px;border-radius:6px;border:1px solid var(--bm-line-soft);
    background:transparent;color:var(--bm-ink3);cursor:pointer;line-height:1.35;margin-left:1px;
}
.bzm-rf-clear:hover{border-color:#F43F5E;color:#F43F5E}
.bzm-radar-wrap{
    position:relative;width:100%;height:88px;border-radius:7px;overflow:hidden;
    border:1px solid var(--bm-line-soft);background:var(--bm-well);cursor:crosshair;
}
.bzm-radar-canvas{width:100%;height:100%;display:block}
.bzm-radar-legend{
    display:flex;align-items:center;gap:8px;font-size:9.5px;color:var(--bm-ink3);margin-top:4px;
    flex-wrap:wrap;line-height:1.2;
}
.bzm-radar-leg-it{display:inline-flex;align-items:center;gap:3px;white-space:nowrap}
.bzm-radar-dot{width:7px;height:7px;border-radius:2px;display:inline-block;flex:0 0 auto}
.bzm-radar-ft{
    display:flex;justify-content:space-between;align-items:center;gap:6px;
    font-size:10px;color:var(--bm-ink3);font-family:'Consolas',monospace;margin-top:4px;
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.bzm-radar-ft.hovering{color:var(--bm-ink-strong);font-weight:600}

.bzm-film-box{
    position:relative;background:#0F172A;border:1px solid var(--bm-film-bd);border-radius:10px;
    overflow:hidden;min-height:110px;max-height:190px;display:flex;align-items:center;justify-content:center;
    min-width:0;
}
.bzm-film-box img{width:100%;height:100%;object-fit:contain;display:block}
.bzm-film-empty{
    display:flex;flex-direction:column;align-items:center;justify-content:center;gap:5px;
    padding:12px 10px;text-align:center;color:#94A3B8;user-select:none;
}
.bzm-film-empty-ico{
    width:28px;height:28px;border-radius:8px;border:1px dashed rgba(148,163,184,.35);
    display:flex;align-items:center;justify-content:center;font-size:13px;color:#64748B;
}
.bzm-film-empty-txt{font-size:10.5px;font-weight:600;color:#CBD5E1}
.bzm-film-empty-sub{font-size:9.5px;color:#64748B}
.bzm-film-tag{
    position:absolute;left:7px;bottom:7px;background:rgba(15,23,42,.78);color:#F8FAFC;
    padding:2px 7px;border-radius:999px;font-size:10px;font-weight:600;backdrop-filter:blur(4px);
}

/* 高级参数 · 三阶渐进式工作台（A+B+C 融合） */
.bzm-adv{
    margin-top:10px;background:var(--bm-card);border:1px solid var(--bm-card-bd);border-radius:14px;
    padding:10px 12px;box-shadow:var(--bm-card-shadow);
}
.bzm-scene-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:10px}
.bzm-scene-card{
    display:flex;flex-direction:column;align-items:flex-start;gap:2px;
    padding:8px 10px;border-radius:11px;border:1px solid var(--bm-line-soft);
    background:var(--bm-surf);color:var(--bm-ink);cursor:pointer;text-align:left;
    font-family:inherit;transition:all .15s ease;
}
.bzm-scene-card:hover{border-color:var(--bm-accent2);background:var(--bm-btn-hover-bg)}
.bzm-scene-card.active{
    border-color:var(--bm-accent);background:var(--bm-accent-soft);
    box-shadow:0 0 0 1px var(--bm-accent-bd);
}
.bzm-scene-title{font-size:11.5px;font-weight:700;color:var(--bm-ink-strong)}
.bzm-scene-card.active .bzm-scene-title{color:var(--bm-accent-ink)}
.bzm-scene-desc{font-size:10px;color:var(--bm-ink3);line-height:1.3}

.bzm-refiner-box{
    background:var(--bm-surf);border:1px solid var(--bm-line-soft);border-radius:11px;
    padding:8px 10px;margin-bottom:8px;
}
.bzm-refiner-box.on{border-color:var(--bm-accent-bd);background:var(--bm-accent-soft)}
.bzm-refiner-hd{display:flex;align-items:center;justify-content:space-between;gap:8px}
.bzm-refiner-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:8px;padding-top:8px;border-top:1px dashed var(--bm-line-soft)}

.bzm-quick-row{display:grid;grid-template-columns:1.25fr 0.75fr 1fr;gap:8px;align-items:end;margin-bottom:8px}
.bzm-managed-bar{
    display:flex;align-items:center;justify-content:space-between;gap:8px;
    padding:6px 9px;border-radius:9px;background:var(--bm-surf2);
    border:1px solid var(--bm-line-soft);font-size:10.5px;color:var(--bm-ink3);
}
.bzm-managed-text{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

.bzm-exp-toggle{
    width:100%;margin-top:8px;padding:6px 10px;border-radius:9px;
    border:1px dashed var(--bm-line);background:transparent;color:var(--bm-ink3);
    font-size:11px;font-weight:600;cursor:pointer;font-family:inherit;
    display:flex;align-items:center;justify-content:space-between;transition:all .15s ease;
}
.bzm-exp-toggle:hover{border-color:var(--bm-accent2);color:var(--bm-accent-hi);background:var(--bm-btn-hover-bg)}
.bzm-exp-wrap{
    margin-top:8px;padding-top:8px;border-top:1px solid var(--bm-line-soft);
}
.bzm-exp-hd{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}
.bzm-tabs{display:flex;background:var(--bm-seg-bg);border-radius:9px;padding:3px;gap:3px;flex:1}
.bzm-tab{
    flex:1;border:none;background:transparent;color:var(--bm-ink3);
    border-radius:7px;padding:4px 8px;font-size:11px;font-weight:600;
    cursor:pointer;font-family:inherit;transition:all .14s ease;white-space:nowrap;
}
.bzm-tab:hover{color:var(--bm-ink-strong)}
.bzm-tab.active{background:var(--bm-accent);color:#FFFFFF;box-shadow:0 2px 6px rgba(91,95,239,.26)}

.bzm-adv-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:6px}
.bzm-field{display:flex;flex-direction:column;gap:3px;min-width:0}
.bzm-field label{font-size:10.5px;color:var(--bm-ink3);font-weight:600}
.bzm-checks{display:flex;flex-wrap:wrap;gap:12px;margin-top:4px}
.bzm-chk{display:inline-flex;align-items:center;gap:5px;font-size:11px;color:var(--bm-ink2);cursor:pointer}
.bzm-chk input{accent-color:var(--bm-accent);cursor:pointer;margin:0}

/* 媒体架 / 文案台内嵌槽位快速绑定条（接入时自动显现，未接时隐藏） */
.bzm-rack-bar{
    margin-bottom:10px;background:var(--bm-card);border:1px solid var(--bm-accent-bd);border-radius:13px;
    padding:8px 11px;box-shadow:0 2px 8px rgba(99,102,241,.07);
}
.bzm-rack-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.bzm-rack-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.bzm-rack-item{display:flex;align-items:center;gap:5px;min-width:0}
.bzm-rack-lbl{font-size:10.5px;font-weight:700;color:var(--bm-ink2);white-space:nowrap}
.bzm-textarea.ext-linked{opacity:.55;background:var(--bm-ext-bg)}

/* 画布比例 + 分辨率预设弹出下拉菜单（白瓷 / 暗室双主题） */
.bzm-dd{position:relative;display:inline-flex;align-items:center}
.bzm-dd-btn{
    display:inline-flex;align-items:center;justify-content:space-between;gap:5px;
    border:1px solid var(--bm-line);background:var(--bm-surf);color:var(--bm-ink);
    border-radius:8px;padding:3px 8px;height:26px;font-size:11.5px;font-weight:600;
    cursor:pointer;font-family:'Consolas','Segoe UI','Microsoft YaHei UI',sans-serif;
    white-space:nowrap;transition:all .14s ease;
}
.bzm-dd-btn:hover,.bzm-dd.open .bzm-dd-btn{
    border-color:var(--bm-accent2);background:var(--bm-card);color:var(--bm-ink-strong);
}
.bzm-dd-caret{font-size:9px;opacity:.7;margin-left:1px}
.bzm-dd-menu{
    display:none;position:absolute;top:calc(100% + 5px);left:0;z-index:9999;
    min-width:196px;max-height:276px;overflow-y:auto;padding:5px;
    border-radius:12px;border:1px solid var(--bm-line);background:var(--bm-card);
    box-shadow:0 12px 28px rgba(15,23,42,.22);
    flex-direction:column;gap:3px;
}
.bzm-root[data-theme="dark"] .bzm-dd-menu{
    background:#191D29;border-color:#2E364D;box-shadow:0 14px 32px rgba(0,0,0,.55);
}
.bzm-dd.open .bzm-dd-menu{display:flex}
.bzm-dd-item{
    display:flex;align-items:center;justify-content:space-between;gap:12px;
    width:100%;padding:6px 10px;border-radius:8px;
    border:1px solid var(--bm-line-soft);background:var(--bm-surf);
    color:var(--bm-ink);font-size:11.5px;font-weight:600;
    cursor:pointer;text-align:left;white-space:nowrap;
    font-family:'Consolas','Segoe UI','Microsoft YaHei UI',sans-serif;
    transition:all .12s ease;
}
.bzm-dd-item:hover{border-color:var(--bm-accent2);background:var(--bm-btn-hover-bg);color:var(--bm-ink-strong)}
.bzm-dd-item.active{
    border-color:var(--bm-accent);background:var(--bm-accent-soft);color:var(--bm-accent-ink);
    box-shadow:inset 0 0 0 1px var(--bm-accent-bd);
}
.bzm-root[data-theme="dark"] .bzm-dd-item.active{
    border-color:#38BDF8;background:rgba(56,189,248,.14);color:#7DD3FC;
    box-shadow:inset 0 0 0 1px rgba(56,189,248,.35);
}
.bzm-dd-tag{font-size:10px;font-weight:500;color:var(--bm-ink3);font-family:'Microsoft YaHei UI',sans-serif}
.bzm-dd-item.active .bzm-dd-tag{color:inherit;opacity:.85}
`;
    document.head.appendChild(style);
})();

function fmtSec(s) {
    if (s == null || !isFinite(s) || s < 0) return "--";
    if (s < 60) return `${s.toFixed(1)}s`;
    const total = Math.round(s);
    const m = Math.floor(total / 60);
    const rem = total % 60;
    return `${m}分${rem}秒`;
}

function shiftCurve(u, s) {
    return (s * u) / (1 + (s - 1) * u);
}

function pinPortLabels(node) {
    if (Array.isArray(node.inputs)) {
        for (const inp of node.inputs) {
            if (INPUT_LABELS[inp.name]) inp.label = INPUT_LABELS[inp.name];
        }
    }
    if (Array.isArray(node.outputs)) {
        for (const out of node.outputs) {
            if (OUTPUT_LABELS[out.name]) out.label = OUTPUT_LABELS[out.name];
        }
    }
}

function hideConfigWidget(node) {
    const w = node.widgets?.find((x) => x.name === "config_json");
    if (!w) return null;
    w.hidden = true;
    w.computeSize = () => [0, -4];
    w.draw = () => {};
    w.mouse = () => {};
    w.serializeValue = () => JSON.stringify(node._bzCfg || DEFAULT_CFG);
    return w;
}

function saveState(node) {
    const json = JSON.stringify(node._bzCfg || DEFAULT_CFG);
    node.imgs = null;
    node.properties = node.properties || {};
    node.properties.bz_magi2_cfg = { ...(node._bzCfg || DEFAULT_CFG) };
    const w = node.widgets?.find((x) => x.name === "config_json");
    if (w) w.value = json;
}

function restoreState(node, info) {
    let restored = null;
    if (info?.properties?.bz_magi2_cfg && typeof info.properties.bz_magi2_cfg === "object") {
        restored = info.properties.bz_magi2_cfg;
    } else if (node.properties?.bz_magi2_cfg && typeof node.properties.bz_magi2_cfg === "object") {
        restored = node.properties.bz_magi2_cfg;
    } else {
        const w = node.widgets?.find((x) => x.name === "config_json");
        const raw = w?.value || (Array.isArray(info?.widgets_values) ? info.widgets_values[0] : null);
        if (typeof raw === "string" && raw.trim().startsWith("{")) {
            try {
                restored = JSON.parse(raw);
            } catch {}
        }
    }
    const merged = { ...DEFAULT_CFG, ...(restored || {}) };
    merged.seconds = Math.max(0, Math.min(30, Math.round(Number(merged.seconds ?? 5) || 0)));
    if (node._bzCfg && typeof node._bzCfg === "object") {
        for (const k of Object.keys(node._bzCfg)) delete node._bzCfg[k];
        Object.assign(node._bzCfg, merged);
    } else {
        node._bzCfg = merged;
    }
    saveState(node);
}

function measureRootHeight(node) {
    const root = node._bzUI?.root;
    if (!root || !root.isConnected) return 0;
    // offsetHeight 不受画布 transform:scale 影响，且 .bzm-root 包在 .bzm-host 内保持自然高度
    const h = Math.ceil(Math.max(root.offsetHeight || 0, root.scrollHeight || 0));
    return h > 160 ? h : 0;
}

function computePanelHeight(node) {
    const measured = measureRootHeight(node);
    if (measured > 0) return measured + 8;
    // 尚未挂载时的估算初值（贴近 740px 宽下的实际渲染高度）
    let h = 752;
    if (node._bzFilmUrl) h += 64;
    if (node._bzAdvOpen) h += 286;
    return h;
}

function computeTargetNodeHeight(node, panelH) {
    // 优先通过 node.computeSize() 自动计入顶部标题栏与 4 个端口的真实占位，再留底部呼吸留白
    const cs = typeof node.computeSize === "function" ? node.computeSize() : [DEFAULT_WIDTH, panelH + 116];
    return Math.ceil(Math.max(cs[1] || 0, panelH + 116)) + 10;
}

function syncNodeSize(node) {
    const panelH = computePanelHeight(node);
    node._bzPanelH = panelH;
    if (node._bzDomW) {
        node._bzDomW.computeSize = () => [node.size?.[0] || DEFAULT_WIDTH, panelH];
        if (node._bzDomW.options) {
            node._bzDomW.options.getMinHeight = () => panelH;
        }
    }
    const targetW = Math.max(DEFAULT_WIDTH, Number(node.properties?._bz_w || 0), node.size?.[0] || DEFAULT_WIDTH);
    const totalH = computeTargetNodeHeight(node, panelH);
    if (Math.abs((node.size?.[0] || 0) - targetW) <= 2 && Math.abs((node.size?.[1] || 0) - totalH) <= 2) {
        return;
    }
    node._bzFixingW = true;
    try {
        node.setSize([targetW, totalH]);
    } finally {
        node._bzFixingW = false;
    }
    node.setDirtyCanvas(true, true);
}

function createMeterRow(label, segClass) {
    const row = document.createElement("div");
    row.className = "bzm-meter-row";
    const lbl = document.createElement("div");
    lbl.className = "bzm-meter-lbl";
    lbl.textContent = label;
    const pills = document.createElement("div");
    pills.className = "bzm-pills";
    const segs = [];
    for (let i = 0; i < 10; i++) {
        const s = document.createElement("div");
        s.className = "bzm-pseg";
        pills.appendChild(s);
        segs.push(s);
    }
    const val = document.createElement("div");
    val.className = "bzm-meter-val";
    val.textContent = "--";
    row.append(lbl, pills, val);
    return {
        el: row,
        update(ratio, text) {
            const lit = Math.max(0, Math.min(10, Math.round(ratio * 10)));
            for (let i = 0; i < 10; i++) {
                segs[i].className = i < lit ? `bzm-pseg ${segClass}` : "bzm-pseg";
            }
            val.textContent = text;
            val.title = text;
        },
    };
}

function computeLayerRadarStats(radarData) {
    if (!radarData || !radarData.has_data || !Array.isArray(radarData.layers)) return null;
    if (radarData._layerStats) return radarData._layerStats;
    const layers = radarData.layers;
    const nLayers = layers.length;
    const epl = Math.max(1, Number(radarData.experts_per_layer) || 256);
    const chunk = Math.max(1, Number(radarData.chunk_experts) || 64);
    const counts = radarData.counts || [];
    const tiers = radarData.tiers || [];

    const stats = [];
    let maxZero = 0;
    let maxTokens = 1;
    let minTokens = Infinity;

    for (let li = 0; li < nLayers; li++) {
        const row = counts[li] || [];
        const trow = tiers[li] || [];
        let active = 0;
        let zero = 0;
        let vramAct = 0;
        let ramAct = 0;
        let diskAct = 0;
        let vramTot = 0;
        let ramTot = 0;
        let diskTot = 0;
        let sumTokens = 0;

        for (let ei = 0; ei < epl; ei++) {
            const c = Number(row[ei] || 0);
            const ci = Math.min(Math.max(0, trow.length - 1), Math.floor(ei / chunk));
            const tier = trow[ci] || 0; // 2=显存, 1=内存, 0=硬盘
            if (tier === 2) vramTot++;
            else if (tier === 1) ramTot++;
            else diskTot++;

            if (c > 0) {
                active++;
                sumTokens += c;
                if (tier === 2) vramAct++;
                else if (tier === 1) ramAct++;
                else diskAct++;
            } else {
                zero++;
            }
        }
        if (zero > maxZero) maxZero = zero;
        if (sumTokens > maxTokens) maxTokens = sumTokens;
        if (sumTokens > 0 && sumTokens < minTokens) minTokens = sumTokens;
        stats.push({
            layerNo: layers[li],
            total: epl,
            active,
            zero,
            vramAct,
            ramAct,
            diskAct,
            vramTot,
            ramTot,
            diskTot,
            sumTokens,
        });
    }
    if (!Number.isFinite(minTokens)) minTokens = 0;
    const result = { stats, maxZero, maxTokens, minTokens };
    radarData._layerStats = result;
    return result;
}

function renderExpertRadarCanvas(canvas, radarData, filterMode, isDark, hoverCell) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(180, Math.round(rect.width || canvas.clientWidth || 300));
    const cssH = Math.max(64, Math.round(rect.height || canvas.clientHeight || 88));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const needW = Math.round(cssW * dpr);
    const needH = Math.round(cssH * dpr);
    if (canvas.width !== needW || canvas.height !== needH) {
        canvas.width = needW;
        canvas.height = needH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const bg = isDark ? "#0B1120" : "#F8FAFC";
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    if (!radarData || !radarData.has_data || !Array.isArray(radarData.layers) || !radarData.layers.length) {
        // 空态占位微柱槽 + 中文提示
        const padX = 8;
        const padTop = 8;
        const padBot = 10;
        const plotW = Math.max(10, cssW - padX * 2);
        const plotH = Math.max(10, cssH - padTop - padBot);
        const step = plotW / 36;
        const bw = Math.max(2, step - 2);
        ctx.fillStyle = isDark ? "rgba(148,163,184,0.08)" : "rgba(15,23,42,0.06)";
        for (let i = 0; i < 36; i++) {
            const bh = plotH * (0.38 + 0.24 * Math.sin(i * 0.45));
            ctx.fillRect(padX + i * step, padTop + plotH - bh, bw, bh);
        }
        ctx.fillStyle = isDark ? "#94A3B8" : "#64748B";
        ctx.font = "11px 'Microsoft YaHei', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("运行 EntroPack 模型一次后，自动绘制 36 层专家雷达", cssW / 2, cssH / 2);
        return;
    }

    const computed = computeLayerRadarStats(radarData);
    if (!computed || !computed.stats.length) return;
    const { stats, maxZero, maxTokens, minTokens } = computed;
    const nLayers = stats.length;

    const padX = 6;
    const padTop = 6;
    const axisH = 13;
    const padBot = axisH + 2;
    const plotW = Math.max(10, cssW - padX * 2);
    const plotH = Math.max(16, cssH - padTop - padBot);
    const baseY = padTop + plotH;

    // 柔和水平参考线（50% 与 100%）
    ctx.strokeStyle = isDark ? "rgba(148,163,184,0.10)" : "rgba(15,23,42,0.07)";
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    for (const frac of [0, 0.5]) {
        const gy = Math.round(padTop + plotH * frac) + 0.5;
        ctx.beginPath(); ctx.moveTo(padX, gy); ctx.lineTo(cssW - padX, gy); ctx.stroke();
    }
    ctx.setLineDash([]);

    // 基线
    ctx.strokeStyle = isDark ? "rgba(148,163,184,0.20)" : "rgba(15,23,42,0.14)";
    ctx.beginPath(); ctx.moveTo(padX, Math.round(baseY) + 0.5); ctx.lineTo(cssW - padX, Math.round(baseY) + 0.5); ctx.stroke();

    const colW = plotW / nLayers;
    const gap = colW >= 7 ? 2 : (colW >= 4.5 ? 1.4 : 0.8);
    const barW = Math.max(2, colW - gap);
    const hoverLi = (hoverCell && hoverCell.li >= 0 && hoverCell.li < nLayers) ? hoverCell.li : -1;

    const trackBg = isDark ? "rgba(51,65,85,0.26)" : "rgba(226,232,240,0.75)";
    const cVram = "#6366F1"; // 显存常驻：蓝紫
    const cRam = "#10B981";  // 内存缓存：翡翠绿
    const cDisk = "#F59E0B"; // 硬盘直读：琥珀橙
    const cZero = "#F43F5E"; // 零激活：玫红

    const drawBarSeg = (x, yTop, w, h, color) => {
        if (h <= 0.2) return;
        ctx.fillStyle = color;
        ctx.fillRect(x, yTop, w, h);
    };

    for (let li = 0; li < nLayers; li++) {
        const st = stats[li];
        const x = padX + li * colW + gap * 0.5;
        const isDimmed = hoverLi >= 0 && hoverLi !== li;
        ctx.globalAlpha = isDimmed ? 0.38 : 1.0;

        // 统一柱槽底色，让结构整齐清爽
        ctx.fillStyle = trackBg;
        ctx.fillRect(x, padTop, barW, plotH);

        if (filterMode === "zero") {
            // 零活模式：按全层最大零活数动态满量程放大，精准锁定零活扎堆的层
            if (st.zero > 0) {
                const denom = Math.max(1, maxZero);
                const h = Math.max(3, (st.zero / denom) * plotH);
                drawBarSeg(x, baseY - h, barW, h, cZero);
            }
        } else if (filterMode === "vram") {
            const frac = st.vramTot / Math.max(1, st.total);
            if (frac > 0) {
                const h = Math.max(2.5, frac * plotH);
                drawBarSeg(x, baseY - h, barW, h, cVram);
            }
        } else if (filterMode === "ram") {
            const frac = st.ramTot / Math.max(1, st.total);
            if (frac > 0) {
                const h = Math.max(2.5, frac * plotH);
                drawBarSeg(x, baseY - h, barW, h, cRam);
            }
        } else if (filterMode === "active") {
            // 激活模式：按该层总路由热度做相对高度 + 天蓝渐变，一眼看清热层与冷层
            if (st.active > 0) {
                const span = Math.max(1, maxTokens - minTokens);
                const heat = maxTokens > minTokens ? ((st.sumTokens - minTokens) / span) : 1;
                const h = Math.max(4, (0.28 + 0.72 * heat) * plotH);
                const alpha = 0.55 + 0.45 * heat;
                drawBarSeg(x, baseY - h, barW, h, `rgba(14,165,233,${alpha.toFixed(2)})`);
            }
        } else {
            // 全部模式：36 层堆叠柱（从底到顶：显存常驻 → 内存缓存 → 硬盘直读 → 顶部零活玫红帽）
            // 若该层有零活，即便比例极小也保留 3px 可见玫红帽，绝不被激活块吞没
            const total = Math.max(1, st.total);
            let zeroH = 0;
            if (st.zero > 0) {
                zeroH = Math.max(3, (st.zero / total) * plotH);
                zeroH = Math.min(plotH, zeroH);
            }
            const actSpace = Math.max(0, plotH - zeroH - (zeroH > 0 && st.active > 0 ? 1 : 0));
            const actTotal = Math.max(1, st.active);
            const hVram = st.vramAct > 0 ? Math.max(1.5, (st.vramAct / actTotal) * actSpace) : 0;
            const hRam = st.ramAct > 0 ? Math.max(1.5, (st.ramAct / actTotal) * actSpace) : 0;
            const hDisk = st.diskAct > 0 ? Math.max(0, actSpace - hVram - hRam) : 0;

            let curY = baseY;
            if (hVram > 0) {
                const hh = Math.min(hVram, curY - padTop);
                curY -= hh;
                drawBarSeg(x, curY, barW, hh, cVram);
            }
            if (hRam > 0) {
                const hh = Math.min(hRam, curY - padTop);
                curY -= hh;
                drawBarSeg(x, curY, barW, hh, cRam);
            }
            if (hDisk > 0) {
                const hh = Math.min(hDisk, curY - padTop);
                curY -= hh;
                drawBarSeg(x, curY, barW, hh, cDisk);
            }
            if (zeroH > 0) {
                drawBarSeg(x, padTop, barW, zeroH, cZero);
            }
        }

        // 悬停柱外框高亮
        if (li === hoverLi) {
            ctx.globalAlpha = 1.0;
            ctx.strokeStyle = isDark ? "rgba(248,250,252,0.88)" : "rgba(15,23,42,0.75)";
            ctx.lineWidth = 1;
            ctx.strokeRect(x - 0.5, padTop - 0.5, barW + 1, plotH + 1);
        }
    }
    ctx.globalAlpha = 1.0;

    // 零活模式右上角轻标尺提示（说明已按峰值自动放大）
    if (filterMode === "zero") {
        ctx.fillStyle = isDark ? "rgba(244,63,94,0.85)" : "rgba(225,29,72,0.85)";
        ctx.font = "9.5px Consolas, 'Microsoft YaHei', monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "top";
        ctx.fillText(maxZero > 0 ? `单层峰值 ${maxZero} 个零活` : "全层无零活", cssW - padX - 1, padTop + 1);
    }

    // 内存模式：若所有层都没有专家 slab 进入 RAM，直接说明原因，避免误以为只是图没画出来
    if (filterMode === "ram" && !stats.some((st) => st.ramTot > 0)) {
        ctx.fillStyle = isDark ? "#94A3B8" : "#64748B";
        ctx.font = "10px 'Microsoft YaHei', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("当前模型内存缓存为 0（RAM 预算被非专家权重占满）", cssW / 2, cssH / 2);
    }

    // 底部极简层号标尺（首、1/3、2/3、尾）
    ctx.fillStyle = isDark ? "#64748B" : "#94A3B8";
    ctx.font = "9px Consolas, monospace";
    ctx.textBaseline = "bottom";
    const tickIdxs = Array.from(new Set([
        0,
        Math.floor((nLayers - 1) / 3),
        Math.floor(((nLayers - 1) * 2) / 3),
        nLayers - 1,
    ]));
    for (const ti of tickIdxs) {
        const tx = padX + (ti + 0.5) * colW;
        if (ti === 0) {
            ctx.textAlign = "left";
            ctx.fillText(`L${stats[ti].layerNo}`, padX, cssH - 1);
        } else if (ti === nLayers - 1) {
            ctx.textAlign = "right";
            ctx.fillText(`L${stats[ti].layerNo}`, cssW - padX, cssH - 1);
        } else {
            ctx.textAlign = "center";
            ctx.fillText(`L${stats[ti].layerNo}`, tx, cssH - 1);
        }
    }
}

function fillSelectOptions(sel, items, currentValue) {
    sel.innerHTML = "";
    const list = Array.isArray(items) && items.length ? items : [{ label: "自动 / 未发现", value: currentValue || "auto" }];
    let matched = false;
    for (const it of list) {
        const opt = document.createElement("option");
        opt.value = it.value;
        opt.textContent = it.label;
        opt.title = it.value;
        if (String(it.value) === String(currentValue)) {
            opt.selected = true;
            matched = true;
        }
        sel.appendChild(opt);
    }
    if (!matched && currentValue) {
        const opt = document.createElement("option");
        opt.value = currentValue;
        opt.textContent = currentValue;
        opt.selected = true;
        sel.appendChild(opt);
    }
    sel.title = sel.value || "";
}

function buildStudioUI(node) {
    const root = document.createElement("div");
    root.className = "bzm-root";
    // 阻断输入/点击事件冒泡，避免误触 ComfyUI 画布拖拽与快捷键
    for (const ev of ["mousedown", "pointerdown", "wheel", "keydown"]) {
        root.addEventListener(ev, (e) => e.stopPropagation());
    }

    if (!node._bzCfg || typeof node._bzCfg !== "object") {
        node._bzCfg = { ...DEFAULT_CFG };
    }
    // 动态穿透到 node._bzCfg，彻底避免 configure/restoreState 后闭包引用脱钩导致参数不生效
    const cfg = new Proxy(
        {},
        {
            get(_, prop) {
                return (node._bzCfg || DEFAULT_CFG)[prop];
            },
            set(_, prop, value) {
                if (!node._bzCfg || typeof node._bzCfg !== "object") {
                    node._bzCfg = { ...DEFAULT_CFG };
                }
                node._bzCfg[prop] = value;
                return true;
            },
        }
    );
    const refs = {};

    // ── 1. 顶栏 ───────────────────────────────────────────────
    const header = document.createElement("div");
    header.className = "bzm-header";
    header.innerHTML = `
        <div class="bzm-brand">
            <div class="bzm-icon">M2</div>
            <div class="bzm-title-wrap">
                <div class="bzm-title">MAGI-2 全能音视频引擎</div>
                <div class="bzm-sub">千卡自适应调度 · 音画同步生成</div>
            </div>
        </div>
        <div class="bzm-actions">
            <button type="button" class="bzm-btn" data-ref="refreshBtn" title="重新检测显存、内存与模型仓">刷新硬件</button>
            <button type="button" class="bzm-btn" data-ref="freeBtn" title="释放 ComfyUI 占用显存">释放显存</button>
            <button type="button" class="bzm-btn" data-ref="themeBtn" title="切换浅色白瓷 / 星夜暗室外观">☾ 暗室</button>
        </div>
    `;
    root.appendChild(header);

    // ── 1.5 内嵌媒体架/文案台槽位快速绑定条（未接线时隐藏）──────────
    const rackBar = document.createElement("div");
    rackBar.className = "bzm-rack-bar";
    rackBar.style.display = "none";
    rackBar.innerHTML = `
        <div class="bzm-rack-top">
            <div style="display:flex;align-items:center;gap:6px;min-width:0">
                <span class="bzm-card-title" style="font-size:12px">槽位快速绑定</span>
                <span class="bzm-pill bzm-pill-lime" data-ref="rackBadge">已接媒体架</span>
                <span class="bzm-pill bzm-pill-indigo" data-ref="promptLinkBadge" style="display:none">已接文案台提示词</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-shrink:0">
                <label class="bzm-chk"><input type="checkbox" data-ref="rackStripChk"><span>剥离@标签</span></label>
                <button type="button" class="bzm-btn" data-ref="rackRefreshBtn">刷新槽位</button>
            </div>
        </div>
        <div class="bzm-rack-grid" data-ref="rackGrid">
            <div class="bzm-rack-item"><span class="bzm-rack-lbl">首帧</span><select class="bzm-select" data-ref="rackFfSel"></select></div>
            <div class="bzm-rack-item"><span class="bzm-rack-lbl">参考图</span><select class="bzm-select" data-ref="rackRefSel"></select></div>
            <div class="bzm-rack-item"><span class="bzm-rack-lbl">引导音</span><select class="bzm-select" data-ref="rackAudSel"></select></div>
        </div>
    `;
    root.appendChild(rackBar);

    // ── 2. 中部双栏 Bento ────────────────────────────────────
    const grid = document.createElement("div");
    grid.className = "bzm-grid";

    // 左栏：创作控制台
    const leftCol = document.createElement("div");
    leftCol.className = "bzm-col";
    const createCard = document.createElement("div");
    createCard.className = "bzm-card bzm-create-card";
    createCard.innerHTML = `
        <div class="bzm-card-hd">
            <div class="bzm-card-title">创作控制台</div>
            <span class="bzm-mode-badge" data-ref="modeHint">纯提示词直出 · 接参考图自动 R2V</span>
        </div>
        <div class="bzm-seg" data-ref="modeSeg">
            <button type="button" class="bzm-seg-btn" data-mode="t2v">文生音视频</button>
            <button type="button" class="bzm-seg-btn" data-mode="i2v">图生音视频</button>
            <button type="button" class="bzm-seg-btn" data-mode="a2v">声音引导</button>
        </div>
        <textarea class="bzm-textarea" data-ref="promptInput" placeholder="输入画面与声音描述（支持中英文）…"></textarea>

        <div class="bzm-ctrl-grid">
            <div class="bzm-ctrl-cell span-2">
                <div class="bzm-ctrl-hd">
                    <span class="bzm-ctrl-lbl">画布规格</span>
                    <span style="font-size:10px;color:var(--bm-ink3)">16 倍数自动对齐</span>
                </div>
                <div class="bzm-canvas-bar">
                    <div class="bzm-dd" data-ref="aspectDd">
                        <button type="button" class="bzm-dd-btn" data-ref="aspectBtn" title="切换画幅比例">
                            <span data-ref="aspectLbl">16:9</span>
                            <span class="bzm-dd-caret">▾</span>
                        </button>
                        <div class="bzm-dd-menu" style="min-width:148px" data-ref="aspectMenu"></div>
                    </div>
                    <div class="bzm-dd" data-ref="resDd">
                        <button type="button" class="bzm-dd-btn" data-ref="resBtn" title="选择该比例下的分辨率预设">
                            <span data-ref="resLbl">预设</span>
                            <span class="bzm-dd-caret">▾</span>
                        </button>
                        <div class="bzm-dd-menu" data-ref="resMenu"></div>
                    </div>
                    <div class="bzm-dim-pair" title="自定义分辨率（自动按 16 倍数对齐）">
                        <input type="number" class="bzm-bare-num" style="width:40px" data-ref="widthNum" step="16" min="64" max="2048">
                        <span style="color:var(--bm-ink3);font-size:10px;font-weight:700">×</span>
                        <input type="number" class="bzm-bare-num" style="width:40px" data-ref="heightNum" step="16" min="64" max="2048">
                    </div>
                </div>
            </div>

            <div class="bzm-ctrl-cell span-2">
                <div class="bzm-ctrl-hd">
                    <span class="bzm-ctrl-lbl">视频时长</span>
                    <div class="bzm-ctrl-tools">
                        <div class="bzm-ctrl-tools" data-ref="secPresets">
                            <button type="button" class="bzm-mini-pill" data-sec="0">单帧</button>
                            <button type="button" class="bzm-mini-pill" data-sec="3">3s</button>
                            <button type="button" class="bzm-mini-pill" data-sec="5">5s</button>
                            <button type="button" class="bzm-mini-pill" data-sec="10">10s</button>
                        </div>
                        <div class="bzm-sec-val">
                            <input type="number" class="bzm-bare-num" style="width:26px" data-ref="secNum" min="0" max="30" step="1">
                            <span class="bzm-unit-txt">秒</span>
                        </div>
                    </div>
                </div>
                <input type="range" class="bzm-range" style="width:100%" data-ref="secSlider" min="0" max="30" step="1">
            </div>

            <div class="bzm-ctrl-cell" data-ref="fpsCell">
                <div class="bzm-ctrl-hd">
                    <span class="bzm-ctrl-lbl">帧率</span>
                    <div class="bzm-ctrl-tools" data-ref="fpsPresets">
                        <button type="button" class="bzm-mini-pill" data-fps="12.5">12.5</button>
                        <button type="button" class="bzm-mini-pill" data-fps="25">25</button>
                    </div>
                </div>
                <div class="bzm-input-unit">
                    <input type="number" class="bzm-bare-num" data-ref="fpsNum" min="1" max="60" step="0.5" title="支持手动输入（原生最佳 12.5 / 25）">
                    <span class="bzm-unit-txt" data-ref="fpsUnit">fps</span>
                </div>
            </div>

            <div class="bzm-ctrl-cell">
                <div class="bzm-ctrl-hd">
                    <span class="bzm-ctrl-lbl">随机种子</span>
                    <div class="bzm-ctrl-tools">
                        <button type="button" class="bzm-mini-pill" data-ref="seedRandBtn" title="设为 -1（每次运行自动随机）">随机</button>
                        <button type="button" class="bzm-mini-pill" data-ref="seedRollBtn" title="摇一个固定随机种子，便于复现画面">🎲</button>
                    </div>
                </div>
                <div class="bzm-input-unit">
                    <input type="number" class="bzm-bare-num" data-ref="seedNum" step="1" min="-1" title="-1 为每次随机，正整数为固定种子">
                    <span class="bzm-unit-txt" data-ref="seedTag">随机</span>
                </div>
            </div>

            <div class="bzm-ctrl-cell span-2">
                <div class="bzm-ctrl-hd">
                    <span class="bzm-ctrl-lbl">出片模式</span>
                    <div class="bzm-ctrl-tools">
                        <span style="font-size:10px;color:var(--bm-ink3)">步数</span>
                        <div class="bzm-sec-val">
                            <input type="number" class="bzm-bare-num" style="width:26px" data-ref="stepsNum" min="1" max="32" step="1" title="自定义采样步数">
                            <span class="bzm-unit-txt">步</span>
                        </div>
                    </div>
                </div>
                <div class="bzm-seg" data-ref="quickSceneChips">
                    <button type="button" class="bzm-seg-btn" data-scene="fast_preview" title="官方 6 步加速配方 + 1步高清精修：6步 + DMD2 LoRA (强度1.0/auto跳层) + euler + magi2_shifted + Refiner（12.5→25fps ~2.1x）">⚡ 极速出片</button>
                    <button type="button" class="bzm-seg-btn" data-scene="hd_refiner" title="8步免 LoRA + 1步高清精修（12.5→25fps ~2.1x）">🎬 高清精修</button>
                    <button type="button" class="bzm-seg-btn" data-scene="native_hq" title="官方最佳画质：16步免 LoRA + unipc2_bh2_logsnr">💎 原生精绘</button>
                </div>
            </div>
        </div>
    `;
    leftCol.appendChild(createCard);

    // 右栏：上(千卡硬件自适应状态) + 下(模型与外部目录)
    const rightCol = document.createElement("div");
    rightCol.className = "bzm-col";

    const hwCard = document.createElement("div");
    hwCard.className = "bzm-card";
    hwCard.innerHTML = `
        <div class="bzm-card-hd">
            <div class="bzm-card-title"><span class="bzm-pill-dot live"></span>千卡硬件自适应<span style="font-size:10px;font-weight:500;color:var(--bm-ink3);margin-left:2px" data-ref="hwLiveTick">实时</span></div>
            <span class="bzm-pill" data-ref="shieldPill">保护 -2.5 GB</span>
        </div>
        <div class="bzm-gpu-line">
            <div class="bzm-gpu-name" data-ref="gpuName">检测显卡中…</div>
            <div class="bzm-gpu-sub" data-ref="gpuArch">--</div>
        </div>
        <div data-ref="metersBox"></div>
        <div class="bzm-hint" style="margin-top:6px;display:flex;justify-content:space-between" data-ref="hwFoot">
            <span data-ref="ioBadge">等待探测</span>
            <span data-ref="hwDetail" style="font-family:Consolas,monospace">--</span>
        </div>
        <div class="bzm-hw-strat">
            <div class="bzm-hw-strat-hd">
                <span class="bzm-ctrl-lbl">N卡显存策略</span>
                <span style="font-size:10px;color:var(--bm-ink3)">实时联动上方预算</span>
            </div>
            <div class="bzm-seg" data-ref="strategySeg">
                <button type="button" class="bzm-seg-btn" data-st="conservative">保守防爆</button>
                <button type="button" class="bzm-seg-btn" data-st="balanced">智能满载(推荐)</button>
                <button type="button" class="bzm-seg-btn" data-st="aggressive">极限压榨</button>
            </div>
        </div>
    `;

    const modelCard = document.createElement("div");
    modelCard.className = "bzm-card";
    modelCard.innerHTML = `
        <div class="bzm-card-hd">
            <div class="bzm-card-title">模型仓与外部目录</div>
            <span class="bzm-pill bzm-pill-lime" data-ref="modelHealth">检测中</span>
        </div>
        <div class="bzm-ext-row">
            <input type="text" class="bzm-text" data-ref="extraDirInput" placeholder="外部模型目录（如 E:\\Models\\magi2，支持任意盘符，留空用默认）">
            <button type="button" class="bzm-btn bzm-btn-dark" data-ref="scanDirBtn">扫描</button>
        </div>
        <div class="bzm-kv"><span class="bzm-k">视频主模型</span><select class="bzm-select" data-ref="modelSel"></select></div>
        <div class="bzm-kv"><span class="bzm-k">加速 LoRA</span><select class="bzm-select" data-ref="loraSel"></select></div>
        <div class="bzm-kv"><span class="bzm-k">文本编码器</span><select class="bzm-select" data-ref="teSel"></select></div>
        <div class="bzm-kv"><span class="bzm-k">视频解码</span><select class="bzm-select" data-ref="vdecSel"></select></div>
        <div class="bzm-kv"><span class="bzm-k">音频解码</span><select class="bzm-select" data-ref="adecSel"></select></div>
        <div class="bzm-kv"><span class="bzm-k">首帧 VAE</span><select class="bzm-select" data-ref="ivaeSel"></select></div>
    `;
    rightCol.append(hwCard, modelCard);
    grid.append(leftCol, rightCol);
    root.appendChild(grid);

    // ── 3. 底部实时监控与画面预览 Bento 卡（40层 + 曲线 + Live Preview）────
    const monCard = document.createElement("div");
    monCard.className = "bzm-card";
    monCard.innerHTML = `
        <div class="bzm-mon-top">
            <div class="bzm-card-title">
                <span>实时调度与预览</span>
                <span class="bzm-pill" data-ref="monPhase">待命</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;min-width:0">
                <span class="bzm-mon-meta" data-ref="monMeta">40 层就绪 · 预计耗时待运行</span>
                <button type="button" class="bzm-btn" data-ref="advToggleBtn">高级参数 ▾</button>
            </div>
        </div>
        <div class="bzm-layers-hd">
            <span>40 LAYERS · 首尾 2 层 Dense（蓝紫），中间 36 层 MoE（翡翠绿）</span>
            <span data-ref="layerCounter" style="font-family:Consolas,monospace">L0 / 40</span>
        </div>
        <div class="bzm-layers" data-ref="layersBar"></div>
        <div class="bzm-mon-body" data-ref="monBody">
            <div class="bzm-chart-box">
                <div class="bzm-radar-hd">
                    <span class="bzm-radar-title" title="仅统计展示 36 层 MoE 的累计专家激活、零激活与 slab 存放层级；不参与采样，也不会额外提速或减少必须读取的字节量">
                        <span>专家雷达</span>
                        <span class="bzm-radar-badge" data-ref="radarBadge">待采集</span>
                    </span>
                    <div class="bzm-radar-filters" data-ref="radarFilters">
                        <button type="button" class="bzm-rf-btn active" data-rfilter="all" title="显示显存/内存/硬盘分层与零激活占位；不显示命中次数">全部</button>
                        <button type="button" class="bzm-rf-btn" data-rfilter="active" title="按 36 层累计路由 token 总量比较冷热（不是当前步实时热力图）">激活</button>
                        <button type="button" class="bzm-rf-btn" data-rfilter="zero" title="累计从未被任何 token 命中的专家数（按层峰值放大）">零活</button>
                        <button type="button" class="bzm-rf-btn" data-rfilter="vram" title="常驻显存的专家数">显存</button>
                        <button type="button" class="bzm-rf-btn" data-rfilter="ram" title="进入内存缓存的专家数；若 RAM 预算被非专家权重占满则为 0">内存</button>
                        <button type="button" class="bzm-rf-clear" data-ref="radarClearBtn" title="清空当前模型的专家热度统计（不影响模型文件）">↺</button>
                    </div>
                </div>
                <div class="bzm-radar-wrap" title="仅统计，不改采样/不减少读取量">
                    <canvas class="bzm-radar-canvas" data-ref="radarCanvas"></canvas>
                </div>
                <div class="bzm-radar-legend">
                    <span class="bzm-radar-leg-it"><i class="bzm-radar-dot" style="background:#6366F1"></i>显存常驻</span>
                    <span class="bzm-radar-leg-it" data-ref="radarLegRam"><i class="bzm-radar-dot" style="background:#10B981"></i>内存缓存</span>
                    <span class="bzm-radar-leg-it"><i class="bzm-radar-dot" style="background:#F59E0B"></i>硬盘直读</span>
                    <span class="bzm-radar-leg-it"><i class="bzm-radar-dot" style="background:#F43F5E"></i>零激活专家</span>
                </div>
                <div class="bzm-radar-ft" data-ref="radarFoot">
                    <span data-ref="radarStatL">激活 -- · 零活 --</span>
                    <span data-ref="radarStatR">显存 -- · 内存 --</span>
                </div>
            </div>
            <div class="bzm-film-box" data-ref="filmBox">
                <div class="bzm-film-empty" data-ref="filmEmpty">
                    <span class="bzm-film-empty-ico">▶</span>
                    <span class="bzm-film-empty-txt" data-ref="filmEmptyTxt">实时画面预览</span>
                    <span class="bzm-film-empty-sub">采样出帧后自动刷新</span>
                </div>
                <img data-ref="filmImg" alt="Live Preview" style="display:none"/>
                <span class="bzm-film-tag" data-ref="filmTag" style="display:none">Preview</span>
            </div>
        </div>
    `;
    root.appendChild(monCard);

    // ── 4. 可折叠高级参数抽屉（A+B+C 融合：场景卡 + 常用精调 + 专家标签页）──
    const advCard = document.createElement("div");
    advCard.className = "bzm-adv";
    advCard.style.display = "none";
    advCard.innerHTML = `
        <div class="bzm-card-hd">
            <div class="bzm-card-title">精修与微调控制</div>
            <span class="bzm-pill bzm-pill-indigo" data-ref="sceneTag">智能托管</span>
        </div>

        <div class="bzm-refiner-box" data-ref="refinerBox">
            <div class="bzm-refiner-hd">
                <label class="bzm-chk" style="font-weight:700;color:var(--bm-accent-ink)">
                    <input type="checkbox" data-ref="refinerEnableChk">
                    <span>✨ 开启 1步高清放大精修（12.5fps → ~2x 高清 & 25fps）</span>
                </label>
                <span style="font-size:10.5px;color:var(--bm-ink3)" data-ref="refinerHint">需本地已下载 Refiner 模型</span>
            </div>
            <div class="bzm-refiner-grid" data-ref="refinerFields" style="display:none">
                <div class="bzm-field"><label>精修模型 (INT8 / BF16)</label><select class="bzm-select" data-ref="refinerModelSel"></select></div>
                <div class="bzm-field"><label>1步精修 LoRA</label><select class="bzm-select" data-ref="refinerLoraSel"></select></div>
                <div class="bzm-field"><label>精修放大倍数</label>
                    <select class="bzm-select" data-ref="refinerSizeSel">
                        <option value="Trained size (about 2.1x)">训练推荐 (约 2.1x)</option>
                        <option value="Exactly 2x">严格 2 倍 (2.0x)</option>
                    </select>
                </div>
                <div class="bzm-field"><label>精修重绘强度 (1~600，默认 220)</label><input type="number" class="bzm-num" style="width:100%" data-ref="refinerNoiseNum" step="10" min="1" max="600" title="越小越贴近原画面，默认 220"></div>
            </div>
        </div>

        <div class="bzm-quick-row">
            <div class="bzm-field"><label>低分起手加速 (Grow)</label>
                <select class="bzm-select" data-ref="growSel">
                    <option value="Off">关闭 (原尺寸直出)</option>
                    <option value="2 sizes">两段渐进 (前1/3步半尺寸)</option>
                    <option value="3 sizes">三段渐进 (半→75%→全尺寸)</option>
                </select>
            </div>
            <div class="bzm-field"><label>LoRA 强度</label><input type="number" class="bzm-num" style="width:100%" data-ref="loraStrNum" step="0.05" min="-2" max="2"></div>
            <div class="bzm-field" style="justify-content:flex-end;padding-bottom:4px">
                <label class="bzm-chk"><input type="checkbox" data-ref="resumeChk"><span>🛡️ 保存断点恢复存档</span></label>
            </div>
        </div>

        <button type="button" class="bzm-exp-toggle" data-ref="expToggleBtn">
            <span data-ref="expToggleTxt">🔒 展开专家底层调试（99% 场景无需改动）</span>
            <span data-ref="expToggleArrow">▾</span>
        </button>

        <div class="bzm-exp-wrap" data-ref="expWrap" style="display:none">
            <div class="bzm-exp-hd">
                <div class="bzm-tabs" data-ref="expTabs">
                    <button type="button" class="bzm-tab active" data-tab="hw">🧠 硬件与缓存</button>
                    <button type="button" class="bzm-tab" data-tab="sample">🎛️ 采样与架构</button>
                    <button type="button" class="bzm-tab" data-tab="io">🔧 I/O 与兼容</button>
                </div>
                <button type="button" class="bzm-btn" data-ref="resetExpBtn" title="将专家底层参数一键还原为千卡安全默认">↺ 恢复默认</button>
            </div>

            <div data-ref="expPaneHw">
                <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
                    <label class="bzm-chk" style="font-weight:600"><input type="checkbox" data-ref="manualHwChk"><span>启用手动覆写硬件缓存（勾选后下方数值生效）</span></label>
                </div>
                <div class="bzm-adv-grid">
                    <div class="bzm-field"><label>注意力后端</label><select class="bzm-select" data-ref="attnSel"></select></div>
                    <div class="bzm-field"><label>显存缓存 (GB)</label><input type="number" class="bzm-num" style="width:100%" data-ref="vramCacheNum" step="0.5" min="0" max="80"></div>
                    <div class="bzm-field"><label>内存缓存 (GB)</label><input type="number" class="bzm-num" style="width:100%" data-ref="ramCacheNum" step="1" min="0" max="256"></div>
                    <div class="bzm-field"><label>专家批次 (experts_per_batch)</label><input type="number" class="bzm-num" style="width:100%" data-ref="epbNum" step="8" min="8" max="256"></div>
                    <div class="bzm-field"><label>Token 分块 (token_chunk)</label><input type="number" class="bzm-num" style="width:100%" data-ref="chunkNum" step="256" min="256" max="4096"></div>
                    <div class="bzm-field"><label>VAE 解码分块 (-1自动 / 0关)</label><input type="number" class="bzm-num" style="width:100%" data-ref="tileNum" step="64" min="-1" max="1024"></div>
                </div>
            </div>

            <div data-ref="expPaneSample" style="display:none">
                <div class="bzm-adv-grid">
                    <div class="bzm-field"><label>采样器 (Sampler)</label><select class="bzm-select" data-ref="samplerSel"></select></div>
                    <div class="bzm-field"><label>调度器 (Scheduler)</label><select class="bzm-select" data-ref="schedSel"></select></div>
                    <div class="bzm-field"><label>步间速度模式 (speed_mode)</label>
                        <select class="bzm-select" data-ref="speedModeSel">
                            <option value="Exact">Exact (官方默认全算)</option>
                            <option value="Step Cache Conservative (EntroPack)">残差跳步 · 保守保真 (EntroPack, 前段低σ跳步, 8步省~12%/16步省~25%)</option>
                            <option value="Step Cache Fast (EntroPack)">残差跳步 · 均衡提速 (EntroPack, 前段低σ跳步, 8步省~25%/16步省~37%)</option>
                            <option value="mHC Cache (EntroPack, experimental)">mHC Cache (EntroPack 实验加速)</option>
                            <option value="Balanced (1.5x)">Balanced (1.5x, 非EntroPack)</option>
                            <option value="Fast (1.5x)">Fast (1.5x, 非EntroPack)</option>
                            <option value="Turbo (1.9x)">Turbo (1.9x, 非EntroPack)</option>
                        </select>
                    </div>
                    <div class="bzm-field"><label>LoRA 跳过层 (skip_layers)</label><input type="text" class="bzm-text" data-ref="skipLayersInput" placeholder="auto"></div>
                    <div class="bzm-field"><label>Video Shift</label><input type="number" class="bzm-num" style="width:100%" data-ref="vShiftNum" step="0.5" min="0.5" max="15"></div>
                    <div class="bzm-field"><label>Audio Shift</label><input type="number" class="bzm-num" style="width:100%" data-ref="aShiftNum" step="0.5" min="0.5" max="15"></div>
                    <div class="bzm-field"><label>Top-K 专家数 (1~8)</label>
                        <input type="number" class="bzm-num" style="width:100%" data-ref="topkNum" min="1" max="8" title="top_k (1~8)">
                    </div>
                    <div class="bzm-field"><label>Spark 保留比例 (%)</label><input type="number" class="bzm-num" style="width:100%" data-ref="sparkKeepNum" step="5" min="5" max="95" title="注意力选 Spark 时生效，默认 30%"></div>
                </div>
            </div>

            <div data-ref="expPaneIo" style="display:none">
                <div class="bzm-checks">
                    <label class="bzm-chk"><input type="checkbox" data-ref="directIoChk"><span>Direct I/O 硬盘直读</span></label>
                    <label class="bzm-chk"><input type="checkbox" data-ref="prefetchChk"><span>异步预取 (prefetch)</span></label>
                    <label class="bzm-chk"><input type="checkbox" data-ref="fastMmChk"><span>快速分组矩阵 (Triton)</span></label>
                </div>
                <div class="bzm-hint" style="margin-top:6px">提示：以上三项默认全开以发挥最高读取与算力性能；仅在旧系统、NAS 网络盘读取异常或 Triton 报错时关闭对应项。</div>
            </div>
        </div>
    `;
    root.appendChild(advCard);

    // 收集 data-ref 引用
    root.querySelectorAll("[data-ref]").forEach((el) => {
        refs[el.dataset.ref] = el;
    });

    // 构建 4 行 10 格分段硬件胶囊条
    const mVram = createMeterRow("实时显存", "on-vram");
    const mRam = createMeterRow("实时内存", "on-ram");
    const mAttn = createMeterRow("加速后端", "on-attn");
    const mDisk = createMeterRow("硬盘空间", "on-disk");
    refs.metersBox.append(mVram.el, mRam.el, mAttn.el, mDisk.el);

    // 构建 40 层进度槽
    const layerSlots = [];
    for (let i = 0; i < 40; i++) {
        const slot = document.createElement("div");
        slot.className = "bzm-lslot";
        slot.title = `第 ${i + 1} 层 (${DENSE_LAYERS.has(i) ? "Dense" : "MoE"})`;
        refs.layersBar.appendChild(slot);
        layerSlots.push(slot);
    }

    // 构建画布比例 & 分辨率预设下拉菜单
    function closeCanvasMenus() {
        refs.aspectDd.classList.remove("open");
        refs.resDd.classList.remove("open");
    }

    function renderAspectMenu() {
        const curKey = resolveCanvasAspect(cfg);
        refs.aspectMenu.innerHTML = "";
        CANVAS_ASPECT_KEYS.forEach((key) => {
            const info = CANVAS_PRESETS[key];
            const item = document.createElement("button");
            item.type = "button";
            item.className = "bzm-dd-item" + (key === curKey ? " active" : "");
            item.innerHTML = `<span>${info.label}</span><span class="bzm-dd-tag">${info.desc}</span>`;
            item.onclick = (e) => {
                e.stopPropagation();
                cfg.aspect = key;
                const defSize = info.sizes[info.defaultIdx] || info.sizes[0];
                cfg.width = defSize.w;
                cfg.height = defSize.h;
                closeCanvasMenus();
                syncUIFromCfg();
                saveState(node);
                scheduleProbe();
            };
            refs.aspectMenu.appendChild(item);
        });
    }

    function renderResMenu() {
        const curKey = resolveCanvasAspect(cfg);
        const info = CANVAS_PRESETS[curKey] || CANVAS_PRESETS["16:9"];
        refs.resMenu.innerHTML = "";
        info.sizes.forEach((sz) => {
            const isAct = Number(cfg.width) === sz.w && Number(cfg.height) === sz.h;
            const item = document.createElement("button");
            item.type = "button";
            item.className = "bzm-dd-item" + (isAct ? " active" : "");
            item.innerHTML = `<span>${sz.w} × ${sz.h}</span>${sz.tag ? `<span class="bzm-dd-tag">${sz.tag}</span>` : ""}`;
            item.onclick = (e) => {
                e.stopPropagation();
                cfg.aspect = curKey;
                cfg.width = sz.w;
                cfg.height = sz.h;
                closeCanvasMenus();
                syncUIFromCfg();
                saveState(node);
                scheduleProbe();
            };
            refs.resMenu.appendChild(item);
        });
    }

    refs.aspectBtn.onclick = (e) => {
        e.stopPropagation();
        const wasOpen = refs.aspectDd.classList.contains("open");
        closeCanvasMenus();
        if (!wasOpen) {
            renderAspectMenu();
            refs.aspectDd.classList.add("open");
        }
    };

    refs.resBtn.onclick = (e) => {
        e.stopPropagation();
        const wasOpen = refs.resDd.classList.contains("open");
        closeCanvasMenus();
        if (!wasOpen) {
            renderResMenu();
            refs.resDd.classList.add("open");
        }
    };

    const onDocPointerDown = (e) => {
        if (!refs.aspectDd.contains(e.target) && !refs.resDd.contains(e.target)) {
            closeCanvasMenus();
        }
    };
    const onDocKeyDown = (e) => {
        if (e.key === "Escape") closeCanvasMenus();
    };
    document.addEventListener("pointerdown", onDocPointerDown);
    document.addEventListener("keydown", onDocKeyDown);

    function updateLayers(layerNum, running) {
        const n = Math.max(0, Math.min(40, Number(layerNum) || 0));
        for (let i = 0; i < 40; i++) {
            const isDense = DENSE_LAYERS.has(i);
            if (i < n) {
                layerSlots[i].className = isDense ? "bzm-lslot dense-done" : "bzm-lslot moe-done";
            } else if (running && i === n) {
                layerSlots[i].className = "bzm-lslot cur";
            } else {
                layerSlots[i].className = "bzm-lslot";
            }
        }
        refs.layerCounter.textContent = `L${n} / 40`;
    }

    function syncUIFromCfg() {
        // 模式
        refs.modeSeg.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", b.dataset.mode === cfg.mode);
        });
        if (cfg.mode === "i2v") {
            refs.modeHint.textContent = "需接左侧「首帧图像」";
            refs.promptInput.placeholder = "描述首帧之后的动作、镜头运动与声音…";
        } else if (cfg.mode === "a2v") {
            refs.modeHint.textContent = "需接左侧「引导音频」";
            refs.promptInput.placeholder = "描述配合引导音频的画面、人物动作与场景…";
        } else {
            refs.modeHint.textContent = "纯提示词直出 · 接参考图自动 R2V";
            refs.promptInput.placeholder = "输入画面与声音描述（支持中英文）…";
        }

        refs.promptInput.value = cfg.prompt || "";
        refs.widthNum.value = cfg.width;
        refs.heightNum.value = cfg.height;
        refs.seedNum.value = cfg.seed;
        const isRandSeed = Number(cfg.seed) < 0;
        if (refs.seedRandBtn) refs.seedRandBtn.classList.toggle("active", isRandSeed);
        if (refs.seedTag) refs.seedTag.textContent = isRandSeed ? "随机" : "固定";

        const activeAspect = resolveCanvasAspect(cfg);
        refs.aspectLbl.textContent = activeAspect;
        const aspectInfo = CANVAS_PRESETS[activeAspect] || CANVAS_PRESETS["16:9"];
        const matchedRes = aspectInfo.sizes.find((sz) => sz.w === Number(cfg.width) && sz.h === Number(cfg.height));
        refs.resLbl.textContent = matchedRes ? (matchedRes.tag || "预设") : "自定义";

        // 时长滑块 + 预设（整数秒）
        const secInt = Math.max(0, Math.min(30, Math.round(Number(cfg.seconds) || 0)));
        refs.secSlider.value = secInt;
        refs.secNum.value = secInt;
        refs.secPresets.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", Number(b.dataset.sec) === secInt);
        });

        // 帧率预设 + 手动（单帧模式柔和变淡提示）
        const isSingleFrame = secInt <= 0;
        if (refs.fpsCell) refs.fpsCell.classList.toggle("is-muted", isSingleFrame);
        if (refs.fpsUnit) refs.fpsUnit.textContent = isSingleFrame ? "单帧" : "fps";
        refs.fpsNum.value = cfg.fps;
        refs.fpsPresets.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", !isSingleFrame && Math.abs(Number(b.dataset.fps) - Number(cfg.fps)) < 0.01);
        });

        // 采样步数
        refs.stepsNum.value = cfg.steps;

        // N卡策略
        refs.strategySeg.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active-dark", b.dataset.st === cfg.strategy);
        });

        refs.extraDirInput.value = cfg.extra_dir || "";

        // 高级区（三阶渐进式工作台）
        refs.manualHwChk.checked = Boolean(cfg.manual_hw);
        refs.speedModeSel.value = cfg.speed_mode || "Exact";
        refs.loraStrNum.value = cfg.lora_strength;
        refs.skipLayersInput.value = cfg.skip_layers || "auto";
        refs.vramCacheNum.value = cfg.vram_cache_gb;
        refs.ramCacheNum.value = cfg.ram_cache_gb;
        refs.epbNum.value = cfg.experts_per_batch;
        refs.chunkNum.value = cfg.token_chunk;
        refs.tileNum.value = cfg.tile_size;
        refs.vShiftNum.value = cfg.video_shift;
        refs.aShiftNum.value = cfg.audio_shift;
        refs.topkNum.value = cfg.top_k;
        refs.sparkKeepNum.value = cfg.spark_keep_percent ?? 30;
        refs.growSel.value = cfg.grow || "Off";
        refs.refinerNoiseNum.value = cfg.refiner_noise ?? 220;
        const refOn = Boolean(cfg.refiner_enable);
        refs.refinerEnableChk.checked = refOn;
        refs.refinerBox.classList.toggle("on", refOn);
        refs.refinerFields.style.display = refOn ? "grid" : "none";
        refs.refinerSizeSel.value = cfg.refiner_size || "Trained size (about 2.1x)";
        refs.directIoChk.checked = Boolean(cfg.direct_io);
        refs.prefetchChk.checked = Boolean(cfg.prefetch);
        refs.fastMmChk.checked = Boolean(cfg.fast_grouped_mm);
        refs.resumeChk.checked = Boolean(cfg.save_resume_checkpoint);

        // 反显匹配的场景预设卡
        let activeScene = "";
        const noLora = !cfg.lora || cfg.lora === "none";
        if (refOn && Number(cfg.steps) <= 7 && !noLora && (cfg.grow || "Off") === "Off") {
            activeScene = "fast_preview";
        } else if (refOn && Number(cfg.steps) <= 10 && noLora && (cfg.grow || "Off") === "Off") {
            activeScene = "hd_refiner";
        } else if (!refOn && Number(cfg.steps) >= 14 && noLora) {
            activeScene = "native_hq";
        }
        refs.quickSceneChips.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", b.dataset.scene === activeScene);
        });
        refs.sceneTag.textContent = activeScene === "hd_refiner"
            ? "高清精修"
            : activeScene === "fast_preview"
                ? "极速出片"
                : activeScene === "native_hq"
                    ? "原生精绘"
                    : "自定义精调";
    }

    // ── 专家雷达状态、绘制、筛选与悬停坐标 ─────────────────────────
    let radarData = null;
    let radarFilter = "all";
    let radarHover = null;
    let radarFetchBusy = false;
    let radarLastFetchAt = 0;

    function updateRadarFooter() {
        if (!refs.radarFoot || !refs.radarStatL || !refs.radarStatR) return;
        if (radarHover && radarData?.has_data) {
            const computed = computeLayerRadarStats(radarData);
            const st = computed?.stats?.[radarHover.li];
            if (st) {
                const pct = ((st.active * 100) / Math.max(1, st.total)).toFixed(1);
                refs.radarFoot.classList.add("hovering");
                refs.radarStatL.textContent = `L${st.layerNo} · 激活 ${st.active.toLocaleString()}(${pct}%) · 零活 ${st.zero}`;
                refs.radarStatR.textContent = `显 ${st.vramTot} · 内 ${st.ramTot} · 盘 ${st.diskTot}`;
                refs.radarFoot.title = "仅统计展示，不参与采样/不减少读取量";
                return;
            }
        }
        refs.radarFoot.classList.remove("hovering");
        if (!radarData?.has_data || !radarData.summary) {
            refs.radarStatL.textContent = "激活 -- · 零活 --";
            refs.radarStatR.textContent = "显存 -- · 内存 --";
            refs.radarFoot.title = "仅统计展示，不参与采样/不减少读取量";
            return;
        }
        const s = radarData.summary;
        const ramCount = Number(s.ram || 0);
        refs.radarStatL.textContent = `激活 ${Number(s.active || 0).toLocaleString()}(${Number(s.active_pct || 0).toFixed(0)}%) · 零活 ${Number(s.zero || 0).toLocaleString()}`;
        refs.radarStatR.textContent = ramCount > 0
            ? `显存 ${Number(s.vram || 0).toLocaleString()} · 内存 ${ramCount.toLocaleString()}`
            : `显存 ${Number(s.vram || 0).toLocaleString()} · 内存 0(未分配)`;
        refs.radarFoot.title = "仅统计展示，不参与采样/不减少读取量" + (ramCount > 0 ? "" : "；RAM 预算被非专家权重占满，专家 slab 未进入内存缓存");
    }

    function redrawExpertRadar() {
        const isDark = root.dataset.theme === "dark";
        const ramCount = Number(radarData?.summary?.ram || 0);
        if (refs.radarLegRam) {
            refs.radarLegRam.style.display = (radarData?.has_data && ramCount <= 0) ? "none" : "inline-flex";
        }
        if (refs.radarBadge) {
            if (radarData?.live) {
                refs.radarBadge.className = "bzm-radar-badge live";
                refs.radarBadge.textContent = `采集中 · 第${(radarData.runs || 0) + 1}次`;
            } else if (radarData?.has_data && (radarData.runs || 0) > 0) {
                refs.radarBadge.className = "bzm-radar-badge";
                refs.radarBadge.textContent = `统计 ${radarData.runs} 次`;
            } else {
                refs.radarBadge.className = "bzm-radar-badge";
                refs.radarBadge.textContent = "待采集";
            }
            refs.radarBadge.title = "仅统计展示，不参与采样/不减少读取量";
        }
        renderExpertRadarCanvas(refs.radarCanvas, radarData, radarFilter, isDark, radarHover);
        updateRadarFooter();
    }

    async function fetchExpertRadar(force = false) {
        const now = Date.now();
        if (!force && (radarFetchBusy || now - radarLastFetchAt < 1200)) return;
        if (!root.isConnected) return;
        radarFetchBusy = true;
        radarLastFetchAt = now;
        try {
            const params = new URLSearchParams({
                extra_dir: cleanDirInput(cfg.extra_dir || ""),
                model: String(cfg.model || ""),
            });
            const res = await api.fetchApi(`/bz_magi2/expert_radar?${params.toString()}`, { cache: "no-store" });
            if (!res.ok) return;
            const data = await res.json();
            if (data?.ok) {
                radarData = data;
                redrawExpertRadar();
            }
        } catch (_) {
            // 静默容错
        } finally {
            radarFetchBusy = false;
        }
    }

    refs.radarFilters?.querySelectorAll(".bzm-rf-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            radarFilter = btn.dataset.rfilter || "all";
            refs.radarFilters.querySelectorAll(".bzm-rf-btn").forEach((b) => {
                b.classList.toggle("active", b === btn);
            });
            redrawExpertRadar();
        });
    });

    if (refs.radarClearBtn) {
        refs.radarClearBtn.addEventListener("click", async () => {
            try {
                await api.fetchApi("/bz_magi2/expert_radar_clear", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        extra_dir: cleanDirInput(cfg.extra_dir || ""),
                        model: String(cfg.model || ""),
                    }),
                });
                radarHover = null;
                await fetchExpertRadar(true);
            } catch (_) {}
        });
    }

    if (refs.radarCanvas) {
        refs.radarCanvas.addEventListener("mousemove", (ev) => {
            if (!radarData?.has_data || !radarData.layers?.length) return;
            const rect = refs.radarCanvas.getBoundingClientRect();
            const padX = 6;
            const plotW = Math.max(10, rect.width - padX * 2);
            const rx = Math.max(0, Math.min(0.9999, (ev.clientX - rect.left - padX) / plotW));
            const li = Math.floor(rx * radarData.layers.length);
            if (!radarHover || radarHover.li !== li) {
                radarHover = { li };
                redrawExpertRadar();
            }
        });
        refs.radarCanvas.addEventListener("mouseleave", () => {
            if (radarHover) {
                radarHover = null;
                redrawExpertRadar();
            }
        });
    }

    // ── 白瓷 / 星夜暗室 双主题一键切换 ──────────────────────────
    function applyTheme(mode) {
        const dark = mode === "dark";
        root.dataset.theme = dark ? "dark" : "light";
        refs.themeBtn.textContent = dark ? "☀ 白瓷" : "☾ 暗室";
        refs.themeBtn.setAttribute("aria-pressed", String(dark));
        redrawExpertRadar();
    }
    refs.themeBtn.onclick = () => {
        const next = root.dataset.theme === "dark" ? "light" : "dark";
        node.properties = node.properties || {};
        node.properties[THEME_KEY] = next;
        applyTheme(next);
    };
    applyTheme(node.properties?.[THEME_KEY] === "dark" ? "dark" : "light");

    // ── 绑定控件事件 ──────────────────────────────────────────
    refs.modeSeg.querySelectorAll("button").forEach((b) => {
        b.onclick = () => {
            cfg.mode = b.dataset.mode;
            syncUIFromCfg();
            saveState(node);
        };
    });

    refs.promptInput.oninput = () => {
        cfg.prompt = refs.promptInput.value;
        saveState(node);
    };

    const onDimChange = () => {
        cfg.width = Math.max(64, Math.min(2048, Math.round((Number(refs.widthNum.value) || 640) / 16) * 16));
        cfg.height = Math.max(64, Math.min(2048, Math.round((Number(refs.heightNum.value) || 352) / 16) * 16));
        cfg.aspect = resolveCanvasAspect({ width: cfg.width, height: cfg.height });
        syncUIFromCfg();
        saveState(node);
        scheduleProbe();
    };
    const onDimInput = () => {
        const w = Number(refs.widthNum.value);
        const h = Number(refs.heightNum.value);
        if (isFinite(w) && w >= 64 && w <= 2048) cfg.width = Math.round(w / 16) * 16;
        if (isFinite(h) && h >= 64 && h <= 2048) cfg.height = Math.round(h / 16) * 16;
        cfg.aspect = resolveCanvasAspect({ width: cfg.width, height: cfg.height });
        refs.aspectLbl.textContent = cfg.aspect;
        const aspectInfo = CANVAS_PRESETS[cfg.aspect] || CANVAS_PRESETS["16:9"];
        const matchedRes = aspectInfo.sizes.find((sz) => sz.w === Number(cfg.width) && sz.h === Number(cfg.height));
        refs.resLbl.textContent = matchedRes ? (matchedRes.tag || "预设") : "自定义";
        saveState(node);
    };
    refs.widthNum.oninput = onDimInput;
    refs.heightNum.oninput = onDimInput;
    refs.widthNum.onchange = onDimChange;
    refs.heightNum.onchange = onDimChange;

    const onSeedChange = () => {
        const v = parseInt(refs.seedNum.value, 10);
        if (!isNaN(v)) {
            cfg.seed = v;
            const isRand = v < 0;
            if (refs.seedRandBtn) refs.seedRandBtn.classList.toggle("active", isRand);
            if (refs.seedTag) refs.seedTag.textContent = isRand ? "随机" : "固定";
            saveState(node);
        }
    };
    refs.seedNum.oninput = onSeedChange;
    refs.seedNum.onchange = () => {
        cfg.seed = parseInt(refs.seedNum.value, 10);
        if (isNaN(cfg.seed)) cfg.seed = -1;
        syncUIFromCfg();
        saveState(node);
    };
    if (refs.seedRandBtn) {
        refs.seedRandBtn.onclick = () => {
            cfg.seed = -1;
            syncUIFromCfg();
            saveState(node);
        };
    }
    if (refs.seedRollBtn) {
        refs.seedRollBtn.onclick = () => {
            cfg.seed = Math.floor(Math.random() * 2147483647) + 1;
            syncUIFromCfg();
            saveState(node);
        };
    }

    const onSecChange = (val, syncInput = true) => {
        const raw = Number(val);
        if (!isFinite(raw)) return;
        const v = Math.max(0, Math.min(30, Math.round(raw)));
        cfg.seconds = v;
        if (syncInput) {
            syncUIFromCfg();
        } else {
            refs.secSlider.value = v;
            refs.secPresets.querySelectorAll("button").forEach((b) => {
                b.classList.toggle("active", Number(b.dataset.sec) === v);
            });
            const isSF = v <= 0;
            if (refs.fpsCell) refs.fpsCell.classList.toggle("is-muted", isSF);
            if (refs.fpsUnit) refs.fpsUnit.textContent = isSF ? "单帧" : "fps";
        }
        saveState(node);
        scheduleProbe();
    };
    refs.secSlider.oninput = () => onSecChange(refs.secSlider.value, true);
    refs.secNum.oninput = () => onSecChange(refs.secNum.value, false);
    refs.secNum.onchange = () => onSecChange(refs.secNum.value, true);
    refs.secPresets.querySelectorAll("button").forEach((b) => {
        b.onclick = () => onSecChange(b.dataset.sec, true);
    });

    const onFpsChange = (val, syncInput = true) => {
        const raw = Number(val);
        if (!isFinite(raw) || raw <= 0) return;
        const v = Math.max(1, Math.min(60, raw));
        cfg.fps = v;
        cfg.fps_mode = (v === 12.5 || v === 25) ? String(v) : "custom";
        if (syncInput) {
            syncUIFromCfg();
        } else {
            refs.fpsPresets.querySelectorAll("button").forEach((b) => {
                b.classList.toggle("active", Math.abs(Number(b.dataset.fps) - v) < 0.01);
            });
        }
        saveState(node);
        scheduleProbe();
    };
    refs.fpsNum.oninput = () => onFpsChange(refs.fpsNum.value, false);
    refs.fpsNum.onchange = () => onFpsChange(refs.fpsNum.value, true);
    refs.fpsPresets.querySelectorAll("button").forEach((b) => {
        b.onclick = () => onFpsChange(b.dataset.fps, true);
    });

    refs.stepsNum.oninput = () => {
        const v = parseInt(refs.stepsNum.value, 10);
        if (!isNaN(v) && v >= 1 && v <= 32) {
            cfg.steps = v;
            cfg.speed_preset = v === 6 ? "fast6" : v === 8 ? "fast8" : v === 16 ? "hq16" : "custom";
            saveState(node);
        }
    };
    refs.stepsNum.onchange = () => {
        cfg.steps = Math.max(1, Math.min(32, parseInt(refs.stepsNum.value, 10) || 8));
        cfg.speed_preset = cfg.steps === 6 ? "fast6" : cfg.steps === 8 ? "fast8" : cfg.steps === 16 ? "hq16" : "custom";
        syncUIFromCfg();
        saveState(node);
    };

    refs.strategySeg.querySelectorAll("button").forEach((b) => {
        b.onclick = () => {
            cfg.strategy = b.dataset.st;
            cfg.manual_hw = false;
            syncUIFromCfg();
            saveState(node);
            runProbe();
        };
    });

    // 模型下拉与外部目录
    const bindSelect = (sel, key) => {
        sel.onchange = () => {
            cfg[key] = sel.value;
            sel.title = sel.value;
            saveState(node);
        };
    };
    bindSelect(refs.modelSel, "model");
    refs.modelSel.addEventListener("change", () => scheduleProbe());
    bindSelect(refs.loraSel, "lora");
    bindSelect(refs.teSel, "text_encoder");
    bindSelect(refs.vdecSel, "video_decoder");
    bindSelect(refs.adecSel, "audio_decoder");
    bindSelect(refs.ivaeSel, "i2v_vae");
    bindSelect(refs.attnSel, "attention_backend");
    bindSelect(refs.samplerSel, "sampler_name");
    bindSelect(refs.schedSel, "scheduler");
    bindSelect(refs.speedModeSel, "speed_mode");
    bindSelect(refs.growSel, "grow");
    bindSelect(refs.refinerModelSel, "refiner_model");
    bindSelect(refs.refinerLoraSel, "refiner_lora");
    bindSelect(refs.refinerSizeSel, "refiner_size");

    const cleanDirInput = (v) => String(v || "").trim().replace(/^["']+|["']+$/g, "").trim();

    refs.scanDirBtn.onclick = () => {
        cfg.extra_dir = cleanDirInput(refs.extraDirInput.value);
        refs.extraDirInput.value = cfg.extra_dir;
        saveState(node);
        runProbe(true);
    };
    refs.extraDirInput.oninput = () => {
        cfg.extra_dir = cleanDirInput(refs.extraDirInput.value);
        saveState(node);
    };
    refs.extraDirInput.onchange = () => {
        cfg.extra_dir = cleanDirInput(refs.extraDirInput.value);
        refs.extraDirInput.value = cfg.extra_dir;
        saveState(node);
    };

    // 高级区展开、场景卡、专家标签页与字段绑定
    refs.advToggleBtn.onclick = () => {
        node._bzAdvOpen = !node._bzAdvOpen;
        advCard.style.display = node._bzAdvOpen ? "block" : "none";
        refs.advToggleBtn.textContent = node._bzAdvOpen ? "收起高级 ▴" : "高级参数 ▾";
        syncNodeSize(node);
    };

    // 一键场景卡（极速=官方6步DMD2 LoRA+Refiner 1步高清放大；高清精修=8步免LoRA+Refiner；原生精绘=16步免LoRA）
    function applyScenePreset(sc) {
        if (sc === "fast_preview") {
            cfg.speed_preset = "fast6";
            cfg.steps = 6;
            cfg.sampler_name = "euler";
            cfg.scheduler = "magi2_shifted";
            cfg.video_shift = 7.0;
            cfg.audio_shift = 3.0;
            cfg.speed_mode = "Exact";
            cfg.grow = "Off";
            cfg.refiner_enable = true;
            cfg.fps = 12.5;
            cfg.fps_mode = "12.5";
            cfg.lora_strength = 1.0;
            cfg.skip_layers = "auto";
            if ((!cfg.lora || cfg.lora === "none") && node._bzDefaultLora && node._bzDefaultLora !== "none") {
                cfg.lora = node._bzDefaultLora;
                refs.loraSel.value = cfg.lora;
            }
        } else if (sc === "hd_refiner") {
            cfg.speed_preset = "fast8";
            cfg.steps = 8;
            cfg.sampler_name = "unipc2_bh2_logsnr";
            cfg.scheduler = "magi2_shifted";
            if (!String(cfg.speed_mode || "").startsWith("Step Cache ")) cfg.speed_mode = "Exact";
            cfg.grow = "Off";
            cfg.refiner_enable = true;
            cfg.fps = 12.5;
            cfg.fps_mode = "12.5";
            cfg.lora = "none";
            refs.loraSel.value = "none";
        } else if (sc === "native_hq") {
            cfg.speed_preset = "hq16";
            cfg.steps = 16;
            cfg.sampler_name = "unipc2_bh2_logsnr";
            cfg.scheduler = "magi2_shifted";
            if (!String(cfg.speed_mode || "").startsWith("Step Cache ")) cfg.speed_mode = "Exact";
            cfg.grow = "Off";
            cfg.refiner_enable = false;
            cfg.lora = "none";
            refs.loraSel.value = "none";
        }
        syncUIFromCfg();
        saveState(node);
        scheduleProbe();
        syncNodeSize(node);
    }
    refs.quickSceneChips.querySelectorAll("button").forEach((b) => {
        b.onclick = () => applyScenePreset(b.dataset.scene);
    });

    // 专家底层调试折叠锁 + 3 标签页（方案 A + C）
    const expPanes = {
        hw: refs.expPaneHw,
        sample: refs.expPaneSample,
        io: refs.expPaneIo,
    };
    function setExpertTab(tabKey) {
        node._bzExpTab = tabKey;
        refs.expTabs.querySelectorAll("button").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.tab === tabKey);
        });
        for (const [k, pane] of Object.entries(expPanes)) {
            pane.style.display = k === tabKey ? "block" : "none";
        }
        syncNodeSize(node);
    }
    refs.expTabs.querySelectorAll("button").forEach((btn) => {
        btn.onclick = () => setExpertTab(btn.dataset.tab);
    });
    refs.expToggleBtn.onclick = () => {
        node._bzExpOpen = !node._bzExpOpen;
        refs.expWrap.style.display = node._bzExpOpen ? "block" : "none";
        refs.expToggleTxt.textContent = node._bzExpOpen
            ? "🔓 收起专家底层调试"
            : "🔒 展开专家底层调试（99% 场景无需改动）";
        refs.expToggleArrow.textContent = node._bzExpOpen ? "▴" : "▾";
        syncNodeSize(node);
    };
    refs.resetExpBtn.onclick = () => {
        cfg.manual_hw = false;
        cfg.attention_backend = "Auto";
        cfg.sampler_name = "unipc2_bh2_logsnr";
        cfg.scheduler = "magi2_shifted";
        cfg.speed_mode = "Exact";
        cfg.skip_layers = "auto";
        cfg.video_shift = 7.0;
        cfg.audio_shift = 3.0;
        cfg.top_k = 8;
        cfg.batch_size = 1;
        cfg.spark_keep_percent = 30.0;
        cfg.direct_io = true;
        cfg.prefetch = true;
        cfg.fast_grouped_mm = true;
        syncUIFromCfg();
        saveState(node);
        runProbe();
    };

    const bindNum = (el, key, parser) => {
        el.onchange = () => {
            const v = parser(el.value);
            if (!isNaN(v)) {
                cfg[key] = v;
                syncUIFromCfg();
                saveState(node);
            }
        };
    };
    bindNum(refs.loraStrNum, "lora_strength", parseFloat);
    bindNum(refs.vramCacheNum, "vram_cache_gb", parseFloat);
    bindNum(refs.ramCacheNum, "ram_cache_gb", parseFloat);
    bindNum(refs.epbNum, "experts_per_batch", (x) => parseInt(x, 10));
    bindNum(refs.chunkNum, "token_chunk", (x) => parseInt(x, 10));
    bindNum(refs.tileNum, "tile_size", (x) => parseInt(x, 10));
    bindNum(refs.vShiftNum, "video_shift", parseFloat);
    bindNum(refs.aShiftNum, "audio_shift", parseFloat);
    bindNum(refs.topkNum, "top_k", (x) => parseInt(x, 10));
    bindNum(refs.sparkKeepNum, "spark_keep_percent", parseFloat);
    bindNum(refs.refinerNoiseNum, "refiner_noise", (x) => parseInt(x, 10));

    refs.skipLayersInput.onchange = () => {
        cfg.skip_layers = refs.skipLayersInput.value.trim() || "auto";
        saveState(node);
    };

    const bindChk = (el, key) => {
        el.onchange = () => {
            cfg[key] = Boolean(el.checked);
            syncUIFromCfg();
            saveState(node);
        };
    };
    bindChk(refs.manualHwChk, "manual_hw");
    bindChk(refs.directIoChk, "direct_io");
    bindChk(refs.prefetchChk, "prefetch");
    bindChk(refs.fastMmChk, "fast_grouped_mm");
    bindChk(refs.resumeChk, "save_resume_checkpoint");
    refs.refinerEnableChk.onchange = () => {
        cfg.refiner_enable = Boolean(refs.refinerEnableChk.checked);
        if (cfg.refiner_enable && Math.abs(Number(cfg.fps) - 12.5) > 0.01) {
            cfg.fps = 12.5;
            cfg.fps_mode = "12.5";
            scheduleProbe();
        }
        syncUIFromCfg();
        saveState(node);
        syncNodeSize(node);
    };

    // ── 内嵌媒体架 / 文案台槽位绑定条联动 ───────────────────────
    function refreshRackBar() {
        const info = readUpstreamRackSlots(node, "refs");
        const promptInp = (node.inputs || []).find((x) => x.name === "prompt_text");
        const hasExtPrompt = Boolean(promptInp && promptInp.link != null);
        const showBar = Boolean(info.connected || hasExtPrompt);

        rackBar.style.display = showBar ? "block" : "none";
        refs.rackGrid.style.display = info.connected ? "grid" : "none";
        refs.promptLinkBadge.style.display = hasExtPrompt ? "inline-flex" : "none";
        refs.promptInput.classList.toggle("ext-linked", hasExtPrompt);
        refs.promptInput.placeholder = hasExtPrompt
            ? "已接外接提示词（无导演台时请在文案台填「片子级基调」，空串将回退本框内容）…"
            : "输入画面与声音描述（支持中英文）…";

        if (info.connected) {
            fillSelect(refs.rackFfSel, buildSlotOptions(info, "first"), cfg.rack_first_frame_slot || "auto");
            fillSelect(refs.rackRefSel, buildSlotOptions(info, "ref"), cfg.rack_ref_image_slot || "auto");
            fillSelect(refs.rackAudSel, buildSlotOptions(info, "audio"), cfg.rack_guide_audio_slot || "auto");
            const total = info.images.length + info.videos.length + info.audios.length;
            refs.rackBadge.style.display = "inline-flex";
            refs.rackBadge.textContent = total > 0
                ? `${info.sourceTitle || "媒体架"} · ${info.images.length}图/${info.videos.length}视/${info.audios.length}音`
                : "已接参考素材 (空)";
        } else {
            refs.rackBadge.style.display = "none";
        }
        refs.rackStripChk.checked = Boolean(cfg.rack_strip_tags !== false);
    }

    refs.rackFfSel.onchange = () => { cfg.rack_first_frame_slot = refs.rackFfSel.value; saveState(node); };
    refs.rackRefSel.onchange = () => { cfg.rack_ref_image_slot = refs.rackRefSel.value; saveState(node); };
    refs.rackAudSel.onchange = () => { cfg.rack_guide_audio_slot = refs.rackAudSel.value; saveState(node); };
    refs.rackStripChk.onchange = () => { cfg.rack_strip_tags = Boolean(refs.rackStripChk.checked); saveState(node); };
    refs.rackRefreshBtn.onclick = refreshRackBar;

    // ── 硬件探测与外部模型扫描 API + 3 秒轻量实时轮询 ───────────
    let probeTimer = null;
    let hwPollBusy = false;
    function scheduleProbe() {
        clearTimeout(probeTimer);
        probeTimer = setTimeout(runProbe, 260);
    }

    function updateHardwareUI(hw, plan) {
        if (!hw || !plan) return;
        node._bzLastHw = hw;
        refs.gpuName.textContent = hw.gpu_name || "未检测到 NVIDIA GPU";
        refs.gpuArch.textContent = `${hw.arch_label || "--"}`;
        refs.shieldPill.textContent = `安全护盾 -${plan.vram_shield_gb ?? 2.5} GB`;

        const vramCap = Math.max(1, Number(hw.vram_total_gb || 24));
        const vramFree = Math.max(0, Number(hw.vram_free_gb || 0));
        const vramUsed = Math.max(0, vramCap - vramFree);
        const ramCap = Math.max(1, Number(hw.ram_total_gb || 32));
        const ramFree = Math.max(0, Number(hw.ram_free_gb || 0));
        const ramUsed = Math.max(0, ramCap - ramFree);

        const effVram = cfg.manual_hw ? Number(cfg.vram_cache_gb || 0) : Number(plan.vram_cache_gb || 0);
        const effRam = cfg.manual_hw ? Number(cfg.ram_cache_gb || 0) : Number(plan.ram_cache_gb || 0);

        mVram.update(vramUsed / vramCap, `${vramUsed.toFixed(1)}/${vramCap.toFixed(0)}G`);
        mRam.update(ramUsed / ramCap, `${ramUsed.toFixed(1)}/${ramCap.toFixed(0)}G`);

        const effAttn = cfg.attention_backend === "Auto" ? (plan.attention_backend || "Default") : cfg.attention_backend;
        node._bzLastAttn = effAttn;
        const attnScore = effAttn === "Mamad Attention" ? 1.0 : effAttn === "SageAttention" ? 0.9 : effAttn === "Sol Sparse" ? 0.85 : effAttn === "Flash H8" ? 0.8 : 0.5;
        mAttn.update(attnScore, effAttn);

        const diskFree = Number(hw.disk?.free_gb || 0);
        const diskTotal = Math.max(1, Number(hw.disk?.total_gb || 500));
        mDisk.update(Math.min(1, diskFree / Math.min(diskTotal, 400)), `${diskFree.toFixed(0)}G空`);

        refs.ioBadge.textContent = `缓存预算: 显${effVram.toFixed(1)}G · 内${effRam.toFixed(1)}G`;
        refs.hwDetail.textContent = `专家${plan.experts_per_batch} · 分块${plan.token_chunk}`;

        const now = new Date();
        const hh = String(now.getHours()).padStart(2, "0");
        const mm = String(now.getMinutes()).padStart(2, "0");
        const ss = String(now.getSeconds()).padStart(2, "0");
        if (refs.hwLiveTick) refs.hwLiveTick.textContent = `实时 ${hh}:${mm}:${ss}`;

        if (!cfg.manual_hw) {
            cfg.vram_cache_gb = plan.vram_cache_gb;
            cfg.ram_cache_gb = plan.ram_cache_gb;
            cfg.experts_per_batch = plan.experts_per_batch;
            cfg.token_chunk = plan.token_chunk;
            cfg.tile_size = plan.tile_size;
            cfg.fast_grouped_mm = plan.fast_grouped_mm;
        }
    }

    async function refreshHardwareOnly() {
        if (hwPollBusy || document.visibilityState !== "visible") return;
        if (!root.isConnected) return;
        hwPollBusy = true;
        try {
            const params = new URLSearchParams({
                hw_only: "1",
                extra_dir: cleanDirInput(cfg.extra_dir || ""),
                strategy: cfg.strategy || "balanced",
                width: String(cfg.width || 640),
                height: String(cfg.height || 352),
                seconds: String(cfg.seconds ?? 5.0),
                fps: String(cfg.fps || 12.5),
                batch_size: "1",
                model: String(cfg.model || ""),
            });
            const res = await api.fetchApi(`/bz_magi2/probe?${params.toString()}`, { cache: "no-store" });
            if (!res.ok) return;
            const data = await res.json();
            if (data?.ok && data.hw && data.plan) {
                updateHardwareUI(data.hw, data.plan);
            }
        } catch (_) {
            // 后台轮询静默容错
        } finally {
            hwPollBusy = false;
        }
    }

    const hwPollTimer = setInterval(refreshHardwareOnly, 3000);

    async function runProbe(forcePreferExt = false) {
        try {
            const cleanedDir = cleanDirInput(cfg.extra_dir || "");
            if (cleanedDir !== (cfg.extra_dir || "")) {
                cfg.extra_dir = cleanedDir;
            }
            const params = new URLSearchParams({
                extra_dir: cleanedDir,
                strategy: cfg.strategy || "balanced",
                width: String(cfg.width || 640),
                height: String(cfg.height || 352),
                seconds: String(cfg.seconds ?? 5.0),
                fps: String(cfg.fps || 12.5),
                batch_size: "1",
                model: String(cfg.model || ""),
            });
            const res = await api.fetchApi(`/bz_magi2/probe?${params.toString()}`, { cache: "no-store" });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const data = await res.json();
            if (!data?.ok) return;

            const hw = data.hw || {};
            const plan = data.plan || {};
            const models = data.models || {};

            // 更新硬件卡片与 10 格分段胶囊条
            updateHardwareUI(hw, plan);
            const attnList = hw.attention?.available || ["Default"];

            // 填充模型下拉清单（若旧工作流残留的 model/lora 不在扫描列表中，或用户刚点了「扫描」且外部目录有效，则自动切到新扫描出的有效项）
            node._bzDefaultLora = models.defaults?.lora || "none";
            const modelVals = new Set((models.models || []).map((x) => x.value));
            const loraVals = new Set((models.loras || []).map((x) => x.value));
            const extHasModel = Boolean(models.extra_dir_valid && models.ext_fallbacks?.model);
            const extHasLora = Boolean(models.extra_dir_valid && models.ext_fallbacks?.lora);
            let modelChanged = false;

            if ((!cfg.model || !modelVals.has(cfg.model) || (forcePreferExt && extHasModel)) && models.defaults?.model) {
                cfg.model = models.defaults.model;
                modelChanged = true;
            }
            if (cfg.lora === "auto") {
                cfg.lora = "none";
                modelChanged = true;
            } else if (cfg.lora && cfg.lora !== "none" && !loraVals.has(cfg.lora)) {
                cfg.lora = extHasLora && forcePreferExt ? node._bzDefaultLora : "none";
                modelChanged = true;
            }
            const resetIfInvalid = (key, opts) => {
                const cur = cfg[key];
                if (!cur || cur === "auto") return;
                const set = new Set((opts || []).map((x) => x.value));
                if (!set.has(cur) || (forcePreferExt && models.extra_dir_valid)) {
                    cfg[key] = "auto";
                    modelChanged = true;
                }
            };
            resetIfInvalid("text_encoder", models.text_encoders);
            resetIfInvalid("video_decoder", models.video_decoders);
            resetIfInvalid("audio_decoder", models.audio_decoders);
            resetIfInvalid("i2v_vae", models.i2v_vaes);
            resetIfInvalid("refiner_model", models.refiners);
            resetIfInvalid("refiner_lora", models.refiner_loras);
            if (modelChanged) saveState(node);

            fillSelectOptions(refs.modelSel, models.models, cfg.model);
            fillSelectOptions(refs.loraSel, models.loras, cfg.lora);
            fillSelectOptions(refs.teSel, models.text_encoders, cfg.text_encoder);
            fillSelectOptions(refs.vdecSel, models.video_decoders, cfg.video_decoder);
            fillSelectOptions(refs.adecSel, models.audio_decoders, cfg.audio_decoder);
            fillSelectOptions(refs.ivaeSel, models.i2v_vaes, cfg.i2v_vae);
            fillSelectOptions(refs.refinerModelSel, models.refiners || [{ label: "自动识别 (INT8 / BF16)", value: "auto" }], cfg.refiner_model || "auto");
            fillSelectOptions(refs.refinerLoraSel, models.refiner_loras || [{ label: "自动识别 (1步精修 LoRA)", value: "auto" }], cfg.refiner_lora || "auto");

            const attnOpts = [{ label: `自动 (${plan.attention_backend || "Default"})`, value: "Auto" }].concat(
                attnList.map((a) => ({ label: a, value: a }))
            );
            fillSelectOptions(refs.attnSel, attnOpts, cfg.attention_backend || "Auto");
            fillSelectOptions(
                refs.samplerSel,
                (data.samplers || ["euler"]).map((s) => ({ label: s, value: s })),
                cfg.sampler_name
            );
            fillSelectOptions(
                refs.schedSel,
                (data.schedulers || ["magi2_shifted"]).map((s) => ({ label: s, value: s })),
                cfg.scheduler
            );

            // 健康状态徽章
            const hasModel = Array.isArray(models.models) && models.models.length > 0;
            if (!hw.plugin_ready) {
                refs.modelHealth.className = "bzm-pill bzm-pill-amber";
                refs.modelHealth.textContent = "缺内置引擎";
            } else if (!hasModel) {
                refs.modelHealth.className = "bzm-pill bzm-pill-amber";
                refs.modelHealth.textContent = "待指定主模型";
            } else {
                refs.modelHealth.className = "bzm-pill bzm-pill-lime";
                refs.modelHealth.textContent = `全部就绪 (${models.models.length})`;
            }

            syncUIFromCfg();
            saveState(node);
            fetchExpertRadar(true);
        } catch (err) {
            if (!node._bzSamplingActive) {
                refs.monPhase.className = "bzm-pill bzm-pill-amber";
                refs.monPhase.textContent = "探测异常";
            }
        }
    }

    refs.refreshBtn.onclick = runProbe;
    refs.freeBtn.onclick = async () => {
        refs.freeBtn.textContent = "释放中…";
        try {
            await api.fetchApi("/bz_magi2/free_vram", { method: "POST" });
            await runProbe();
        } finally {
            refs.freeBtn.textContent = "释放显存";
        }
    };

    // ── 接入官方实时事件（全流程预计剩余 + 40层进度 + 调度曲线 / Live Preview）──
    const stopEtaTimer = () => {
        if (node._bzEtaTimer) {
            clearInterval(node._bzEtaTimer);
            node._bzEtaTimer = null;
        }
    };

    const renderEtaMeta = (overrideText = null) => {
        if (overrideText != null) {
            refs.monMeta.textContent = overrideText;
            return;
        }
        const st = node._bzEtaState;
        if (!st) return;
        const dt = Math.max(0, (Date.now() - st.ts) / 1000);
        const elapsed = st.elapsed + dt;
        if (st.eta != null && isFinite(st.eta)) {
            const rem = Math.max(1.0, st.eta - dt);
            const approx = st.isEst ? "约 " : "";
            const estTag = st.isEst ? " (首轮估算)" : "";
            refs.monMeta.textContent = `已耗时 ${fmtSec(elapsed)} · 整片剩余 ${approx}${fmtSec(rem)}${estTag}`;
        } else {
            const hint = st.waitHint || "正在测速…";
            refs.monMeta.textContent = `已耗时 ${fmtSec(elapsed)} · ${hint}`;
        }
    };

    const setEtaState = (elapsedVal, etaVal, isEst, breakdown = "", waitHint = "") => {
        node._bzEtaState = {
            ts: Date.now(),
            elapsed: Math.max(0, Number(elapsedVal || 0)),
            eta: (etaVal != null && isFinite(Number(etaVal))) ? Math.max(0, Number(etaVal)) : null,
            isEst: Boolean(isEst),
            waitHint: waitHint || "",
        };
        if (breakdown) {
            refs.monMeta.title = `整片预计构成：${breakdown}`;
        } else {
            refs.monMeta.title = "";
        }
        renderEtaMeta();
        if (node._bzRunActive && !node._bzEtaTimer) {
            node._bzEtaTimer = setInterval(() => {
                if (!node._bzRunActive) {
                    stopEtaTimer();
                    return;
                }
                renderEtaMeta();
            }, 1000);
        }
    };

    const STAGE_LABELS = {
        prepare: "准备中",
        encode_ref: "参考编码",
        encode_text: "文本编码",
        latent: "潜空间准备",
        refiner_text: "精修编码",
        refiner: "精修放大",
        decode: "音画解码",
    };

    const onMonitor = (ev) => {
        const d = ev?.detail;
        if (!d || String(d.node) !== String(node.id)) return;

        if (node.imgs) {
            node.imgs = null;
            node.setDirtyCanvas(true, true);
        }

        const isStudio = Boolean(d.is_studio);
        const elapsedDisp = (isStudio && d.elapsed_total_s != null) ? d.elapsed_total_s : d.elapsed_s;
        const etaDisp = (isStudio && d.eta_total_s !== undefined) ? d.eta_total_s : d.eta_s;

        if (d.phase === "stage") {
            const st = String(d.stage || "prepare");
            node._bzRunActive = true;
            node._bzSamplingActive = (st === "refiner");
            refs.monPhase.className = "bzm-pill bzm-pill-indigo";
            if (st === "refiner" && d.layer != null) {
                const tilePrefix = Number(d.tiles || 1) > 1 ? ` ${d.tile}/${d.tiles}块` : "";
                refs.monPhase.textContent = `精修${tilePrefix} · L${d.layer}/40`;
                updateLayers(d.layer, true);
            } else {
                refs.monPhase.textContent = STAGE_LABELS[st] || d.label || "处理中";
                if (st === "prepare" || st === "encode_ref" || st === "encode_text" || st === "latent") {
                    updateLayers(0, false);
                } else if (st === "decode") {
                    updateLayers(40, false);
                }
            }
            if (d.vram_cur_gb != null) {
                const curV = Number(d.vram_cur_gb);
                const capV = Math.max(1, Number(node._bzLastHw?.vram_total_gb || 24));
                mVram.update(curV / capV, `${curV.toFixed(1)}/${capV.toFixed(0)}G`);
            }
            setEtaState(
                elapsedDisp,
                etaDisp,
                d.eta_is_est,
                d.breakdown || "",
                st === "encode_text" ? "文本编码中，进入采样后精确计算整片剩余" : "整片剩余待测速"
            );
            return;
        }

        if (d.phase === "start") {
            node._bzRunActive = true;
            node._bzSamplingActive = true;
            node._bzCurStep = 0;
            refs.monPhase.className = "bzm-pill bzm-pill-indigo";
            refs.monPhase.textContent = `启动 0/${d.steps || cfg.steps} 步`;
            setEtaState(
                elapsedDisp,
                etaDisp,
                d.eta_is_est,
                d.breakdown || "",
                `${d.speed_mode || cfg.speed_mode} · 准备去噪…`
            );
            if (!node._bzFilmUrl && refs.filmEmptyTxt) {
                refs.filmEmptyTxt.textContent = "正在去噪 · 等待首帧预览…";
            }
            updateLayers(0, true);
            fetchExpertRadar(true);
        }

        if (d.phase === "running") {
            const prevStep = node._bzCurStep || 0;
            node._bzRunActive = true;
            node._bzSamplingActive = true;
            node._bzCurStep = Number(d.step || 0);
            refs.monPhase.className = "bzm-pill bzm-pill-indigo";
            refs.monPhase.textContent = `第 ${d.step}/${d.steps} 步 · L${d.layer}/40`;
            setEtaState(
                elapsedDisp,
                etaDisp,
                d.eta_is_est,
                d.breakdown || "",
                "整片剩余测速中…"
            );
            updateLayers(d.layer, true);
            if (node._bzCurStep !== prevStep || Number(d.layer || 0) % 10 === 0) {
                fetchExpertRadar(false);
            }
            if (d.vram_cur_gb != null) {
                const curV = Number(d.vram_cur_gb);
                const capV = Math.max(1, Number(node._bzLastHw?.vram_total_gb || 24));
                mVram.update(curV / capV, `${curV.toFixed(1)}/${capV.toFixed(0)}G`);
            }
        }

        if (d.film) {
            node._bzFilmUrl = d.film;
            if (refs.filmEmpty) refs.filmEmpty.style.display = "none";
            refs.filmImg.style.display = "block";
            refs.filmImg.src = d.film;
            refs.filmTag.style.display = "";
            refs.filmTag.textContent = `第 ${d.film_step || node._bzCurStep || 1} 步实时预览${d.film_sharp ? " · 清晰" : ""}`;
        }

        if (d.phase === "done") {
            node._bzSamplingActive = false;
            node._bzCurStep = Number(d.steps || cfg.steps);
            if (isStudio) {
                node._bzRunActive = true;
                refs.monPhase.className = "bzm-pill bzm-pill-indigo";
                refs.monPhase.textContent = d.refiner_enabled ? "采样完成 · 待精修" : "采样完成 · 待解码";
                setEtaState(
                    elapsedDisp,
                    etaDisp,
                    d.eta_is_est,
                    d.breakdown || "",
                    d.refiner_enabled ? "即将进入精修与音画解码…" : "正在音画解码…"
                );
            } else {
                node._bzRunActive = false;
                stopEtaTimer();
                refs.monPhase.className = "bzm-pill bzm-pill-lime";
                refs.monPhase.textContent = `采样完成 · ${fmtSec(d.elapsed_s)}`;
                renderEtaMeta(`已完成 ${d.steps || cfg.steps} 步去噪，正在音画解码…`);
            }
            updateLayers(40, false);
            fetchExpertRadar(true);
            setTimeout(() => fetchExpertRadar(true), 800);
        }

        if (d.phase === "complete") {
            node._bzRunActive = false;
            node._bzSamplingActive = false;
            stopEtaTimer();
            const sd = d.stage_durations || {};
            const totalS = sd.total_s != null ? sd.total_s : elapsedDisp;
            refs.monPhase.className = "bzm-pill bzm-pill-lime";
            refs.monPhase.textContent = `整片完成 · ${fmtSec(totalS)}`;
            const segs = [];
            if (Number(sd.encode_s || 0) > 0.5) segs.push(`编码 ${fmtSec(sd.encode_s)}`);
            if (Number(sd.sampling_s || 0) > 0.5) segs.push(`采样 ${fmtSec(sd.sampling_s)}`);
            if (Number(sd.refiner_s || 0) > 0.5) segs.push(`精修 ${fmtSec(sd.refiner_s)}`);
            if (Number(sd.decode_s || 0) > 0.5) segs.push(`解码 ${fmtSec(sd.decode_s)}`);
            renderEtaMeta(segs.length ? segs.join(" · ") : `全流程总耗时 ${fmtSec(totalS)}`);
            refs.monMeta.title = segs.length ? `本次真实耗时：${segs.join(" + ")}` : "";
            updateLayers(40, false);
            fetchExpertRadar(true);
        }
    };

    const onInterrupt = () => {
        node._bzRunActive = false;
        node._bzSamplingActive = false;
        stopEtaTimer();
        refs.monPhase.className = "bzm-pill bzm-pill-amber";
        refs.monPhase.textContent = "已中断";
    };

    const onRackChange = () => refreshRackBar();
    window.addEventListener("bz:rack-change", onRackChange);
    api.addEventListener("magi2-live-monitor", onMonitor);
    api.addEventListener("execution_interrupted", onInterrupt);
    api.addEventListener("execution_error", onInterrupt);

    node._bzCleanup = () => {
        clearTimeout(probeTimer);
        clearInterval(hwPollTimer);
        stopEtaTimer();
        if (node._bzResizeRaf) cancelAnimationFrame(node._bzResizeRaf);
        if (node._bzRo) {
            node._bzRo.disconnect();
            node._bzRo = null;
        }
        window.removeEventListener("bz:rack-change", onRackChange);
        document.removeEventListener("pointerdown", onDocPointerDown);
        document.removeEventListener("keydown", onDocKeyDown);
        api.removeEventListener("magi2-live-monitor", onMonitor);
        api.removeEventListener("execution_interrupted", onInterrupt);
        api.removeEventListener("execution_error", onInterrupt);
    };

    syncUIFromCfg();
    refreshRackBar();
    updateLayers(0, false);
    setTimeout(runProbe, 80);

    const host = document.createElement("div");
    host.className = "bzm-host";
    host.appendChild(root);

    return { host, root, syncUIFromCfg, runProbe, refreshRackBar, applyTheme, redrawExpertRadar };
}

function setupStudioNode(node) {
    pinPortLabels(node);
    hideConfigWidget(node);
    if (!node._bzCfg) node._bzCfg = { ...DEFAULT_CFG };
    node._bzAdvOpen = false;
    node._bzFilmUrl = null;
    node._bzCurStep = 0;

    const ui = buildStudioUI(node);
    node._bzUI = ui;

    node._bzDomW = node.addDOMWidget("magi2_studio_panel", "magi2_studio_panel", ui.host, {
        serialize: false,
        getMinHeight: () => computePanelHeight(node),
    });

    const wi = node.widgets.indexOf(node._bzDomW);
    if (wi > 0) node.widgets.splice(0, 0, node.widgets.splice(wi, 1)[0]);

    // 监听内层 .bzm-root 自然高度变化，实时让外框严丝合缝包裹，不溢出底部
    if (typeof ResizeObserver !== "undefined") {
        node._bzRo = new ResizeObserver(() => {
            if (node._bzResizeRaf) cancelAnimationFrame(node._bzResizeRaf);
            node._bzResizeRaf = requestAnimationFrame(() => {
                node._bzResizeRaf = 0;
                syncNodeSize(node);
                ui.redrawExpertRadar();
            });
        });
        node._bzRo.observe(ui.root);
    }

    node.imgs = null;
    node.properties = node.properties || {};
    if (!node.properties._bz_w) node.properties._bz_w = DEFAULT_WIDTH;
    syncNodeSize(node);
    requestAnimationFrame(() => syncNodeSize(node));
}

app.registerExtension({
    name: "banzhang.magi2.studio",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            setupStudioNode(this);
            return r;
        };

        const origConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            pinPortLabels(this);
            hideConfigWidget(this);
            restoreState(this, info);
            if (info?.properties?._bz_w) {
                this.properties = this.properties || {};
                this.properties._bz_w = info.properties._bz_w;
            }
            if (info?.properties?.[THEME_KEY]) {
                this.properties = this.properties || {};
                this.properties[THEME_KEY] = info.properties[THEME_KEY];
            }
            if (this._bzUI) {
                this._bzUI.applyTheme(this.properties?.[THEME_KEY] === "dark" ? "dark" : "light");
                this._bzUI.syncUIFromCfg();
                this._bzUI.runProbe();
                setTimeout(() => this._bzUI.refreshRackBar(), 60);
            }
            syncNodeSize(this);
            return r;
        };

        const origConn = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = origConn ? origConn.apply(this, arguments) : undefined;
            if (this._bzUI) setTimeout(() => this._bzUI.refreshRackBar(), 40);
            return r;
        };

        // 铁律：onResize 分流，防止 Alt 复制 / Vue 布局覆盖导致节点缩水
        const origResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function (size) {
            if (origResize) origResize.apply(this, arguments);
            if (this._bzFixingW) return;
            const isUserDrag = app.canvas?.resizing_node === this;
            if (isUserDrag) {
                this.properties = this.properties || {};
                this.properties._bz_w = Math.max(DEFAULT_WIDTH, size[0]);
            } else {
                const wantW = Math.max(DEFAULT_WIDTH, Number(this.properties?._bz_w || DEFAULT_WIDTH));
                const panelH = computePanelHeight(this);
                const wantH = computeTargetNodeHeight(this, panelH);
                if (Math.abs(size[0] - wantW) > 4 || Math.abs(size[1] - wantH) > 4) {
                    this._bzFixingW = true;
                    try {
                        this.setSize([wantW, wantH]);
                    } finally {
                        this._bzFixingW = false;
                    }
                    this.setDirtyCanvas(true, true);
                }
            }
        };

        const origRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._bzCleanup) this._bzCleanup();
            return origRemoved ? origRemoved.apply(this, arguments) : undefined;
        };
    },
});
