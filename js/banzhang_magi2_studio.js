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

const ASPECT_PRESETS = [
    { key: "16:9", label: "16:9 标清", w: 640, h: 352 },
    { key: "9:16", label: "9:16 竖屏", w: 352, h: 640 },
    { key: "1:1", label: "1:1 方形", w: 512, h: 512 },
    { key: "16:9_hd", label: "16:9 高清", w: 896, h: 512 },
    { key: "720p", label: "720p 超清", w: 1280, h: 720 },
];

const DEFAULT_CFG = {
    mode: "t2v",
    prompt: "雨夜霓虹街头的赛博朋克咖啡馆，镜头缓缓推进，温暖灯光倒映在湿润地面，伴随细雨声与轻柔爵士钢琴。",
    aspect: "16:9",
    width: 640,
    height: 352,
    seconds: 5.0,
    fps_mode: "12.5",
    fps: 12.5,
    speed_preset: "fast6",
    steps: 6,
    seed: -1,
    strategy: "balanced",
    extra_dir: "",
    model: "",
    lora: "auto",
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
    sampler_name: "euler",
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
    rack_first_frame_slot: "auto",
    rack_ref_image_slot: "auto",
    rack_guide_audio_slot: "auto",
    rack_strip_tags: true,
};

// ── 注入局部作用域 CSS（方案 A：柔和雾紫白 Bento 质感）────────────────
(function injectCss() {
    const ID = "bz-magi2-studio-css";
    if (document.getElementById(ID)) return;
    const style = document.createElement("style");
    style.id = ID;
    style.textContent = `
.bzm-host{width:100%;box-sizing:border-box;display:block}
.bzm-root{
    width:100%;box-sizing:border-box;
    background:linear-gradient(155deg,#F5F6FC 0%,#ECEFF9 100%);
    border:1px solid #DFE3F0;border-radius:16px;
    padding:12px;color:#18181B;
    font-family:'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif;
    font-size:12px;line-height:1.4;user-select:none;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.85);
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
.bzm-title{font-size:14.5px;font-weight:700;color:#111827;letter-spacing:-.2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-sub{font-size:11px;color:#64748B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-actions{display:flex;align-items:center;gap:6px;flex-shrink:0}
.bzm-pill{
    display:inline-flex;align-items:center;gap:5px;
    padding:4px 10px;border-radius:999px;font-size:11px;font-weight:600;
    background:#FFFFFF;border:1px solid #E2E6F2;color:#334155;
    white-space:nowrap;
}
.bzm-pill-lime{background:#D9F99D;border-color:#BEF264;color:#166534}
.bzm-pill-indigo{background:#EEF2FF;border-color:#C7D2FE;color:#4338CA}
.bzm-pill-amber{background:#FEF3C7;border-color:#FDE68A;color:#92400E}
.bzm-pill-dot{width:7px;height:7px;border-radius:50%;background:#22C55E;flex-shrink:0}
.bzm-btn{
    border:1px solid #DCE1EF;background:#FFFFFF;color:#334155;
    border-radius:999px;padding:4px 10px;font-size:11px;font-weight:600;
    cursor:pointer;transition:all .15s ease;font-family:inherit;white-space:nowrap;
}
.bzm-btn:hover{border-color:#6366F1;color:#4F46E5;background:#F8F9FF}
.bzm-btn-dark{background:#18181B;border-color:#18181B;color:#FFFFFF}
.bzm-btn-dark:hover{background:#27272A;color:#FFFFFF;border-color:#27272A}

.bzm-grid{display:grid;grid-template-columns:1.12fr 1fr;gap:10px;margin-bottom:10px}
.bzm-col{display:flex;flex-direction:column;gap:10px;min-width:0}
.bzm-card{
    background:#FFFFFF;border:1px solid #E6E9F4;border-radius:14px;
    padding:10px 12px;box-shadow:0 3px 12px rgba(15,23,42,.035);
    min-width:0;
}
.bzm-card-hd{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px}
.bzm-card-title{font-size:12.5px;font-weight:700;color:#1E293B;display:flex;align-items:center;gap:6px}

.bzm-seg{
    display:flex;background:#F1F3FA;border-radius:10px;padding:3px;gap:3px;
}
.bzm-seg-btn{
    flex:1;border:none;background:transparent;color:#64748B;
    border-radius:8px;padding:4px 6px;font-size:11px;font-weight:600;
    cursor:pointer;transition:all .15s ease;font-family:inherit;white-space:nowrap;
}
.bzm-seg-btn:hover{color:#1E293B}
.bzm-seg-btn.active{background:#5B5FEF;color:#FFFFFF;box-shadow:0 2px 6px rgba(91,95,239,.28)}
.bzm-seg-btn.active-dark{background:#18181B;color:#FFFFFF;box-shadow:0 2px 6px rgba(24,24,27,.22)}

.bzm-textarea{
    width:100%;height:74px;resize:none;border:1px solid #E2E6F2;border-radius:10px;
    padding:8px 9px;font-size:12px;line-height:1.45;color:#18181B;
    background:#FAFBFD;outline:none;font-family:inherit;user-select:text;
    margin-top:8px;transition:border-color .15s ease;
}
.bzm-textarea:focus{border-color:#5B5FEF;background:#FFFFFF}

.bzm-hint{font-size:10.5px;color:#64748B;margin-top:4px}
.bzm-row{display:flex;align-items:center;gap:6px;margin-top:8px}
.bzm-label{font-size:11px;font-weight:600;color:#475569;white-space:nowrap;min-width:44px}
.bzm-chips{display:flex;flex-wrap:wrap;gap:4px;flex:1}
.bzm-chip{
    border:1px solid #E2E6F2;background:#F8F9FD;color:#475569;
    border-radius:8px;padding:3px 7px;font-size:11px;font-weight:600;
    cursor:pointer;font-family:inherit;transition:all .12s ease;white-space:nowrap;
}
.bzm-chip:hover{border-color:#6366F1;color:#4F46E5}
.bzm-chip.active{background:#EEF2FF;border-color:#6366F1;color:#4338CA}

.bzm-slider-wrap{display:flex;align-items:center;gap:6px;flex:1;min-width:0}
.bzm-range{
    flex:1;min-width:60px;height:5px;accent-color:#5B5FEF;cursor:pointer;margin:0;
}
.bzm-num{
    width:56px;border:1px solid #DCE1EF;border-radius:7px;padding:3px 6px;
    font-size:11.5px;font-weight:600;color:#18181B;background:#FAFBFD;
    text-align:center;outline:none;font-family:'Consolas','Segoe UI',monospace;user-select:text;
}
.bzm-num:focus{border-color:#5B5FEF;background:#FFFFFF}
.bzm-text{
    flex:1;min-width:0;border:1px solid #DCE1EF;border-radius:8px;padding:4px 8px;
    font-size:11.5px;color:#18181B;background:#FAFBFD;outline:none;
    font-family:inherit;user-select:text;
}
.bzm-text:focus{border-color:#5B5FEF;background:#FFFFFF}
.bzm-select{
    flex:1;min-width:0;border:1px solid #DCE1EF;border-radius:8px;padding:4px 6px;
    font-size:11.5px;color:#18181B;background:#FAFBFD;outline:none;
    font-family:inherit;cursor:pointer;text-overflow:ellipsis;
}
.bzm-select:focus{border-color:#5B5FEF;background:#FFFFFF}

/* 10 格分段胶囊条（参考图核心特征） */
.bzm-gpu-line{display:flex;align-items:baseline;justify-content:space-between;gap:6px;margin-bottom:6px}
.bzm-gpu-name{font-size:12.5px;font-weight:700;color:#0F172A;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-gpu-sub{font-size:10.5px;color:#64748B;font-family:'Consolas',monospace;white-space:nowrap}
.bzm-meter-row{display:grid;grid-template-columns:54px 1fr 78px;align-items:center;gap:6px;margin-top:5px}
.bzm-meter-lbl{font-size:11px;color:#64748B;font-weight:600}
.bzm-pills{display:grid;grid-template-columns:repeat(10,1fr);gap:3px}
.bzm-pseg{height:7px;border-radius:999px;background:#E8ECF5;transition:background .2s ease}
.bzm-pseg.on-vram{background:#6366F1}
.bzm-pseg.on-ram{background:#22C55E}
.bzm-pseg.on-attn{background:#38BDF8}
.bzm-pseg.on-disk{background:#FB923C}
.bzm-meter-val{font-size:10.5px;font-weight:700;color:#334155;text-align:right;font-family:'Consolas',monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* 模型健康选择列表 */
.bzm-kv{display:grid;grid-template-columns:64px 1fr;align-items:center;gap:6px;margin-top:5px}
.bzm-k{font-size:11px;color:#64748B;font-weight:600}
.bzm-ext-row{display:flex;gap:5px;margin-bottom:6px}

/* 实时监控与画面预览卡（40层 + Shifted Euler + Live Preview） */
.bzm-mon-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.bzm-mon-meta{font-size:11px;color:#64748B;font-family:'Consolas',monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bzm-layers-hd{display:flex;justify-content:space-between;font-size:10px;color:#64748B;margin-bottom:4px}
.bzm-layers{display:grid;grid-template-columns:repeat(40,1fr);gap:2px;height:14px;margin-bottom:8px}
.bzm-lslot{border-radius:2px;background:#E2E8F0;transition:background .12s ease}
.bzm-lslot.dense-done{background:#6366F1}
.bzm-lslot.moe-done{background:#10B981}
.bzm-lslot.cur{background:#18181B;box-shadow:0 0 0 1px #6366F1}

.bzm-mon-body{display:grid;grid-template-columns:1fr 1fr;gap:10px;align-items:stretch}
.bzm-mon-body.no-film{grid-template-columns:1fr}
.bzm-chart-box{
    background:#FAFBFD;border:1px solid #E6E9F4;border-radius:10px;padding:7px 9px;
    display:flex;flex-direction:column;justify-content:space-between;
}
.bzm-chart-hd{display:flex;justify-content:space-between;align-items:center;font-size:10px;color:#64748B;margin-bottom:4px}
.bzm-chart-svg{width:100%;height:68px;display:block}
.bzm-chart-ft{display:flex;justify-content:space-between;font-size:10px;color:#64748B;font-family:'Consolas',monospace;margin-top:3px}

.bzm-film-box{
    position:relative;background:#0F172A;border:1px solid #CBD5E1;border-radius:10px;
    overflow:hidden;min-height:110px;max-height:190px;display:flex;align-items:center;justify-content:center;
}
.bzm-film-box img{width:100%;height:100%;object-fit:contain;display:block}
.bzm-film-tag{
    position:absolute;left:7px;bottom:7px;background:rgba(15,23,42,.78);color:#F8FAFC;
    padding:2px 7px;border-radius:999px;font-size:10px;font-weight:600;backdrop-filter:blur(4px);
}

/* 高级参数折叠抽屉 */
.bzm-adv{
    margin-top:10px;background:#FFFFFF;border:1px solid #E6E9F4;border-radius:14px;
    padding:10px 12px;
}
.bzm-adv-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px}
.bzm-field{display:flex;flex-direction:column;gap:3px;min-width:0}
.bzm-field label{font-size:10.5px;color:#64748B;font-weight:600}
.bzm-checks{display:flex;flex-wrap:wrap;gap:12px;margin-top:8px;padding-top:8px;border-top:1px dashed #E2E6F2}
.bzm-chk{display:inline-flex;align-items:center;gap:5px;font-size:11px;color:#334155;cursor:pointer}
.bzm-chk input{accent-color:#5B5FEF;cursor:pointer;margin:0}

/* 媒体架 / 文案台内嵌槽位快速绑定条（接入时自动显现，未接时隐藏） */
.bzm-rack-bar{
    margin-bottom:10px;background:#FFFFFF;border:1px solid #C7D2FE;border-radius:13px;
    padding:8px 11px;box-shadow:0 2px 8px rgba(99,102,241,.07);
}
.bzm-rack-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.bzm-rack-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.bzm-rack-item{display:flex;align-items:center;gap:5px;min-width:0}
.bzm-rack-lbl{font-size:10.5px;font-weight:700;color:#475569;white-space:nowrap}
.bzm-textarea.ext-linked{opacity:.55;background:#F1F5F9}
`;
    document.head.appendChild(style);
})();

function fmtSec(s) {
    if (s == null || !isFinite(s) || s < 0) return "--";
    if (s < 60) return `${s.toFixed(1)}s`;
    const m = Math.floor(s / 60);
    const rem = Math.round(s % 60);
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

function renderScheduleSvg(svg, steps, currentStep, videoShift, audioShift) {
    const n = Math.max(2, Number(steps) || 6);
    const cur = Math.max(0, Number(currentStep) || 0);
    const vs = Number(videoShift) || 7.0;
    const as = Number(audioShift) || 3.0;
    const W = 280;
    const H = 68;
    const padX = 10;
    const padY = 8;
    const usableW = W - padX * 2;
    const usableH = H - padY * 2;

    const ptsV = [];
    const ptsA = [];
    for (let i = 0; i <= n; i++) {
        const u = 1.0 - i / n;
        const x = padX + (i / n) * usableW;
        const yV = padY + (1.0 - shiftCurve(u, vs)) * usableH;
        const yA = padY + (1.0 - shiftCurve(u, as)) * usableH;
        ptsV.push([x, yV]);
        ptsA.push([x, yA]);
    }
    const toPath = (pts) => pts.map((p, idx) => `${idx === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");

    let dots = "";
    for (let i = 0; i < n; i++) {
        const done = i < cur;
        const active = i === cur && cur > 0;
        const rV = active ? 3.8 : 2.5;
        const rA = active ? 3.5 : 2.2;
        dots += `<circle cx="${ptsV[i][0].toFixed(1)}" cy="${ptsV[i][1].toFixed(1)}" r="${rV}" fill="${done || active ? "#10B981" : "#CBD5E1"}" />`;
        dots += `<circle cx="${ptsA[i][0].toFixed(1)}" cy="${ptsA[i][1].toFixed(1)}" r="${rA}" fill="${done || active ? "#FB923C" : "#E2E8F0"}" />`;
    }

    svg.innerHTML = `
        <line x1="${padX}" y1="${padY}" x2="${W - padX}" y2="${padY}" stroke="#EDF0F7" stroke-width="1"/>
        <line x1="${padX}" y1="${H / 2}" x2="${W - padX}" y2="${H / 2}" stroke="#EDF0F7" stroke-width="1"/>
        <line x1="${padX}" y1="${H - padY}" x2="${W - padX}" y2="${H - padY}" stroke="#E2E8F0" stroke-width="1"/>
        <path d="${toPath(ptsV)}" fill="none" stroke="#10B981" stroke-width="1.8" stroke-linecap="round"/>
        <path d="${toPath(ptsA)}" fill="none" stroke="#FB923C" stroke-width="1.6" stroke-dasharray="3,2" stroke-linecap="round"/>
        ${dots}
    `;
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
            <span class="bzm-pill bzm-pill-lime" data-ref="statusPill"><span class="bzm-pill-dot"></span><span data-ref="statusText">智能探测中…</span></span>
            <button type="button" class="bzm-btn" data-ref="refreshBtn" title="重新检测显存、内存与模型仓">刷新硬件</button>
            <button type="button" class="bzm-btn" data-ref="freeBtn" title="释放 ComfyUI 占用显存">释放显存</button>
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
    createCard.className = "bzm-card";
    createCard.innerHTML = `
        <div class="bzm-card-hd">
            <div class="bzm-card-title">创作控制台</div>
            <span class="bzm-pill bzm-pill-indigo" data-ref="specSummary">640×352 · 5.0s · 12.5fps</span>
        </div>
        <div class="bzm-seg" data-ref="modeSeg">
            <button type="button" class="bzm-seg-btn" data-mode="t2v">文生音视频</button>
            <button type="button" class="bzm-seg-btn" data-mode="i2v">图生音视频</button>
            <button type="button" class="bzm-seg-btn" data-mode="a2v">声音引导</button>
        </div>
        <div class="bzm-hint" data-ref="modeHint">纯提示词直出音视频；接入左侧「参考图像」可自动启用 R2V。</div>
        <textarea class="bzm-textarea" data-ref="promptInput" placeholder="输入画面与声音描述（支持中英文）…"></textarea>

        <div class="bzm-row">
            <span class="bzm-label">画幅</span>
            <div class="bzm-chips" data-ref="aspectChips"></div>
        </div>
        <div class="bzm-row">
            <span class="bzm-label">分辨率</span>
            <input type="number" class="bzm-num" data-ref="widthNum" step="16" min="64" max="2048">
            <span style="color:#94A3B8;font-weight:700">×</span>
            <input type="number" class="bzm-num" data-ref="heightNum" step="16" min="64" max="2048">
            <span class="bzm-label" style="min-width:auto;margin-left:6px">种子</span>
            <input type="number" class="bzm-num" style="width:78px" data-ref="seedNum" step="1" min="-1" title="-1 表示每次随机种子">
        </div>

        <div class="bzm-row">
            <span class="bzm-label">时长(秒)</span>
            <div class="bzm-slider-wrap">
                <input type="range" class="bzm-range" data-ref="secSlider" min="0" max="30" step="0.5">
                <input type="number" class="bzm-num" style="width:52px" data-ref="secNum" min="0" max="30" step="0.1">
            </div>
            <div class="bzm-chips" style="flex:0 0 auto" data-ref="secPresets">
                <button type="button" class="bzm-chip" data-sec="0">单帧</button>
                <button type="button" class="bzm-chip" data-sec="3">3s</button>
                <button type="button" class="bzm-chip" data-sec="5">5s</button>
                <button type="button" class="bzm-chip" data-sec="10">10s</button>
            </div>
        </div>

        <div class="bzm-row">
            <span class="bzm-label">帧率</span>
            <div class="bzm-chips" style="flex:0 0 auto" data-ref="fpsPresets">
                <button type="button" class="bzm-chip" data-fps="12.5">12.5 fps</button>
                <button type="button" class="bzm-chip" data-fps="25">25.0 fps</button>
            </div>
            <input type="number" class="bzm-num" style="width:60px" data-ref="fpsNum" min="1" max="60" step="0.5" title="支持手动自定义帧率（模型原生最佳为 12.5 / 25）">
            <span style="font-size:10.5px;color:#64748B">手动</span>
        </div>

        <div class="bzm-row">
            <span class="bzm-label">速度档</span>
            <div class="bzm-chips" data-ref="speedPresets">
                <button type="button" class="bzm-chip" data-sp="fast6">极速 6步</button>
                <button type="button" class="bzm-chip" data-sp="mid10">均衡 10步</button>
                <button type="button" class="bzm-chip" data-sp="hq16">精绘 16步</button>
            </div>
            <input type="number" class="bzm-num" style="width:48px" data-ref="stepsNum" min="1" max="32" step="1" title="自定义采样步数">
            <span style="font-size:10.5px;color:#64748B">步</span>
        </div>

        <div class="bzm-row" style="margin-top:9px">
            <span class="bzm-label">N卡策略</span>
            <div class="bzm-seg" style="flex:1" data-ref="strategySeg">
                <button type="button" class="bzm-seg-btn" data-st="conservative">保守防爆</button>
                <button type="button" class="bzm-seg-btn" data-st="balanced">智能满载(推荐)</button>
                <button type="button" class="bzm-seg-btn" data-st="aggressive">极限压榨</button>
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
            <div class="bzm-card-title"><span class="bzm-pill-dot"></span>千卡硬件自适应</div>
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
    `;

    const modelCard = document.createElement("div");
    modelCard.className = "bzm-card";
    modelCard.innerHTML = `
        <div class="bzm-card-hd">
            <div class="bzm-card-title">模型仓与外部目录</div>
            <span class="bzm-pill bzm-pill-lime" data-ref="modelHealth">检测中</span>
        </div>
        <div class="bzm-ext-row">
            <input type="text" class="bzm-text" data-ref="extraDirInput" placeholder="外部模型目录（如 D:\\Models\\magi2，留空用默认）">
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
        <div class="bzm-mon-body no-film" data-ref="monBody">
            <div class="bzm-chart-box">
                <div class="bzm-chart-hd">
                    <span style="font-weight:700;color:#334155">SHIFTED EULER 调度曲线</span>
                    <span>
                        <span style="color:#10B981;font-weight:700" data-ref="vShiftLbl">● 视频 s=7.0</span>
                        &nbsp;
                        <span style="color:#FB923C;font-weight:700" data-ref="aShiftLbl">● 音频 s=3.0</span>
                    </span>
                </div>
                <svg class="bzm-chart-svg" viewBox="0 0 280 68" preserveAspectRatio="none" data-ref="curveSvg"></svg>
                <div class="bzm-chart-ft">
                    <span data-ref="fitFoot">调度预算: 等待探测</span>
                    <span data-ref="vramFoot">显存 --</span>
                </div>
            </div>
            <div class="bzm-film-box" data-ref="filmBox" style="display:none">
                <img data-ref="filmImg" alt="Live Preview"/>
                <span class="bzm-film-tag" data-ref="filmTag">Preview</span>
            </div>
        </div>
    `;
    root.appendChild(monCard);

    // ── 4. 可折叠高级参数抽屉（保留原版全部参数自定义能力）──────────
    const advCard = document.createElement("div");
    advCard.className = "bzm-adv";
    advCard.style.display = "none";
    advCard.innerHTML = `
        <div class="bzm-card-hd">
            <div class="bzm-card-title">原始全量高级参数（默认由千卡引擎自动接管）</div>
            <label class="bzm-chk"><input type="checkbox" data-ref="manualHwChk"><span>启用手动覆写硬件缓存</span></label>
        </div>
        <div class="bzm-adv-grid">
            <div class="bzm-field"><label>注意力后端</label><select class="bzm-select" data-ref="attnSel"></select></div>
            <div class="bzm-field"><label>采样器 (Sampler)</label><select class="bzm-select" data-ref="samplerSel"></select></div>
            <div class="bzm-field"><label>调度器 (Scheduler)</label><select class="bzm-select" data-ref="schedSel"></select></div>

            <div class="bzm-field"><label>步间速度模式 (speed_mode)</label>
                <select class="bzm-select" data-ref="speedModeSel">
                    <option value="Exact">Exact (6步LoRA必选)</option>
                    <option value="Balanced (1.5x)">Balanced (1.5x)</option>
                    <option value="Fast (1.5x)">Fast (1.5x)</option>
                    <option value="Turbo (1.9x)">Turbo (1.9x)</option>
                </select>
            </div>
            <div class="bzm-field"><label>LoRA 强度</label><input type="number" class="bzm-num" style="width:100%" data-ref="loraStrNum" step="0.05" min="-2" max="2"></div>
            <div class="bzm-field"><label>LoRA 跳过层 (skip_layers)</label><input type="text" class="bzm-text" data-ref="skipLayersInput" placeholder="auto"></div>

            <div class="bzm-field"><label>显存缓存 (GB，需勾选覆写)</label><input type="number" class="bzm-num" style="width:100%" data-ref="vramCacheNum" step="0.5" min="0" max="80"></div>
            <div class="bzm-field"><label>内存缓存 (GB，需勾选覆写)</label><input type="number" class="bzm-num" style="width:100%" data-ref="ramCacheNum" step="1" min="0" max="256"></div>
            <div class="bzm-field"><label>专家批次 (experts_per_batch)</label><input type="number" class="bzm-num" style="width:100%" data-ref="epbNum" step="8" min="8" max="256"></div>

            <div class="bzm-field"><label>Token 分块 (token_chunk)</label><input type="number" class="bzm-num" style="width:100%" data-ref="chunkNum" step="256" min="256" max="8192"></div>
            <div class="bzm-field"><label>VAE 解码分块 (-1自动 / 0关闭)</label><input type="number" class="bzm-num" style="width:100%" data-ref="tileNum" step="64" min="-1" max="1024"></div>
            <div class="bzm-field"><label>原生底部伪彩预览 (已禁用)</label><input type="number" class="bzm-num" style="width:100%;opacity:.55" data-ref="prevStepNum" value="0" disabled title="面板已内置清晰实时预览，底层潜空间伪彩图已关闭"></div>

            <div class="bzm-field"><label>Video Shift</label><input type="number" class="bzm-num" style="width:100%" data-ref="vShiftNum" step="0.5" min="0.5" max="20"></div>
            <div class="bzm-field"><label>Audio Shift</label><input type="number" class="bzm-num" style="width:100%" data-ref="aShiftNum" step="0.5" min="0.5" max="20"></div>
            <div class="bzm-field"><label>Top-K 专家数 / Batch</label>
                <div style="display:flex;gap:4px">
                    <input type="number" class="bzm-num" style="flex:1" data-ref="topkNum" min="1" max="16" title="top_k">
                    <input type="number" class="bzm-num" style="flex:1" data-ref="batchNum" min="1" max="16" title="batch_size">
                </div>
            </div>
        </div>
        <div class="bzm-checks">
            <label class="bzm-chk"><input type="checkbox" data-ref="directIoChk"><span>Direct I/O 硬盘直读</span></label>
            <label class="bzm-chk"><input type="checkbox" data-ref="prefetchChk"><span>异步预取 (prefetch)</span></label>
            <label class="bzm-chk"><input type="checkbox" data-ref="fastMmChk"><span>快速分组矩阵 (Triton)</span></label>
            <label class="bzm-chk"><input type="checkbox" data-ref="resumeChk"><span>保存断点恢复存档</span></label>
        </div>
    `;
    root.appendChild(advCard);

    // 收集 data-ref 引用
    root.querySelectorAll("[data-ref]").forEach((el) => {
        refs[el.dataset.ref] = el;
    });

    // 构建 4 行 10 格分段硬件胶囊条
    const mVram = createMeterRow("显存缓存", "on-vram");
    const mRam = createMeterRow("内存缓存", "on-ram");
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

    // 构建画幅预设胶囊
    ASPECT_PRESETS.forEach((ap) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "bzm-chip";
        b.dataset.aspect = ap.key;
        b.textContent = ap.label;
        b.onclick = () => {
            cfg.aspect = ap.key;
            cfg.width = ap.w;
            cfg.height = ap.h;
            syncUIFromCfg();
            saveState(node);
            scheduleProbe();
        };
        refs.aspectChips.appendChild(b);
    });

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
            refs.modeHint.textContent = "图生音视频：请将图片连接到节点左侧「首帧图像 (可选)」端口。";
        } else if (cfg.mode === "a2v") {
            refs.modeHint.textContent = "声音引导视频：请将音频连接到节点左侧「引导音频 (可选)」端口。";
        } else {
            refs.modeHint.textContent = "文生音视频：填提示词直接生成；接入「参考图像」自动启用 R2V。";
        }

        refs.promptInput.value = cfg.prompt || "";
        refs.widthNum.value = cfg.width;
        refs.heightNum.value = cfg.height;
        refs.seedNum.value = cfg.seed;

        refs.aspectChips.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", b.dataset.aspect === cfg.aspect);
        });

        // 时长滑块 + 预设
        refs.secSlider.value = cfg.seconds;
        refs.secNum.value = cfg.seconds;
        refs.secPresets.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", Math.abs(Number(b.dataset.sec) - Number(cfg.seconds)) < 0.01);
        });

        // 帧率预设 + 手动
        refs.fpsNum.value = cfg.fps;
        refs.fpsPresets.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", Math.abs(Number(b.dataset.fps) - Number(cfg.fps)) < 0.01);
        });

        // 速度档 + 步数
        refs.stepsNum.value = cfg.steps;
        refs.speedPresets.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active", b.dataset.sp === cfg.speed_preset);
        });

        // N卡策略
        refs.strategySeg.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("active-dark", b.dataset.st === cfg.strategy);
        });

        refs.extraDirInput.value = cfg.extra_dir || "";

        // 高级区
        refs.manualHwChk.checked = Boolean(cfg.manual_hw);
        refs.speedModeSel.value = cfg.speed_mode || "Exact";
        refs.loraStrNum.value = cfg.lora_strength;
        refs.skipLayersInput.value = cfg.skip_layers || "auto";
        refs.vramCacheNum.value = cfg.vram_cache_gb;
        refs.ramCacheNum.value = cfg.ram_cache_gb;
        refs.epbNum.value = cfg.experts_per_batch;
        refs.chunkNum.value = cfg.token_chunk;
        refs.tileNum.value = cfg.tile_size;
        refs.prevStepNum.value = 0;
        refs.vShiftNum.value = cfg.video_shift;
        refs.aShiftNum.value = cfg.audio_shift;
        refs.topkNum.value = cfg.top_k;
        refs.batchNum.value = cfg.batch_size;
        refs.directIoChk.checked = Boolean(cfg.direct_io);
        refs.prefetchChk.checked = Boolean(cfg.prefetch);
        refs.fastMmChk.checked = Boolean(cfg.fast_grouped_mm);
        refs.resumeChk.checked = Boolean(cfg.save_resume_checkpoint);

        // 规格摘要 + 曲线
        const secTxt = Number(cfg.seconds) <= 0 ? "单帧" : `${Number(cfg.seconds).toFixed(1)}s`;
        refs.specSummary.textContent = `${cfg.width}×${cfg.height} · ${secTxt} · ${cfg.fps}fps`;
        refs.vShiftLbl.textContent = `● 视频 s=${Number(cfg.video_shift).toFixed(1)}`;
        refs.aShiftLbl.textContent = `● 音频 s=${Number(cfg.audio_shift).toFixed(1)}`;
        renderScheduleSvg(refs.curveSvg, cfg.steps, node._bzCurStep || 0, cfg.video_shift, cfg.audio_shift);
    }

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
        cfg.aspect = "custom";
        syncUIFromCfg();
        saveState(node);
        scheduleProbe();
    };
    const onDimInput = () => {
        const w = Number(refs.widthNum.value);
        const h = Number(refs.heightNum.value);
        if (isFinite(w) && w >= 64 && w <= 2048) cfg.width = Math.round(w / 16) * 16;
        if (isFinite(h) && h >= 64 && h <= 2048) cfg.height = Math.round(h / 16) * 16;
        cfg.aspect = "custom";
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
            saveState(node);
        }
    };
    refs.seedNum.oninput = onSeedChange;
    refs.seedNum.onchange = () => {
        cfg.seed = parseInt(refs.seedNum.value, 10);
        if (isNaN(cfg.seed)) cfg.seed = -1;
        saveState(node);
    };

    const onSecChange = (val, syncInput = true) => {
        const raw = Number(val);
        if (!isFinite(raw)) return;
        const v = Math.max(0, Math.min(30, Math.round(raw * 10) / 10));
        cfg.seconds = v;
        if (syncInput) {
            syncUIFromCfg();
        } else {
            refs.secSlider.value = v;
            refs.secPresets.querySelectorAll("button").forEach((b) => {
                b.classList.toggle("active", Math.abs(Number(b.dataset.sec) - v) < 0.01);
            });
            const secTxt = v <= 0 ? "单帧" : `${v.toFixed(1)}s`;
            refs.specSummary.textContent = `${cfg.width}×${cfg.height} · ${secTxt} · ${cfg.fps}fps`;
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
            const secTxt = Number(cfg.seconds) <= 0 ? "单帧" : `${Number(cfg.seconds).toFixed(1)}s`;
            refs.specSummary.textContent = `${cfg.width}×${cfg.height} · ${secTxt} · ${cfg.fps}fps`;
        }
        saveState(node);
        scheduleProbe();
    };
    refs.fpsNum.oninput = () => onFpsChange(refs.fpsNum.value, false);
    refs.fpsNum.onchange = () => onFpsChange(refs.fpsNum.value, true);
    refs.fpsPresets.querySelectorAll("button").forEach((b) => {
        b.onclick = () => onFpsChange(b.dataset.fps, true);
    });

    refs.speedPresets.querySelectorAll("button").forEach((b) => {
        b.onclick = () => {
            const sp = b.dataset.sp;
            cfg.speed_preset = sp;
            if (sp === "fast6") {
                cfg.steps = 6;
                cfg.speed_mode = "Exact";
                if (cfg.lora === "none" && node._bzDefaultLora && node._bzDefaultLora !== "none") {
                    cfg.lora = node._bzDefaultLora;
                    refs.loraSel.value = cfg.lora;
                }
            } else if (sp === "mid10") {
                cfg.steps = 10;
                cfg.speed_mode = "Exact";
            } else {
                cfg.steps = 16;
                cfg.speed_mode = "Balanced (1.5x)";
                cfg.lora = "none";
                refs.loraSel.value = "none";
            }
            syncUIFromCfg();
            saveState(node);
        };
    });

    refs.stepsNum.oninput = () => {
        const v = parseInt(refs.stepsNum.value, 10);
        if (!isNaN(v) && v >= 1 && v <= 32) {
            cfg.steps = v;
            cfg.speed_preset = v === 6 ? "fast6" : v === 16 ? "hq16" : "custom";
            saveState(node);
        }
    };
    refs.stepsNum.onchange = () => {
        cfg.steps = Math.max(1, Math.min(32, parseInt(refs.stepsNum.value, 10) || 6));
        cfg.speed_preset = cfg.steps === 6 ? "fast6" : cfg.steps === 16 ? "hq16" : "custom";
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
    bindSelect(refs.loraSel, "lora");
    bindSelect(refs.teSel, "text_encoder");
    bindSelect(refs.vdecSel, "video_decoder");
    bindSelect(refs.adecSel, "audio_decoder");
    bindSelect(refs.ivaeSel, "i2v_vae");
    bindSelect(refs.attnSel, "attention_backend");
    bindSelect(refs.samplerSel, "sampler_name");
    bindSelect(refs.schedSel, "scheduler");
    bindSelect(refs.speedModeSel, "speed_mode");

    refs.scanDirBtn.onclick = () => {
        cfg.extra_dir = refs.extraDirInput.value.trim();
        saveState(node);
        runProbe();
    };
    refs.extraDirInput.oninput = () => {
        cfg.extra_dir = refs.extraDirInput.value.trim();
        saveState(node);
    };
    refs.extraDirInput.onchange = () => {
        cfg.extra_dir = refs.extraDirInput.value.trim();
        saveState(node);
    };

    // 高级区展开与字段绑定
    refs.advToggleBtn.onclick = () => {
        node._bzAdvOpen = !node._bzAdvOpen;
        advCard.style.display = node._bzAdvOpen ? "block" : "none";
        refs.advToggleBtn.textContent = node._bzAdvOpen ? "收起高级 ▴" : "高级参数 ▾";
        syncNodeSize(node);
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
    bindNum(refs.prevStepNum, "preview_step", (x) => parseInt(x, 10));
    bindNum(refs.vShiftNum, "video_shift", parseFloat);
    bindNum(refs.aShiftNum, "audio_shift", parseFloat);
    bindNum(refs.topkNum, "top_k", (x) => parseInt(x, 10));
    bindNum(refs.batchNum, "batch_size", (x) => parseInt(x, 10));

    refs.skipLayersInput.onchange = () => {
        cfg.skip_layers = refs.skipLayersInput.value.trim() || "auto";
        saveState(node);
    };

    const bindChk = (el, key) => {
        el.onchange = () => {
            cfg[key] = Boolean(el.checked);
            saveState(node);
        };
    };
    bindChk(refs.manualHwChk, "manual_hw");
    bindChk(refs.directIoChk, "direct_io");
    bindChk(refs.prefetchChk, "prefetch");
    bindChk(refs.fastMmChk, "fast_grouped_mm");
    bindChk(refs.resumeChk, "save_resume_checkpoint");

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
            ? "已由左侧「外接提示词 (文案台)」接管，运行将优先使用文案台内容…"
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

    // ── 硬件探测与外部模型扫描 API ─────────────────────────────
    let probeTimer = null;
    function scheduleProbe() {
        clearTimeout(probeTimer);
        probeTimer = setTimeout(runProbe, 260);
    }

    async function runProbe() {
        try {
            refs.statusText.textContent = "探测硬件中…";
            const params = new URLSearchParams({
                extra_dir: cfg.extra_dir || "",
                strategy: cfg.strategy || "balanced",
                width: String(cfg.width || 640),
                height: String(cfg.height || 352),
                seconds: String(cfg.seconds ?? 5.0),
                fps: String(cfg.fps || 12.5),
                batch_size: String(cfg.batch_size || 1),
            });
            const res = await api.fetchApi(`/bz_magi2/probe?${params.toString()}`, { cache: "no-store" });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const data = await res.json();
            if (!data?.ok) return;

            const hw = data.hw || {};
            const plan = data.plan || {};
            const models = data.models || {};

            // 更新硬件卡片与 10 格分段胶囊条
            refs.gpuName.textContent = hw.gpu_name || "未检测到 NVIDIA GPU";
            refs.gpuArch.textContent = `${hw.arch_label || "--"}`;
            refs.shieldPill.textContent = `安全护盾 -${plan.vram_shield_gb ?? 2.5} GB`;

            const vramCap = Math.max(1, hw.vram_total_gb || 24);
            const ramCap = Math.max(1, hw.ram_total_gb || 32);
            const effVram = cfg.manual_hw ? Number(cfg.vram_cache_gb || 0) : Number(plan.vram_cache_gb || 0);
            const effRam = cfg.manual_hw ? Number(cfg.ram_cache_gb || 0) : Number(plan.ram_cache_gb || 0);

            mVram.update(effVram / vramCap, `${effVram.toFixed(1)}/${vramCap.toFixed(0)}G`);
            mRam.update(effRam / ramCap, `${effRam.toFixed(1)}/${ramCap.toFixed(0)}G`);

            const attnList = hw.attention?.available || ["Default"];
            const effAttn = cfg.attention_backend === "Auto" ? (plan.attention_backend || "Default") : cfg.attention_backend;
            const attnScore = effAttn === "SageAttention" ? 0.9 : effAttn === "Sol Sparse" ? 0.85 : effAttn === "Flash H8" ? 0.8 : 0.5;
            mAttn.update(attnScore, effAttn);

            const diskFree = hw.disk?.free_gb || 0;
            const diskTotal = Math.max(1, hw.disk?.total_gb || 500);
            mDisk.update(Math.min(1, diskFree / Math.min(diskTotal, 400)), `${diskFree.toFixed(0)}G空`);

            refs.ioBadge.textContent = plan.io_badge || "自动流式直读";
            refs.hwDetail.textContent = `专家${plan.experts_per_batch} · 分块${plan.token_chunk}`;
            refs.fitFoot.textContent = `预算: 显存${effVram.toFixed(1)}G · 内存${effRam.toFixed(1)}G · ${plan.experts_per_batch}专家`;
            refs.vramFoot.textContent = `空闲 ${Number(hw.vram_free_gb || 0).toFixed(1)}/${Number(hw.vram_total_gb || 0).toFixed(0)}G`;

            // 未手动覆写时，把推荐值同步进高级框便于用户查看
            if (!cfg.manual_hw) {
                cfg.vram_cache_gb = plan.vram_cache_gb;
                cfg.ram_cache_gb = plan.ram_cache_gb;
                cfg.experts_per_batch = plan.experts_per_batch;
                cfg.token_chunk = plan.token_chunk;
                cfg.tile_size = plan.tile_size;
                cfg.fast_grouped_mm = plan.fast_grouped_mm;
            }

            // 填充模型下拉清单
            node._bzDefaultLora = models.defaults?.lora || "none";
            if (!cfg.model && models.defaults?.model) cfg.model = models.defaults.model;
            if (cfg.lora === "auto") cfg.lora = node._bzDefaultLora;

            fillSelectOptions(refs.modelSel, models.models, cfg.model);
            fillSelectOptions(refs.loraSel, models.loras, cfg.lora);
            fillSelectOptions(refs.teSel, models.text_encoders, cfg.text_encoder);
            fillSelectOptions(refs.vdecSel, models.video_decoders, cfg.video_decoder);
            fillSelectOptions(refs.adecSel, models.audio_decoders, cfg.audio_decoder);
            fillSelectOptions(refs.ivaeSel, models.i2v_vaes, cfg.i2v_vae);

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
                refs.modelHealth.textContent = "缺官方插件";
                refs.statusPill.className = "bzm-pill bzm-pill-amber";
                refs.statusText.textContent = "未找到 MAGI-2 插件";
            } else if (!hasModel) {
                refs.modelHealth.className = "bzm-pill bzm-pill-amber";
                refs.modelHealth.textContent = "待指定主模型";
                refs.statusPill.className = "bzm-pill bzm-pill-amber";
                refs.statusText.textContent = "请指定外部模型目录";
            } else {
                refs.modelHealth.className = "bzm-pill bzm-pill-lime";
                refs.modelHealth.textContent = `全部就绪 (${models.models.length})`;
                refs.statusPill.className = "bzm-pill bzm-pill-lime";
                refs.statusText.textContent = cfg.manual_hw ? "手动覆写就绪" : "千卡自适应就绪";
            }

            syncUIFromCfg();
            saveState(node);
        } catch (err) {
            refs.statusPill.className = "bzm-pill bzm-pill-amber";
            refs.statusText.textContent = "探测异常，可点刷新";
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

    // ── 接入官方实时事件（40层进度 / 调度曲线 / 显存 / Live Preview）──
    const onMonitor = (ev) => {
        const d = ev?.detail;
        if (!d || String(d.node) !== String(node.id)) return;

        if (node.imgs) {
            node.imgs = null;
            node.setDirtyCanvas(true, true);
        }

        if (d.phase === "start") {
            node._bzCurStep = 0;
            refs.monPhase.className = "bzm-pill bzm-pill-indigo";
            refs.monPhase.textContent = `启动 0/${d.steps || cfg.steps} 步`;
            refs.monMeta.textContent = `${d.speed_mode || cfg.speed_mode} · 准备去噪…`;
            refs.statusPill.className = "bzm-pill bzm-pill-indigo";
            refs.statusText.textContent = "音视频采样中…";
            updateLayers(0, true);
            renderScheduleSvg(refs.curveSvg, d.steps || cfg.steps, 0, d.video_shift ?? cfg.video_shift, d.audio_shift ?? cfg.audio_shift);
        }

        if (d.fit) {
            const f = d.fit;
            refs.fitFoot.textContent = `${f.auto ? "自动" : "调度"}: 显存${Number(f.vram_cache_gb || 0).toFixed(1)}G · 内存${Number(f.ram_cache_gb || 0).toFixed(1)}G · ${f.experts_per_batch || 0}专家`;
        }

        if (d.phase === "running") {
            node._bzCurStep = Number(d.step || 0);
            refs.monPhase.className = "bzm-pill bzm-pill-indigo";
            refs.monPhase.textContent = `第 ${d.step}/${d.steps} 步 · L${d.layer}/40`;
            refs.monMeta.textContent = `已耗时 ${fmtSec(d.elapsed_s)} · 预计剩余 ${fmtSec(d.eta_s)}`;
            updateLayers(d.layer, true);
            renderScheduleSvg(refs.curveSvg, d.steps || cfg.steps, d.step || 0, cfg.video_shift, cfg.audio_shift);
            if (d.vram_cur_gb != null) {
                refs.vramFoot.textContent = `显存 ${Number(d.vram_cur_gb).toFixed(1)} / 峰值 ${Number(d.vram_peak_gb || d.vram_cur_gb).toFixed(1)} GiB`;
            }
        }

        if (d.film) {
            const firstTime = !node._bzFilmUrl;
            node._bzFilmUrl = d.film;
            refs.filmImg.src = d.film;
            refs.filmTag.textContent = `第 ${d.film_step || node._bzCurStep || 1} 步实时预览${d.film_sharp ? " · 清晰" : ""}`;
            refs.filmBox.style.display = "flex";
            refs.monBody.classList.remove("no-film");
            if (firstTime) syncNodeSize(node);
        }

        if (d.phase === "done") {
            node._bzCurStep = Number(d.steps || cfg.steps);
            refs.monPhase.className = "bzm-pill bzm-pill-lime";
            refs.monPhase.textContent = `采样完成 · ${fmtSec(d.elapsed_s)}`;
            refs.monMeta.textContent = `已完成 ${d.steps || cfg.steps} 步去噪，正在音画解码…`;
            refs.statusPill.className = "bzm-pill bzm-pill-lime";
            refs.statusText.textContent = "生成完成";
            updateLayers(40, false);
            renderScheduleSvg(refs.curveSvg, d.steps || cfg.steps, d.steps || cfg.steps, cfg.video_shift, cfg.audio_shift);
        }
    };

    const onInterrupt = () => {
        refs.monPhase.className = "bzm-pill bzm-pill-amber";
        refs.monPhase.textContent = "已中断";
        refs.statusPill.className = "bzm-pill bzm-pill-lime";
        refs.statusText.textContent = "千卡自适应就绪";
    };

    api.addEventListener("magi2-live-monitor", onMonitor);
    api.addEventListener("execution_interrupted", onInterrupt);
    api.addEventListener("execution_error", onInterrupt);

    node._bzCleanup = () => {
        clearTimeout(probeTimer);
        if (node._bzResizeRaf) cancelAnimationFrame(node._bzResizeRaf);
        if (node._bzRo) {
            node._bzRo.disconnect();
            node._bzRo = null;
        }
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

    return { host, root, syncUIFromCfg, runProbe, refreshRackBar };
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
            if (this._bzUI) {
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
