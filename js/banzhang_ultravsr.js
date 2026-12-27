import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ═══════════════════════════════════════════════════════════════════════
//  👨‍🏫 班长 终极流式超分（RelayVSR × ReCaVSR）· 方案 A 单栏胶囊流面板
//  设计语法：冷雾白底 + 纯白圆角卡 + 电光紫蓝主强调 + 青柠绿状态徽章 +
//           10 格分段 LED 硬件护航条 + 深炭黑渐进披露专业参数抽屉
// ═══════════════════════════════════════════════════════════════════════

const DEFAULT_WIDTH = 460;
const MIN_WIDTH = 400;
const PROP_CFG_KEY = "banzhang_ultravsr_cfg";
const PROP_W_KEY = "banzhang_ultravsr_w";
const PROP_THEME_KEY = "banzhang_ultravsr_theme";

const DEFAULT_CFG = {
    engine: "relayvsr",
    preset: "balanced",
    scale: 2,
    relay_weight: "",
    relay_precision: "bf16（推荐）",
    relay_accel: true,
    relay_chunk: 24,
    relay_tile: "2×2",
    reca_weight: "",
    reca_decoder: "flashdecoder",
    reca_vae: "",
    reca_color_fix: "wavelet",
    reca_sharpness: 0.8,
    reca_kernels: "fast",
    reca_tile: "自动",
    reca_kv_offload: false,
    reca_seed: 42,
    encoder: "auto",
    fps: 24.0,
    adv_open: false,
};

const RELAY_TILES = [
    "不分块（最快，吃显存）",
    "2×2",
    "3×3（推荐，8G 卡）",
    "4×4",
];

const RECA_TILES = [
    ["自动", "自动（智能最少分块 · 推荐）"],
    ["不分块（最快，吃显存）", "不分块（整图最快）"],
    ["1×2", "1×2 分块（横屏 4K/5K 极速）"],
    ["2×1", "2×1 分块（竖屏 4K/5K 极速）"],
    ["2×2", "2×2 分块（纯 GPU）"],
    ["3×3（推荐，8G 卡）", "3×3 分块（12G/8G 推荐）"],
    ["4×4", "4×4 分块（8G 跑 5K）"],
];

const RECA_SHARPNESS = [
    ["0.5", "轻柔（50% · 胶片柔焦）"],
    ["0.65", "柔和（65% · 2×清晰源推荐）"],
    ["0.8", "自然（80% · 通用去黑边）"],
    ["1", "原味（100% · 模型直出）"],
];

// ── 局部样式注入（全部以 .bzuv- 隔离，绝不污染 ComfyUI 其他节点） ─────────
(function injectCss() {
    const ID = "banzhang-ultravsr-css";
    if (document.getElementById(ID)) return;
    const s = document.createElement("style");
    s.id = ID;
    s.textContent = `
.bzuv-root{
    width:100%;box-sizing:border-box;
    background:transparent;color:#14161F;
    font-family:"Microsoft YaHei UI","PingFang SC","Segoe UI",system-ui,sans-serif;
    font-size:12px;line-height:1.35;user-select:none;
}
.bzuv-inner{
    width:100%;box-sizing:border-box;
    color-scheme:light;
    --uv-bg:#F4F5FA; --uv-card:#FFFFFF; --uv-deep:#F7F8FC; --uv-soft:#F1F3F9; --uv-hover:#EEF1FA;
    --uv-ink:#14161F; --uv-ink2:#525866; --uv-ink3:#646A7A; --uv-sub:#7A8194;
    --uv-line:rgba(15,23,42,0.08); --uv-line-card:rgba(15,23,42,0.06); --uv-line-in:rgba(15,23,42,0.10);
    --uv-shadow:0 3px 12px rgba(15,23,42,0.035); --uv-inset:inset 0 1px 0 rgba(255,255,255,0.85);
    --uv-accent:#5B5CE6; --uv-accent-soft:#F3F4FF; --uv-accent-line:rgba(91,92,230,0.22);
    --uv-icon-bg:linear-gradient(135deg,#1E2130 0%,#14161F 100%);
    --uv-dark-btn:#151822; --uv-dark-btn-h:#1F2433; --uv-dark-btn-r:#A8B0C6;
    --uv-scale-act:#151822; --uv-seg-off:#E8EBF3;
    --uv-ok-bg:#ECFDF5; --uv-ok-ink:#059669;
    background:var(--uv-bg);color:var(--uv-ink);
    border-radius:14px;padding:10px;
    border:1px solid var(--uv-line);
    box-shadow:var(--uv-inset);
}
.bzuv-inner[data-theme="dark"]{
    color-scheme:dark;
    --uv-bg:#14161E; --uv-card:#1E212C; --uv-deep:#171A23; --uv-soft:#252936; --uv-hover:#2B3040;
    --uv-ink:#F2F4F8; --uv-ink2:#A6AFBF; --uv-ink3:#94A0B6; --uv-sub:#7E8799;
    --uv-line:rgba(255,255,255,0.10); --uv-line-card:rgba(255,255,255,0.08); --uv-line-in:rgba(255,255,255,0.14);
    --uv-shadow:0 3px 12px rgba(0,0,0,0.28); --uv-inset:inset 0 1px 0 rgba(255,255,255,0.05);
    --uv-accent:#6366F1; --uv-accent-soft:rgba(99,102,241,0.18); --uv-accent-line:rgba(99,102,241,0.42);
    --uv-icon-bg:linear-gradient(135deg,#6366F1 0%,#4338CA 100%);
    --uv-dark-btn:#252938; --uv-dark-btn-h:#2F3548; --uv-dark-btn-r:#A6AFBF;
    --uv-scale-act:#6366F1; --uv-seg-off:#282C3A;
    --uv-ok-bg:rgba(34,197,94,0.16); --uv-ok-ink:#4ADE80;
}
.bzuv-root *{box-sizing:border-box;}
.bzuv-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;padding:0 2px;}
.bzuv-top-r{display:flex;align-items:center;gap:6px;flex-shrink:0;}
.bzuv-brand{display:flex;align-items:center;gap:8px;min-width:0;}
.bzuv-icon{
    width:28px;height:28px;border-radius:9px;flex-shrink:0;
    background:var(--uv-icon-bg);
    color:#fff;display:flex;align-items:center;justify-content:center;font-size:13px;
}
.bzuv-title{font-size:13px;font-weight:800;color:var(--uv-ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bzuv-sub{font-size:10px;font-weight:600;color:var(--uv-sub);letter-spacing:0.25px;}
.bzuv-pill-status{
    display:inline-flex;align-items:center;gap:5px;flex-shrink:0;
    background:var(--uv-card);border:1px solid var(--uv-line);
    padding:4px 9px;border-radius:999px;font-size:11px;font-weight:700;color:var(--uv-ink);
}
.bzuv-theme-btn{
    display:inline-flex;align-items:center;gap:4px;flex-shrink:0;
    background:var(--uv-card);border:1px solid var(--uv-line-in);
    padding:4px 9px;border-radius:999px;font-family:inherit;
    font-size:11px;font-weight:700;color:var(--uv-ink2);cursor:pointer;
    transition:all .14s ease;
}
.bzuv-theme-btn:hover{border-color:var(--uv-accent);color:var(--uv-ink);}
.bzuv-dot{width:7px;height:7px;border-radius:50%;background:#22C55E;box-shadow:0 0 0 2.5px rgba(34,197,94,0.2);}
.bzuv-dot.warm{background:#F59E0B;box-shadow:0 0 0 2.5px rgba(245,158,11,0.22);}

.bzuv-card{
    background:var(--uv-card);border-radius:13px;
    border:1px solid var(--uv-line-card);
    box-shadow:var(--uv-shadow);
    padding:10px 12px;margin-bottom:8px;
}
.bzuv-card-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;}
.bzuv-card-title{font-size:12px;font-weight:800;color:var(--uv-ink);}
.bzuv-lime{
    background:#B8F23B;color:#1D2B05;font-size:10.5px;font-weight:800;
    padding:2px 8px;border-radius:999px;white-space:nowrap;
}
.bzuv-soft{
    background:var(--uv-soft);color:var(--uv-ink2);font-size:10.5px;font-weight:600;
    padding:2px 8px;border-radius:999px;font-variant-numeric:tabular-nums;
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:240px;
}

.bzuv-eng-sw{
    display:grid;grid-template-columns:1fr 1fr;gap:4px;
    background:var(--uv-soft);padding:3px;border-radius:10px;margin-bottom:9px;
}
.bzuv-eng-btn{
    border:none;background:transparent;cursor:pointer;
    padding:7px 6px;border-radius:8px;text-align:center;
    font-family:inherit;color:var(--uv-ink2);transition:all .15s ease;
    display:flex;flex-direction:column;align-items:center;gap:2px;
}
.bzuv-eng-btn b{font-size:12px;font-weight:800;}
.bzuv-eng-btn span{font-size:10px;opacity:0.84;}
.bzuv-eng-btn.active{
    background:var(--uv-accent);color:#FFFFFF;
    box-shadow:0 3px 10px rgba(91,92,230,0.32);
}

.bzuv-label{font-size:10.5px;font-weight:700;color:var(--uv-ink3);margin-bottom:4px;display:block;}
.bzuv-presets{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-bottom:9px;}
.bzuv-preset{
    border:1.5px solid transparent;background:var(--uv-deep);border-radius:10px;
    padding:7px 8px;cursor:pointer;text-align:left;font-family:inherit;
    transition:all .14s ease;
}
.bzuv-preset:hover{background:var(--uv-hover);}
.bzuv-preset.active{background:var(--uv-accent-soft);border-color:var(--uv-accent);}
.bzuv-preset b{display:block;font-size:11.5px;font-weight:800;color:var(--uv-ink);margin-bottom:1px;}
.bzuv-preset span{display:block;font-size:10px;color:var(--uv-ink3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}

.bzuv-core-row{display:grid;grid-template-columns:126px 1fr;gap:8px;align-items:end;}
.bzuv-scale-seg{
    display:flex;background:var(--uv-soft);padding:3px;border-radius:9px;gap:3px;
}
.bzuv-scale-btn{
    flex:1;border:none;background:transparent;cursor:pointer;
    padding:6px 0;border-radius:7px;font-family:inherit;
    font-size:11.5px;font-weight:800;color:var(--uv-ink2);
    font-variant-numeric:tabular-nums;
}
.bzuv-scale-btn.active{background:var(--uv-scale-act);color:#FFFFFF;}

.bzuv-select,.bzuv-input{
    width:100%;height:30px;padding:0 8px;
    background:var(--uv-deep);color:var(--uv-ink);
    border:1px solid var(--uv-line-in);border-radius:9px;
    font-family:inherit;font-size:11.5px;font-weight:600;outline:none;
    font-variant-numeric:tabular-nums;
}
.bzuv-select:focus,.bzuv-input:focus{border-color:var(--uv-accent);background:var(--uv-card);}

.bzuv-leds{display:flex;flex-direction:column;gap:6px;}
.bzuv-led-row{display:grid;grid-template-columns:52px 1fr 68px;align-items:center;gap:8px;}
.bzuv-led-k{font-size:11px;font-weight:600;color:var(--uv-ink3);}
.bzuv-led-bars{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;}
.bzuv-seg{height:7px;border-radius:999px;background:var(--uv-seg-off);}
.bzuv-seg.p{background:#7C69EF;}
.bzuv-seg.b{background:#38BDF8;}
.bzuv-seg.g{background:#34D399;}
.bzuv-seg.o{background:#FB923C;}
.bzuv-led-v{font-size:11px;font-weight:800;color:var(--uv-ink);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}

.bzuv-adv-btn{
    width:100%;border:1px solid var(--uv-line);cursor:pointer;font-family:inherit;
    background:var(--uv-dark-btn);color:#FFFFFF;border-radius:11px;
    padding:9px 12px;margin-bottom:8px;
    display:flex;align-items:center;justify-content:space-between;gap:8px;
    box-shadow:0 4px 12px rgba(0,0,0,0.16);
}
.bzuv-adv-btn:hover{background:var(--uv-dark-btn-h);}
.bzuv-adv-l{font-size:11.5px;font-weight:700;display:flex;align-items:center;gap:6px;}
.bzuv-adv-r{font-size:10.5px;color:var(--uv-dark-btn-r);font-variant-numeric:tabular-nums;white-space:nowrap;}

.bzuv-adv-panel{
    background:var(--uv-card);border-radius:13px;
    border:1px solid var(--uv-accent-line);
    padding:10px 12px;margin-bottom:8px;
}
.bzuv-grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px;}
.bzuv-grid2:last-child{margin-bottom:0;}
.bzuv-chk{
    display:flex;align-items:center;justify-content:space-between;gap:8px;
    background:var(--uv-deep);border-radius:9px;padding:7px 10px;cursor:pointer;
}
.bzuv-chk span{font-size:11px;font-weight:700;color:var(--uv-ink);}
.bzuv-chk input{accent-color:var(--uv-accent);width:15px;height:15px;margin:0;cursor:pointer;}

.bzuv-footer{
    background:var(--uv-card);border:1px solid var(--uv-line-card);
    border-radius:10px;padding:6px 10px;
    display:flex;align-items:center;justify-content:space-between;gap:8px;
    font-size:10.5px;color:var(--uv-ink2);font-variant-numeric:tabular-nums;
}
.bzuv-foot-l{display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden;}
.bzuv-foot-msg{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bzuv-tag-ok{
    background:var(--uv-ok-bg);color:var(--uv-ok-ink);font-weight:800;font-size:9.5px;
    padding:2px 6px;border-radius:5px;flex-shrink:0;
}
.bzuv-unload{
    border:1px solid var(--uv-line-in);background:var(--uv-deep);color:var(--uv-ink);
    border-radius:999px;padding:3px 9px;font-size:10.5px;font-weight:700;
    cursor:pointer;flex-shrink:0;font-family:inherit;
}
.bzuv-unload:hover{border-color:var(--uv-accent);color:var(--uv-accent);background:var(--uv-accent-soft);}
`;
    document.head.appendChild(s);
})();

// ── 工具函数 ─────────────────────────────────────────────────────────────
function parseCfg(raw) {
    const out = { ...DEFAULT_CFG };
    if (typeof raw === "string" && raw.trim()) {
        try {
            const obj = JSON.parse(raw);
            if (obj && typeof obj === "object" && !Array.isArray(obj)) {
                Object.assign(out, obj);
            }
        } catch { /* ignore */ }
    } else if (raw && typeof raw === "object" && !Array.isArray(raw)) {
        Object.assign(out, raw);
    }
    return out;
}

function syncCfg(node) {
    const json = JSON.stringify(node._bzUvCfg || DEFAULT_CFG);
    const w = node.widgets?.find((x) => x.name === "超分配置");
    if (w) w.value = json;
    if (node.properties) node.properties[PROP_CFG_KEY] = json;
}

function hideConfigWidget(node) {
    const w = node.widgets?.find((x) => x.name === "超分配置");
    if (!w) return;
    w.hidden = true;
    w.computeSize = () => [0, -4];
    w.draw = () => {};
    w.mouse = () => {};
    w.serializeValue = () => JSON.stringify(node._bzUvCfg || DEFAULT_CFG);
}

function calcPanelHeight(cfg) {
    // 初始估算高度，DOM 挂载后由 ResizeObserver 实时贴合自然高度
    const base = 442;
    const vaeExtra = (cfg.engine === "recavsr" && cfg.reca_decoder === "vae") ? 54 : 0;
    if (!cfg.adv_open) return base + vaeExtra;
    return cfg.engine === "recavsr" ? base + vaeExtra + 178 : base + 150;
}

function wantWidth(node) {
    const saved = Number(node.properties?.[PROP_W_KEY]);
    if (Number.isFinite(saved) && saved >= MIN_WIDTH) return saved;
    return Math.max(node.size?.[0] || 0, DEFAULT_WIDTH);
}

function measureAndResize(node) {
    if (!node || node.flags?.collapsed) return;
    const cfg = node._bzUvCfg || DEFAULT_CFG;
    const inner = node._bzUvInner || node._bzUvRoot;
    const measured = inner ? Math.ceil(Math.max(inner.offsetHeight || 0, inner.scrollHeight || 0)) : 0;
    const nextH = measured > 100 ? measured + 6 : calcPanelHeight(cfg);
    if (Math.abs(nextH - (node._bzUvHeight || 0)) > 1) {
        node._bzUvHeight = nextH;
    }
    applyNodeSize(node);
}

function applyNodeSize(node) {
    if (!node || node._bzUvFixing) return;
    const cfg = node._bzUvCfg || DEFAULT_CFG;
    const panelH = Math.max(260, Math.ceil(node._bzUvHeight || calcPanelHeight(cfg)));
    node._bzUvHeight = panelH;
    if (node._bzUvDom) {
        node._bzUvDom.computeSize = () => [node.size?.[0] || DEFAULT_WIDTH, panelH];
        node._bzUvDom.computeLayoutSize = () => ({
            minHeight: panelH,
            maxHeight: panelH,
            minWidth: MIN_WIDTH,
        });
    }
    const targetW = wantWidth(node);
    const cs = node.computeSize ? node.computeSize() : [targetW, panelH + 76];
    const targetH = Math.ceil(Math.max(cs?.[1] || 0, panelH + 74));
    node._bzUvFixing = true;
    try {
        node.setSize([targetW, targetH]);
    } finally {
        node._bzUvFixing = false;
    }
    node.setDirtyCanvas?.(true, true);
}

function makeLedBars(filled, colorClass) {
    const wrap = document.createElement("div");
    wrap.className = "bzuv-led-bars";
    const n = Math.max(0, Math.min(10, Math.round(filled)));
    for (let i = 0; i < 10; i++) {
        const seg = document.createElement("div");
        seg.className = "bzuv-seg" + (i < n ? " " + colorClass : "");
        wrap.appendChild(seg);
    }
    return wrap;
}

function applyPreset(cfg, preset, statusData) {
    cfg.preset = preset;
    if (cfg.engine === "relayvsr") {
        const weights = statusData?.relay_weights || [];
        if (preset === "vram8g") {
            cfg.relay_tile = "3×3（推荐，8G 卡）";
            cfg.relay_accel = true;
            cfg.relay_chunk = 16;
            const q = weights.find((w) => w.quantized);
            if (q) cfg.relay_weight = q.id;
        } else if (preset === "balanced") {
            cfg.relay_tile = "2×2";
            cfg.relay_accel = true;
            cfg.relay_chunk = 24;
            const orig = weights.find((w) => !w.quantized);
            if (orig) cfg.relay_weight = orig.id;
        } else if (preset === "ultra4k") {
            cfg.relay_tile = "2×2";
            cfg.relay_accel = false;
            cfg.relay_chunk = 24;
            cfg.scale = 4;
            const x4 = weights.find((w) => w.scale === 4 && !w.quantized) || weights.find((w) => w.scale === 4);
            if (x4) cfg.relay_weight = x4.id;
        }
    } else {
        const weights = statusData?.reca_weights || [];
        if (cfg.encoder === "h264" || cfg.encoder === "av1") cfg.encoder = "auto";
        if (preset === "vram8g") {
            cfg.reca_decoder = "flashdecoder";
            cfg.reca_kv_offload = false;
            cfg.reca_color_fix = "wavelet";
            cfg.reca_sharpness = 0.65;
            cfg.reca_kernels = "fast";
            cfg.reca_tile = "3×3（推荐，8G 卡）";
            cfg.scale = 2;
            const q = weights.find((w) => w.is_int8);
            if (q) cfg.reca_weight = q.id;
        } else if (preset === "balanced") {
            cfg.reca_decoder = "flashdecoder";
            cfg.reca_kv_offload = false;
            cfg.reca_color_fix = "wavelet";
            cfg.reca_sharpness = 0.8;
            cfg.reca_kernels = "fast";
            cfg.reca_tile = "自动";
            cfg.scale = 4;
            const q = weights.find((w) => w.is_int8) || weights[0];
            if (q) cfg.reca_weight = q.id;
        } else if (preset === "ultra4k") {
            cfg.reca_decoder = "flashdecoder";
            cfg.reca_kv_offload = false;
            cfg.reca_color_fix = "adain";
            cfg.reca_sharpness = 0.8;
            cfg.reca_kernels = "exact";
            cfg.reca_tile = "自动";
            cfg.scale = 4;
            const orig = weights.find((w) => !w.is_int8) || weights[0];
            if (orig) cfg.reca_weight = orig.id;
        }
    }
}

function updateLiveStatusDom(node) {
    const live = node?._bzUvLive;
    const st = node?._bzUvStatus;
    if (!live || !st) return;
    const cfg = node._bzUvCfg || DEFAULT_CFG;
    const isReca = cfg.engine === "recavsr";
    const gpu = st.gpu || { name: "检测显卡中…", used_gb: 0, total_gb: 0, pct: 0, cuda: false };
    const loaded = isReca ? !!st.reca_loaded : !!st.relay_loaded;

    if (live.dot) live.dot.className = `bzuv-dot ${loaded ? "warm" : ""}`;
    if (live.statusText) live.statusText.textContent = loaded ? "已热驻显存" : "热态待命";

    const gpuSummary = gpu.total_gb > 0
        ? `${gpu.name.replace("NVIDIA GeForce ", "")} · ${gpu.used_gb}/${gpu.total_gb} GB`
        : gpu.name;
    if (live.gpuBadge) {
        live.gpuBadge.textContent = gpuSummary;
        live.gpuBadge.title = gpuSummary;
    }
    if (live.vramVal) {
        live.vramVal.textContent = gpu.total_gb > 0 ? `${gpu.pct}%` : "未知";
    }
    if (live.vramBars) {
        const filled = gpu.total_gb > 0 ? Math.max(1, Math.min(10, Math.round(gpu.pct / 10))) : 0;
        const cls = gpu.pct >= 80 ? "o" : "p";
        const segs = live.vramBars.children;
        for (let i = 0; i < segs.length; i++) {
            segs[i].className = i < filled ? `bzuv-seg ${cls}` : "bzuv-seg";
        }
    }
}

async function fetchStatus(node, liveOnly = false) {
    if (!node || node._bzUvFetching) return;
    node._bzUvFetching = true;
    try {
        const resp = await api.fetchApi("/banzhang/ultravsr/status", { cache: "no-store" });
        if (!resp.ok) return;
        const data = await resp.json();
        if (data?.ok) {
            node._bzUvStatus = data;
            if (liveOnly && node._bzUvLive) {
                updateLiveStatusDom(node);
                return;
            }
            // 若当前权重为空，自动选中第一个可用权重并同步
            const cfg = node._bzUvCfg;
            if (!cfg.relay_weight && data.relay_weights?.length) {
                cfg.relay_weight = data.relay_weights[0].id;
            }
            if (!cfg.reca_weight && data.reca_weights?.length) {
                cfg.reca_weight = data.reca_weights[0].id;
            }
            syncCfg(node);
            renderPanel(node);
        }
    } catch { /* ignore */ } finally {
        node._bzUvFetching = false;
    }
}

// ── 面板渲染（方案 A 单栏胶囊流） ────────────────────────────────────────
function renderPanel(node) {
    const root = node._bzUvInner || node._bzUvRoot;
    if (!root) return;
    const cfg = node._bzUvCfg || DEFAULT_CFG;
    const st = node._bzUvStatus || {};
    const gpu = st.gpu || { name: "检测显卡中…", used_gb: 0, total_gb: 0, pct: 0, cuda: false };
    const isReca = cfg.engine === "recavsr";

    root.innerHTML = "";
    const isDark = node.properties?.[PROP_THEME_KEY] === "dark";
    root.dataset.theme = isDark ? "dark" : "light";

    // 1. 顶栏（品牌 + 状态丸 + 白瓷/暗室一键切换）
    const top = document.createElement("div");
    top.className = "bzuv-top";
    const loaded = isReca ? st.reca_loaded : st.relay_loaded;
    top.innerHTML = `
        <div class="bzuv-brand">
            <div class="bzuv-icon">⚡</div>
            <div>
                <div class="bzuv-title">终极流式超分工作台</div>
                <div class="bzuv-sub">RELAYVSR × RECAVSR UNIFIED</div>
            </div>
        </div>
        <div class="bzuv-top-r">
            <div class="bzuv-pill-status">
                <span class="bzuv-dot ${loaded ? "warm" : ""}"></span>
                <span>${loaded ? "已热驻显存" : "热态待命"}</span>
            </div>
        </div>
    `;
    const themeBtn = document.createElement("button");
    themeBtn.type = "button";
    themeBtn.className = "bzuv-theme-btn";
    themeBtn.textContent = isDark ? "☀ 白瓷" : "☾ 暗室";
    themeBtn.title = "一键切换柔光白瓷 / 星夜暗室外观（随工作流自动保存）";
    themeBtn.setAttribute("aria-pressed", String(isDark));
    themeBtn.onclick = (e) => {
        e.stopPropagation();
        if (!node.properties) node.properties = {};
        const next = node.properties[PROP_THEME_KEY] === "dark" ? "light" : "dark";
        node.properties[PROP_THEME_KEY] = next;
        root.dataset.theme = next;
        themeBtn.textContent = next === "dark" ? "☀ 白瓷" : "☾ 暗室";
        themeBtn.setAttribute("aria-pressed", String(next === "dark"));
        node.setDirtyCanvas?.(true, true);
    };
    top.querySelector(".bzuv-top-r")?.appendChild(themeBtn);
    root.appendChild(top);
    const liveRefs = {
        dot: top.querySelector(".bzuv-dot"),
        statusText: top.querySelector(".bzuv-pill-status span:last-child"),
        gpuBadge: null,
        vramBars: null,
        vramVal: null,
    };
    node._bzUvLive = liveRefs;

    // 2. 核心引擎与新手场景预设卡
    const coreCard = document.createElement("div");
    coreCard.className = "bzuv-card";

    const cHead = document.createElement("div");
    cHead.className = "bzuv-card-head";
    cHead.innerHTML = `
        <span class="bzuv-card-title">超分引擎与场景预设</span>
        <span class="bzuv-lime">${isReca ? "Wan2.2 单步 · FlashDecoder" : "新手推荐 · 硬切防鬼影"}</span>
    `;
    coreCard.appendChild(cHead);

    // 引擎双切胶囊
    const engSw = document.createElement("div");
    engSw.className = "bzuv-eng-sw";
    const mkEngBtn = (id, title, sub) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "bzuv-eng-btn" + (cfg.engine === id ? " active" : "");
        b.innerHTML = `<b>${title}</b><span>${sub}</span>`;
        b.onclick = (e) => {
            e.stopPropagation();
            if (cfg.engine === id) return;
            cfg.engine = id;
            cfg.scale = id === "recavsr" ? 4 : 2;
            applyPreset(cfg, cfg.preset === "custom" ? "balanced" : cfg.preset, st);
            syncCfg(node);
            renderPanel(node);
            applyNodeSize(node);
        };
        return b;
    };
    engSw.append(
        mkEngBtn("relayvsr", "RelayVSR 接力引擎", "视频+单图 · 2×/4× · 无鬼影"),
        mkEngBtn("recavsr", "ReCaVSR 单步扩散", "Wan2.2 4×重构 · 极速解码"),
    );
    coreCard.appendChild(engSw);

    // 一键场景预设
    const pLabel = document.createElement("span");
    pLabel.className = "bzuv-label";
    pLabel.textContent = "一键场景预设（自动匹配分块与精度）";
    coreCard.appendChild(pLabel);

    const pGrid = document.createElement("div");
    pGrid.className = "bzuv-presets";
    const presetDefs = isReca
        ? [
            { id: "vram8g", name: "8G 省显存", sub: "INT8 · 3×3 分块 · 纯 GPU" },
            { id: "balanced", name: "均衡推荐", sub: "自动空间分块 · 小波校色" },
            { id: "ultra4k", name: "4K 极清", sub: "4× 自动分块 · AdaIN" },
        ]
        : [
            { id: "vram8g", name: "8G 省显存", sub: "3×3 分块 · int8 加速" },
            { id: "balanced", name: "均衡推荐", sub: "2×2 分块 · bf16 原质" },
            { id: "ultra4k", name: "4K 极清", sub: "4× 原版 · 无损精度" },
        ];
    presetDefs.forEach((pd) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "bzuv-preset" + (cfg.preset === pd.id ? " active" : "");
        btn.innerHTML = `<b>${pd.name}</b><span>${pd.sub}</span>`;
        btn.onclick = (e) => {
            e.stopPropagation();
            applyPreset(cfg, pd.id, st);
            syncCfg(node);
            renderPanel(node);
        };
        pGrid.appendChild(btn);
    });
    coreCard.appendChild(pGrid);

    // 放大倍率 + 内置权重包
    const coreRow = document.createElement("div");
    coreRow.className = "bzuv-core-row";

    const scaleBox = document.createElement("div");
    scaleBox.innerHTML = `<span class="bzuv-label">放大倍率</span>`;
    const scaleSeg = document.createElement("div");
    scaleSeg.className = "bzuv-scale-seg";
    const scales = isReca ? [1.5, 2, 4] : [2, 4];
    scales.forEach((sc) => {
        const sb = document.createElement("button");
        sb.type = "button";
        sb.className = "bzuv-scale-btn" + (Number(cfg.scale) === sc ? " active" : "");
        sb.textContent = sc + "×";
        sb.onclick = (e) => {
            e.stopPropagation();
            cfg.scale = sc;
            cfg.preset = "custom";
            syncCfg(node);
            renderPanel(node);
        };
        scaleSeg.appendChild(sb);
    });
    scaleBox.appendChild(scaleSeg);

    const wBox = document.createElement("div");
    wBox.innerHTML = `<span class="bzuv-label">内置权重包（免连加载器）</span>`;
    const wSel = document.createElement("select");
    wSel.className = "bzuv-select";
    const wList = isReca ? (st.reca_weights || []) : (st.relay_weights || []);
    const curW = isReca ? cfg.reca_weight : cfg.relay_weight;
    if (!wList.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = isReca ? "未发现 models/recavsr 权重" : "未发现 models/relayvsr 权重";
        wSel.appendChild(opt);
    } else {
        wList.forEach((it) => {
            const opt = document.createElement("option");
            opt.value = it.id;
            opt.textContent = it.label || it.id;
            if (it.id === curW) opt.selected = true;
            wSel.appendChild(opt);
        });
    }
    wSel.onchange = () => {
        if (isReca) cfg.reca_weight = wSel.value;
        else cfg.relay_weight = wSel.value;
        cfg.preset = "custom";
        syncCfg(node);
        renderPanel(node);
    };
    wBox.appendChild(wSel);

    coreRow.append(scaleBox, wBox);
    coreCard.appendChild(coreRow);

    // ReCaVSR 选择 Wan VAE 解码且专业参数折叠时，在核心卡直接提供手动 VAE 选择器（展开态在专业区显示，避免重复）
    if (isReca && cfg.reca_decoder === "vae" && !cfg.adv_open) {
        const vaeWrap = document.createElement("div");
        vaeWrap.style.marginTop = "8px";
        const vLb = document.createElement("span");
        vLb.className = "bzuv-label";
        vLb.textContent = "内置 Wan VAE（models/vae，手动选择，免接端口）";
        const vSel = document.createElement("select");
        vSel.className = "bzuv-select";
        const vList = st.vae_list || [];
        const optEmpty = document.createElement("option");
        optEmpty.value = "";
        optEmpty.textContent = vList.length ? "— 请手动选择 Wan VAE —" : "未发现 models/vae 文件";
        vSel.appendChild(optEmpty);
        vList.forEach((it) => {
            const o = document.createElement("option");
            o.value = it.id;
            o.textContent = it.label || it.id;
            if (it.id === cfg.reca_vae) o.selected = true;
            vSel.appendChild(o);
        });
        vSel.onchange = () => {
            cfg.reca_vae = vSel.value;
            cfg.preset = "custom";
            syncCfg(node);
            renderPanel(node);
        };
        vaeWrap.append(vLb, vSel);
        coreCard.appendChild(vaeWrap);
    }

    root.appendChild(coreCard);

    // 3. 设备与显存护航（真实 GPU 信息 + 10 格分段 LED 条）
    const hwCard = document.createElement("div");
    hwCard.className = "bzuv-card";
    const hwHead = document.createElement("div");
    hwHead.className = "bzuv-card-head";
    const gpuSummary = gpu.total_gb > 0
        ? `${gpu.name.replace("NVIDIA GeForce ", "")} · ${gpu.used_gb}/${gpu.total_gb} GB`
        : gpu.name;
    hwHead.innerHTML = `
        <span class="bzuv-card-title">设备与显存护航</span>
        <span class="bzuv-soft" title="${gpuSummary}">${gpuSummary}</span>
    `;
    liveRefs.gpuBadge = hwHead.querySelector(".bzuv-soft");
    hwCard.appendChild(hwHead);

    const leds = document.createElement("div");
    leds.className = "bzuv-leds";

    const addLed = (k, filled, cls, valText) => {
        const r = document.createElement("div");
        r.className = "bzuv-led-row";
        const lk = document.createElement("span");
        lk.className = "bzuv-led-k";
        lk.textContent = k;
        const bars = makeLedBars(filled, cls);
        const lv = document.createElement("span");
        lv.className = "bzuv-led-v";
        lv.textContent = valText;
        r.append(lk, bars, lv);
        leds.appendChild(r);
        return { bars, lv };
    };

    const vramSegs = gpu.total_gb > 0 ? Math.max(1, Math.round(gpu.pct / 10)) : 0;
    const vramRow = addLed("当前显存", vramSegs, gpu.pct >= 80 ? "o" : "p", gpu.total_gb > 0 ? `${gpu.pct}%` : "未知");
    liveRefs.vramBars = vramRow.bars;
    liveRefs.vramVal = vramRow.lv;

    if (isReca) {
        addLed("加速内核", cfg.reca_kernels === "fast" ? 9 : 6, "b", cfg.reca_kernels === "fast" ? "Triton" : "精准模式");
        const tileTag = (cfg.reca_tile || "自动").split("（")[0];
        addLed("防爆护航", 10, "g", cfg.reca_kv_offload ? "KV卸载开" : `分块:${tileTag}`);
    } else {
        addLed("加速内核", cfg.relay_accel ? 9 : 5, "b", cfg.relay_accel ? "INT8+KV8" : "原版SDPA");
        addLed("防爆护航", 10, "g", "硬切+流式");
    }
    hwCard.appendChild(leds);
    root.appendChild(hwCard);

    // 4. 深炭黑可折叠「展开专业参数」抽屉按钮
    const advBtn = document.createElement("button");
    advBtn.type = "button";
    advBtn.className = "bzuv-adv-btn";
    const sharpPct = Math.round(Number(cfg.reca_sharpness ?? 0.8) * 100);
    const advSummary = isReca
        ? `${(cfg.reca_tile || "自动").split("（")[0]}分块 · 锐度${sharpPct}% · ${cfg.encoder.toUpperCase()}`
        : `${cfg.relay_chunk}帧 · ${cfg.relay_tile.split("（")[0]} · ${cfg.encoder.toUpperCase()}`;
    advBtn.innerHTML = `
        <span class="bzuv-adv-l"><span>✦</span><span>${cfg.adv_open ? "收起专业参数" : "展开专业参数（分块 / 编码 / 色彩 / 卸载）"}</span></span>
        <span class="bzuv-adv-r">${advSummary} ${cfg.adv_open ? "▴" : "▾"}</span>
    `;
    advBtn.onclick = (e) => {
        e.stopPropagation();
        cfg.adv_open = !cfg.adv_open;
        syncCfg(node);
        renderPanel(node);
        measureAndResize(node);
        requestAnimationFrame(() => measureAndResize(node));
    };
    root.appendChild(advBtn);

    // 5. 展开后的专业参数区（按引擎动态只显示有效项）
    if (cfg.adv_open) {
        const adv = document.createElement("div");
        adv.className = "bzuv-adv-panel";

        const mkSelectField = (label, options, value, onChange) => {
            const box = document.createElement("div");
            const lb = document.createElement("span");
            lb.className = "bzuv-label";
            lb.textContent = label;
            const sel = document.createElement("select");
            sel.className = "bzuv-select";
            options.forEach(([v, txt]) => {
                const o = document.createElement("option");
                o.value = v;
                o.textContent = txt;
                if (String(v) === String(value)) o.selected = true;
                sel.appendChild(o);
            });
            sel.onchange = () => {
                onChange(sel.value);
                cfg.preset = "custom";
                syncCfg(node);
                renderPanel(node);
            };
            box.append(lb, sel);
            return box;
        };

        const mkNumField = (label, value, min, max, step, onChange) => {
            const box = document.createElement("div");
            const lb = document.createElement("span");
            lb.className = "bzuv-label";
            lb.textContent = label;
            const inp = document.createElement("input");
            inp.className = "bzuv-input";
            inp.type = "number";
            inp.min = String(min);
            inp.max = String(max);
            inp.step = String(step);
            inp.value = String(value);
            inp.onchange = () => {
                const n = Number(inp.value);
                if (Number.isFinite(n)) {
                    onChange(Math.max(min, Math.min(max, n)));
                    cfg.preset = "custom";
                    syncCfg(node);
                }
            };
            box.append(lb, inp);
            return box;
        };

        const mkToggle = (label, checked, onChange) => {
            const lb = document.createElement("label");
            lb.className = "bzuv-chk";
            const sp = document.createElement("span");
            sp.textContent = label;
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.checked = !!checked;
            cb.onchange = () => {
                onChange(cb.checked);
                cfg.preset = "custom";
                syncCfg(node);
                renderPanel(node);
            };
            lb.append(sp, cb);
            return lb;
        };

        if (!isReca) {
            const g1 = document.createElement("div");
            g1.className = "bzuv-grid2";
            g1.append(
                mkSelectField("空间分块（降显存）", RELAY_TILES.map((t) => [t, t]), cfg.relay_tile, (v) => { cfg.relay_tile = v; }),
                mkNumField("时间块帧数 (2~64)", cfg.relay_chunk, 2, 64, 1, (v) => { cfg.relay_chunk = Math.round(v); }),
            );
            const g2 = document.createElement("div");
            g2.className = "bzuv-grid2";
            g2.append(
                mkSelectField("计算精度", [["bf16（推荐）", "bf16（30/40/50系）"], ["fp16", "fp16（20系及老卡）"]], cfg.relay_precision, (v) => { cfg.relay_precision = v; }),
                mkToggle("INT8 注意力 + KV8 加速", cfg.relay_accel, (v) => { cfg.relay_accel = v; }),
            );
            const g3 = document.createElement("div");
            g3.className = "bzuv-grid2";
            g3.append(
                mkSelectField("视频编码器", [["h264", "H.264（通用）"], ["h265", "H.265（省体积）"], ["av1", "AV1（极小）"]], cfg.encoder, (v) => { cfg.encoder = v; }),
                mkNumField("图像序列帧率 (fps)", cfg.fps, 1, 240, 0.5, (v) => { cfg.fps = v; }),
            );
            adv.append(g1, g2, g3);
        } else {
            const g0 = document.createElement("div");
            g0.className = "bzuv-grid2";
            g0.append(
                mkSelectField("空间分块（纯 GPU 防爆）", RECA_TILES, cfg.reca_tile || "自动", (v) => { cfg.reca_tile = v; }),
                mkSelectField("解码器模式", [["flashdecoder", "FlashDecoder（极速免VAE）"], ["vae", "Wan VAE（精细，内置选择）"]], cfg.reca_decoder, (v) => { cfg.reca_decoder = v; }),
            );
            const g1 = document.createElement("div");
            g1.className = "bzuv-grid2";
            const sharpVal = String(Number(cfg.reca_sharpness ?? 0.8));
            g1.append(
                mkSelectField("防偏色校正", [["wavelet", "小波校正（推荐）"], ["adain", "AdaIN 色彩对齐"], ["none", "关闭"]], cfg.reca_color_fix, (v) => { cfg.reca_color_fix = v; }),
                mkSelectField("细节锐度（去过锐黑边）", RECA_SHARPNESS, sharpVal, (v) => { cfg.reca_sharpness = Number(v); }),
            );
            const vList = st.vae_list || [];
            const vaeOpts = [["", vList.length ? "— 请手动选择 Wan VAE —" : "未发现 models/vae 文件"]];
            vList.forEach((it) => vaeOpts.push([it.id, it.label || it.id]));
            const gVae = document.createElement("div");
            gVae.style.marginBottom = "8px";
            gVae.appendChild(
                mkSelectField(
                    cfg.reca_decoder === "vae" ? "内置 Wan VAE（当前生效）" : "内置 Wan VAE（切到 Wan VAE 模式时生效）",
                    vaeOpts,
                    cfg.reca_vae || "",
                    (v) => {
                        cfg.reca_vae = v;
                        if (v) cfg.reca_decoder = "vae";
                    },
                ),
            );
            const g2 = document.createElement("div");
            g2.className = "bzuv-grid2";
            g2.append(
                mkSelectField("注意力内核", [["fast", "Triton Fast（推荐）"], ["exact", "Exact 原版逐位"]], cfg.reca_kernels, (v) => { cfg.reca_kernels = v; }),
                mkSelectField("视频编码器", [["auto", "Auto（NVENC 优先）"], ["h264", "H.264（CPU 通用）"], ["h264_nvenc", "H.264 NVENC"], ["hevc_nvenc", "HEVC NVENC"]], cfg.encoder, (v) => { cfg.encoder = v; }),
            );
            const g3 = document.createElement("div");
            g3.className = "bzuv-grid2";
            g3.append(
                mkNumField("图像序列帧率 (fps)", cfg.fps, 1, 240, 0.5, (v) => { cfg.fps = v; }),
                mkNumField("随机种子", cfg.reca_seed, 0, 99999999, 1, (v) => { cfg.reca_seed = Math.round(v); }),
            );
            const g4 = document.createElement("div");
            g4.style.marginBottom = "2px";
            g4.appendChild(
                mkToggle("允许 CPU KV 卸载（极卡·仅应急）", cfg.reca_kv_offload, (v) => { cfg.reca_kv_offload = v; }),
            );
            adv.append(g0, g1, gVae, g2, g3, g4);
        }
        root.appendChild(adv);
    }

    // 6. 底部状态条 + 一键释放显存
    const foot = document.createElement("div");
    foot.className = "bzuv-footer";
    const footL = document.createElement("div");
    footL.className = "bzuv-foot-l";
    const hintMsg = isReca
        ? "接视频直出 MP4 保音轨 · 接图像自动输出"
        : "接视频流式直出 · 接图像自动零拷贝帧流";
    footL.innerHTML = `<span class="bzuv-tag-ok">READY</span><span class="bzuv-foot-msg" title="${hintMsg}">${hintMsg}</span>`;

    const unloadBtn = document.createElement("button");
    unloadBtn.type = "button";
    unloadBtn.className = "bzuv-unload";
    unloadBtn.textContent = "释放显存";
    unloadBtn.title = "立即卸载 RelayVSR / ReCaVSR 缓存并回收显存";
    unloadBtn.onclick = async (e) => {
        e.stopPropagation();
        unloadBtn.textContent = "释放中…";
        try {
            const resp = await api.fetchApi("/banzhang/ultravsr/unload", { method: "POST" });
            if (resp.ok) {
                const data = await resp.json();
                if (data?.ok) node._bzUvStatus = data;
            }
        } catch { /* ignore */ }
        renderPanel(node);
    };
    foot.append(footL, unloadBtn);
    root.appendChild(foot);
    requestAnimationFrame(() => measureAndResize(node));
}

function setupPanel(node) {
    if (node._bzUvDom || typeof node.addDOMWidget !== "function") return;
    hideConfigWidget(node);
    if (!node.properties) node.properties = {};
    node._bzUvCfg = parseCfg(node.properties?.[PROP_CFG_KEY] ?? node.widgets?.find((w) => w.name === "超分配置")?.value);
    node._bzUvStatus = node._bzUvStatus || null;
    node._bzUvHeight = calcPanelHeight(node._bzUvCfg);

    const root = document.createElement("div");
    root.className = "bzuv-root";
    const inner = document.createElement("div");
    inner.className = "bzuv-inner";
    root.appendChild(inner);
    // 阻断交互冒泡，防止误拖画布或触发 ComfyUI 快捷键
    ["mousedown", "pointerdown", "keydown", "wheel"].forEach((ev) => {
        root.addEventListener(ev, (e) => e.stopPropagation());
    });

    node._bzUvRoot = root;
    node._bzUvInner = inner;
    const dom = node.addDOMWidget("ultravsr_panel", "ultravsr_panel", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => node._bzUvHeight,
        getMaxHeight: () => node._bzUvHeight,
        getHeight: () => node._bzUvHeight,
    });
    dom.computeSize = () => [node.size?.[0] || DEFAULT_WIDTH, node._bzUvHeight];
    dom.computeLayoutSize = () => ({
        minHeight: node._bzUvHeight,
        maxHeight: node._bzUvHeight,
        minWidth: MIN_WIDTH,
    });
    node._bzUvDom = dom;

    if (!Number.isFinite(Number(node.properties[PROP_W_KEY]))) {
        node.properties[PROP_W_KEY] = Math.max(DEFAULT_WIDTH, Math.round(node.size?.[0] || 0));
    }

    // 监听不定高内容层 .bzuv-inner，避免外层容器被 VueNodes 锁死高度时不触发 ResizeObserver
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => {
        if (!node._bzUvInner || node.flags?.collapsed) return;
        const measured = Math.ceil(Math.max(node._bzUvInner.offsetHeight || 0, node._bzUvInner.scrollHeight || 0));
        const nextH = measured > 100 ? measured + 6 : 0;
        if (nextH > 0 && Math.abs(nextH - node._bzUvHeight) > 1) {
            node._bzUvHeight = nextH;
            if (app.canvas?.resizing_node === node) node.setDirtyCanvas?.(true, true);
            else applyNodeSize(node);
        }
    }) : null;
    if (ro) ro.observe(inner);

    // 尺寸真值守卫（AGENTS.md 铁律：防止 Alt 复制或 Vue 默认布局压窄节点）
    const prevResize = node.onResize;
    node.onResize = function (size) {
        prevResize?.call(this, size);
        if (this._bzUvFixing) return;
        const userDragging = app.canvas?.resizing_node === this;
        if (userDragging) {
            const w = Math.max(MIN_WIDTH, Math.round(size[0]));
            if (!this.properties) this.properties = {};
            this.properties[PROP_W_KEY] = w;
            if (size[0] < MIN_WIDTH) size[0] = MIN_WIDTH;
            return;
        }
        const targetW = wantWidth(this);
        if (Math.abs(size[0] - targetW) > 1) {
            applyNodeSize(this);
            return;
        }
        const csH = this.computeSize ? this.computeSize()[1] : (this._bzUvHeight + 72);
        if (Math.abs(size[1] - csH) > 2) size[1] = csH;
    };

    const prevConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        prevConfigure?.call(this, info);
        hideConfigWidget(this);
        const raw = info?.properties?.[PROP_CFG_KEY]
            ?? info?.widgets_values_named?.["超分配置"]
            ?? this.widgets?.find((w) => w.name === "超分配置")?.value;
        this._bzUvCfg = parseCfg(raw);
        if (info?.properties?.[PROP_W_KEY]) {
            if (!this.properties) this.properties = {};
            this.properties[PROP_W_KEY] = Math.max(MIN_WIDTH, Number(info.properties[PROP_W_KEY]) || DEFAULT_WIDTH);
        }
        if (info?.properties?.[PROP_THEME_KEY]) {
            if (!this.properties) this.properties = {};
            this.properties[PROP_THEME_KEY] = info.properties[PROP_THEME_KEY] === "dark" ? "dark" : "light";
        }
        if (this._bzUvRoot) {
            renderPanel(this);
            applyNodeSize(this);
        }
        syncCfg(this);
    };

    // 实时显存/热驻状态轮询（每 2 秒局部刷新 DOM，不重绘整面板、不抢焦点；后台页签/折叠态自动暂停）
    const pollLive = () => {
        if (document.hidden || node.flags?.collapsed || !node._bzUvRoot?.isConnected) return;
        fetchStatus(node, true);
    };
    const pollTimer = setInterval(pollLive, 2000);
    const onVisChange = () => {
        if (!document.hidden) pollLive();
    };
    document.addEventListener("visibilitychange", onVisChange);
    const onExecEvent = () => pollLive();
    const execEvents = ["execution_start", "executed", "execution_interrupted", "execution_error"];
    execEvents.forEach((ev) => api.addEventListener?.(ev, onExecEvent));

    const prevRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        clearInterval(pollTimer);
        document.removeEventListener("visibilitychange", onVisChange);
        execEvents.forEach((ev) => api.removeEventListener?.(ev, onExecEvent));
        ro?.disconnect();
        prevRemoved?.apply(this, args);
    };

    renderPanel(node);
    syncCfg(node);
    applyNodeSize(node);
    fetchStatus(node);
}

app.registerExtension({
    name: "banzhang.ultravsr.unified",
    nodeCreated(node) {
        if (node.comfyClass === "BanZhangUltraVSR") setupPanel(node);
    },
});
