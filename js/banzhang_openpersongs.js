import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ═══════════════════════════════════════════════════════════════════════
//  🧊 班长 3DGS 人像一键重建 · 单页极简 Bento 面板（白瓷 / 暗室双模）
//  严守 AGENTS.md 节点开发铁律：双通道高度声明、合法隐藏原生 widget、
//  properties 双写持久化、onResize 宽度真值守卫、端口中文钉名、资源全释放。
// ═══════════════════════════════════════════════════════════════════════

const DEFAULT_WIDTH = 700;
const MIN_WIDTH = 620;
const PROP_CFG_KEY = "banzhang_openpersongs_cfg";
const PROP_W_KEY = "banzhang_openpersongs_w";
const PROP_THEME_KEY = "banzhang_openpersongs_theme";
const PROP_PID_KEY = "banzhang_openpersongs_pid";

const DEFAULT_CFG = {
    quality: "hd",
    framing: "auto",
    refine_detail: true,
    clean_floaters: true,
    point_count: 0,
    splat_scale: 1.0,
    bg_threshold: 0.95,
    arc_degrees: 360.0,
    fov_deg: 42.0,
    project_name: "",
    force_retrain: false,
    adv_open: false,
};

const QUALITY_OPTS = [
    ["fast", "快速预览", "约20秒"],
    ["hd", "高清推荐", "均衡细腻"],
    ["ultra", "极致细节", "发丝质感"],
];

const FRAMING_OPTS = [
    ["auto", "自动识别"],
    ["full_body", "全身"],
    ["half_body", "半身"],
    ["head", "头像"],
];

const STEPS_LABEL = ["1.解析素材", "2.构建骨架", "3.3DGS重建", "4.打包网页"];

const PORT_LABELS = {
    portrait_image: "人像照片",
    turnaround_video: "转体视频 (可选)",
};

// ── 隔离样式注入（.bzop- 前缀，绝不污染宿主） ────────────────────────────
(function injectCss() {
    const ID = "banzhang-openpersongs-css";
    if (document.getElementById(ID)) return;
    const s = document.createElement("style");
    s.id = ID;
    s.textContent = `
.bzop-root{
    width:100%;box-sizing:border-box;background:transparent;
    font-family:"Microsoft YaHei UI","PingFang SC","Segoe UI",system-ui,sans-serif;
    font-size:12px;line-height:1.35;user-select:none;
}
.bzop-root *{box-sizing:border-box;}
.bzop-inner{
    width:100%;color-scheme:light;
    --op-bg:#EEF1FA; --op-card:#FFFFFF; --op-soft:#F4F6FC; --op-stage:#E7ECF7;
    --op-ink:#121622; --op-ink2:#525866; --op-sub:#7A8194;
    --op-line:rgba(15,23,42,0.08); --op-line-card:rgba(15,23,42,0.06);
    --op-accent:#5555EE; --op-accent-soft:rgba(85,85,238,0.10); --op-accent-line:rgba(85,85,238,0.28);
    --op-lime:#A7EB34; --op-lime-ink:#1E2E05;
    --op-cta:#121622; --op-cta-h:#21283D;
    --op-shadow:0 4px 16px rgba(15,23,42,0.04);
    background:var(--op-bg);color:var(--op-ink);
    border-radius:16px;padding:12px;border:1px solid var(--op-line);
}
.bzop-inner[data-theme="dark"]{
    color-scheme:dark;
    --op-bg:#141720; --op-card:#1E222F; --op-soft:#252A3A; --op-stage:#11141C;
    --op-ink:#F2F4F8; --op-ink2:#A8B0C2; --op-sub:#7F889C;
    --op-line:rgba(255,255,255,0.10); --op-line-card:rgba(255,255,255,0.08);
    --op-accent:#6D6FF6; --op-accent-soft:rgba(109,111,246,0.18); --op-accent-line:rgba(109,111,246,0.42);
    --op-lime:#A7EB34; --op-lime-ink:#142202;
    --op-cta:#5555EE; --op-cta-h:#6969F5;
    --op-shadow:0 4px 16px rgba(0,0,0,0.32);
}
.bzop-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;}
.bzop-brand{display:flex;align-items:center;gap:9px;min-width:0;}
.bzop-logo{
    width:30px;height:30px;border-radius:10px;flex-shrink:0;
    background:linear-gradient(135deg,#5555EE 0%,#2E3192 100%);
    color:#fff;display:flex;align-items:center;justify-content:center;font-size:15px;
    box-shadow:0 3px 10px rgba(85,85,238,0.28);
}
.bzop-title{font-size:13.5px;font-weight:800;color:var(--op-ink);white-space:nowrap;}
.bzop-sub{font-size:10.5px;color:var(--op-sub);margin-top:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bzop-top-r{display:flex;align-items:center;gap:6px;flex-shrink:0;}
.bzop-pill{
    display:inline-flex;align-items:center;gap:5px;
    background:var(--op-card);border:1px solid var(--op-line);
    padding:4px 9px;border-radius:999px;font-size:10.5px;font-weight:700;color:var(--op-ink2);
}
.bzop-dot{width:7px;height:7px;border-radius:50%;background:var(--op-lime);box-shadow:0 0 0 2px rgba(167,235,52,0.25);}
.bzop-theme-btn{
    border:1px solid var(--op-line);background:var(--op-card);color:var(--op-ink2);
    border-radius:999px;padding:4px 9px;font-size:10.5px;font-weight:700;cursor:pointer;
}
.bzop-theme-btn:hover{border-color:var(--op-accent-line);color:var(--op-accent);}

.bzop-main{display:grid;grid-template-columns:1.12fr 1fr;gap:10px;align-items:stretch;}
.bzop-stage-card{
    position:relative;background:var(--op-stage);border:1px solid var(--op-line-card);
    border-radius:14px;overflow:hidden;min-height:320px;display:flex;flex-direction:column;
}
.bzop-canvas{width:100%;flex:1;min-height:320px;display:block;cursor:grab;}
.bzop-canvas:active{cursor:grabbing;}
.bzop-orig-img{
    position:absolute;inset:0;width:100%;height:100%;object-fit:contain;
    background:var(--op-stage);opacity:0;pointer-events:none;transition:opacity 0.14s ease;
}
.bzop-orig-img.show{opacity:1;}
.bzop-empty{
    position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;
    text-align:center;padding:18px;pointer-events:none;gap:8px;
}
.bzop-empty-ic{
    width:46px;height:46px;border-radius:14px;background:var(--op-card);
    border:1px solid var(--op-line);display:flex;align-items:center;justify-content:center;
    font-size:22px;box-shadow:var(--op-shadow);
}
.bzop-empty-t{font-size:12.5px;font-weight:800;color:var(--op-ink);}
.bzop-empty-s{font-size:11px;color:var(--op-sub);max-width:220px;line-height:1.45;}
.bzop-stage-top{
    position:absolute;top:8px;left:8px;right:8px;display:flex;justify-content:space-between;
    pointer-events:none;gap:6px;
}
.bzop-badge{
    background:rgba(255,255,255,0.88);color:#121622;border:1px solid rgba(15,23,42,0.08);
    border-radius:999px;padding:3px 8px;font-size:10px;font-weight:700;backdrop-filter:blur(8px);
}
.bzop-inner[data-theme="dark"] .bzop-badge{background:rgba(20,23,32,0.82);color:#F2F4F8;border-color:rgba(255,255,255,0.12);}
.bzop-stage-bar{
    position:absolute;bottom:8px;left:8px;right:8px;display:flex;justify-content:center;gap:5px;
    pointer-events:auto;
}
.bzop-mini-btn{
    border:1px solid rgba(15,23,42,0.08);background:rgba(255,255,255,0.90);color:#121622;
    border-radius:999px;padding:4px 9px;font-size:10.5px;font-weight:700;cursor:pointer;
    backdrop-filter:blur(8px);
}
.bzop-mini-btn:hover{background:#FFFFFF;color:#5555EE;}
.bzop-inner[data-theme="dark"] .bzop-mini-btn{background:rgba(26,30,42,0.88);color:#E5E7EB;border-color:rgba(255,255,255,0.14);}

.bzop-ctrl-col{display:flex;flex-direction:column;gap:8px;}
.bzop-card{
    background:var(--op-card);border:1px solid var(--op-line-card);
    border-radius:13px;padding:10px 11px;box-shadow:var(--op-shadow);
}
.bzop-label{
    font-size:11px;font-weight:800;color:var(--op-ink2);margin-bottom:7px;
    display:flex;align-items:center;justify-content:space-between;
}
.bzop-seg3{display:grid;grid-template-columns:repeat(3,1fr);gap:5px;}
.bzop-seg4{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;}
.bzop-opt{
    border:1px solid var(--op-line);background:var(--op-soft);color:var(--op-ink2);
    border-radius:10px;padding:6px 4px;text-align:center;cursor:pointer;transition:all 0.12s;
}
.bzop-opt:hover{border-color:var(--op-accent-line);}
.bzop-opt.act{
    background:var(--op-accent);color:#FFFFFF;border-color:var(--op-accent);
    box-shadow:0 3px 10px rgba(85,85,238,0.24);
}
.bzop-opt-t{font-size:11.5px;font-weight:800;display:block;}
.bzop-opt-s{font-size:9.5px;opacity:0.78;display:block;margin-top:1px;}

.bzop-tog-row{
    display:flex;align-items:center;justify-content:space-between;gap:8px;
    padding:6px 0;cursor:pointer;
}
.bzop-tog-row + .bzop-tog-row{border-top:1px solid var(--op-line-card);}
.bzop-tog-txt{font-size:11.5px;font-weight:700;color:var(--op-ink);}
.bzop-tog-sub{font-size:10px;color:var(--op-sub);margin-top:1px;}
.bzop-switch{
    width:34px;height:19px;border-radius:999px;background:var(--op-soft);
    border:1px solid var(--op-line);position:relative;flex-shrink:0;transition:all 0.15s;
}
.bzop-switch::after{
    content:"";position:absolute;top:2px;left:2px;width:13px;height:13px;border-radius:50%;
    background:#fff;box-shadow:0 1px 3px rgba(0,0,0,0.2);transition:transform 0.15s;
}
.bzop-switch.on{background:var(--op-accent);border-color:var(--op-accent);}
.bzop-switch.on::after{transform:translateX(15px);}

.bzop-foot{
    margin-top:10px;background:var(--op-card);border:1px solid var(--op-line-card);
    border-radius:13px;padding:10px 11px;box-shadow:var(--op-shadow);
}
.bzop-steps{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-bottom:7px;}
.bzop-step{
    background:var(--op-soft);border-radius:8px;padding:4px 6px;text-align:center;
    font-size:10px;font-weight:700;color:var(--op-sub);border:1px solid transparent;
}
.bzop-step.done{background:rgba(167,235,52,0.20);color:var(--op-ink);border-color:rgba(132,204,22,0.35);}
.bzop-step.run{background:var(--op-accent-soft);color:var(--op-accent);border-color:var(--op-accent-line);}
.bzop-bar-bg{height:5px;border-radius:999px;background:var(--op-soft);overflow:hidden;margin-bottom:8px;}
.bzop-bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,#5555EE,#84CC16);transition:width 0.25s ease;}
.bzop-status-line{
    font-size:11px;color:var(--op-ink2);margin-bottom:9px;
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.bzop-actions{display:flex;align-items:center;gap:7px;}
.bzop-btn-cta{
    flex:1.4;border:none;background:var(--op-cta);color:#fff;
    border-radius:11px;padding:9px 14px;font-size:12.5px;font-weight:800;cursor:pointer;
}
.bzop-btn-cta:hover{background:var(--op-cta-h);}
.bzop-btn-sec{
    flex:1;border:1px solid var(--op-accent-line);background:var(--op-accent-soft);color:var(--op-accent);
    border-radius:11px;padding:9px 10px;font-size:12px;font-weight:800;cursor:pointer;
}
.bzop-btn-sec:disabled{opacity:0.42;cursor:not-allowed;}
.bzop-btn-adv{
    border:1px solid var(--op-line);background:var(--op-soft);color:var(--op-ink2);
    border-radius:11px;padding:9px 10px;font-size:11.5px;font-weight:700;cursor:pointer;flex-shrink:0;
}
.bzop-adv{
    margin-top:9px;padding-top:9px;border-top:1px dashed var(--op-line);
    display:grid;grid-template-columns:repeat(2,1fr);gap:8px;
}
.bzop-field label{display:block;font-size:10.5px;font-weight:700;color:var(--op-sub);margin-bottom:3px;}
.bzop-input{
    width:100%;padding:5px 8px;border-radius:8px;border:1px solid var(--op-line);
    background:var(--op-soft);color:var(--op-ink);font-size:11.5px;outline:none;
}
.bzop-input:focus{border-color:var(--op-accent);}
.bzop-sl-row{display:flex;flex-direction:column;gap:4px;padding:4px 0;}
.bzop-sl-row + .bzop-sl-row{margin-top:4px;padding-top:6px;border-top:1px solid var(--op-line-card);}
.bzop-sl-head{display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:11px;font-weight:700;color:var(--op-ink);}
.bzop-sl-val{font-size:10.5px;font-weight:800;color:var(--op-accent);font-variant-numeric:tabular-nums;}
.bzop-sl-line{display:flex;align-items:center;gap:6px;}
.bzop-range{flex:1;height:4px;accent-color:var(--op-accent);cursor:pointer;margin:0;}
.bzop-sl-num{
    width:58px;padding:2px 5px;border-radius:6px;border:1px solid var(--op-line);
    background:var(--op-soft);color:var(--op-ink);font-size:10.5px;font-weight:700;
    text-align:center;outline:none;font-variant-numeric:tabular-nums;
}
.bzop-sl-num:focus{border-color:var(--op-accent);}
.bzop-sl-rst{
    border:1px solid var(--op-line);background:var(--op-soft);color:var(--op-ink2);
    border-radius:6px;padding:2px 6px;font-size:10px;font-weight:700;cursor:pointer;flex-shrink:0;
}
.bzop-sl-rst:hover{border-color:var(--op-accent-line);color:var(--op-accent);}
`;
    document.head.appendChild(s);
})();

// ── 配置读写与端口钉名 ──────────────────────────────────────────────────
function parseCfg(raw) {
    const out = { ...DEFAULT_CFG };
    if (typeof raw === "string" && raw.trim()) {
        try {
            const obj = JSON.parse(raw);
            if (obj && typeof obj === "object") Object.assign(out, obj);
        } catch { /* ignore */ }
    } else if (raw && typeof raw === "object") {
        Object.assign(out, raw);
    }
    return out;
}

function pinPortLabels(node) {
    if (!Array.isArray(node.inputs)) return;
    for (const slot of node.inputs) {
        if (slot && PORT_LABELS[slot.name]) {
            slot.label = PORT_LABELS[slot.name];
        }
    }
}

function hideConfigWidget(node) {
    const w = node.widgets?.find((x) => x.name === "config_json");
    if (!w || w._bzOpHidden) return;
    w._bzOpHidden = true;
    w.hidden = true;
    w.computeSize = () => [0, -4];
    w.draw = () => {};
    w.mouse = () => false;
}

function syncCfg(node) {
    if (!node._bzOpCfg) return;
    const jsonStr = JSON.stringify(node._bzOpCfg);
    if (!node.properties) node.properties = {};
    node.properties[PROP_CFG_KEY] = jsonStr;
    const w = node.widgets?.find((x) => x.name === "config_json");
    if (w) w.value = jsonStr;
}

function wantWidth(node) {
    const saved = Number(node.properties?.[PROP_W_KEY]);
    if (Number.isFinite(saved) && saved >= MIN_WIDTH) return Math.round(saved);
    return DEFAULT_WIDTH;
}

function applyNodeSize(node) {
    if (!node || node.flags?.collapsed) return;
    const w = wantWidth(node);
    const h = (node._bzOpHeight || 470) + 74;
    node._bzOpFixing = true;
    try {
        node.setSize?.([w, h]);
        node.setDirtyCanvas?.(true, true);
    } finally {
        node._bzOpFixing = false;
    }
}

function measureAndResize(node) {
    if (!node._bzOpInner || node.flags?.collapsed) return;
    const measured = Math.ceil(Math.max(node._bzOpInner.offsetHeight || 0, node._bzOpInner.scrollHeight || 0));
    const nextH = measured > 120 ? measured + 6 : 0;
    if (nextH > 0 && Math.abs(nextH - (node._bzOpHeight || 0)) > 1) {
        node._bzOpHeight = nextH;
        if (app.canvas?.resizing_node === node) node.setDirtyCanvas?.(true, true);
        else applyNodeSize(node);
    }
}

// ── 内嵌轻量 3DGS 预览渲染器（WebGL2 优先，自动降级 Canvas2D） ────────────
function f16ToF32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7C00) >> 10;
    const f = h & 0x03FF;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

class MiniSplatViewer {
    constructor(canvas, getDark) {
        this.canvas = canvas;
        this.getDark = getDark;
        this.gl = canvas.getContext("webgl2", { antialias: true }) || canvas.getContext("webgl", { antialias: true });
        this.ctx2d = this.gl ? null : canvas.getContext("2d");
        this.N = 0;
        this.extent = 1.0;
        this.sizeMult = 1.0;
        this.yaw = 0;
        this.pitch = 0.08;
        this.dist = 2.6;
        this.autoSpin = true;
        this.dragging = false;
        this.lx = 0;
        this.ly = 0;
        this.raf = 0;
        this.disposed = false;
        this.lastSortYaw = -99;
        this.lastSortPitch = -99;

        if (this.gl) this._initGL();
        this._bindEvents();
        this._loop();
    }

    _initGL() {
        const gl = this.gl;
        const vs = `attribute vec3 aPos; attribute float aSz; attribute vec4 aCol;
        uniform mat4 uMVP; uniform float uScale; varying vec4 vCol;
        void main(){
            vec4 p = uMVP * vec4(aPos, 1.0);
            gl_Position = p;
            gl_PointSize = clamp((aSz * uScale) / max(0.25, p.w), 2.5, 48.0);
            vCol = aCol;
        }`;
        const fs = `precision mediump float; varying vec4 vCol;
        void main(){
            vec2 d = gl_PointCoord - vec2(0.5);
            float r2 = dot(d, d) * 4.0;
            if(r2 > 1.0) discard;
            float a = exp(-r2 * 1.45) * vCol.a;
            if(a < 0.02) discard;
            gl_FragColor = vec4(vCol.rgb, a);
        }`;
        const mk = (t, src) => { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); return s; };
        this.prog = gl.createProgram();
        gl.attachShader(this.prog, mk(gl.VERTEX_SHADER, vs));
        gl.attachShader(this.prog, mk(gl.FRAGMENT_SHADER, fs));
        gl.linkProgram(this.prog);
        gl.useProgram(this.prog);
        this.bPos = gl.createBuffer();
        this.bSz = gl.createBuffer();
        this.bCol = gl.createBuffer();
        this.lPos = gl.getAttribLocation(this.prog, "aPos");
        this.lSz = gl.getAttribLocation(this.prog, "aSz");
        this.lCol = gl.getAttribLocation(this.prog, "aCol");
        this.uMVP = gl.getUniformLocation(this.prog, "uMVP");
        this.uScale = gl.getUniformLocation(this.prog, "uScale");
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }

    _bindEvents() {
        const cv = this.canvas;
        this._onDown = (e) => {
            e.stopPropagation();
            this.dragging = true;
            this.lx = e.clientX;
            this.ly = e.clientY;
            this.autoSpin = false;
            cv.setPointerCapture?.(e.pointerId);
        };
        this._onMove = (e) => {
            if (!this.dragging) return;
            e.stopPropagation();
            const dx = e.clientX - this.lx;
            const dy = e.clientY - this.ly;
            this.lx = e.clientX;
            this.ly = e.clientY;
            this.yaw -= dx * 0.011;
            this.pitch = Math.max(-1.15, Math.min(1.15, this.pitch + dy * 0.009));
        };
        this._onUp = () => { this.dragging = false; };
        this._onWheel = (e) => {
            e.preventDefault();
            e.stopPropagation();
            this.dist = Math.max(0.8, Math.min(6.5, this.dist * (1 + e.deltaY * 0.001)));
        };
        cv.addEventListener("pointerdown", this._onDown);
        cv.addEventListener("pointermove", this._onMove);
        cv.addEventListener("pointerup", this._onUp);
        cv.addEventListener("wheel", this._onWheel, { passive: false });
    }

    loadPack(pack) {
        if (!pack || !pack.data_b64 || !pack.count) return;
        const rawStr = atob(pack.data_b64);
        const bytes = new Uint8Array(rawStr.length);
        for (let i = 0; i < rawStr.length; i++) bytes[i] = rawStr.charCodeAt(i);
        const dv = new DataView(bytes.buffer);
        const N = pack.count;
        this.N = N;
        this.extent = pack.extent || 1.0;
        this.dist = Math.max(1.8, this.extent * 2.75);
        this.pos = new Float32Array(N * 3);
        this.sz = new Float32Array(N);
        this.col = new Float32Array(N * 4);
        this.sPos = new Float32Array(N * 3);
        this.sSz = new Float32Array(N);
        this.sCol = new Float32Array(N * 4);
        this.order = new Int32Array(N);
        this.depth = new Float32Array(N);
        for (let i = 0; i < N; i++) {
            const o = i * 12;
            this.pos[i * 3] = f16ToF32(dv.getUint16(o, true));
            this.pos[i * 3 + 1] = f16ToF32(dv.getUint16(o + 2, true));
            this.pos[i * 3 + 2] = f16ToF32(dv.getUint16(o + 4, true));
            this.sz[i] = dv.getUint16(o + 6, true) / 20000.0;
            this.col[i * 4] = bytes[o + 8] / 255.0;
            this.col[i * 4 + 1] = bytes[o + 9] / 255.0;
            this.col[i * 4 + 2] = bytes[o + 10] / 255.0;
            this.col[i * 4 + 3] = bytes[o + 11] / 255.0;
            this.order[i] = i;
        }
        this.lastSortYaw = -99;
        this.lastSortPitch = -99;
    }

    resetView() {
        this.yaw = 0;
        this.pitch = 0.08;
        this.dist = Math.max(1.8, (this.extent || 1.0) * 2.75);
    }

    _sortAndUpload(fx, fy, fz) {
        const N = this.N;
        for (let i = 0; i < N; i++) {
            this.depth[i] = this.pos[i * 3] * fx + this.pos[i * 3 + 1] * fy + this.pos[i * 3 + 2] * fz;
        }
        this.order.sort((a, b) => this.depth[b] - this.depth[a]);
        for (let i = 0; i < N; i++) {
            const k = this.order[i];
            this.sPos[i * 3] = this.pos[k * 3];
            this.sPos[i * 3 + 1] = this.pos[k * 3 + 1];
            this.sPos[i * 3 + 2] = this.pos[k * 3 + 2];
            this.sSz[i] = this.sz[k];
            this.sCol[i * 4] = this.col[k * 4];
            this.sCol[i * 4 + 1] = this.col[k * 4 + 1];
            this.sCol[i * 4 + 2] = this.col[k * 4 + 2];
            this.sCol[i * 4 + 3] = this.col[k * 4 + 3];
        }
        const gl = this.gl;
        if (!gl) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bPos);
        gl.bufferData(gl.ARRAY_BUFFER, this.sPos, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bSz);
        gl.bufferData(gl.ARRAY_BUFFER, this.sSz, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bCol);
        gl.bufferData(gl.ARRAY_BUFFER, this.sCol, gl.DYNAMIC_DRAW);
    }

    _loop() {
        if (this.disposed) return;
        this.raf = requestAnimationFrame(() => this._loop());
        if (document.hidden || !this.canvas.isConnected) return;

        const rect = this.canvas.getBoundingClientRect();
        if (rect.width < 10 || rect.height < 10) return;
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const W = Math.floor(rect.width * dpr);
        const H = Math.floor(rect.height * dpr);
        if (this.canvas.width !== W || this.canvas.height !== H) {
            this.canvas.width = W;
            this.canvas.height = H;
            this.gl?.viewport(0, 0, W, H);
        }

        const dark = Boolean(this.getDark?.());
        if (this.gl) {
            const gl = this.gl;
            if (dark) gl.clearColor(0.067, 0.078, 0.11, 1);
            else gl.clearColor(0.906, 0.925, 0.969, 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
            if (!this.N) return;

            if (this.autoSpin && !this.dragging) this.yaw += 0.008;
            const cx = this.dist * Math.cos(this.pitch) * Math.sin(this.yaw);
            const cy = this.dist * Math.sin(this.pitch);
            const cz = this.dist * Math.cos(this.pitch) * Math.cos(this.yaw);
            const fl = Math.hypot(cx, cy, cz) || 1;
            const fx = -cx / fl, fy = -cy / fl, fz = -cz / fl;
            if (Math.abs(this.yaw - this.lastSortYaw) > 0.08 || Math.abs(this.pitch - this.lastSortPitch) > 0.08) {
                this._sortAndUpload(fx, fy, fz);
                this.lastSortYaw = this.yaw;
                this.lastSortPitch = this.pitch;
            }
            const rx = -fz, rz = fx, rl = Math.hypot(rx, rz) || 1;
            const r0 = rx / rl, r2 = rz / rl;
            const u0 = -fy * r2, u1 = fx * r2 - fz * r0, u2 = fy * r0;
            const view = new Float32Array([
                r0, u0, -fx, 0,
                0, u1, -fy, 0,
                r2, u2, -fz, 0,
                -(r0 * cx + r2 * cz), -(u0 * cx + u1 * cy + u2 * cz), (fx * cx + fy * cy + fz * cz), 1,
            ]);
            const fov = 0.72, asp = W / Math.max(1, H), f = 1 / Math.tan(fov / 2), zn = 0.1, zf = 50;
            const proj = new Float32Array([
                f / asp, 0, 0, 0,
                0, f, 0, 0,
                0, 0, (zf + zn) / (zn - zf), -1,
                0, 0, (2 * zf * zn) / (zn - zf), 0,
            ]);
            const mvp = new Float32Array(16);
            for (let c = 0; c < 4; c++) {
                for (let r = 0; r < 4; r++) {
                    mvp[c * 4 + r] =
                        proj[r] * view[c * 4] +
                        proj[4 + r] * view[c * 4 + 1] +
                        proj[8 + r] * view[c * 4 + 2] +
                        proj[12 + r] * view[c * 4 + 3];
                }
            }
            gl.useProgram(this.prog);
            gl.uniformMatrix4fv(this.uMVP, false, mvp);
            gl.uniform1f(this.uScale, H * 4.8 * (this.sizeMult || 1.0));
            gl.bindBuffer(gl.ARRAY_BUFFER, this.bPos);
            gl.enableVertexAttribArray(this.lPos);
            gl.vertexAttribPointer(this.lPos, 3, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.bSz);
            gl.enableVertexAttribArray(this.lSz);
            gl.vertexAttribPointer(this.lSz, 1, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.bCol);
            gl.enableVertexAttribArray(this.lCol);
            gl.vertexAttribPointer(this.lCol, 4, gl.FLOAT, false, 0, 0);
            gl.drawArrays(gl.POINTS, 0, this.N);
        } else if (this.ctx2d) {
            const ctx = this.ctx2d;
            ctx.fillStyle = dark ? "#11141C" : "#E7ECF7";
            ctx.fillRect(0, 0, W, H);
        }
    }

    dispose() {
        this.disposed = true;
        cancelAnimationFrame(this.raf);
        const cv = this.canvas;
        cv.removeEventListener("pointerdown", this._onDown);
        cv.removeEventListener("pointermove", this._onMove);
        cv.removeEventListener("pointerup", this._onUp);
        cv.removeEventListener("wheel", this._onWheel);
        if (this.gl) {
            this.gl.deleteBuffer(this.bPos);
            this.gl.deleteBuffer(this.bSz);
            this.gl.deleteBuffer(this.bCol);
            this.gl.deleteProgram(this.prog);
        }
    }
}

// ── 面板构建与增量刷新 ──────────────────────────────────────────────────
function syncViewerSizeMult(node) {
    if (!node._bzOpViewer || !node._bzOpCfg) return;
    const baseScale = Number(node._bzOpMeta?.splat_scale || 1.0);
    const curScale = Number(node._bzOpCfg.splat_scale || 1.0);
    const mult = curScale / Math.max(0.2, baseScale);
    node._bzOpViewer.sizeMult = Math.max(0.15, Math.min(6.0, mult));
}

async function loadPreviewForNode(node, pid) {
    if (!pid || node._bzOpLoadedPid === pid) return;
    try {
        const resp = await api.fetchApi(`/banzhang/openpersongs/preview?project_id=${encodeURIComponent(pid)}`);
        if (!resp.ok) return;
        const data = await resp.json();
        if (!data?.ok || !data?.pack) return;
        node._bzOpLoadedPid = pid;
        if (!node.properties) node.properties = {};
        node.properties[PROP_PID_KEY] = pid;
        node._bzOpMeta = data.meta || null;
        node._bzOpViewer?.loadPack(data.pack);
        syncViewerSizeMult(node);
        if (node._bzOpRefs?.origImg) {
            node._bzOpRefs.origImg.src = `/banzhang/openpersongs/orig_photo?project_id=${encodeURIComponent(pid)}&t=${Date.now()}`;
        }
        updateLiveDOM(node);
    } catch { /* ignore */ }
}

async function fetchStatus(node) {
    try {
        const resp = await api.fetchApi(`/banzhang/openpersongs/status?node_id=${encodeURIComponent(String(node.id ?? "default"))}`);
        if (!resp.ok) return;
        const data = await resp.json();
        if (!data?.ok) return;
        node._bzOpStatus = data;
        const pid = data.node?.project_id || node.properties?.[PROP_PID_KEY] || data.latest_project_id || "";
        if (pid && pid !== node._bzOpLoadedPid) {
            loadPreviewForNode(node, pid);
        }
        updateLiveDOM(node);
    } catch { /* ignore */ }
}

function updateLiveDOM(node) {
    const refs = node._bzOpRefs;
    if (!refs) return;
    const st = node._bzOpStatus || {};
    const bk = st.backend || {};
    const ns = st.node || {};
    const pid = ns.project_id || node._bzOpLoadedPid || node.properties?.[PROP_PID_KEY] || "";
    const hasModel = Boolean(node._bzOpViewer?.N > 0);

    if (refs.backendTxt) {
        refs.backendTxt.textContent = bk.active_label || "GPU 3DGS 就绪";
    }
    if (refs.backendDot) {
        const noGpu = bk.cuda === false;
        refs.backendDot.style.background = noGpu ? "#EF4444" : "";
        refs.backendDot.style.boxShadow = noGpu ? "0 0 0 2px rgba(239,68,68,0.28)" : "";
    }
    if (refs.emptyOverlay) {
        refs.emptyOverlay.style.display = hasModel ? "none" : "flex";
    }
    if (refs.stageBadge) {
        const meta = node._bzOpMeta || ns.meta;
        if (hasModel && meta) {
            refs.stageBadge.textContent = `${((meta.num_points || 0) / 1000).toFixed(1)}k 高斯球 · ${meta.quality_label || "3DGS"}`;
            refs.stageBadge.style.display = "inline-block";
        } else {
            refs.stageBadge.style.display = "none";
        }
    }
    if (refs.openHtmlBtn) {
        refs.openHtmlBtn.disabled = !pid;
    }

    const stepIdx = Number(ns.step_idx || (hasModel ? 4 : 0));
    const pct = Number(ns.pct ?? (hasModel ? 100 : 0));
    const state = ns.state || (hasModel ? "done" : "idle");

    refs.stepEls?.forEach((el, i) => {
        const sNum = i + 1;
        el.classList.remove("done", "run");
        if (state === "done" || sNum < stepIdx) el.classList.add("done");
        else if (state === "running" && sNum === stepIdx) el.classList.add("run");
    });

    if (refs.barFill) refs.barFill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
    if (refs.statusLine) {
        refs.statusLine.textContent = ns.detail || (hasModel ? "已加载 3D 人像 · 左侧可直接拖拽 360° 旋转预览" : "连接白底人像或 360° 转体视频，点击下方按钮一键生成");
    }
    if (refs.spinBtn && node._bzOpViewer) {
        refs.spinBtn.textContent = node._bzOpViewer.autoSpin ? "暂停旋转" : "自动旋转";
    }
}

function renderControls(node) {
    const cfg = node._bzOpCfg;
    const refs = node._bzOpRefs;
    if (!refs) return;

    const isDark = (node.properties?.[PROP_THEME_KEY] === "dark");
    node._bzOpInner?.setAttribute("data-theme", isDark ? "dark" : "light");
    if (refs.themeBtn) refs.themeBtn.textContent = isDark ? "☀ 白瓷" : "☾ 暗室";

    refs.qualBtns?.forEach(([val, el]) => el.classList.toggle("act", cfg.quality === val));
    refs.frameBtns?.forEach(([val, el]) => el.classList.toggle("act", cfg.framing === val));
    refs.togRefine?.classList.toggle("on", Boolean(cfg.refine_detail));
    refs.togClean?.classList.toggle("on", Boolean(cfg.clean_floaters));

    const pc = Number(cfg.point_count || 0);
    if (refs.pcRange) refs.pcRange.value = String(pc);
    if (refs.pcNum) refs.pcNum.value = String(pc);
    if (refs.pcVal) refs.pcVal.textContent = pc <= 0 ? "自动" : `${(pc / 1000).toFixed(pc >= 10000 ? 0 : 1)}k 点`;

    const ss = Number(cfg.splat_scale || 1.0);
    if (refs.ssRange) refs.ssRange.value = String(ss);
    if (refs.ssNum) refs.ssNum.value = ss.toFixed(2);
    if (refs.ssVal) refs.ssVal.textContent = `${ss.toFixed(2)}x`;
    syncViewerSizeMult(node);

    if (refs.advWrap) {
        refs.advWrap.style.display = cfg.adv_open ? "grid" : "none";
    }
    requestAnimationFrame(() => measureAndResize(node));
}

function buildPanelDOM(node) {
    const inner = node._bzOpInner;
    inner.innerHTML = "";
    const cfg = node._bzOpCfg;
    const refs = {};
    node._bzOpRefs = refs;

    // 1. 顶栏
    const top = document.createElement("div");
    top.className = "bzop-top";
    top.innerHTML = `
        <div class="bzop-brand">
            <div class="bzop-logo">🧊</div>
            <div>
                <div class="bzop-title">3DGS 人像一键重建</div>
                <div class="bzop-sub">直连白底人像 / 360° 转体视频 · 零编译开箱即用</div>
            </div>
        </div>
    `;
    const topR = document.createElement("div");
    topR.className = "bzop-top-r";
    const pill = document.createElement("div");
    pill.className = "bzop-pill";
    const dot = document.createElement("span");
    dot.className = "bzop-dot";
    refs.backendDot = dot;
    const bkTxt = document.createElement("span");
    bkTxt.textContent = "GPU 3DGS 就绪";
    pill.append(dot, bkTxt);
    refs.backendTxt = bkTxt;

    const themeBtn = document.createElement("button");
    themeBtn.type = "button";
    themeBtn.className = "bzop-theme-btn";
    themeBtn.onclick = (e) => {
        e.stopPropagation();
        if (!node.properties) node.properties = {};
        node.properties[PROP_THEME_KEY] = node.properties[PROP_THEME_KEY] === "dark" ? "light" : "dark";
        renderControls(node);
    };
    refs.themeBtn = themeBtn;
    topR.append(pill, themeBtn);
    top.appendChild(topR);
    inner.appendChild(top);

    // 2. 中部双列主区
    const main = document.createElement("div");
    main.className = "bzop-main";

    // 2a. 左侧 3D 交互预览窗
    const stage = document.createElement("div");
    stage.className = "bzop-stage-card";
    const cv = document.createElement("canvas");
    cv.className = "bzop-canvas";
    const origImg = document.createElement("img");
    origImg.className = "bzop-orig-img";
    origImg.alt = "原图对比";
    refs.origImg = origImg;

    const empty = document.createElement("div");
    empty.className = "bzop-empty";
    empty.innerHTML = `
        <div class="bzop-empty-ic">🧊</div>
        <div class="bzop-empty-t">360° 实时 3D 预览窗</div>
        <div class="bzop-empty-s">连入白底人像照片或 360° 转体视频，点击下方「一键生成」后即可直接拖拽旋转</div>
    `;
    refs.emptyOverlay = empty;

    const stTop = document.createElement("div");
    stTop.className = "bzop-stage-top";
    const badge = document.createElement("span");
    badge.className = "bzop-badge";
    badge.style.display = "none";
    refs.stageBadge = badge;
    stTop.appendChild(badge);

    const stBar = document.createElement("div");
    stBar.className = "bzop-stage-bar";

    const spinBtn = document.createElement("button");
    spinBtn.type = "button";
    spinBtn.className = "bzop-mini-btn";
    spinBtn.textContent = "暂停旋转";
    spinBtn.onclick = (e) => {
        e.stopPropagation();
        if (!node._bzOpViewer) return;
        node._bzOpViewer.autoSpin = !node._bzOpViewer.autoSpin;
        updateLiveDOM(node);
    };
    refs.spinBtn = spinBtn;

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "bzop-mini-btn";
    resetBtn.textContent = "重置视角";
    resetBtn.onclick = (e) => {
        e.stopPropagation();
        node._bzOpViewer?.resetView();
    };

    const cmpBtn = document.createElement("button");
    cmpBtn.type = "button";
    cmpBtn.className = "bzop-mini-btn";
    cmpBtn.textContent = "按住对比原图";
    const showOrig = (on) => origImg.classList.toggle("show", on);
    cmpBtn.addEventListener("pointerdown", (e) => { e.stopPropagation(); showOrig(true); });
    cmpBtn.addEventListener("pointerup", () => showOrig(false));
    cmpBtn.addEventListener("pointerleave", () => showOrig(false));
    cmpBtn.addEventListener("pointercancel", () => showOrig(false));

    stBar.append(spinBtn, resetBtn, cmpBtn);
    stage.append(cv, origImg, empty, stTop, stBar);

    node._bzOpViewer?.dispose();
    node._bzOpViewer = new MiniSplatViewer(cv, () => node.properties?.[PROP_THEME_KEY] === "dark");

    // 2b. 右侧 3 项极简设置卡
    const ctrlCol = document.createElement("div");
    ctrlCol.className = "bzop-ctrl-col";

    // 卡 1：生成画质
    const cQual = document.createElement("div");
    cQual.className = "bzop-card";
    cQual.innerHTML = `<div class="bzop-label"><span>生成画质</span><span style="font-weight:600;color:var(--op-sub)">推荐默认</span></div>`;
    const seg3 = document.createElement("div");
    seg3.className = "bzop-seg3";
    refs.qualBtns = [];
    QUALITY_OPTS.forEach(([val, title, sub]) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "bzop-opt";
        b.innerHTML = `<span class="bzop-opt-t">${title}</span><span class="bzop-opt-s">${sub}</span>`;
        b.onclick = (e) => {
            e.stopPropagation();
            cfg.quality = val;
            syncCfg(node);
            renderControls(node);
        };
        refs.qualBtns.push([val, b]);
        seg3.appendChild(b);
    });
    cQual.appendChild(seg3);

    // 卡 2：人物构图
    const cFrame = document.createElement("div");
    cFrame.className = "bzop-card";
    cFrame.innerHTML = `<div class="bzop-label"><span>人物构图</span><span style="font-weight:600;color:var(--op-sub)">自动适配视角</span></div>`;
    const seg4 = document.createElement("div");
    seg4.className = "bzop-seg4";
    refs.frameBtns = [];
    FRAMING_OPTS.forEach(([val, title]) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "bzop-opt";
        b.innerHTML = `<span class="bzop-opt-t">${title}</span>`;
        b.onclick = (e) => {
            e.stopPropagation();
            cfg.framing = val;
            syncCfg(node);
            renderControls(node);
        };
        refs.frameBtns.push([val, b]);
        seg4.appendChild(b);
    });
    cFrame.appendChild(seg4);

    // 卡 3：自动美化与修瑕
    const cFix = document.createElement("div");
    cFix.className = "bzop-card";
    cFix.innerHTML = `<div class="bzop-label"><span>自动美化与修瑕</span></div>`;

    const mkToggle = (title, sub, key, refName) => {
        const row = document.createElement("div");
        row.className = "bzop-tog-row";
        row.innerHTML = `<div><div class="bzop-tog-txt">${title}</div><div class="bzop-tog-sub">${sub}</div></div>`;
        const sw = document.createElement("div");
        sw.className = "bzop-switch";
        refs[refName] = sw;
        row.appendChild(sw);
        row.onclick = (e) => {
            e.stopPropagation();
            cfg[key] = !cfg[key];
            syncCfg(node);
            renderControls(node);
        };
        return row;
    };
    cFix.append(
        mkToggle("精修人脸、发丝与衣物质感", "自动在细节区域加密高斯球", "refine_detail", "togRefine"),
        mkToggle("自动清理悬浮杂点与重影", "剔除空中孤立噪点与异常片状", "clean_floaters", "togClean"),
    );

    // 卡 4：高斯点数量与大小（手动调节，大小拖动即时预览）
    const cSplat = document.createElement("div");
    cSplat.className = "bzop-card";
    cSplat.innerHTML = `<div class="bzop-label"><span>高斯点数量与大小</span><span style="font-weight:600;color:var(--op-sub)">0 为自动</span></div>`;

    // 4a. 高斯点数量
    const pcRow = document.createElement("div");
    pcRow.className = "bzop-sl-row";
    const pcHead = document.createElement("div");
    pcHead.className = "bzop-sl-head";
    const pcVal = document.createElement("span");
    pcVal.className = "bzop-sl-val";
    refs.pcVal = pcVal;
    pcHead.append(document.createTextNode("点数量（重新生成生效）"), pcVal);

    const pcLine = document.createElement("div");
    pcLine.className = "bzop-sl-line";
    const pcRange = document.createElement("input");
    pcRange.type = "range";
    pcRange.className = "bzop-range";
    pcRange.min = "0";
    pcRange.max = "120000";
    pcRange.step = "2000";
    refs.pcRange = pcRange;

    const pcNum = document.createElement("input");
    pcNum.type = "number";
    pcNum.className = "bzop-sl-num";
    pcNum.min = "0";
    pcNum.max = "150000";
    pcNum.step = "1000";
    pcNum.title = "输入 0 为自动，手动范围 2000~150000";
    refs.pcNum = pcNum;

    const pcRst = document.createElement("button");
    pcRst.type = "button";
    pcRst.className = "bzop-sl-rst";
    pcRst.textContent = "自动";

    const applyPointCount = (rawVal) => {
        const n = Math.round(Number(rawVal) || 0);
        cfg.point_count = n <= 0 ? 0 : Math.min(150000, Math.max(2000, n));
        syncCfg(node);
        renderControls(node);
    };
    pcRange.oninput = (e) => { e.stopPropagation(); applyPointCount(pcRange.value); };
    pcNum.onchange = (e) => { e.stopPropagation(); applyPointCount(pcNum.value); };
    pcRst.onclick = (e) => { e.stopPropagation(); applyPointCount(0); };
    pcLine.append(pcRange, pcNum, pcRst);
    pcRow.append(pcHead, pcLine);

    // 4b. 高斯点大小（实时刷新左侧 3D 预览）
    const ssRow = document.createElement("div");
    ssRow.className = "bzop-sl-row";
    const ssHead = document.createElement("div");
    ssHead.className = "bzop-sl-head";
    const ssVal = document.createElement("span");
    ssVal.className = "bzop-sl-val";
    refs.ssVal = ssVal;
    ssHead.append(document.createTextNode("点大小（实时预览 + 导出）"), ssVal);

    const ssLine = document.createElement("div");
    ssLine.className = "bzop-sl-line";
    const ssRange = document.createElement("input");
    ssRange.type = "range";
    ssRange.className = "bzop-range";
    ssRange.min = "0.2";
    ssRange.max = "3.0";
    ssRange.step = "0.05";
    refs.ssRange = ssRange;

    const ssNum = document.createElement("input");
    ssNum.type = "number";
    ssNum.className = "bzop-sl-num";
    ssNum.min = "0.2";
    ssNum.max = "3.0";
    ssNum.step = "0.05";
    ssNum.title = "高斯点大小倍率（0.20 ~ 3.00）";
    refs.ssNum = ssNum;

    const ssRst = document.createElement("button");
    ssRst.type = "button";
    ssRst.className = "bzop-sl-rst";
    ssRst.textContent = "默认";

    const applySplatScale = (rawVal) => {
        const v = Number(rawVal);
        const clamped = Number.isFinite(v) ? Math.min(3.0, Math.max(0.2, v)) : 1.0;
        cfg.splat_scale = Math.round(clamped * 100) / 100;
        syncCfg(node);
        renderControls(node);
    };
    ssRange.oninput = (e) => { e.stopPropagation(); applySplatScale(ssRange.value); };
    ssNum.onchange = (e) => { e.stopPropagation(); applySplatScale(ssNum.value); };
    ssRst.onclick = (e) => { e.stopPropagation(); applySplatScale(1.0); };
    ssLine.append(ssRange, ssNum, ssRst);
    ssRow.append(ssHead, ssLine);

    cSplat.append(pcRow, ssRow);

    ctrlCol.append(cQual, cFrame, cFix, cSplat);
    main.append(stage, ctrlCol);
    inner.appendChild(main);

    // 3. 底部统一状态条与主操作区
    const foot = document.createElement("div");
    foot.className = "bzop-foot";

    const stepsRow = document.createElement("div");
    stepsRow.className = "bzop-steps";
    refs.stepEls = STEPS_LABEL.map((txt) => {
        const el = document.createElement("div");
        el.className = "bzop-step";
        el.textContent = txt;
        stepsRow.appendChild(el);
        return el;
    });

    const barBg = document.createElement("div");
    barBg.className = "bzop-bar-bg";
    const barFill = document.createElement("div");
    barFill.className = "bzop-bar-fill";
    barFill.style.width = "0%";
    refs.barFill = barFill;
    barBg.appendChild(barFill);

    const statusLine = document.createElement("div");
    statusLine.className = "bzop-status-line";
    statusLine.textContent = "连接白底人像或 360° 转体视频，点击下方按钮一键生成";
    refs.statusLine = statusLine;

    const actions = document.createElement("div");
    actions.className = "bzop-actions";

    const ctaBtn = document.createElement("button");
    ctaBtn.type = "button";
    ctaBtn.className = "bzop-btn-cta";
    ctaBtn.textContent = "✦ 一键生成 3D 人像";
    ctaBtn.onclick = (e) => {
        e.stopPropagation();
        app.queuePrompt?.(0, 1);
    };

    const openHtmlBtn = document.createElement("button");
    openHtmlBtn.type = "button";
    openHtmlBtn.className = "bzop-btn-sec";
    openHtmlBtn.textContent = "↗ 打开离线 3D 预览";
    openHtmlBtn.disabled = true;
    openHtmlBtn.onclick = (e) => {
        e.stopPropagation();
        const pid = node._bzOpLoadedPid || node.properties?.[PROP_PID_KEY] || "";
        if (!pid) return;
        window.open(`/banzhang/openpersongs/viewer?project_id=${encodeURIComponent(pid)}`, "_blank", "noopener");
    };
    refs.openHtmlBtn = openHtmlBtn;

    const advBtn = document.createElement("button");
    advBtn.type = "button";
    advBtn.className = "bzop-btn-adv";
    advBtn.textContent = "⚙ 高级";
    advBtn.onclick = (e) => {
        e.stopPropagation();
        cfg.adv_open = !cfg.adv_open;
        syncCfg(node);
        renderControls(node);
    };

    actions.append(ctaBtn, openHtmlBtn, advBtn);

    // 折叠高级设置抽屉
    const advWrap = document.createElement("div");
    advWrap.className = "bzop-adv";
    refs.advWrap = advWrap;

    const mkNum = (label, key, min, max, step) => {
        const wrap = document.createElement("div");
        wrap.className = "bzop-field";
        wrap.innerHTML = `<label>${label}</label>`;
        const inp = document.createElement("input");
        inp.type = "number";
        inp.className = "bzop-input";
        inp.min = String(min);
        inp.max = String(max);
        inp.step = String(step);
        inp.value = String(cfg[key]);
        inp.onchange = () => {
            const v = Number(inp.value);
            if (Number.isFinite(v)) {
                cfg[key] = Math.min(max, Math.max(min, v));
                inp.value = String(cfg[key]);
                syncCfg(node);
            }
        };
        wrap.appendChild(inp);
        return wrap;
    };

    const projWrap = document.createElement("div");
    projWrap.className = "bzop-field";
    projWrap.innerHTML = `<label>项目名称（选填 · 留空自动命名）</label>`;
    const projInp = document.createElement("input");
    projInp.type = "text";
    projInp.className = "bzop-input";
    projInp.placeholder = "例如：girl_01";
    projInp.value = cfg.project_name || "";
    projInp.onchange = () => {
        cfg.project_name = projInp.value.trim();
        syncCfg(node);
    };
    projWrap.appendChild(projInp);

    const cacheWrap = document.createElement("div");
    cacheWrap.className = "bzop-field";
    cacheWrap.innerHTML = `<label>缓存控制</label>`;
    const cacheRow = document.createElement("div");
    cacheRow.style.display = "flex";
    cacheRow.style.gap = "6px";

    const retrainBtn = document.createElement("button");
    retrainBtn.type = "button";
    retrainBtn.className = "bzop-btn-adv";
    retrainBtn.style.flex = "1";
    retrainBtn.style.padding = "5px 8px";
    const syncRetrainTxt = () => { retrainBtn.textContent = cfg.force_retrain ? "忽略缓存：开" : "智能复用缓存"; };
    syncRetrainTxt();
    retrainBtn.onclick = (e) => {
        e.stopPropagation();
        cfg.force_retrain = !cfg.force_retrain;
        syncRetrainTxt();
        syncCfg(node);
    };

    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "bzop-btn-adv";
    clearBtn.style.padding = "5px 8px";
    clearBtn.textContent = "清空缓存";
    clearBtn.onclick = async (e) => {
        e.stopPropagation();
        clearBtn.textContent = "清理中…";
        try {
            await api.fetchApi("/banzhang/openpersongs/clear_cache", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({}),
            });
            node._bzOpLoadedPid = "";
            if (node.properties) node.properties[PROP_PID_KEY] = "";
        } catch { /* ignore */ }
        clearBtn.textContent = "已清空";
        setTimeout(() => { clearBtn.textContent = "清空缓存"; }, 1200);
        fetchStatus(node);
    };
    cacheRow.append(retrainBtn, clearBtn);
    cacheWrap.appendChild(cacheRow);

    advWrap.append(
        mkNum("白底识别阈值（默认 0.95）", "bg_threshold", 0.75, 0.99, 0.01),
        mkNum("转体覆盖角度（默认 360°）", "arc_degrees", 60, 360, 15),
        projWrap,
        cacheWrap,
    );

    foot.append(stepsRow, barBg, statusLine, actions, advWrap);
    inner.appendChild(foot);

    renderControls(node);
    updateLiveDOM(node);
}

// ── 节点挂载与生命周期守卫 ──────────────────────────────────────────────
function setupPanel(node) {
    if (node._bzOpDom || typeof node.addDOMWidget !== "function") return;
    pinPortLabels(node);
    hideConfigWidget(node);
    if (!node.properties) node.properties = {};

    node._bzOpCfg = parseCfg(node.properties?.[PROP_CFG_KEY] ?? node.widgets?.find((w) => w.name === "config_json")?.value);
    node._bzOpHeight = 470;
    node._bzOpLoadedPid = "";

    const root = document.createElement("div");
    root.className = "bzop-root";
    const inner = document.createElement("div");
    inner.className = "bzop-inner";
    root.appendChild(inner);

    ["mousedown", "pointerdown", "keydown", "wheel"].forEach((ev) => {
        root.addEventListener(ev, (e) => e.stopPropagation());
    });

    node._bzOpRoot = root;
    node._bzOpInner = inner;

    const dom = node.addDOMWidget("openpersongs_panel", "openpersongs_panel", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => node._bzOpHeight,
        getMaxHeight: () => node._bzOpHeight,
        getHeight: () => node._bzOpHeight,
    });
    dom.computeSize = () => [node.size?.[0] || DEFAULT_WIDTH, node._bzOpHeight];
    dom.computeLayoutSize = () => ({
        minHeight: node._bzOpHeight,
        maxHeight: node._bzOpHeight,
        minWidth: MIN_WIDTH,
    });
    node._bzOpDom = dom;

    if (!Number.isFinite(Number(node.properties[PROP_W_KEY]))) {
        node.properties[PROP_W_KEY] = Math.max(DEFAULT_WIDTH, Math.round(node.size?.[0] || 0));
    }

    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => measureAndResize(node)) : null;
    if (ro) ro.observe(inner);

    // 宽度真值守卫（AGENTS.md 铁律）
    const prevResize = node.onResize;
    node.onResize = function (size) {
        prevResize?.call(this, size);
        if (this._bzOpFixing) return;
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
        const csH = this.computeSize ? this.computeSize()[1] : (this._bzOpHeight + 74);
        if (Math.abs(size[1] - csH) > 2) size[1] = csH;
    };

    const prevConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        prevConfigure?.call(this, info);
        pinPortLabels(this);
        hideConfigWidget(this);
        const raw = info?.properties?.[PROP_CFG_KEY]
            ?? info?.widgets_values_named?.config_json
            ?? this.widgets?.find((w) => w.name === "config_json")?.value;
        this._bzOpCfg = parseCfg(raw);
        if (info?.properties?.[PROP_W_KEY]) {
            if (!this.properties) this.properties = {};
            this.properties[PROP_W_KEY] = Math.max(MIN_WIDTH, Number(info.properties[PROP_W_KEY]) || DEFAULT_WIDTH);
        }
        if (info?.properties?.[PROP_THEME_KEY]) {
            if (!this.properties) this.properties = {};
            this.properties[PROP_THEME_KEY] = info.properties[PROP_THEME_KEY] === "dark" ? "dark" : "light";
        }
        if (info?.properties?.[PROP_PID_KEY]) {
            if (!this.properties) this.properties = {};
            this.properties[PROP_PID_KEY] = String(info.properties[PROP_PID_KEY]);
        }
        buildPanelDOM(this);
        syncCfg(this);
        applyNodeSize(this);
        fetchStatus(this);
    };

    // 执行完成事件直接刷新 3D 预览
    const prevExecuted = node.onExecuted;
    node.onExecuted = function (output) {
        prevExecuted?.call(this, output);
        const item = output?.bz_3dgs_result?.[0];
        if (item?.project_id) {
            this._bzOpLoadedPid = "";
            loadPreviewForNode(this, item.project_id);
        }
        fetchStatus(this);
    };

    const pollLive = () => {
        if (document.hidden || node.flags?.collapsed || !node._bzOpRoot?.isConnected) return;
        fetchStatus(node);
    };
    const pollTimer = setInterval(pollLive, 1500);
    const onVisChange = () => { if (!document.hidden) pollLive(); };
    document.addEventListener("visibilitychange", onVisChange);
    const execEvents = ["execution_start", "executed", "execution_interrupted", "execution_error"];
    execEvents.forEach((ev) => api.addEventListener?.(ev, pollLive));

    const prevRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        clearInterval(pollTimer);
        document.removeEventListener("visibilitychange", onVisChange);
        execEvents.forEach((ev) => api.removeEventListener?.(ev, pollLive));
        ro?.disconnect();
        this._bzOpViewer?.dispose();
        prevRemoved?.apply(this, args);
    };

    buildPanelDOM(node);
    syncCfg(node);
    applyNodeSize(node);
    fetchStatus(node);
}

app.registerExtension({
    name: "banzhang.openpersongs.onepage",
    nodeCreated(node) {
        if (node.comfyClass === "BanZhang_OpenPersonGS") setupPanel(node);
    },
});
