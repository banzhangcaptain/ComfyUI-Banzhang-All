import { app } from "../../scripts/app.js";

// ═══════════════════════════════════════════════════════════════════════
//  🔌 媒体架音视频转接器 · 方案 A Bento 轻量化槽位绑定条
//  - 零侵入读取上游「H3 媒体架 / H3 文案台」的槽位清单（只读，不修改原节点）
//  - 导出 readUpstreamRackSlots / buildSlotOptions 供 MAGI-2 全能引擎内嵌复用
// ═══════════════════════════════════════════════════════════════════════

const NODE_TYPE = "BanZhang_MediaRackBridge";
const DEFAULT_WIDTH = 420;

const INPUT_LABELS = {
    refs: "参考素材 (媒体架/文案台)",
    prompt_text: "外接提示词 (文案台)",
};

const OUTPUT_LABELS = {
    first_frame: "首帧图像",
    ref_image: "参考图像",
    guide_audio: "引导音频",
    prompt: "提示词",
    summary: "绑定摘要",
};

const DEFAULT_CFG = {
    first_frame_slot: "auto",
    ref_image_slot: "auto",
    guide_audio_slot: "auto",
    strip_tags: true,
    max_audio_seconds: 30.0,
};

function shortName(filePath) {
    if (!filePath) return "";
    const parts = String(filePath).replace(/\\/g, "/").split("/");
    const base = parts[parts.length - 1] || "";
    return base.length > 18 ? base.slice(0, 16) + "…" : base;
}

/**
 * 沿 ComfyUI 连线只读查找上游「H3 媒体架」的 rack_data 槽位（最多回溯 6 跳，可穿透文案台）。
 * 绝不修改上游节点任何属性。
 */
export function readUpstreamRackSlots(node, inputName = "refs") {
    const empty = { connected: false, sourceTitle: "", images: [], videos: [], audios: [] };
    if (!node || !Array.isArray(node.inputs)) return empty;
    const inp = node.inputs.find((x) => x.name === inputName);
    if (!inp || inp.link == null) return empty;

    const graph = node.graph || app.graph;
    if (!graph || !graph.links) return { ...empty, connected: true };

    let curNode = node;
    let curInputName = inputName;
    const visited = new Set([node.id]);

    for (let hop = 0; hop < 6; hop++) {
        const slot = (curNode.inputs || []).find((x) => x.name === curInputName)
            || (curNode.inputs || []).find((x) => x.type === "H3_REFS");
        if (!slot || slot.link == null) break;
        const link = graph.links instanceof Map ? graph.links.get(slot.link) : graph.links[slot.link];
        if (!link) break;
        const up = graph.getNodeById ? graph.getNodeById(link.origin_id) : null;
        if (!up || visited.has(up.id)) break;
        visited.add(up.id);

        // 优先读取媒体架实时内存态 up.gmr.st.slots，再回退解析 rack_data widget 字符串
        let slots = up?.gmr?.st?.slots || null;
        if (!slots) {
            const rackW = (up.widgets || []).find((w) => w.name === "rack_data");
            if (rackW && typeof rackW.value === "string" && rackW.value.trim().startsWith("{")) {
                try {
                    const parsed = JSON.parse(rackW.value);
                    slots = parsed?.slots || null;
                } catch (_) {
                    slots = null;
                }
            }
        }
        if (slots && typeof slots === "object") {
            try {
                const images = [];
                const videos = [];
                const audios = [];

                (slots.images || []).forEach((it, idx) => {
                    if (it && it.file) {
                        const alias = Array.isArray(it.alias) && it.alias.length ? it.alias[0] : "";
                        images.push({
                            key: `img:${idx + 1}`,
                            tag: `@图片${idx + 1}`,
                            label: `@图片${idx + 1} · ${alias || shortName(it.file)}`,
                        });
                    }
                });
                (slots.videos || []).forEach((it, idx) => {
                    if (it && it.file) {
                        const alias = Array.isArray(it.alias) && it.alias.length ? it.alias[0] : "";
                        videos.push({
                            key: `vid:${idx + 1}`,
                            tag: `@视频${idx + 1}`,
                            audio: it.audio !== false,
                            label: `@视频${idx + 1} · ${alias || shortName(it.file)}`,
                        });
                    }
                });
                (slots.audios || []).forEach((it, idx) => {
                    if (it && it.file) {
                        const alias = Array.isArray(it.alias) && it.alias.length ? it.alias[0] : "";
                        audios.push({
                            key: `aud:${idx + 1}`,
                            tag: `@音频${idx + 1}`,
                            label: `@音频${idx + 1} · ${alias || shortName(it.file)}`,
                        });
                    }
                });

                return {
                    connected: true,
                    sourceTitle: up.title || "H3 媒体架",
                    images,
                    videos,
                    audios,
                };
            } catch {
                // 解析失败继续兜底
            }
        }
        curNode = up;
        curInputName = "参考素材";
    }
    return { ...empty, connected: true };
}

export function buildSlotOptions(rackInfo, kind) {
    if (kind === "audio") {
        const opts = [
            { value: "auto", label: "自动（@音频/视频音轨）" },
            { value: "none", label: "不使用" },
        ];
        if (rackInfo && (rackInfo.audios.length || rackInfo.videos.length)) {
            rackInfo.audios.forEach((a) => opts.push({ value: a.key, label: a.label }));
            rackInfo.videos.forEach((v) => {
                if (v.audio) opts.push({ value: v.key, label: `${v.label} (音轨)` });
            });
        } else {
            for (let i = 1; i <= 3; i++) opts.push({ value: `aud:${i}`, label: `@音频${i}` });
            for (let i = 1; i <= 2; i++) opts.push({ value: `vid:${i}`, label: `@视频${i} (音轨)` });
        }
        return opts;
    }

    const opts = [
        { value: "auto", label: kind === "first" ? "自动（首张/点名图）" : "自动（次张/点名图）" },
        { value: "none", label: "不使用" },
    ];
    if (rackInfo && (rackInfo.images.length || rackInfo.videos.length)) {
        rackInfo.images.forEach((im) => opts.push({ value: im.key, label: im.label }));
        rackInfo.videos.forEach((v) => opts.push({ value: v.key, label: `${v.label} (首帧)` }));
    } else {
        for (let i = 1; i <= 6; i++) opts.push({ value: `img:${i}`, label: `@图片${i}` });
        for (let i = 1; i <= 2; i++) opts.push({ value: `vid:${i}`, label: `@视频${i} (首帧)` });
    }
    return opts;
}

export function fillSelect(sel, opts, curVal) {
    sel.innerHTML = "";
    let matched = false;
    for (const o of opts) {
        const opt = document.createElement("option");
        opt.value = o.value;
        opt.textContent = o.label;
        if (String(o.value) === String(curVal)) {
            opt.selected = true;
            matched = true;
        }
        sel.appendChild(opt);
    }
    if (!matched && curVal) {
        const opt = document.createElement("option");
        opt.value = curVal;
        opt.textContent = curVal;
        opt.selected = true;
        sel.appendChild(opt);
    }
}

(function injectCss() {
    const ID = "bz-rack-bridge-css";
    if (document.getElementById(ID)) return;
    const s = document.createElement("style");
    s.id = ID;
    s.textContent = `
.bzb-host{width:100%;box-sizing:border-box;display:block}
.bzb-root{
    width:100%;box-sizing:border-box;
    background:linear-gradient(155deg,#F5F6FC 0%,#ECEFF9 100%);
    border:1px solid #DFE3F0;border-radius:14px;
    padding:10px;color:#18181B;
    font-family:'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif;
    font-size:11.5px;line-height:1.4;user-select:none;
}
.bzb-root *{box-sizing:border-box}
.bzb-hd{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px}
.bzb-title{font-size:12.5px;font-weight:700;color:#1E293B;display:flex;align-items:center;gap:6px}
.bzb-badge{
    display:inline-flex;align-items:center;gap:4px;padding:2px 8px;border-radius:999px;
    font-size:10.5px;font-weight:600;background:#EEF2FF;border:1px solid #C7D2FE;color:#4338CA;
}
.bzb-badge.ok{background:#D9F99D;border-color:#BEF264;color:#166534}
.bzb-btn{
    border:1px solid #DCE1EF;background:#FFFFFF;color:#334155;border-radius:999px;
    padding:2px 9px;font-size:10.5px;font-weight:600;cursor:pointer;font-family:inherit;
}
.bzb-btn:hover{border-color:#6366F1;color:#4F46E5}
.bzb-card{
    background:#FFFFFF;border:1px solid #E6E9F4;border-radius:11px;padding:8px 10px;
}
.bzb-row{display:grid;grid-template-columns:62px 1fr;align-items:center;gap:6px;margin-top:5px}
.bzb-row:first-child{margin-top:0}
.bzb-lbl{font-size:11px;font-weight:600;color:#475569}
.bzb-sel{
    width:100%;min-width:0;border:1px solid #DCE1EF;border-radius:8px;padding:4px 6px;
    font-size:11px;color:#18181B;background:#FAFBFD;outline:none;font-family:inherit;cursor:pointer;
}
.bzb-sel:focus{border-color:#5B5FEF;background:#FFFFFF}
.bzb-ft{
    display:flex;align-items:center;justify-content:space-between;gap:8px;
    margin-top:8px;padding-top:7px;border-top:1px dashed #E2E6F2;
}
.bzb-chk{display:inline-flex;align-items:center;gap:5px;font-size:11px;color:#334155;cursor:pointer}
.bzb-chk input{accent-color:#5B5FEF;cursor:pointer;margin:0}
.bzb-hint{font-size:10px;color:#64748B}
`;
    document.head.appendChild(s);
})();

function pinPortLabels(node) {
    for (const inp of node.inputs || []) {
        if (INPUT_LABELS[inp.name]) inp.label = INPUT_LABELS[inp.name];
    }
    for (const out of node.outputs || []) {
        if (OUTPUT_LABELS[out.name]) out.label = OUTPUT_LABELS[out.name];
    }
}

function hideCfgWidget(node) {
    const w = node.widgets?.find((x) => x.name === "bridge_cfg");
    if (!w) return null;
    w.hidden = true;
    w.computeSize = () => [0, -4];
    w.draw = () => {};
    w.mouse = () => {};
    w.serializeValue = () => JSON.stringify(node._bzbCfg || DEFAULT_CFG);
    return w;
}

function saveState(node) {
    node.properties = node.properties || {};
    node.properties.bz_bridge_cfg = { ...(node._bzbCfg || DEFAULT_CFG) };
    const w = node.widgets?.find((x) => x.name === "bridge_cfg");
    if (w) w.value = JSON.stringify(node._bzbCfg || DEFAULT_CFG);
}

function restoreState(node, info) {
    let restored = null;
    if (info?.properties?.bz_bridge_cfg && typeof info.properties.bz_bridge_cfg === "object") {
        restored = info.properties.bz_bridge_cfg;
    } else if (node.properties?.bz_bridge_cfg && typeof node.properties.bz_bridge_cfg === "object") {
        restored = node.properties.bz_bridge_cfg;
    } else {
        const w = node.widgets?.find((x) => x.name === "bridge_cfg");
        const raw = w?.value || (Array.isArray(info?.widgets_values) ? info.widgets_values[0] : null);
        if (typeof raw === "string" && raw.trim().startsWith("{")) {
            try { restored = JSON.parse(raw); } catch {}
        }
    }
    node._bzbCfg = { ...DEFAULT_CFG, ...(restored || {}) };
    saveState(node);
}

function computePanelH(node) {
    const r = node._bzbUI?.root;
    if (r && r.isConnected) {
        const h = Math.ceil(Math.max(r.offsetHeight || 0, r.scrollHeight || 0));
        if (h > 90) return h + 8;
    }
    return 188;
}

function syncNodeSize(node) {
    const panelH = computePanelH(node);
    if (node._bzbDomW) {
        node._bzbDomW.computeSize = () => [node.size?.[0] || DEFAULT_WIDTH, panelH];
        if (node._bzbDomW.options) node._bzbDomW.options.getMinHeight = () => panelH;
    }
    const targetW = Math.max(DEFAULT_WIDTH, Number(node.properties?._bzb_w || 0), node.size?.[0] || DEFAULT_WIDTH);
    const cs = typeof node.computeSize === "function" ? node.computeSize() : [targetW, panelH + 126];
    const totalH = Math.ceil(Math.max(cs[1] || 0, panelH + 126)) + 8;
    if (Math.abs((node.size?.[0] || 0) - targetW) <= 2 && Math.abs((node.size?.[1] || 0) - totalH) <= 2) return;
    node._bzbFixing = true;
    try {
        node.setSize([targetW, totalH]);
    } finally {
        node._bzbFixing = false;
    }
    node.setDirtyCanvas(true, true);
}

function buildBridgeUI(node) {
    const root = document.createElement("div");
    root.className = "bzb-root";
    for (const ev of ["mousedown", "pointerdown", "wheel", "keydown"]) {
        root.addEventListener(ev, (e) => e.stopPropagation());
    }

    root.innerHTML = `
        <div class="bzb-hd">
            <div class="bzb-title">
                <span>槽位快速绑定</span>
                <span class="bzb-badge" data-ref="badge">待接媒体架</span>
            </div>
            <button type="button" class="bzb-btn" data-ref="refreshBtn">刷新槽位</button>
        </div>
        <div class="bzb-card">
            <div class="bzb-row"><span class="bzb-lbl">首帧图像</span><select class="bzb-sel" data-ref="ffSel"></select></div>
            <div class="bzb-row"><span class="bzb-lbl">参考图像</span><select class="bzb-sel" data-ref="refSel"></select></div>
            <div class="bzb-row"><span class="bzb-lbl">引导音频</span><select class="bzb-sel" data-ref="audSel"></select></div>
            <div class="bzb-ft">
                <label class="bzb-chk"><input type="checkbox" data-ref="stripChk"><span>自动剥离 @图片/@音频 标签</span></label>
                <span class="bzb-hint" data-ref="cntHint">通用标准输出</span>
            </div>
        </div>
    `;

    const refs = {};
    root.querySelectorAll("[data-ref]").forEach((el) => { refs[el.dataset.ref] = el; });

    function refreshSlots() {
        const cfg = node._bzbCfg || DEFAULT_CFG;
        const info = readUpstreamRackSlots(node, "refs");
        fillSelect(refs.ffSel, buildSlotOptions(info, "first"), cfg.first_frame_slot);
        fillSelect(refs.refSel, buildSlotOptions(info, "ref"), cfg.ref_image_slot);
        fillSelect(refs.audSel, buildSlotOptions(info, "audio"), cfg.guide_audio_slot);
        refs.stripChk.checked = Boolean(cfg.strip_tags);

        const total = info.images.length + info.videos.length + info.audios.length;
        if (info.connected && total > 0) {
            refs.badge.className = "bzb-badge ok";
            refs.badge.textContent = `已读 ${info.images.length}图/${info.videos.length}视/${info.audios.length}音`;
        } else if (info.connected) {
            refs.badge.className = "bzb-badge";
            refs.badge.textContent = "已接线 · 槽位空";
        } else {
            refs.badge.className = "bzb-badge";
            refs.badge.textContent = "待接媒体架/文案台";
        }
    }

    refs.ffSel.onchange = () => { node._bzbCfg.first_frame_slot = refs.ffSel.value; saveState(node); };
    refs.refSel.onchange = () => { node._bzbCfg.ref_image_slot = refs.refSel.value; saveState(node); };
    refs.audSel.onchange = () => { node._bzbCfg.guide_audio_slot = refs.audSel.value; saveState(node); };
    refs.stripChk.onchange = () => { node._bzbCfg.strip_tags = Boolean(refs.stripChk.checked); saveState(node); };
    refs.refreshBtn.onclick = refreshSlots;

    const host = document.createElement("div");
    host.className = "bzb-host";
    host.appendChild(root);

    const onRackChange = () => refreshSlots();
    window.addEventListener("bz:rack-change", onRackChange);
    node._bzbOnRackChange = onRackChange;

    refreshSlots();
    return { host, root, refreshSlots };
}

function setupBridgeNode(node) {
    pinPortLabels(node);
    hideCfgWidget(node);
    if (!node._bzbCfg) node._bzbCfg = { ...DEFAULT_CFG };

    const ui = buildBridgeUI(node);
    node._bzbUI = ui;

    node._bzbDomW = node.addDOMWidget("rack_bridge_panel", "rack_bridge_panel", ui.host, {
        serialize: false,
        getMinHeight: () => computePanelH(node),
    });
    const wi = node.widgets.indexOf(node._bzbDomW);
    if (wi > 0) node.widgets.splice(0, 0, node.widgets.splice(wi, 1)[0]);

    if (typeof ResizeObserver !== "undefined") {
        node._bzbRo = new ResizeObserver(() => {
            if (node._bzbRaf) cancelAnimationFrame(node._bzbRaf);
            node._bzbRaf = requestAnimationFrame(() => {
                node._bzbRaf = 0;
                syncNodeSize(node);
            });
        });
        node._bzbRo.observe(ui.root);
    }

    node.properties = node.properties || {};
    if (!node.properties._bzb_w) node.properties._bzb_w = DEFAULT_WIDTH;
    syncNodeSize(node);
    requestAnimationFrame(() => {
        ui.refreshSlots();
        syncNodeSize(node);
    });
}

app.registerExtension({
    name: "banzhang.media_rack.bridge",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            setupBridgeNode(this);
            return r;
        };

        const origConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            pinPortLabels(this);
            hideCfgWidget(this);
            restoreState(this, info);
            if (info?.properties?._bzb_w) {
                this.properties = this.properties || {};
                this.properties._bzb_w = info.properties._bzb_w;
            }
            if (this._bzbUI) {
                setTimeout(() => this._bzbUI.refreshSlots(), 60);
            }
            syncNodeSize(this);
            return r;
        };

        const origConn = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = origConn ? origConn.apply(this, arguments) : undefined;
            if (this._bzbUI) setTimeout(() => this._bzbUI.refreshSlots(), 40);
            return r;
        };

        const origResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function (size) {
            if (origResize) origResize.apply(this, arguments);
            if (this._bzbFixing) return;
            const isUserDrag = app.canvas?.resizing_node === this;
            if (isUserDrag) {
                this.properties = this.properties || {};
                this.properties._bzb_w = Math.max(DEFAULT_WIDTH, size[0]);
            } else {
                const wantW = Math.max(DEFAULT_WIDTH, Number(this.properties?._bzb_w || DEFAULT_WIDTH));
                const panelH = computePanelH(this);
                const cs = typeof this.computeSize === "function" ? this.computeSize() : [wantW, panelH + 126];
                const wantH = Math.ceil(Math.max(cs[1] || 0, panelH + 126)) + 8;
                if (Math.abs(size[0] - wantW) > 4 || Math.abs(size[1] - wantH) > 4) {
                    this._bzbFixing = true;
                    try { this.setSize([wantW, wantH]); } finally { this._bzbFixing = false; }
                    this.setDirtyCanvas(true, true);
                }
            }
        };

        const origRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._bzbOnRackChange) {
                window.removeEventListener("bz:rack-change", this._bzbOnRackChange);
                this._bzbOnRackChange = null;
            }
            if (this._bzbRaf) cancelAnimationFrame(this._bzbRaf);
            if (this._bzbRo) {
                this._bzbRo.disconnect();
                this._bzbRo = null;
            }
            return origRemoved ? origRemoved.apply(this, arguments) : undefined;
        };
    },
});
