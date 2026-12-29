import { app } from "../../scripts/app.js";

// ═══════════════════════════════════════════════════════════════════════
//  🎚️ 多 Sigmas 方案切换器 (BanZhang_SigmasSwitcher)
//  视觉风格对齐「🛡️ 多 LoRA 管理器 (实时融合)」：极简暗色高密度行卡片
//  核心交互：单选一键切换 | 行内迷你曲线 | 手风琴数值编辑 | 快捷算法生成
// ═══════════════════════════════════════════════════════════════════════

const NODE_NAME = "BanZhang_SigmasSwitcher";
const PROP_KEY = "banzhang_sigmas_switcher_cfg";
const WIDTH_PROP_KEY = "_bz_sigmas_sw_w";
const MAX_PROFILES = 16;
const MIN_WIDTH = 360;
const PANEL_MARGIN = 4;
const BOTTOM_PAD = 8;

const DEFAULT_STATE = {
    active_id: "p1",
    ensure_zero: true,
    items: [
        {
            id: "p1",
            name: "流匹配 8步 (Shift 2.0)",
            sigmas: "1.0, 0.933, 0.857, 0.769, 0.667, 0.545, 0.4, 0.222, 0.0",
        },
        {
            id: "p2",
            name: "极速 4步",
            sigmas: "1.0, 0.72, 0.42, 0.16, 0.0",
        },
        {
            id: "p3",
            name: "二采精修 2步",
            sigmas: "0.45, 0.18, 0.0",
        },
    ],
};

// ── 样式注入（对齐 js/banzhang_lora_loader.js 的暗色极简卡片体系） ─────────
(function injectCss() {
    const ID = "banzhang-sigmas-switcher-css";
    if (document.getElementById(ID)) return;
    const s = document.createElement("style");
    s.id = ID;
    s.textContent = `
.bzs-wrap{width:100%;box-sizing:border-box;font-family:'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;color:#e8e8e8}
.bzs-inner{width:100%;padding:4px 8px 6px;box-sizing:border-box}
.bzs-bar{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:5px;padding:2px 2px 3px;border-bottom:1px solid rgba(255,255,255,.07);font-size:11.5px}
.bzs-summary{display:flex;align-items:center;gap:5px;min-width:0;overflow:hidden}
.bzs-dot-live{width:7px;height:7px;border-radius:50%;background:#4a9eff;box-shadow:0 0 6px rgba(74,158,255,.7);flex-shrink:0}
.bzs-dot-live.bzs-err{background:#ff6b6b;box-shadow:0 0 6px rgba(255,107,107,.7)}
.bzs-sum-name{color:#e8e8e8;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bzs-sum-meta{color:#8f96a3;font-size:11px;white-space:nowrap;flex-shrink:0}
.bzs-opts{display:flex;align-items:center;gap:4px;flex-shrink:0}
.bzs-pill{border:1px solid #3a3d45;background:#22242a;color:#9aa0aa;border-radius:4px;padding:1px 6px;font-size:11px;cursor:pointer;line-height:17px;user-select:none;font-family:inherit;transition:border-color .12s,color .12s,background .12s}
.bzs-pill:hover{border-color:#4a9eff;color:#dcdcdc}
.bzs-pill.on{border-color:rgba(74,158,255,.75);background:rgba(74,158,255,.16);color:#7cc0ff}
.bzs-list{display:flex;flex-direction:column;gap:4px;margin-bottom:5px}
.bzs-item{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.09);border-radius:6px;transition:border-color .12s,background .12s,opacity .12s}
.bzs-item.bzs-inactive{opacity:.62}
.bzs-item.bzs-inactive:hover{opacity:.96;border-color:rgba(255,255,255,.18)}
.bzs-item.bzs-active{background:rgba(74,158,255,.10);border-color:rgba(74,158,255,.55);opacity:1}
.bzs-row{display:flex;align-items:center;gap:5px;padding:3px 5px;cursor:pointer}
.bzs-radio{width:14px;height:14px;border-radius:50%;border:1.5px solid #59606e;display:flex;align-items:center;justify-content:center;flex-shrink:0;box-sizing:border-box;background:#1c1e24}
.bzs-active .bzs-radio{border-color:#4a9eff}
.bzs-radio-dot{width:6px;height:6px;border-radius:50%;background:transparent}
.bzs-active .bzs-radio-dot{background:#4a9eff}
.bzs-idx{font-size:10.5px;color:#7e8594;min-width:16px;text-align:center;flex-shrink:0;font-family:ui-monospace,Consolas,monospace;user-select:none}
.bzs-active .bzs-idx{color:#7cc0ff}
.bzs-name{flex:1;min-width:60px;background:#22242a;color:#e8e8e8;border:1px solid #3a3d45;border-radius:5px;padding:2px 6px;font-size:12px;outline:none;font-family:inherit}
.bzs-name:focus{border-color:#4a9eff}
.bzs-spark{width:44px;height:18px;flex-shrink:0;display:block;background:#1a1c22;border:1px solid #2e313a;border-radius:4px}
.bzs-badge{font-size:11px;padding:1px 5px;border-radius:4px;background:#22242a;border:1px solid #343842;color:#b8bec9;white-space:nowrap;flex-shrink:0;min-width:34px;text-align:center;user-select:none}
.bzs-active .bzs-badge{border-color:rgba(74,158,255,.45);color:#cfe5ff}
.bzs-badge.bzs-warn{color:#ffb46a;border-color:rgba(255,180,106,.45)}
.bzs-badge.bzs-bad{color:#ff6b6b;border-color:rgba(255,107,107,.5)}
.bzs-ibtn{width:20px;height:20px;line-height:18px;text-align:center;border:none;border-radius:5px;background:transparent;color:#9aa0aa;font-size:13px;cursor:pointer;flex-shrink:0;padding:0;font-family:inherit}
.bzs-ibtn:hover{background:rgba(255,255,255,.09);color:#e8e8e8}
.bzs-ibtn.on{color:#4a9eff;background:rgba(74,158,255,.15)}
.bzs-ibtn.del{color:#ff6b6b;font-size:15px}
.bzs-ibtn.del:hover{background:rgba(255,107,107,.16)}
.bzs-drawer{padding:5px 6px 6px;border-top:1px solid rgba(255,255,255,.07);background:rgba(16,18,23,.45);border-radius:0 0 5px 5px}
.bzs-ta{width:100%;box-sizing:border-box;background:#1c1e24;color:#e8e8e8;border:1px solid #3a3d45;border-radius:5px;padding:5px 7px;font-size:11.5px;line-height:1.45;resize:vertical;min-height:42px;max-height:120px;outline:none;font-family:ui-monospace,Consolas,'Courier New',monospace}
.bzs-ta:focus{border-color:#4a9eff}
.bzs-status{font-size:11px;margin:3px 0 5px;color:#8f96a3;display:flex;align-items:center;justify-content:space-between;gap:6px}
.bzs-status.ok{color:#6ee7b7}
.bzs-status.warn{color:#ffb46a}
.bzs-status.err{color:#ff6b6b}
.bzs-tools{display:flex;flex-wrap:wrap;align-items:center;gap:4px;margin-bottom:4px}
.bzs-tools:last-child{margin-bottom:0}
.bzs-tlabel{font-size:11px;color:#8a8f99;margin-right:2px;user-select:none}
.bzs-step-in{width:42px;background:#22242a;color:#e8e8e8;border:1px solid #3a3d45;border-radius:4px;padding:1px 4px;font-size:11.5px;outline:none;text-align:center}
.bzs-step-in:focus{border-color:#4a9eff}
.bzs-tbtn{border:1px solid #3a3d45;background:#22242a;color:#cfd4dc;border-radius:4px;padding:1px 6px;font-size:11px;line-height:17px;cursor:pointer;font-family:inherit}
.bzs-tbtn:hover{border-color:#4a9eff;color:#4a9eff}
.bzs-foot{display:flex;gap:5px}
.bzs-add{flex:1;text-align:center;padding:3px 0;border:1px dashed #3a3d45;border-radius:6px;color:#9aa0aa;font-size:12px;cursor:pointer;user-select:none;background:rgba(255,255,255,.03);font-family:inherit}
.bzs-add:hover{border-color:#4a9eff;color:#4a9eff}
.bzs-full{color:#e8a13c;font-size:11.5px;text-align:center;padding:3px 0;flex:1}
`;
    document.head.appendChild(s);
})();

// ── 工具函数：解析、格式化与快捷算法生成 ──────────────────────────────────
function genId() {
    return "p" + Math.random().toString(36).slice(2, 8);
}

function cloneDefaultState() {
    return JSON.parse(JSON.stringify(DEFAULT_STATE));
}

function fmtNum(v) {
    if (Math.abs(v) < 1e-6) return "0";
    const s = Number(v).toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
    return s || "0";
}

function parseSigmas(raw, ensureZero) {
    const text = String(raw ?? "").trim();
    if (!text) return { ok: false, error: "数值为空，请填写至少 2 个数字", values: [], effective: [] };

    let tokens = null;
    if (text.startsWith("[") && text.endsWith("]")) {
        try {
            const arr = JSON.parse(text);
            if (Array.isArray(arr)) tokens = arr.map(String);
        } catch {
            tokens = null;
        }
    }
    if (!tokens) {
        const cleaned = text.replace(/^[\[\(]+|[\]\)]+$/g, "");
        tokens = cleaned.split(/[\s,;，；]+/).filter(Boolean);
    }
    if (!tokens.length) {
        return { ok: false, error: "数值为空，请填写至少 2 个数字", values: [], effective: [] };
    }

    const values = [];
    for (let i = 0; i < tokens.length; i++) {
        const n = Number(tokens[i]);
        if (!Number.isFinite(n)) {
            return { ok: false, error: `第 ${i + 1} 项「${tokens[i]}」不是有效数字`, values: [], effective: [] };
        }
        if (n < 0) {
            return { ok: false, error: `第 ${i + 1} 项「${tokens[i]}」不能为负数`, values: [], effective: [] };
        }
        values.push(n);
    }

    const effective = values.slice();
    let autoZero = false;
    if (ensureZero && effective.length > 0 && effective[effective.length - 1] > 1e-6) {
        effective.push(0.0);
        autoZero = true;
    }

    if (effective.length < 2) {
        return { ok: false, error: "至少需要 2 个数值（1 步采样）", values, effective };
    }

    let nonDecreasing = false;
    for (let i = 1; i < effective.length; i++) {
        if (effective[i] > effective[i - 1] + 1e-6) {
            nonDecreasing = true;
            break;
        }
    }

    return {
        ok: true,
        values,
        effective,
        steps: effective.length - 1,
        autoZero,
        nonDecreasing,
        first: effective[0],
        last: effective[effective.length - 1],
    };
}

function generateSigmas(kind, steps) {
    const n = Math.max(1, Math.min(64, Math.round(Number(steps) || 8)));
    const vals = [];
    if (kind === "linear") {
        for (let i = 0; i <= n; i++) vals.push(1 - i / n);
    } else if (kind === "cosine") {
        for (let i = 0; i <= n; i++) vals.push(0.5 * (1 + Math.cos((Math.PI * i) / n)));
    } else if (kind === "shift2" || kind === "shift3") {
        const shift = kind === "shift3" ? 3.0 : 2.0;
        for (let i = 0; i <= n; i++) {
            const t = 1 - i / n;
            vals.push(t <= 0 ? 0 : (shift * t) / (1 + (shift - 1) * t));
        }
    } else if (kind === "karras") {
        // 归一化 Karras (rho=7, s_max=1.0, s_min=0.02)
        const rho = 7.0;
        const sMax = 1.0;
        const sMin = 0.02;
        const maxInv = Math.pow(sMax, 1 / rho);
        const minInv = Math.pow(sMin, 1 / rho);
        for (let i = 0; i < n; i++) {
            const ramp = n === 1 ? 0 : i / (n - 1);
            vals.push(Math.pow(maxInv + ramp * (minInv - maxInv), rho));
        }
        vals.push(0.0);
    }
    return vals.map(fmtNum).join(", ");
}

function renderSparklineSvg(parsed, isActive) {
    const W = 44;
    const H = 18;
    const pad = 2;
    if (!parsed.ok || parsed.effective.length < 2) {
        return `<svg class="bzs-spark" viewBox="0 0 ${W} ${H}"><line x1="6" y1="9" x2="38" y2="9" stroke="#ff6b6b" stroke-width="1.4" stroke-dasharray="3,2"/></svg>`;
    }
    const arr = parsed.effective;
    const maxV = Math.max(...arr, 1e-6);
    const pts = arr.map((v, i) => {
        const x = pad + (i / (arr.length - 1)) * (W - pad * 2);
        const y = H - pad - (v / maxV) * (H - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const stroke = parsed.nonDecreasing ? "#ffb46a" : isActive ? "#4a9eff" : "#7e8796";
    const fill = parsed.nonDecreasing
        ? "rgba(255,180,106,.16)"
        : isActive
            ? "rgba(74,158,255,.22)"
            : "rgba(126,135,150,.12)";
    const polyPts = `${pad},${H - pad} ${pts.join(" ")} ${W - pad},${H - pad}`;
    return `<svg class="bzs-spark" viewBox="0 0 ${W} ${H}"><polygon points="${polyPts}" fill="${fill}"/><polyline points="${pts.join(" ")}" fill="none" stroke="${stroke}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

// ── 状态归一化与双写持久化（widget.value + node.properties） ─────────────────
function normalizeState(raw) {
    let data = raw;
    if (typeof data === "string") {
        try { data = JSON.parse(data); } catch { data = null; }
    }
    if (!data || typeof data !== "object" || !Array.isArray(data.items) || !data.items.length) {
        return cloneDefaultState();
    }
    const items = data.items.slice(0, MAX_PROFILES).map((it, idx) => ({
        id: String(it?.id || `p${idx + 1}`),
        name: String(it?.name || `方案 ${idx + 1}`),
        sigmas: Array.isArray(it?.sigmas) ? it.sigmas.join(", ") : String(it?.sigmas ?? ""),
    }));
    const activeId = items.some((x) => x.id === data.active_id) ? data.active_id : items[0].id;
    return {
        active_id: activeId,
        ensure_zero: data.ensure_zero !== false,
        items,
    };
}

function syncState(node) {
    const json = JSON.stringify(node._bzState);
    const cfgW = node.widgets?.find((w) => w.name === "方案配置");
    if (cfgW) cfgW.value = json;
    node.properties = node.properties || {};
    node.properties[PROP_KEY] = JSON.parse(json);
    node.setDirtyCanvas?.(true, true);
}

// ── 局部更新辅助（输入时不丢光标） ──────────────────────────────────────────
function updateSummaryBar(node) {
    const bar = node._bzSummaryEl;
    if (!bar) return;
    const st = node._bzState;
    const active = st.items.find((x) => x.id === st.active_id) || st.items[0];
    const parsed = parseSigmas(active?.sigmas, st.ensure_zero);
    const dot = bar.querySelector(".bzs-dot-live");
    const nameEl = bar.querySelector(".bzs-sum-name");
    const metaEl = bar.querySelector(".bzs-sum-meta");
    if (dot) dot.classList.toggle("bzs-err", !parsed.ok);
    if (nameEl) nameEl.textContent = active ? active.name : "未选择";
    if (metaEl) {
        if (parsed.ok) {
            metaEl.textContent = `${parsed.steps}步 · ${fmtNum(parsed.first)}→${fmtNum(parsed.last)}`;
        } else {
            metaEl.textContent = "配置无效";
        }
    }
}

function updateRowVisuals(node, itemEl, item) {
    const st = node._bzState;
    const isActive = item.id === st.active_id;
    const parsed = parseSigmas(item.sigmas, st.ensure_zero);

    const sparkBox = itemEl.querySelector(".bzs-spark-slot");
    if (sparkBox) sparkBox.innerHTML = renderSparklineSvg(parsed, isActive);

    const badge = itemEl.querySelector(".bzs-badge");
    if (badge) {
        badge.classList.remove("bzs-warn", "bzs-bad");
        if (!parsed.ok) {
            badge.textContent = "⚠ 无效";
            badge.classList.add("bzs-bad");
            badge.title = parsed.error;
        } else {
            badge.textContent = `${parsed.steps}步`;
            if (parsed.nonDecreasing) badge.classList.add("bzs-warn");
            badge.title = `共 ${parsed.steps} 步 (${parsed.effective.length} 个点)\n序列: ${parsed.effective.map(fmtNum).join(", ")}`;
        }
    }

    const statusEl = itemEl.querySelector(".bzs-status");
    if (statusEl) {
        statusEl.classList.remove("ok", "warn", "err");
        if (!parsed.ok) {
            statusEl.classList.add("err");
            statusEl.textContent = `✕ ${parsed.error}`;
        } else if (parsed.nonDecreasing) {
            statusEl.classList.add("warn");
            statusEl.textContent = `⚠ ${parsed.steps} 步 · ${fmtNum(parsed.first)} → ${fmtNum(parsed.last)}（非单调递减，重启采样可忽略）`;
        } else {
            statusEl.classList.add("ok");
            const zTag = parsed.autoZero ? "（已自动末尾补 0）" : "";
            statusEl.textContent = `✓ ${parsed.steps} 步 · 范围 ${fmtNum(parsed.first)} → ${fmtNum(parsed.last)}${zTag}`;
        }
    }
}

// ── 面板构建 ───────────────────────────────────────────────────────────────
function rebuildPanel(node) {
    const inner = node._bzInner;
    if (!inner) return;
    const st = node._bzState;
    inner.innerHTML = "";

    // 1. 顶部极简摘要 + 全局保护胶囊
    const bar = document.createElement("div");
    bar.className = "bzs-bar";

    const sum = document.createElement("div");
    sum.className = "bzs-summary";
    sum.innerHTML = `<span class="bzs-dot-live"></span><span class="bzs-sum-name"></span><span class="bzs-sum-meta"></span>`;
    node._bzSummaryEl = sum;

    const opts = document.createElement("div");
    opts.className = "bzs-opts";

    const btnZero = document.createElement("button");
    btnZero.type = "button";
    btnZero.className = "bzs-pill" + (st.ensure_zero ? " on" : "");
    btnZero.textContent = "末尾补0";
    btnZero.title = "开启时：若末尾值 > 0 自动追加 0.0 确保完全去噪；做截断/中间段采样时可关闭";
    btnZero.onclick = (e) => {
        e.stopPropagation();
        st.ensure_zero = !st.ensure_zero;
        syncState(node);
        rebuildPanel(node);
    };

    opts.append(btnZero);
    bar.append(sum, opts);
    inner.appendChild(bar);
    updateSummaryBar(node);

    // 2. 方案卡片列表
    const listEl = document.createElement("div");
    listEl.className = "bzs-list";

    st.items.forEach((item, index) => {
        const isActive = item.id === st.active_id;
        const isExpanded = node._bzExpandedId === item.id;

        const card = document.createElement("div");
        card.className = "bzs-item " + (isActive ? "bzs-active" : "bzs-inactive");

        const row = document.createElement("div");
        row.className = "bzs-row";
        row.title = "点击切换到该方案；双击展开/收起数值编辑";
        row.onclick = () => {
            if (st.active_id !== item.id) {
                st.active_id = item.id;
                syncState(node);
                rebuildPanel(node);
            }
        };
        row.ondblclick = (e) => {
            e.stopPropagation();
            node._bzExpandedId = isExpanded ? null : item.id;
            rebuildPanel(node);
        };

        // 单选圆点
        const radio = document.createElement("div");
        radio.className = "bzs-radio";
        radio.innerHTML = `<span class="bzs-radio-dot"></span>`;

        // 序号
        const idxEl = document.createElement("span");
        idxEl.className = "bzs-idx";
        idxEl.textContent = `#${index}`;
        idxEl.title = `方案 #${index}`;

        // 名称输入框
        const nameIn = document.createElement("input");
        nameIn.className = "bzs-name";
        nameIn.type = "text";
        nameIn.value = item.name;
        nameIn.placeholder = "方案名称";
        nameIn.onclick = (e) => e.stopPropagation();
        nameIn.ondblclick = (e) => e.stopPropagation();
        nameIn.oninput = () => {
            item.name = nameIn.value;
            if (item.id === st.active_id) updateSummaryBar(node);
            syncState(node);
        };

        // 迷你折线图
        const sparkSlot = document.createElement("span");
        sparkSlot.className = "bzs-spark-slot";

        // 步数徽标
        const badge = document.createElement("span");
        badge.className = "bzs-badge";

        // 展开编辑按钮
        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "bzs-ibtn" + (isExpanded ? " on" : "");
        editBtn.textContent = isExpanded ? "▴" : "✎";
        editBtn.title = isExpanded ? "收起数值编辑" : "展开编辑 Sigmas 数值";
        editBtn.onclick = (e) => {
            e.stopPropagation();
            node._bzExpandedId = isExpanded ? null : item.id;
            rebuildPanel(node);
        };

        // 删除按钮
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "bzs-ibtn del";
        delBtn.textContent = "×";
        delBtn.title = st.items.length <= 1 ? "至少保留 1 个方案" : "删除该方案";
        delBtn.disabled = st.items.length <= 1;
        if (st.items.length <= 1) delBtn.style.opacity = "0.28";
        delBtn.onclick = (e) => {
            e.stopPropagation();
            if (st.items.length <= 1) return;
            st.items.splice(index, 1);
            if (st.active_id === item.id) {
                st.active_id = st.items[Math.min(index, st.items.length - 1)].id;
            }
            if (node._bzExpandedId === item.id) {
                node._bzExpandedId = null;
            }
            syncState(node);
            rebuildPanel(node);
        };

        row.append(radio, idxEl, nameIn, sparkSlot, badge, editBtn, delBtn);
        card.appendChild(row);

        // 3. 手风琴展开编辑抽屉
        if (isExpanded) {
            const drawer = document.createElement("div");
            drawer.className = "bzs-drawer";
            drawer.onclick = (e) => e.stopPropagation();

            const ta = document.createElement("textarea");
            ta.className = "bzs-ta";
            ta.rows = 2;
            ta.value = item.sigmas;
            ta.placeholder = "输入 Sigmas 数值（支持逗号 / 空格 / 换行 / JSON 数组），例如：1.0, 0.72, 0.42, 0.16, 0.0";
            ta.oninput = () => {
                item.sigmas = ta.value;
                updateRowVisuals(node, card, item);
                if (item.id === st.active_id) updateSummaryBar(node);
                syncState(node);
            };

            const statusEl = document.createElement("div");
            statusEl.className = "bzs-status";

            // 快捷算法生成栏
            const genBar = document.createElement("div");
            genBar.className = "bzs-tools";
            const gLabel = document.createElement("span");
            gLabel.className = "bzs-tlabel";
            gLabel.textContent = "快速生成:";

            const stepIn = document.createElement("input");
            stepIn.className = "bzs-step-in";
            stepIn.type = "number";
            stepIn.min = "1";
            stepIn.max = "64";
            stepIn.step = "1";
            const curParsed = parseSigmas(item.sigmas, st.ensure_zero);
            stepIn.value = String(curParsed.ok ? curParsed.steps : 8);
            stepIn.title = "生成步数（1~64）";

            const makeGenBtn = (label, kind, tip) => {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "bzs-tbtn";
                b.textContent = label;
                b.title = tip;
                b.onclick = () => {
                    const sText = generateSigmas(kind, stepIn.value);
                    item.sigmas = sText;
                    ta.value = sText;
                    updateRowVisuals(node, card, item);
                    if (item.id === st.active_id) updateSummaryBar(node);
                    syncState(node);
                };
                return b;
            };

            genBar.append(
                gLabel,
                stepIn,
                makeGenBtn("Shift2", "shift2", "流匹配 Shift=2.0（H3 / Flux / Wan 通用）"),
                makeGenBtn("Shift3", "shift3", "流匹配 Shift=3.0（高噪段更密）"),
                makeGenBtn("Karras", "karras", "归一化 Karras 曲线（末段更精细）"),
                makeGenBtn("余弦", "cosine", "余弦平滑衰减"),
                makeGenBtn("线性", "linear", "等距线性衰减")
            );

            // 整理与排序工具栏
            const actBar = document.createElement("div");
            actBar.className = "bzs-tools";

            const makeActBtn = (label, tip, fn) => {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "bzs-tbtn";
                b.textContent = label;
                b.title = tip;
                b.onclick = fn;
                return b;
            };

            actBar.append(
                makeActBtn("降序整理", "按从大到小排序并格式化数值", () => {
                    const p = parseSigmas(item.sigmas, false);
                    if (!p.ok) return;
                    const sorted = p.values.slice().sort((a, b) => b - a);
                    item.sigmas = sorted.map(fmtNum).join(", ");
                    ta.value = item.sigmas;
                    updateRowVisuals(node, card, item);
                    if (item.id === st.active_id) updateSummaryBar(node);
                    syncState(node);
                }),
                makeActBtn("末尾归0", "确保末尾以 0.0 结束", () => {
                    const p = parseSigmas(item.sigmas, false);
                    if (!p.ok) return;
                    const arr = p.values.slice();
                    if (arr[arr.length - 1] > 1e-6) arr.push(0.0);
                    item.sigmas = arr.map(fmtNum).join(", ");
                    ta.value = item.sigmas;
                    updateRowVisuals(node, card, item);
                    if (item.id === st.active_id) updateSummaryBar(node);
                    syncState(node);
                }),
                makeActBtn("复制数值", "复制当前 Sigmas 到剪贴板", () => {
                    navigator.clipboard?.writeText(item.sigmas).catch(() => {});
                }),
                makeActBtn("↑", "上移方案顺序", () => {
                    if (index <= 0) return;
                    const tmp = st.items[index - 1];
                    st.items[index - 1] = st.items[index];
                    st.items[index] = tmp;
                    syncState(node);
                    rebuildPanel(node);
                }),
                makeActBtn("↓", "下移方案顺序", () => {
                    if (index >= st.items.length - 1) return;
                    const tmp = st.items[index + 1];
                    st.items[index + 1] = st.items[index];
                    st.items[index] = tmp;
                    syncState(node);
                    rebuildPanel(node);
                })
            );

            drawer.append(ta, statusEl, genBar, actBar);
            card.appendChild(drawer);
        }

        updateRowVisuals(node, card, item);
        listEl.appendChild(card);
    });

    inner.appendChild(listEl);

    // 4. 底部操作栏（复刻多 LoRA 管理器虚线添加按钮）
    const foot = document.createElement("div");
    foot.className = "bzs-foot";

    if (st.items.length >= MAX_PROFILES) {
        const full = document.createElement("div");
        full.className = "bzs-full";
        full.textContent = `最多 ${MAX_PROFILES} 套方案，请先删除再添加`;
        foot.appendChild(full);
    } else {
        const addBtn = document.createElement("button");
        addBtn.type = "button";
        addBtn.className = "bzs-add";
        addBtn.textContent = "＋ 添加 Sigmas 方案";
        addBtn.onclick = (e) => {
            e.stopPropagation();
            const created = {
                id: genId(),
                name: `自定义方案 ${st.items.length + 1}`,
                sigmas: generateSigmas("shift2", 8),
            };
            st.items.push(created);
            st.active_id = created.id;
            node._bzExpandedId = created.id;
            syncState(node);
            rebuildPanel(node);
        };

        foot.append(addBtn);
    }

    inner.appendChild(foot);
    node._bzFitPanel?.();
}

// ── 隐藏原生 widget（不改 type，遵守铁律） ─────────────────────────────────
function hideNativeWidgets(node) {
    const cfg = node.widgets?.find((w) => w.name === "方案配置");
    if (cfg) {
        cfg.hidden = true;
        cfg.computeSize = () => [0, -4];
        cfg.draw = () => {};
        cfg.mouse = () => {};
        cfg.serializeValue = () => JSON.stringify(node._bzState || cloneDefaultState());
    }
}

// ── 双通道高度贴合 + onResize 宽度真值守卫（防 Alt 复制缩宽） ──────────────
function setupPanel(node) {
    hideNativeWidgets(node);

    node._bzState = node._bzState || cloneDefaultState();
    node._bzExpandedId = null;
    node._bzPanelH = 160;
    node._bz_fixingW = false;

    const wrap = document.createElement("div");
    wrap.className = "bzs-wrap";
    wrap.addEventListener("mousedown", (e) => e.stopPropagation());
    wrap.addEventListener("keydown", (e) => e.stopPropagation());

    const inner = document.createElement("div");
    inner.className = "bzs-inner";
    wrap.appendChild(inner);

    node._bzWrap = wrap;
    node._bzInner = inner;

    const domW = node.addDOMWidget("sigmas_switcher_panel", "sigmas_switcher_panel", wrap, {
        serialize: false,
        margin: PANEL_MARGIN,
        getMinHeight: () => node._bzPanelH,
        getMaxHeight: () => node._bzPanelH,
        getHeight: () => node._bzPanelH,
    });
    node._bzDomW = domW;

    // 面板移到 widgets[0]，紧跟端口下方
    const wi = node.widgets.indexOf(domW);
    if (wi > 0) node.widgets.splice(0, 0, node.widgets.splice(wi, 1)[0]);

    const declareSize = () => {
        const pad = 2 * (domW.margin ?? PANEL_MARGIN) - 4;
        domW.computeSize = () => [node.size[0], node._bzPanelH + pad];
        domW.computeLayoutSize = () => ({
            minHeight: node._bzPanelH + pad,
            maxHeight: node._bzPanelH + pad,
            minWidth: 0,
        });
    };

    const getSavedWidth = () => {
        const w = Number(node.properties?.[WIDTH_PROP_KEY]);
        return Number.isFinite(w) && w >= MIN_WIDTH ? w : Math.max(MIN_WIDTH, node.size?.[0] || MIN_WIDTH);
    };

    const fit = () => {
        if (!node._bzInner || !node._bzDomW || node.flags?.collapsed) return;
        const measured = Math.max(node._bzInner.offsetHeight | 0, node._bzInner.scrollHeight | 0);
        if (measured > 20) node._bzPanelH = measured;
        declareSize();

        let cs = [0, 0];
        try { cs = node.computeSize() || [0, 0]; } catch {}
        const m = domW.margin ?? PANEL_MARGIN;
        const byDom = (domW.y || 0) + m + node._bzPanelH + m + BOTTOM_PAD;
        const needH = Math.ceil(Math.max(cs[1] || 0, byDom));
        const targetW = Math.max(MIN_WIDTH, getSavedWidth(), cs[0] || 0);

        if (
            Math.abs((node.size?.[1] || 0) - needH) > 2 ||
            Math.abs((node.size?.[0] || 0) - targetW) > 1
        ) {
            node._bz_fixingW = true;
            try {
                node.setSize([targetW, needH]);
            } finally {
                node._bz_fixingW = false;
            }
            node.setDirtyCanvas?.(true, true);
        }
    };

    node._bzFitPanel = () => {
        fit();
        requestAnimationFrame(fit);
        setTimeout(fit, 80);
    };

    if (typeof ResizeObserver !== "undefined") {
        node._bzRO = new ResizeObserver(fit);
        node._bzRO.observe(inner);
    }

    // onResize 宽度真值守卫：区分「用户亲手拖边角」vs「Vue 默认布局覆盖 / Alt 复制」
    const prevResize = node.onResize;
    node.onResize = function (size) {
        prevResize?.apply(this, arguments);
        if (this._bz_fixingW || this.flags?.collapsed) return;

        const isUserDragging = app.canvas?.resizing_node === this;
        const curW = Math.max(MIN_WIDTH, Math.round(size?.[0] ?? this.size?.[0] ?? MIN_WIDTH));

        if (isUserDragging) {
            this.properties = this.properties || {};
            this.properties[WIDTH_PROP_KEY] = curW;
            fit();
            return;
        }

        const savedW = Number(this.properties?.[WIDTH_PROP_KEY]);
        if (Number.isFinite(savedW) && savedW >= MIN_WIDTH && Math.abs(curW - savedW) > 2) {
            this._bz_fixingW = true;
            try {
                this.setSize([savedW, this.size?.[1] || 180]);
            } finally {
                this._bz_fixingW = false;
            }
        }
        fit();
    };

    const prevRemoved = node.onRemoved;
    node.onRemoved = function () {
        if (this._bzRO) {
            this._bzRO.disconnect();
            this._bzRO = null;
        }
        prevRemoved?.apply(this, arguments);
    };

    node.properties = node.properties || {};
    if (!Number.isFinite(Number(node.properties[WIDTH_PROP_KEY]))) {
        node.properties[WIDTH_PROP_KEY] = Math.max(MIN_WIDTH, 400);
    }

    declareSize();
    rebuildPanel(node);
    syncState(node);
}

// ── 注册扩展 ───────────────────────────────────────────────────────────────
app.registerExtension({
    name: "banzhang.sigmas.switcher",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            origCreated?.apply(this, arguments);
            setupPanel(this);
        };

        const origConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            origConfigure?.apply(this, arguments);
            const raw =
                info?.properties?.[PROP_KEY] ??
                info?.widgets_values_named?.["方案配置"] ??
                (Array.isArray(info?.widgets_values) ? info.widgets_values[0] : null);
            this._bzState = normalizeState(raw);
            if (Number.isFinite(Number(info?.properties?.[WIDTH_PROP_KEY]))) {
                this.properties = this.properties || {};
                this.properties[WIDTH_PROP_KEY] = Number(info.properties[WIDTH_PROP_KEY]);
            }
            hideNativeWidgets(this);
            rebuildPanel(this);
            syncState(this);
        };
    },
});
