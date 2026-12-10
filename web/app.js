/* 循证 · DDXPlus 知识表达工作台
   训练在 Python（python-lab/）完成，这里只做浏览器端的精确推理与可视化。 */
(function () {
  "use strict";

  const M = window.MODEL;
  if (!M) { document.body.innerHTML = "<p style='padding:40px'>缺少 model.js，请先运行 scripts/build_data.py</p>"; return; }

  const CODES = M.features.map(f => f.code);
  const FZH = Object.fromEntries(M.features.map(f => [f.code, f.zh]));
  const DISEASES = M.diseases;
  const DZH = Object.fromEntries(DISEASES.map(d => [d.key, d.zh]));
  const DZH_ALL = Object.assign({}, DZH, Object.fromEntries(M.full.diseases.map(d => [d.key, d.zh])));
  const DCOLOR = { urti: "#2b7a6e", bron: "#a9762f", pneu: "#b0453a", flu: "#685a93", sinu: "#6c8a45",
    phar: "#58798a", tbc: "#8a4b2f", bch: "#8a793f", asth: "#4f6f8a", copd: "#7b5a6a" };
  const state = { caseIndex: 0, evidence: {}, alpha: 1, order: "forward", tab: "diagnose" };
  let net = null;
  let lastPosterior = null;

  /* ------------------------------------------------------------- helpers */
  const $ = sel => document.querySelector(sel);
  const el = (tag, cls, html) => { const n = document.createElement(tag); if (cls) n.className = cls; if (html !== undefined) n.innerHTML = html; return n; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const fmtP = p => {
    if (p >= 0.99995) return ">99.99%";
    if (p >= 0.9995) return "99.9%";
    if (p <= 0.00005) return "<0.01%";
    if (p <= 0.0005) return "<0.1%";
    return (p * 100).toFixed(1) + "%";
  };
  const fmtPP = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1) + "pp";
  const fmtPct = p => (p * 100).toFixed(2) + "%";
  const fmtWeight = w => w >= 0.01 ? w.toFixed(4) : w.toExponential(2);
  const valText = v => v === 1 ? "是" : v === 0 ? "否" : "未知";
  const colorAlpha = (hex, a) => {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  };

  /* ------------------------------------------------------------- network */
  function buildNetwork(alpha) {
    const n = DISEASES.length, rows = M.counts.rows;
    const prior = {}, cpt = {};
    DISEASES.forEach(d => {
      prior[d.key] = (M.counts.total[d.key] + alpha) / (rows + alpha * n);
    });
    CODES.forEach(code => {
      cpt[code] = {};
      DISEASES.forEach(d => {
        cpt[code][d.key] = (M.counts.positive[code][d.key] + alpha) / (M.counts.total[d.key] + 2 * alpha);
      });
    });
    return { prior, cpt };
  }

  // 因子：scope 保存列顺序，table 的键用 "|" 连接取值。
  function baseFactors(network) {
    const out = [{ scope: ["D"], table: Object.assign({}, network.prior) }];
    CODES.forEach(code => {
      const table = {};
      DISEASES.forEach(d => {
        table[`${d.key}|0`] = 1 - network.cpt[code][d.key];
        table[`${d.key}|1`] = network.cpt[code][d.key];
      });
      out.push({ scope: ["D", code], table });
    });
    return out;
  }

  function restrict(factor, evidence) {
    const keep = [];
    const fixed = [];
    factor.scope.forEach((name, i) => {
      if (Object.prototype.hasOwnProperty.call(evidence, name)) fixed.push([i, evidence[name]]);
      else keep.push(i);
    });
    if (!fixed.length) return factor;
    const scope = keep.map(i => factor.scope[i]);
    const table = {};
    Object.entries(factor.table).forEach(([key, p]) => {
      const parts = key.split("|");
      if (!fixed.every(([i, v]) => String(parts[i]) === String(v))) return;
      table[keep.map(i => parts[i]).join("|")] = p;
    });
    return { scope, table };
  }

  function multiply(a, b) {
    const common = [];
    a.scope.forEach((name, i) => {
      const j = b.scope.indexOf(name);
      if (j >= 0) common.push([i, j]);
    });
    const extra = b.scope.map((name, j) => name).filter(name => !a.scope.includes(name));
    const extraIdx = extra.map(name => b.scope.indexOf(name));
    const scope = a.scope.concat(extra);
    const table = {};
    Object.entries(a.table).forEach(([ka, pa]) => {
      const av = ka.split("|");
      Object.entries(b.table).forEach(([kb, pb]) => {
        const bv = kb.split("|");
        if (!common.every(([i, j]) => av[i] === bv[j])) return;
        table[av.concat(extraIdx.map(j => bv[j])).join("|")] = pa * pb;
      });
    });
    return { scope, table };
  }

  function sumOut(factor, variable) {
    const idx = factor.scope.indexOf(variable);
    const scope = factor.scope.filter((_, i) => i !== idx);
    const table = {};
    Object.entries(factor.table).forEach(([key, p]) => {
      const parts = key.split("|");
      const next = parts.filter((_, i) => i !== idx).join("|");
      table[next] = (table[next] || 0) + p;
    });
    return { scope, table };
  }

  function infer(network, evidence, order) {
    // 未知证据在 Python 里是“删除键”；浏览器里用 undefined 表示，这里统一剔除。
    const observed = {};
    Object.entries(evidence).forEach(([key, value]) => { if (value !== undefined) observed[key] = value; });
    let factors = baseFactors(network).map(f => restrict(f, observed));
    const hidden = CODES.filter(code => !Object.prototype.hasOwnProperty.call(observed, code));
    const sequence = order === "reverse" ? hidden.slice().reverse() : hidden;
    const trace = [];
    sequence.forEach(variable => {
      const bucket = factors.filter(f => f.scope.includes(variable));
      const product = bucket.reduce((acc, f) => acc ? multiply(acc, f) : f, null);
      const result = sumOut(product, variable);
      trace.push({ variable, inputs: bucket.length, productRows: Object.keys(product.table).length, resultRows: Object.keys(result.table).length });
      factors = factors.filter(f => !f.scope.includes(variable));
      factors.push(result);
    });
    const final = factors.reduce((acc, f) => acc ? multiply(acc, f) : f, null);
    const weights = {};
    let normalizer = 0;
    DISEASES.forEach(d => {
      weights[d.key] = final.table[d.key] || 0;
      normalizer += weights[d.key];
    });
    const posterior = DISEASES.map(d => ({ key: d.key, p: normalizer ? weights[d.key] / normalizer : 0 }))
      .sort((a, b) => b.p - a.p);
    return { posterior, weights, normalizer, trace, hidden: hidden.length, peak: trace.length ? Math.max(...trace.map(t => t.productRows)) : 5 };
  }

  /* ------------------------------------------------------------- render: cases */
  function renderCases() {
    const strip = $("#case-strip");
    strip.innerHTML = "";
    M.cases.forEach((c, i) => {
      const b = el("button", "case-chip" + (i === state.caseIndex ? " active" : ""));
      b.innerHTML = `<span class="cid">CASE ${String(i + 1).padStart(2, "0")}</span>
        <span class="ctag">${c.title}</span>
        <span class="cval">${c.positives} 阳性 · ${DZH[c.bnTop] || c.bnTop}</span>`;
      b.title = `${c.id} · 金标准 ${DZH[c.label]} · 贝叶斯 ${fmtP(c.bnP)}`;
      b.addEventListener("click", () => loadCase(i));
      strip.appendChild(b);
    });
  }

  function loadCase(index) {
    state.caseIndex = index;
    const c = M.cases[index];
    state.evidence = {};
    CODES.forEach(code => { state.evidence[code] = c.x[code]; });
    renderCases();
    renderPatient();
    renderEvidence();
    updateAll();
  }

  function renderPatient() {
    const c = M.cases[state.caseIndex];
    $("#patient").innerHTML = `
      <div class="avatar">${c.sex === "男" ? "♂" : "♀"}</div>
      <div><div class="p-name">${c.age} 岁 · ${c.sex}</div>
      <div class="p-meta">${c.id} · ${c.positives} 项阳性</div></div>
      <div class="p-truth">金标准（仅核对）<b>${DZH[c.label]}</b></div>`;
  }

  function renderEvidence() {
    const list = $("#evidence-list");
    list.innerHTML = "";
    M.features.forEach(f => {
      const v = state.evidence[f.code];
      const row = el("div", "ev-row");
      row.innerHTML = `<span class="ev-name">${f.zh}<em>${f.code}</em></span>
        <span class="seg3">
          <button data-code="${f.code}" data-val="1" class="${v === 1 ? "on-yes" : ""}" title="已观测存在">是</button>
          <button data-code="${f.code}" data-val="0" class="${v === 0 ? "on-no" : ""}" title="已观测不存在">否</button>
          <button data-code="${f.code}" data-val="u" class="${v === undefined ? "on-unk" : ""}" title="未观测">未知</button>
        </span>`;
      list.appendChild(row);
    });
    const observed = CODES.filter(code => state.evidence[code] !== undefined).length;
    $("#observed-count").textContent = `${observed} / 16 已观测`;
  }

  $("#evidence-list").addEventListener("click", e => {
    const btn = e.target.closest("button[data-code]");
    if (!btn) return;
    const code = btn.dataset.code;
    const next = btn.dataset.val === "u" ? undefined : Number(btn.dataset.val);
    state.evidence[code] = next;
    renderEvidence();
    updateAll();
  });

  $("#btn-positive").addEventListener("click", () => {
    CODES.forEach(code => { if (state.evidence[code] === 0) state.evidence[code] = undefined; });
    renderEvidence(); updateAll();
  });
  $("#btn-reset").addEventListener("click", () => loadCase(state.caseIndex));
  $("#btn-random").addEventListener("click", () => loadCase((state.caseIndex + 1) % M.cases.length));

  /* ------------------------------------------------------------- render: posterior */
  function renderPosterior(result) {
    const top = result.posterior[0];
    const priorTop = net.prior[top.key];
    const delta = (top.p - priorTop) * 100;
    $("#top-name").textContent = DZH[top.key];
    $("#top-prob").textContent = fmtP(top.p);
    $("#top-sub").textContent = `训练先验 ${fmtP(priorTop)} · 证据使概率 ${fmtPP(delta)}`;
    const badge = $("#top-badge");
    const truth = M.cases[state.caseIndex].label;
    if (top.key === truth) { badge.textContent = "与金标准一致"; badge.className = "verdict-badge"; }
    else { badge.textContent = "与金标准不一致"; badge.className = "verdict-badge warn"; }

    const list = $("#posterior-list");
    list.innerHTML = "";
    result.posterior.forEach((d, i) => {
      const row = el("div", "post-row" + (i === 0 ? " top" : "") + (d.p < 0.01 ? " dim" : ""));
      row.innerHTML = `<span class="post-label">${DZH[d.key]}</span>
        <span class="post-track"><span class="post-fill" style="width:${Math.max(d.p * 100, 0.7)}%;background:${DCOLOR[d.key]}"></span>
        <span class="post-prior" style="left:${net.prior[d.key] * 100}%" title="训练先验 ${fmtP(net.prior[d.key])}"></span></span>
        <span class="post-value">${fmtP(d.p)}</span>`;
      list.appendChild(row);
    });

    $("#pev").textContent = result.normalizer ? fmtWeight(result.normalizer) : "—";
    $("#obs-foot").textContent = CODES.length - result.hidden;
    $("#hidden-foot").textContent = result.hidden;
    $("#truth").textContent = `测试标签：${DZH[truth]}（未参与推理）`;
  }

  function renderImpact(result) {
    const observed = CODES.filter(code => state.evidence[code] !== undefined);
    const topKey = result.posterior[0].key;
    const items = [];
    const others = DISEASES.filter(d => d.key !== topKey);
    observed.forEach(code => {
      const value = state.evidence[code];
      const pTop = value === 1 ? net.cpt[code][topKey] : 1 - net.cpt[code][topKey];
      const pOther = others.reduce((sum, d) => {
        const p = value === 1 ? net.cpt[code][d.key] : 1 - net.cpt[code][d.key];
        return sum + p;
      }, 0) / others.length;
      const bits = Math.log2(pTop / Math.max(pOther, 1e-12));
      items.push({ code, value, bits });
    });
    items.sort((a, b) => Math.abs(b.bits) - Math.abs(a.bits));
    const box = $("#impact-list");
    box.innerHTML = "";
    items.slice(0, 4).forEach(item => {
      const dir = item.bits >= 0 ? "up" : "down";
      const chip = el("span", "impact " + dir);
      chip.innerHTML = `${FZH[item.code]} ${valText(item.value)} <b>${item.bits >= 0 ? "+" : "−"}${Math.abs(item.bits).toFixed(1)} bit</b>`;
      chip.title = `该证据对“${DZH[topKey]}”的对数似然比：${item.bits.toFixed(2)} bit（正数支持，负数反对）`;
      box.appendChild(chip);
    });
    if (!items.length) box.innerHTML = `<span class="impact">当前没有已观测证据</span>`;
  }

  /* ------------------------------------------------------------- render: graph */
  function renderGraph() {
    const W = 430, C = W / 2, R = 156;
    const ns = "http://www.w3.org/2000/svg";
    let svg = `<svg viewBox="0 0 ${W} ${W}" role="img" aria-label="贝叶斯网络结构图">`;
    const pts = M.features.map((f, i) => {
      const angle = (-90 + i * 360 / M.features.length) * Math.PI / 180;
      return { f, x: C + Math.cos(angle) * R, y: C + Math.sin(angle) * R };
    });
    // 先画边，再画节点，避免线压住文字。
    pts.forEach(p => {
      const v = state.evidence[p.f.code];
      const stroke = v === 1 ? "#0e6a5f" : v === 0 ? "#c9c0ab" : "#d8c79f";
      const dash = v === undefined ? ' stroke-dasharray="3 4"' : "";
      svg += `<line x1="${C}" y1="${C}" x2="${p.x}" y2="${p.y}" stroke="${stroke}" stroke-width="${v === 1 ? 1.6 : 1}" opacity="${v === undefined ? .7 : .9}"${dash}/>`;
    });
    svg += `<circle cx="${C}" cy="${C}" r="34" fill="#1c2b27" stroke="#0e6a5f" stroke-width="3"/>`;
    svg += `<text x="${C}" y="${C - 3}" text-anchor="middle" fill="#f7f3e8" font-family="var(--serif)" font-size="13">疾病</text>`;
    svg += `<text x="${C}" y="${C + 11}" text-anchor="middle" fill="#8fb3a8" font-family="var(--mono)" font-size="8">Disease</text>`;
    pts.forEach(p => {
      const v = state.evidence[p.f.code];
      const fill = v === 1 ? "#0e6a5f" : v === 0 ? "#e9e2d2" : "#fffdf7";
      const stroke = v === 1 ? "#0e6a5f" : v === 0 ? "#b8ae98" : "#c9a85e";
      const mark = v === 1 ? "✓" : v === 0 ? "✕" : "?";
      const ink = v === 1 ? "#fff" : v === 0 ? "#6f7d77" : "#a87a26";
      const dist = Math.hypot(p.x - C, p.y - C) || 1;
      const ux = (p.x - C) / dist, uy = (p.y - C) / dist;
      const lx = p.x + ux * 25, ly = p.y + uy * 22;
      const anchor = ux > 0.18 ? "start" : ux < -0.18 ? "end" : "middle";
      const dy = Math.abs(ux) < 0.18 ? (uy < 0 ? -6 : 10) : 3;
      svg += `<g class="node-hit" data-code="${p.f.code}" tabindex="0" role="button" aria-label="${p.f.zh}，${valText(v)}">
        <circle cx="${p.x}" cy="${p.y}" r="19" fill="transparent"/>
        <circle class="node-core" cx="${p.x}" cy="${p.y}" r="10.5" fill="${fill}" stroke="${stroke}" stroke-width="1.2"${v === undefined ? ' stroke-dasharray="2.5 2.5"' : ""}/>
        <text x="${p.x}" y="${p.y + 3}" text-anchor="middle" font-size="8.5" fill="${ink}" font-family="var(--mono)">${mark}</text>
        <text class="node-label" x="${lx}" y="${ly + dy}" text-anchor="${anchor}">${p.f.zh}</text>
        <text class="node-code" x="${lx}" y="${ly + dy + 10}" text-anchor="${anchor}">${p.f.code}</text>
      </g>`;
    });
    svg += `</svg>`;
    $("#graph").innerHTML = svg;
  }

  $("#graph").addEventListener("click", e => {
    const g = e.target.closest("[data-code]");
    if (!g) return;
    const code = g.dataset.code;
    const v = state.evidence[code];
    state.evidence[code] = v === 1 ? 0 : v === 0 ? undefined : 1;
    renderEvidence(); updateAll();
  });

  /* ------------------------------------------------------------- render: trace */
  function renderTrace(result) {
    const steps = [
      { t: "限制证据，保留未知", d: `17 个 CPT 因子固定 <span class="mono">${CODES.length - result.hidden}</span> 项观测；<span class="mono">${result.hidden}</span> 个未观测变量保留整列，等待求和。` },
      { t: "相乘与消元", d: result.hidden
          ? `按 <span class="mono">${state.order === "reverse" ? "逆序" : "正序"}</span> 依次合并涉及隐藏变量的因子；峰值因子 <span class="mono">${result.peak}</span> 行。`
          : `没有隐藏变量；16 个证据因子与 1 个先验因子在疾病变量上直接相乘，结果 <span class="mono">5</span> 行。` },
      { t: "归一化", d: `未归一化权重之和 <span class="mono">P(E)=${fmtWeight(result.normalizer)}</span>；同除后 5 类后验之和为 1。` },
    ];
    $("#trace").innerHTML = steps.map((s, i) => `
      <div class="trace-step"><span class="trace-num">${i + 1}</span>
      <div><div class="trace-title">${s.t}</div><div class="trace-desc">${s.d}</div></div></div>`).join("");

    let table = `<table><thead><tr><th>疾病</th><th>先验</th><th>权重</th><th>后验</th></tr></thead><tbody>`;
    result.posterior.forEach(d => {
      table += `<tr><td>${DZH[d.key]}</td><td>${fmtP(net.prior[d.key])}</td><td>${fmtWeight(result.weights[d.key])}</td><td>${fmtP(d.p)}</td></tr>`;
    });
    table += `</tbody></table>`;
    $("#trace-table").innerHTML = table;
    $("#peak").textContent = `峰值因子 ${result.peak} 行`;
  }

  /* ------------------------------------------------------------- render: tree */
  function predictTree(node, evidence) {
    const path = [];
    while (node.children) {
      const feature = node.feature;
      const value = evidence[feature];
      const child = node.children[String(value)];
      path.push({ feature, value, fallback: !child });
      if (!child) break;
      node = child;
    }
    const counts = node.counts || {};
    const label = node.label;
    return { node, path, label, counts, n: node.n, confidence: node.n ? (counts[label] || 0) / node.n : 0, fallback: !!(path.length && path[path.length - 1].fallback) };
  }

  function layoutTree(root) {
    const nodes = [];
    const edges = [];
    let leaf = 0;
    let counter = 0;
    const gap = 116, top = 34, level = 108, w = 112, h = 50;

    function walk(node, depth, parent) {
      const id = counter++;
      let x;
      if (node.children) {
        const kids = Object.entries(node.children).map(([val, child]) => {
          const r = walk(child, depth + 1, id);
          edges.push({ from: id, to: r.id, value: val });
          return r;
        });
        x = kids.reduce((sum, k) => sum + k.x, 0) / kids.length;
      } else {
        x = 80 + leaf * gap;
        leaf += 1;
      }
      nodes[id] = { id, node, x, y: top + depth * level, depth, parent };
      node._lid = id;
      return { id, x };
    }
    walk(root, 0, null);
    return { nodes, edges, width: Math.max(1040, 150 + (leaf - 1) * gap + 70), height: top + 4 * level + h + 30, w, h };
  }

  function renderTree() {
    const c = M.cases[state.caseIndex];
    const evidence = Object.assign({}, state.evidence, { age: c.x.age, sex: c.x.sex });
    const result = predictTree(M.tree, evidence);
    const L = layoutTree(M.tree);

    // 沿着当前证据走一遍，记录高亮节点与边（此时 _lid 已就位）。
    const pathNodes = new Set();
    const pathEdges = new Set();
    let cursor = M.tree;
    result.path.forEach(step => {
      const parentId = cursor._lid;
      const val = String(step.value);
      pathNodes.add(parentId);
      const child = cursor.children ? cursor.children[val] : null;
      if (child) {
        pathNodes.add(child._lid);
        pathEdges.add(parentId + "-" + val);
        cursor = child;
      }
    });
    pathNodes.add(result.node._lid);

    let svg = `<svg viewBox="0 0 ${L.width} ${L.height}" role="img" aria-label="ID3 决策树">`;
    L.edges.forEach(e => {
      const a = L.nodes[e.from], b = L.nodes[e.to];
      const x1 = a.x, y1 = a.y + L.h, x2 = b.x, y2 = b.y;
      const mid = y1 + (y2 - y1) / 2;
      const active = pathEdges.has(e.from + "-" + e.value);
      svg += `<path class="tree-edge" d="M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2}" fill="none"
        stroke="${active ? "#0e6a5f" : "#cfc7b6"}" stroke-width="${active ? 2.2 : 1.1}" opacity="${active ? 1 : .8}"/>`;
      svg += `<rect x="${(x1 + x2) / 2 - 9}" y="${mid - 8}" width="18" height="14" rx="3" fill="#fffdf7" stroke="${active ? "#0e6a5f" : "#ded7c6"}" stroke-width=".7"/>`;
      svg += `<text x="${(x1 + x2) / 2}" y="${mid + 2.5}" text-anchor="middle" font-size="8" font-family="var(--mono)" fill="${active ? "#0e6a5f" : "#8b958f"}">${e.value === "0" ? "否" : e.value === "1" ? "是" : e.value}</text>`;
    });
    L.nodes.forEach(n => {
      const node = n.node;
      const active = pathNodes.has(n.id);
      const isLeaf = !node.children;
      const key = node.label;
      const fill = isLeaf ? colorAlpha(DCOLOR[key] || "#888", active ? .2 : .1) : (active ? "#eef7f3" : "#fffdf7");
      const stroke = active ? "#0e6a5f" : (isLeaf ? colorAlpha(DCOLOR[key] || "#888", .45) : "#d8d0be");
      let title, sub;
      if (isLeaf) {
        title = DZH_ALL[key] || key;
        sub = `n=${node.n} · ${Math.round((node.counts[key] || 0) / node.n * 100)}%`;
      } else {
        title = FZH[node.feature] || node.feature;
        sub = `n=${node.n} · Δ${(node.gain || 0).toFixed(2)}`;
      }
      svg += `<g class="tree-node">
        <rect x="${n.x - L.w / 2}" y="${n.y}" width="${L.w}" height="${L.h}" rx="7" fill="${fill}" stroke="${stroke}" stroke-width="${active ? 2 : 1}"/>
        <text x="${n.x}" y="${n.y + 21}" text-anchor="middle" font-size="12" font-weight="600" fill="#1c2b27">${title}</text>
        <text x="${n.x}" y="${n.y + 37}" text-anchor="middle" font-size="8" font-family="var(--mono)" fill="#6f7d77">${sub}</text>
      </g>`;
    });
    svg += `</svg>`;
    $("#tree-canvas").innerHTML = svg;

    // 路径列表
    $("#path-list").innerHTML = result.path.map((step, i) => `
      <div class="path-step${step.fallback ? " fallback" : ""}">
        <span class="idx">${String(i + 1).padStart(2, "0")}</span>
        <b>${FZH[step.feature] || step.feature}</b>
        <span class="val">${valText(step.value)}</span>
      </div>`).join("") + `<div class="path-arrow">↓</div>`;
    const dist = Object.entries(result.counts).sort((a, b) => b[1] - a[1]);
    $("#leaf-box").innerHTML = `
      <span class="lb-label">LEAF / ${result.fallback ? "FALLBACK" : "PREDICTION"}</span>
      <div class="lb-name">${DZH_ALL[result.label]}</div>
      <div class="lb-meta">叶内 ${result.n} 例 · 置信度 ${(result.confidence * 100).toFixed(1)}% ${result.fallback ? "· 未观测，回退多数类" : ""}</div>
      <div class="lb-dist">${dist.map(([k, v]) => `<span style="width:${v / result.n * 100}%;background:${DCOLOR[k]}"></span>`).join("")}</div>`;
    $("#tree-verdict").textContent = `${DZH_ALL[result.label]} · ${(result.confidence * 100).toFixed(1)}%`;
  }

  function renderRules() {
    const table = $("#rules-table");
    table.innerHTML = `<thead><tr><th>IF</th><th>THEN</th><th>覆盖 n</th><th>叶内置信度</th><th>类别分布</th></tr></thead><tbody></tbody>`;
    const tbody = table.querySelector("tbody");
    M.rules.forEach(r => {
      const conds = r.conditions.map(([f, v]) => `<span class="cond-pill${v === 0 ? " no" : ""}">${FZH[f]} = ${valText(v)}</span>`).join("");
      const distMax = Math.max(1, ...DISEASES.map(d => (r.dist && r.dist[d.key]) || 0));
      const dist = DISEASES.map(d => {
        const v = (r.dist && r.dist[d.key]) || 0;
        return `<span style="height:${Math.max(2, v / distMax * 14)}px;background:${DCOLOR[d.key]}" title="${DZH[d.key]} ${v}"></span>`;
      }).join("");
      const tr = el("tr");
      tr.innerHTML = `<td>${conds}</td><td><b>${DZH[r.label]}</b></td><td class="mono">${r.n}</td>
        <td><span class="conf-bar"><i style="width:${r.confidence * 40}px"></i>${(r.confidence * 100).toFixed(1)}%</span></td>
        <td><span class="dist-mini">${dist}</span></td>`;
      tbody.appendChild(tr);
    });
  }

  /* ------------------------------------------------------------- render: eval */
  function renderEval() {
    const bn = M.metrics.bayes, tr = M.metrics.tree;
    $("#kpi-row").innerHTML = `
      <div class="kpi"><div class="k-label">BAYES / ACCURACY</div><div class="k-value">${(bn.accuracy * 100).toFixed(1)}%</div><div class="k-note">17 节点 · 16 证据 · α=1</div></div>
      <div class="kpi"><div class="k-label">ID3 / ACCURACY</div><div class="k-value">${(tr.accuracy * 100).toFixed(1)}%</div><div class="k-note">深度 4 · 9 叶 · 预剪枝</div></div>
      <div class="kpi"><div class="k-label">GAP</div><div class="k-value">+${((bn.accuracy - tr.accuracy) * 100).toFixed(1)}<small style="font-size:12px">pp</small></div><div class="k-note">概率叠加 vs 单一路径</div></div>
      <div class="kpi"><div class="k-label">TRAIN / TEST</div><div class="k-value">4,000<span style="font-size:13px"> / 1,000</span></div><div class="k-note">五类各 800 / 200，留出评估</div></div>`;
    $("#bn-acc").textContent = (bn.accuracy * 100).toFixed(1) + "%";
    $("#tree-acc").textContent = (tr.accuracy * 100).toFixed(1) + "%";
    renderMatrix("#bn-matrix", bn.matrix);
    renderMatrix("#tree-matrix", tr.matrix);
    renderSweep("#depth-table", ["深度", "节点", "叶", "准确率"], M.metrics.depthSweep.map(r => [r.depth, r.nodes, r.leaves, (r.accuracy * 100).toFixed(1) + "%"]));
    renderSweep("#leaf-table", ["minLeaf", "节点", "叶", "准确率"], M.metrics.leafSweep.map(r => [r.minLeaf, r.nodes, r.leaves, (r.accuracy * 100).toFixed(1) + "%"]));
    renderSweep("#alpha-table", ["α", "准确率", "说明"], M.metrics.alphaSweep.map(r => [r.alpha, (r.accuracy * 100).toFixed(2) + "%", r.alpha === 1 ? "默认" : r.alpha < 1 ? "更信数据" : "更强平滑"]));
  }

  function renderMatrix(sel, matrix) {
    const short = { urti: "上感", bron: "支气", pneu: "肺炎", flu: "流感", sinu: "鼻窦" };
    const max = Math.max(...matrix.flat());
    let html = `<table class="matrix"><thead><tr><th></th>${DISEASES.map(d => `<th>${short[d.key]}</th>`).join("")}</tr></thead><tbody>`;
    matrix.forEach((row, i) => {
      html += `<tr><td class="rowhead">${short[DISEASES[i].key]}</td>`;
      row.forEach((v, j) => {
        const a = v / max;
        const fg = a > 0.5 ? "#f7f3e8" : "#1c2b27";
        html += `<td><span class="cell" style="background:${a ? `rgba(14,106,95,${0.08 + a * 0.82})` : "#f4efe2"};color:${fg}">${v}</span></td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    $(sel).innerHTML = html;
  }

  function renderSweep(sel, head, rows) {
    let html = `<table><thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>`;
    rows.forEach(r => { html += `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`; });
    html += `</tbody></table>`;
    $(sel).innerHTML = html;
  }

  /* ------------------------------------------------------------- render: full */
  function renderFull() {
    const F = M.full, tb = F.tbCase;
    $("#full-kpi").innerHTML = `
      <div class="kpi"><div class="k-label">TRAIN ROWS</div><div class="k-value">${Object.values(F.counts).reduce((a, b) => a + b, 0).toLocaleString("en-US")}</div><div class="k-note">完整 train.csv 中 10 类子集</div></div>
      <div class="kpi"><div class="k-label">DISEASES</div><div class="k-value">10</div><div class="k-note">含肺结核 / 支气管扩张 / 哮喘</div></div>
      <div class="kpi"><div class="k-label">EVIDENCES</div><div class="k-value">23</div><div class="k-note">二值症状与风险因素</div></div>
      <div class="kpi"><div class="k-label">HOLDOUT ACCURACY</div><div class="k-value">${(F.metrics.accuracy * 100).toFixed(2)}%</div><div class="k-note">39,087 例 · 10 类</div></div>`;

    $("#full-evidence").innerHTML = F.features.map(f => {
      const on = tb.x[f.code] === 1;
      return `<span class="${on ? "" : "neg"}" title="${f.code}">${f.zh}</span>`;
    }).join("");

    const prior = F.prior;
    $("#full-posterior").innerHTML = tb.posterior.map(([key, p], i) => `
      <div class="post-row${i === 0 ? " top" : ""}${p < 0.01 ? " dim" : ""}">
        <span class="post-label">${DZH_ALL[key] || key}</span>
        <span class="post-track"><span class="post-fill" style="width:${Math.max(p * 100, 0.7)}%;background:${DCOLOR[key] || "#2b7a6e"}"></span>
        <span class="post-prior" style="left:${(prior[key] || 0) * 100}%"></span></span>
        <span class="post-value">${fmtP(p)}</span>
      </div>`).join("");

    const positives = F.features.filter(f => tb.x[f.code] === 1);
    const others = F.diseases.filter(d => d.key !== "tbc");
    const rows = positives.map(f => {
      const p = F.cpt[f.code].tbc;
      const avg = others.reduce((s, d) => s + F.cpt[f.code][d.key], 0) / others.length;
      const ratio = avg > 0 ? p / avg : Infinity;
      return { name: f.zh, p, avg, ratio };
    }).sort((a, b) => b.ratio - a.ratio);
    $("#drivers-table").innerHTML = `<thead><tr><th>证据</th><th>P(E|结核)</th><th>其他类均值</th><th>似然比</th></tr></thead><tbody>${rows.map(r => `
      <tr><td>${r.name}</td><td class="mono">${r.p < 0.001 ? "<0.1%" : fmtP(r.p)}</td>
      <td class="mono">${r.avg < 0.001 ? "<0.1%" : fmtP(r.avg)}</td>
      <td class="mono">${r.ratio > 999 ? ">999×" : r.ratio.toFixed(1) + "×"}</td></tr>`).join("")}</tbody>`;

    const matrix = F.metrics.matrix;
    $("#recall-grid").innerHTML = F.diseases.map((d, i) => {
      const total = matrix[i].reduce((a, b) => a + b, 0);
      const recall = total ? matrix[i][i] / total : 0;
      return `<div class="recall-row"><span>${d.zh}</span>
        <span class="recall-track"><span class="recall-fill" style="width:${recall * 100}%;background:${DCOLOR[d.key] || "#2b7a6e"}"></span></span>
        <span class="rv">${(recall * 100).toFixed(1)}%</span></div>`;
    }).join("");
    const tbIndex = F.diseases.findIndex(d => d.key === "tbc");
    const tbTotal = matrix[tbIndex].reduce((a, b) => a + b, 0);
    $("#tb-recall").textContent = (matrix[tbIndex][tbIndex] / tbTotal * 100).toFixed(1) + "%";
  }

  /* ------------------------------------------------------------- orchestration */
  function updateAll() {
    const result = infer(net, state.evidence, state.order);
    lastPosterior = result;
    renderPosterior(result);
    renderImpact(result);
    renderGraph();
    renderTrace(result);
    renderTree();
  }

  function setTab(tab) {
    state.tab = tab;
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + tab));
    document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
    if (location.hash !== "#" + tab) history.replaceState(null, "", "#" + tab);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  document.querySelectorAll(".tab").forEach(btn => btn.addEventListener("click", () => setTab(btn.dataset.tab)));
  document.querySelectorAll("[data-tab-link]").forEach(a => a.addEventListener("click", e => { e.preventDefault(); setTab(a.dataset.tabLink); }));
  $("#order-toggle").addEventListener("click", e => {
    const b = e.target.closest("button[data-order]");
    if (!b) return;
    state.order = b.dataset.order;
    document.querySelectorAll("#order-toggle button").forEach(x => x.classList.toggle("active", x === b));
    updateAll();
  });
  $("#alpha").addEventListener("input", e => {
    state.alpha = Number(e.target.value);
    $("#alpha-out").textContent = state.alpha.toFixed(1);
    net = buildNetwork(state.alpha);
    updateAll();
  });

  window.addEventListener("hashchange", () => {
    const tab = location.hash.replace("#", "");
    if (["diagnose", "tree", "eval", "full"].includes(tab) && tab !== state.tab) setTab(tab);
  });

  /* ------------------------------------------------------------- init */
  net = buildNetwork(1);
  renderRules();
  renderEval();
  renderFull();
  loadCase(0);
  const hash = location.hash.replace("#", "");
  if (["tree", "eval", "full"].includes(hash)) setTab(hash);
})();
