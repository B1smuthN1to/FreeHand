// Subagent navigation, recursive tree drawer, inline spawn cards, and sidebar tree sync.
"use strict";
(() => {
  const TOOL_NAMES = new Set(["spawn_subagent", "list_subagents", "wait_subagent", "stop_subagent"]);
  const cache = new Map();       // root_id or session_id -> tree payload
  const expanded = new Set();    // root session IDs expanded in the sidebar
  const pending = new Map();     // sid -> in-flight promise
  let refreshTimer = 0;
  let clockTimer = 0;
  let lastSession = null;

  const zh = () => document.documentElement.lang === "zh-CN";
  const tr = (en, cn) => (zh() && cn ? cn : en);

  const shortClock = (since) => {
    const t = Math.max(0, Math.floor(Date.now() / 1000 - since));
    const pad = (n) => String(n).padStart(2, "0");
    return t < 60 ? `${t}s` : t < 3600 ? `${Math.floor(t / 60)}:${pad(t % 60)}`
      : `${Math.floor(t / 3600)}:${pad(Math.floor(t / 60) % 60)}:${pad(t % 60)}`;
  };

  const statusKind = (node) => {
    if (!node) return "idle";
    if (node.busy || node.status === "running") return "working";
    if (["error", "failed", "interrupted", "timeout"].includes(node.status)) return "failed";
    if (["replied", "done"].includes(node.status)) return "done";
    return "idle";
  };

  const statusLabel = (node) => {
    const st = node?.busy ? "running" : (node?.status || "idle");
    return ({
      running: tr("Running", "运行中"),
      replied: tr("Done", "已完成"),
      done: tr("Done", "已完成"),
      error: tr("Failed", "失败"),
      failed: tr("Failed", "失败"),
      interrupted: tr("Stopped", "已停止"),
      timeout: tr("Timed out", "超时"),
      idle: tr("Idle", "空闲"),
    })[st] || st.replace(/_/g, " ");
  };

  const previewText = (item) => {
    if (!item) return "";
    if (item.last_turn?.text) return String(item.last_turn.text);
    if (item.busy && item.doing) {
      return String(item.doing.label || item.doing.text || item.doing.kind || tr("Working…", "运行中…"));
    }
    return "";
  };

  const flattenTree = (node, out = new Map()) => {
    if (!node || !node.id) return out;
    out.set(node.id, node);
    for (const child of node.children || []) flattenTree(child, out);
    return out;
  };

  const storeTree = (data) => {
    if (!data) return;
    if (data.root_id) cache.set(data.root_id, data);
    if (data.session_id) cache.set(data.session_id, data);
    if (data.tree) {
      for (const id of flattenTree(data.tree).keys()) cache.set(id, data);
    }
  };

  const currentTree = (sid = view.session) => (sid ? cache.get(sid) || null : null);

  const nodeById = (id, sid = view.session) => {
    const data = currentTree(sid) || cache.get(id);
    if (!data?.tree) return null;
    return flattenTree(data.tree).get(id) || null;
  };

  const makeDot = (kind) => {
    const dot = el("span", `sub-dot ${kind}`);
    if (kind === "working") dot.style.animationDelay = `-${(Date.now() % 5200) / 1000}s`;
    dot.setAttribute("role", "img");
    dot.setAttribute("aria-label", statusLabel({ status: kind === "working" ? "running" : kind }));
    return dot;
  };

  // ---- header button + ancestor breadcrumb ------------------------------------------------------------------------
  const headerBtn = el("button", "subagents-chip");
  headerBtn.id = "subagents-btn";
  headerBtn.type = "button";
  headerBtn.hidden = true;
  headerBtn.addEventListener("click", () => {
    if (view.drawer === "subagents") closeDrawer();
    else openDrawerView();
  });
  const headTools = document.querySelector("#head .head-tools");
  if (headTools) headTools.before(headerBtn);

  async function navigate(id, { preserveDrawer = false } = {}) {
    if (!id || id === view.session) return;
    await guard(openSession)(id);
    if (preserveDrawer) openDrawerView();
  }

  function drawHeader() {
    const st = view.state;
    const counts = st?.subagent_counts || currentTree()?.counts || { total: 0, running: 0, failed: 0 };
    const ancestors = Array.isArray(st?.ancestors) ? st.ancestors : [];
    const rootTree = currentTree()?.tree;
    const rootTotal = rootTree?.subagent_counts?.total ?? counts.total ?? 0;
    const rootRunning = rootTree?.subagent_counts?.running ?? counts.running ?? 0;
    const showBtn = Boolean(st && (rootTotal > 0 || ancestors.length > 0));
    headerBtn.hidden = !showBtn;
    if (showBtn) {
      headerBtn.replaceChildren();
      if (rootRunning > 0) headerBtn.append(makeDot("working"));
      else headerBtn.append(icon("agents"));
      const countText = rootRunning > 0
        ? `${rootRunning}/${rootTotal}`
        : (rootTotal === 1 ? tr("1 subagent", "1 个子代理") : tr(`${rootTotal} subagents`, `${rootTotal} 个子代理`));
      headerBtn.append(el("span", "", countText));
      headerBtn.classList.toggle("active", view.drawer === "subagents");
      headerBtn.setAttribute("aria-pressed", String(view.drawer === "subagents"));
      headerBtn.title = tr("Browse subagent tree and live previews", "浏览子代理树与最新回复预览");
    }

    const crumb = $("crumb");
    if (!crumb) return;
    if (ancestors.length > 0) {
      crumb.classList.add("subagent-crumbs");
      crumb.classList.remove("raw");
      crumb.replaceChildren();
      for (const anc of ancestors) {
        const link = el("button", "crumb-link", anc.title || anc.id);
        link.type = "button";
        link.title = tr(`Open ${anc.title || anc.id}`, `打开 ${anc.title || anc.id}`);
        link.addEventListener("click", () => navigate(anc.id));
        crumb.append(link, el("span", "crumb-sep", "›"));
      }
      const badge = el("span", "subagent-depth", ancestors.length > 1
        ? tr(`Subagent · L${ancestors.length}`, `子代理 · L${ancestors.length}`)
        : tr("Subagent", "子代理"));
      crumb.append(badge);
    } else {
      crumb.classList.remove("subagent-crumbs");
    }
  }

  // ---- fetching + live sync ---------------------------------------------------------------------------------------
  async function loadTree(sid, { force = false } = {}) {
    if (!sid) return null;
    if (!force && pending.has(sid)) return pending.get(sid);
    const req = api(`/api/sessions/${sid}/subagents`)
      .then((data) => {
        storeTree(data);
        if (data.root_id && data.ancestors?.length) expanded.add(data.root_id);
        if (sid === view.session) {
          if (data.usage && view.state && view.state.id === sid) {
            view.state = { ...view.state, usage: data.usage };
            if (typeof drawMeter === "function") drawMeter();
          }
          drawHeader();
          syncInlineCards();
          if (view.drawer === "subagents") drawDrawer();
        }
        drawSidebarTrees();
        return data;
      })
      .catch(() => null)
      .finally(() => {
        if (pending.get(sid) === req) pending.delete(sid);
      });
    pending.set(sid, req);
    return req;
  }

  function invalidate(sid = view.session) {
    if (!sid) return;
    clearTimeout(refreshTimer);
    refreshTimer = setTimeout(() => {
      loadTree(sid, { force: true });
    }, 100);
  }

  function onSessionOpened(data) {
    const sid = data?.state?.id;
    if (!sid) return;
    if (lastSession !== sid) {
      lastSession = sid;
      if (data.state?.ancestors?.length) {
        expanded.add(data.state.ancestors[0].id);
      }
    }
    drawHeader();
    if (data.state?.subagent_counts?.total > 0 || data.state?.ancestors?.length > 0 || data.state?.subagent) {
      loadTree(sid, { force: true });
    }
  }

  function onEvent(ev) {
    if (!ev) return;
    if (ev.type === "subagents_changed") {
      if (view.state) {
        const patch = {};
        if (ev.counts && (!ev.source || ev.source !== view.session || ev.counts.total >= 0)) {
          patch.subagent_counts = ev.counts;
        }
        if (ev.usage) patch.usage = ev.usage;
        if (Object.keys(patch).length) view.state = { ...view.state, ...patch };
      }
      if (typeof drawMeter === "function") drawMeter();
      if (typeof refreshContextDrawer === "function") refreshContextDrawer();
      invalidate(view.session);
      if (typeof pollOverview === "function") pollOverview(true);
    } else if (ev.type === "idle" || ev.type === "turn_end") {
      if (view.state?.subagent_counts?.total > 0 || view.state?.ancestors?.length > 0) {
        invalidate(view.session);
      }
    }
  }

  // ---- drawer: recursive tree explorer ----------------------------------------------------------------------------
  function stopSubagent(targetId, includeDescendants = true) {
    const owner = currentTree()?.root_id || view.session || targetId;
    return api(`/api/sessions/${owner}/subagents/stop`, {
      id: targetId,
      include_descendants: includeDescendants,
    }).then(() => {
      invalidate(view.session || owner);
      if (typeof pollOverview === "function") pollOverview(true);
    });
  }

  function treeNodeEl(node, { depth = 0, compact = false, preserveDrawer = true } = {}) {
    const wrap = el("div", `sub-tree-item${compact ? " compact" : ""}`);
    const row = el("div", `sub-node${node.id === view.session ? " current" : ""}`);
    row.setAttribute("role", "button");
    row.tabIndex = 0;
    if (node.id === view.session) row.setAttribute("aria-current", "page");
    row.dataset.subagentNode = node.id;

    const kind = statusKind(node);
    const head = el("div", "sub-node-head");
    const title = el("span", "sub-node-title", node.title || node.id);
    const side = el("span", "sub-node-side");
    if (node.busy && node.since) {
      const clock = el("span", "sub-clock", shortClock(node.since));
      clock.dataset.since = String(node.since);
      side.append(clock);
    } else if (node.depth === 0) {
      side.append(el("span", "sub-pill", tr("Root", "主会话")));
    } else {
      side.append(el("span", `sub-status ${kind}`, statusLabel(node)));
    }
    head.append(makeDot(kind), title, side);

    const metaParts = [];
    if (node.model && typeof modelLabel === "function") metaParts.push(modelLabel(node.model));
    if (node.turns) metaParts.push(plural(node.turns, "turn"));
    if (node.context_tokens) {
      metaParts.push(node.context_window ? `${tokens(node.context_tokens)}/${tokens(node.context_window)}`
        : `${tokens(node.context_tokens)} ctx`);
    }
    if (node.cost != null && node.cost > 0) {
      metaParts.push(node.cost < 0.01 ? `$${node.cost.toFixed(4)}` : `$${node.cost.toFixed(2)}`);
    }
    const descCount = node.subagent_counts?.total || 0;
    if (descCount > 0) {
      const running = node.subagent_counts?.running || 0;
      metaParts.push(running > 0
        ? tr(`${running}/${descCount} child running`, `${running}/${descCount} 子代理运行中`)
        : tr(`${descCount} child`, `${descCount} 个子代理`));
    }
    const meta = metaParts.length && !compact ? el("div", "sub-node-meta", metaParts.join(" · ")) : null;

    const preview = previewText(node);
    const prevEl = preview ? el("div", `sub-node-preview ${kind}`, preview) : null;

    const body = el("div", "sub-node-body");
    body.append(head);
    if (meta) body.append(meta);
    if (prevEl) body.append(prevEl);
    row.append(body);

    if (node.busy && !compact) {
      const stop = el("button", "icon sub-stop");
      stop.type = "button";
      stop.title = tr("Stop subagent", "停止子代理");
      stop.setAttribute("aria-label", stop.title);
      stop.append(icon("stop"));
      stop.addEventListener("click", guard(async (event) => {
        event.stopPropagation();
        stop.disabled = true;
        await stopSubagent(node.id, true);
      }));
      row.append(stop);
    }

    const go = () => navigate(node.id, { preserveDrawer });
    row.addEventListener("click", (event) => {
      if (!event.target.closest("button")) go();
    });
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        go();
      }
    });

    wrap.append(row);
    if (Array.isArray(node.children) && node.children.length > 0) {
      const kids = el("div", "sub-children");
      for (const child of node.children) {
        kids.append(treeNodeEl(child, { depth: depth + 1, compact, preserveDrawer }));
      }
      wrap.append(kids);
    }
    return wrap;
  }

  function startClock() {
    if (clockTimer) return;
    clockTimer = setInterval(() => {
      if (view.drawer !== "subagents") {
        clearInterval(clockTimer);
        clockTimer = 0;
        return;
      }
      for (const node of $("drawer-body").querySelectorAll(".sub-clock[data-since]")) {
        node.textContent = shortClock(Number(node.dataset.since));
      }
    }, 1000);
  }

  function drawDrawer() {
    const data = currentTree();
    const tools = [];
    const refresh = el("button", "icon");
    refresh.type = "button";
    refresh.title = tr("Refresh subagents", "刷新子代理");
    refresh.setAttribute("aria-label", refresh.title);
    refresh.append(icon("refresh"));
    refresh.addEventListener("click", () => loadTree(view.session, { force: true }));
    tools.push(refresh);

    const rootRunning = data?.tree?.subagent_counts?.running || 0;
    if (rootRunning > 0 && data?.root_id) {
      const stopAll = el("button", "quiet", tr("Stop all", "全部停止"));
      stopAll.type = "button";
      stopAll.addEventListener("click", guard(async () => {
        stopAll.disabled = true;
        await stopSubagent("", true);
      }));
      tools.push(stopAll);
    }

    const wrap = el("div", "sub-drawer");
    if (!data) {
      wrap.append(el("div", "empty", tr("Loading subagents…", "正在加载子代理…")));
    } else if (!data.tree || (!data.tree.children?.length && !data.ancestors?.length)) {
      wrap.append(panelEmpty("agents", tr("No subagents yet", "暂无子代理"),
        tr("Subagents spawned by this session or its children appear here with live previews.",
          "此会话或其子代理派生的子代理及最新预览会显示在这里。")));
    } else {
      const counts = data.tree.subagent_counts || { total: 0, running: 0, failed: 0 };
      const summary = el("div", "sub-summary", [
        tr(`${counts.total} total`, `共 ${counts.total} 个`),
        counts.running ? tr(`${counts.running} running`, `${counts.running} 个运行中`) : "",
        counts.failed ? tr(`${counts.failed} failed`, `${counts.failed} 个失败`) : "",
      ].filter(Boolean).join(" · "));
      wrap.append(summary, treeNodeEl(data.tree, { preserveDrawer: true }));
    }
    const scrollTop = view.drawer === "subagents" ? $("drawer-body").scrollTop : 0;
    openDrawer("subagents", tr("Subagents", "子代理"), tools, [wrap]);
    $("drawer-body").scrollTop = scrollTop;
    if (rootRunning > 0) startClock();
  }

  function openDrawerView() {
    drawDrawer();
    if (view.session) loadTree(view.session, { force: true });
  }

  // ---- inline tool cards in #log ----------------------------------------------------------------------------------
  function buildTool(name, args) {
    const box = step("tool", "running subagent-step");
    const run = box.parentNode;
    if (!run.classList.contains("cmds")) {
      run.classList.add("cmds");
      run.open = true;
    }
    const summary = el("summary");
    const title = name === "spawn_subagent"
      ? (args?.title || String(args?.task || "").split("\n")[0].slice(0, 72) || tr("Subagent", "子代理"))
      : name === "wait_subagent" ? tr("Wait for subagent", "等待子代理")
      : name === "stop_subagent" ? tr("Stop subagent", "停止子代理")
      : tr("List subagents", "查看子代理");
    const labelWrap = el("span", "cmd description sub-tool-label");
    labelWrap.append(icon("agents"), el("span", "sub-tool-title", title));
    const status = el("span", "status", "running");
    summary.append(labelWrap, status);
    box.append(summary);

    const card = el("div", "sub-inline-card");
    const cardHead = el("div", "sub-inline-head");
    const cardPreview = el("div", "sub-inline-preview");
    const cardMeta = el("div", "sub-inline-meta");
    card.append(cardHead, cardPreview, cardMeta);
    card.hidden = true;
    box.append(card);

    const output = el("pre", "tool-output");
    output.tabIndex = 0;
    output.setAttribute("aria-label", "Subagent tool output");
    box.append(output);
    box.open = false;

    return {
      box, output, status, args, name, subagentTool: true, card, cardHead, cardPreview, cardMeta,
      labelWrap, command: title, started: Date.now(), at: view.clock, live: "",
    };
  }

  function fillCard(box, result) {
    if (!box) return;
    const card = box.querySelector(".sub-inline-card");
    if (!card) return;
    const targetId = result?.id || box.dataset.subagentId || "";
    const live = targetId ? nodeById(targetId) : null;
    const merged = live ? { ...result, ...live } : result;
    if (!merged || (!targetId && box.dataset.subagentTool !== "list_subagents")) {
      card.hidden = true;
      return;
    }
    if (targetId) box.dataset.subagentId = targetId;
    card.hidden = false;
    const head = card.querySelector(".sub-inline-head");
    const prev = card.querySelector(".sub-inline-preview");
    const meta = card.querySelector(".sub-inline-meta");

    head.replaceChildren();
    if (targetId) {
      const kind = statusKind(merged);
      head.append(makeDot(kind), el("span", "sub-inline-title", merged.title || targetId));
      const openBtn = el("button", "sub-open-btn", tr("Open →", "打开 →"));
      openBtn.type = "button";
      openBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        navigate(targetId);
      });
      head.append(openBtn);
      const statusEl = box.querySelector(":scope > summary .status");
      if (statusEl) statusEl.textContent = statusLabel(merged);
      box.classList.toggle("running", Boolean(merged.busy));
      box.classList.toggle("failed", kind === "failed");
    } else if (Array.isArray(merged.subagents)) {
      head.append(el("span", "sub-inline-title", tr("Subagents snapshot", "子代理快照")));
    }

    const preview = previewText(merged) || (merged.reply ? String(merged.reply).slice(0, 220) : "");
    prev.textContent = preview;
    prev.hidden = !preview;

    const parts = [];
    if (merged.model && typeof modelLabel === "function") parts.push(modelLabel(merged.model));
    if (merged.depth) parts.push(`L${merged.depth}`);
    const desc = merged.subagent_counts?.total || (Array.isArray(merged.children) ? merged.children.length : 0);
    if (desc > 0) {
      const running = merged.subagent_counts?.running || 0;
      parts.push(running > 0
        ? tr(`↳ ${running}/${desc} subagents running`, `↳ ${running}/${desc} 个子代理运行中`)
        : tr(`↳ ${desc} subagents`, `↳ ${desc} 个子代理`));
    }
    meta.textContent = parts.join(" · ");
    meta.hidden = !parts.length;
  }

  function finishTool(tool, data) {
    tool.box.dataset.subagentTool = tool.name;
    tool.box.classList.remove("running");
    const stopped = data.status === "stopped";
    tool.box.classList.toggle("stopped", stopped);
    tool.box.classList.toggle("failed", data.ok === false && !stopped);
    tool.status.textContent = data.status || "";
    const parsed = data.subagent_result || null;
    if (parsed && (tool.name === "spawn_subagent" || tool.name === "wait_subagent" || tool.name === "stop_subagent")) {
      const id = parsed.id || tool.args?.id || "";
      if (id) tool.box.dataset.subagentId = id;
      fillCard(tool.box, parsed);
      tool.box.open = data.ok === false;
      if (data.ok !== false && !view.replaying) {
        invalidate(view.session);
      }
    } else if (parsed && tool.name === "list_subagents") {
      fillCard(tool.box, parsed);
      tool.box.open = data.ok === false;
    } else if (data.ok === false) {
      tool.box.open = true;
    }
    tool.output.textContent = data.output || (data.done === false ? "" : "(no output)");
  }

  function syncInlineCards() {
    for (const box of log.querySelectorAll(".subagent-step[data-subagent-id]")) {
      const id = box.dataset.subagentId;
      const node = nodeById(id);
      if (node) fillCard(box, node);
    }
  }

  // ---- sidebar expandable subagent trees --------------------------------------------------------------------------
  function decorateSidebarRow(row, s) {
    const preview = previewText(s);
    if (preview) {
      const line = el("span", "preview", preview);
      line.title = preview;
      row.append(line);
    }
    const counts = s.subagent_counts;
    if (counts && counts.total > 0) {
      const wrap = el("div", "sub-row-group");
      wrap.dataset.rootSession = s.id;
      const toggle = el("button", `sub-badge${counts.running > 0 ? " running" : ""}`);
      toggle.type = "button";
      const isOpen = expanded.has(s.id);
      toggle.setAttribute("aria-expanded", String(isOpen));
      toggle.title = tr("Toggle subagents", "展开或收起子代理");
      const label = counts.running > 0 ? `${counts.running}/${counts.total}` : String(counts.total);
      toggle.append(icon("chev"), el("span", "", label));
      toggle.addEventListener("click", (event) => {
        event.stopPropagation();
        if (expanded.has(s.id)) expanded.delete(s.id);
        else {
          expanded.add(s.id);
          loadTree(s.id, { force: true });
        }
        toggle.setAttribute("aria-expanded", String(expanded.has(s.id)));
        renderSidebarTreeFor(wrap, s.id);
      });
      const meta = row.querySelector(".meta");
      if (meta) meta.before(toggle);
      else row.append(toggle);
      wrap.append(row);
      if (isOpen) {
        if (!cache.has(s.id)) loadTree(s.id);
        renderSidebarTreeFor(wrap, s.id);
      }
      return wrap;
    }
    return row;
  }

  function renderSidebarTreeFor(wrap, sid) {
    wrap.querySelector(":scope > .sub-side-tree")?.remove();
    if (!expanded.has(sid)) return;
    const data = cache.get(sid);
    const box = el("div", "sub-side-tree");
    if (!data?.tree?.children?.length) {
      if (!data) box.append(el("div", "sub-side-empty", tr("Loading…", "加载中…")));
      else return;
    } else {
      for (const child of data.tree.children) {
        box.append(treeNodeEl(child, { compact: true, preserveDrawer: false }));
      }
    }
    wrap.append(box);
  }

  function drawSidebarTrees() {
    for (const wrap of document.querySelectorAll(".sub-row-group[data-root-session]")) {
      const sid = wrap.dataset.rootSession;
      if (expanded.has(sid)) renderSidebarTreeFor(wrap, sid);
    }
  }

  window.freehandSubagents = {
    isTool: (name) => TOOL_NAMES.has(name),
    buildTool,
    finishTool,
    drawHeader,
    onSessionOpened,
    onEvent,
    invalidate,
    decorateSidebarRow,
    openDrawer: openDrawerView,
    navigate,
  };
})();
