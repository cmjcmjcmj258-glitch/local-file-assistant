(function () {
  "use strict";

  const state = {
    view: "search",
    searchMode: "fast",
    semanticSignature: null,
    searchExt: "",
    searchDir: "",
    searchTag: "",
    searchSort: "relevance:desc",
    searchItems: [],
    searchTotal: 0,
    searchVersion: 0,
    displayedQuery: null,
    searchPending: false,
    selectedIndex: -1,
    previewOpen: false,
    previewData: null,
    previewVersion: 0,
    rules: [],
    rulesDir: "",
    jsonMode: false,
    currentPlan: null,
    planFilter: "all",
    planSelectedIndices: null,
    rulePreviewVersion: 0,
    ruleGenerating: false,
    ruleExecuting: false,
    dedupGroups: [],
    dedupChecked: new Set(),
    dedupDir: "",
    dedupMinSize: 1,
    dedupIncludeEmpty: false,
    dedupExecuting: false,
    rollingBack: false,
    historyItems: [],
    historyTotal: 0,
    expandedBatches: new Map(),
    quarantineStatus: null,
    settingsDirty: false,
    hotkeyDirty: false,
    config: null,
    status: null,
    commonDirs: [],
    isScanning: false,
    scanProgress: null,
    activeScanId: null,
    scanModalOpen: false,
    scanBackgrounded: false,
    scanCancelPending: false,
    dedupRunning: false,
    dedupCancelPending: false,
    dedupJobId: null,
    dedupProgress: null,
    aiModalOpen: false,
    aiPollVersion: 0,
  };

  let searchTimer = null;
  let searchComposing = false;
  let searchController = null;
  let searchLoadingTimer = null;
  const tagWrites = new Map();
  let toastTimer = null;
  let toastHovered = false;
  let confirmResolver = null;
  let scanPollTimer = null;
  let scanAutoCloseTimer = null;
  let scanPollToken = 0;
  let dedupPollTimer = null;
  let dedupPollToken = 0;
  let aiPollTimer = null;

  const launchToken = new URLSearchParams(location.hash.slice(1)).get("session");
  if (launchToken) {
    sessionStorage.setItem("lfa_session", launchToken);
    history.replaceState(null, "", location.pathname + location.search);
  }
  const sessionToken = sessionStorage.getItem("lfa_session") || "";

  function $(id) {
    return document.getElementById(id);
  }

  function isImeEvent(e) {
    return Boolean(e?.isComposing || e?.keyCode === 229);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes === null || bytes === undefined) return "-";
    if (bytes < 1024) return `${bytes} B`;
    const units = ["KB", "MB", "GB", "TB"];
    let val = bytes / 1024;
    let idx = 0;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx += 1;
    }
    return `${val.toFixed(val >= 10 ? 1 : 2)} ${units[idx]}`;
  }

  function formatTimeNs(mtimeNs) {
    if (!mtimeNs) return "-";
    const d = new Date(Number(mtimeNs) / 1e6);
    if (Number.isNaN(d.getTime())) return "-";
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function formatRelativeTimeNs(mtimeNs) {
    if (!mtimeNs) return "-";
    const d = new Date(Number(mtimeNs) / 1e6);
    if (Number.isNaN(d.getTime())) return "-";
    const pad = (n) => String(n).padStart(2, "0");
    const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
    const now = new Date();
    const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const targetDayStart = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    const diffDays = Math.round((todayStart - targetDayStart) / 86400000);
    if (diffDays === 0) return `今天 ${hm}`;
    if (diffDays === 1) return `昨天 ${hm}`;
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${hm}`;
  }

  function formatIsoTime(isoStr) {
    if (!isoStr) return "-";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr;
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function splitPath(fullPath) {
    const raw = String(fullPath || "");
    const idx = Math.max(raw.lastIndexOf("\\"), raw.lastIndexOf("/"));
    if (idx < 0) return { name: raw, dir: "" };
    return { name: raw.slice(idx + 1) || raw, dir: raw.slice(0, idx) };
  }

  function joinWinPath(base, sub) {
    const cleanBase = String(base || "").replace(/[\\/]+$/, "");
    if (!cleanBase) return sub;
    const sep = cleanBase.includes("/") && !cleanBase.includes("\\") ? "/" : "\\";
    return `${cleanBase}${sep}${sub}`;
  }

  function translateMatchSource(src) {
    const map = { filename: "文件名", fts: "正文", vector: "语义", summary: "摘要", tag: "标签" };
    return map[src] || src;
  }

  function translateIndexState(st) {
    const map = {
      indexed: "已索引",
      pending: "索引中",
      skipped: "已跳过",
      unsupported: "仅索引路径",
      skipped_too_large: "超大小跳过",
      locked: "文件被占用",
      error: "读取异常",
    };
    return map[st] || st || "-";
  }

  function translateOpType(op) {
    const map = {
      move: "移动",
      rename: "重命名",
      archive: "按日期归档",
      quarantine: "移入隔离区",
      trash: "移入回收站",
    };
    return map[op] || op;
  }

  function translateConflict(c) {
    const map = {
      none: "正常",
      no_op: "无需移动",
      disk_exists: "目标已有同名文件",
      batch_collision: "本次整理重名",
    };
    return map[c] || c;
  }

  function translateBatchStatus(st) {
    const map = {
      running: "执行中",
      completed: "已完成",
      partial_failed: "部分失败",
      failed: "执行失败",
      rolling_back: "撤销中",
      rolled_back: "已撤销还原",
      rolled_back_with_skipped: "已还原可恢复项，其余已跳过",
      rollback_partial_failed: "撤销部分失败",
    };
    return map[st] || st;
  }

  function translateLogStatus(st) {
    const map = {
      applied: "已执行",
      succeeded: "已执行",
      skipped: "已跳过",
      failed: "失败",
      backup_pending: "原目标已隔离待恢复",
      needs_attention: "中断待核查",
      rolled_back: "已恢复",
      compensated: "已恢复原目标，无需撤销",
      rollback_skipped: "撤销跳过",
      rollback_failed: "撤销失败",
      pending: "等待中",
    };
    return map[st] || st;
  }

  function renderMarkdownSafe(raw) {
    const lines = String(raw || "").split(/\r?\n/);
    let html = "";
    let inCode = false;
    let inList = false;
    const inlineFmt = (s) =>
      escapeHtml(s)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");
    const closeList = () => {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
    };
    for (const line of lines) {
      if (line.trim().startsWith("```")) {
        closeList();
        html += inCode ? "</pre>" : "<pre>";
        inCode = !inCode;
        continue;
      }
      if (inCode) {
        html += `${escapeHtml(line)}\n`;
        continue;
      }
      if (/^#{1,3}\s+/.test(line)) {
        closeList();
        const level = line.match(/^(#{1,3})/)[1].length;
        html += `<h${level}>${inlineFmt(line.replace(/^#{1,3}\s+/, ""))}</h${level}>`;
      } else if (/^\s*[-*]\s+/.test(line)) {
        if (!inList) {
          html += "<ul>";
          inList = true;
        }
        html += `<li>${inlineFmt(line.replace(/^\s*[-*]\s+/, ""))}</li>`;
      } else if (/^---+$/.test(line.trim())) {
        closeList();
        html += "<hr />";
      } else if (line.trim() === "") {
        closeList();
      } else {
        closeList();
        html += `<p>${inlineFmt(line)}</p>`;
      }
    }
    if (inCode) html += "</pre>";
    closeList();
    return html || `<pre class="preview-excerpt">${escapeHtml(raw)}</pre>`;
  }

  function renderSnippetHtml(snippet) {
    if (!snippet) return "";
    return escapeHtml(snippet).replace(/\[([^\]]+)\]/g, "<mark>$1</mark>");
  }

  function scheduleToastHide(delayMs) {
    if (typeof clearTimeout === "function") clearTimeout(toastTimer);
    if (typeof setTimeout !== "function") return;
    toastTimer = setTimeout(() => {
      if (toastHovered) return;
      $("toast")?.classList?.add("hidden");
    }, delayMs);
  }

  function showToast(msg, type = "info") {
    const el = $("toast");
    if (!el) return;
    const iconMap = { success: "✓", warn: "!", error: "✕", info: "i" };
    const icon = iconMap[type] || "i";
    el.innerHTML = `<span class="toast-icon" aria-hidden="true">${icon}</span><span class="toast-text">${escapeHtml(msg)}</span>`;
    el.title = "点击可立即关闭";
    el.classList?.remove("hidden", "toast-info", "toast-success", "toast-warn", "toast-error", "toast-pop");
    if (el.offsetWidth !== undefined) void el.offsetWidth;
    el.classList?.add(`toast-${type}`, "toast-pop");
    const duration = type === "error" || type === "warn" ? 4200 : 3000;
    scheduleToastHide(duration);
  }

  async function withButtonBusy(btn, busyText, fn) {
    if (!btn) return fn();
    if (btn.dataset?.busy === "1") return undefined;
    const pill = btn.children?.length > 0 ? btn.querySelector?.(".pill") : null;
    const hasChildDom = Boolean(btn.children?.length > 0);
    const labelTarget = pill || (hasChildDom ? null : btn);
    const origText = labelTarget ? labelTarget.textContent : "";
    const origDisabled = Boolean(btn.disabled);
    if (btn.dataset) btn.dataset.busy = "1";
    btn.disabled = true;
    if (busyText && labelTarget) labelTarget.textContent = busyText;
    try {
      return await fn();
    } finally {
      if (btn.dataset) delete btn.dataset.busy;
      if (btn.isConnected !== false) {
        btn.disabled = origDisabled;
        if (busyText && labelTarget && labelTarget.textContent === busyText) {
          labelTarget.textContent = origText;
        }
      }
    }
  }

  async function copyToClipboard(text, triggerBtn = null) {
    if (!text) {
      showToast("当前没有可复制的路径", "warn");
      return;
    }
    let copied = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        copied = true;
      }
    } catch (_) {}
    if (!copied) {
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        copied = Boolean(document.execCommand("copy"));
        document.body.removeChild(ta);
      } catch (_) {}
    }
    if (copied) {
      showToast("已复制文件路径到剪贴板", "success");
      if (triggerBtn && triggerBtn.dataset?.copyBusy !== "1") {
        const orig = triggerBtn.textContent;
        if (triggerBtn.dataset) triggerBtn.dataset.copyBusy = "1";
        triggerBtn.textContent = "已复制 ✓";
        setTimeout(() => {
          if (triggerBtn.dataset) delete triggerBtn.dataset.copyBusy;
          if (triggerBtn.isConnected !== false) triggerBtn.textContent = orig;
        }, 1500);
      }
    } else {
      showToast("复制失败，请手动选中路径复制", "error");
    }
  }

  async function requestLocal(url, options = {}) {
    const opts = {
      ...options,
      headers: { "Content-Type": "application/json", ...(options.headers || {}), "X-LFA-Session": sessionToken },
    };
    const resp = await fetch(url, opts);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        if (Array.isArray(err.detail)) {
          detail = err.detail.slice(0, 3).map(({loc, msg}) => `${loc.join(".")}: ${msg}`).join("；") || detail;
        } else {
          detail = err.detail || detail;
        }
      } catch (_) {}
      throw new Error(detail);
    }
    return resp;
  }

  async function apiFetch(url, options = {}) {
    return (await requestLocal(url, options)).json();
  }

  function hasPyWebView() {
    return Boolean(window.pywebview && window.pywebview.api);
  }

  // ---------------- Modals ----------------
  function closeConfirmModal(accepted) {
    $("confirm-modal").classList.add("hidden");
    if (confirmResolver) {
      const resolve = confirmResolver;
      confirmResolver = null;
      resolve(Boolean(accepted));
    }
  }

  function openConfirmModal({ title, message, note = "", confirmText = "确认执行", danger = false }) {
    if (confirmResolver) closeConfirmModal(false);
    $("confirm-modal-title").textContent = title || "确认操作";
    $("confirm-modal-message").textContent = message || "";
    const noteEl = $("confirm-modal-note");
    if (note) {
      noteEl.textContent = note;
      noteEl.classList.remove("hidden");
    } else {
      noteEl.classList.add("hidden");
    }
    const okBtn = $("confirm-modal-ok");
    okBtn.textContent = confirmText;
    okBtn.className = danger ? "danger-btn" : "primary-btn";
    $("confirm-modal").classList.remove("hidden");
    okBtn.focus();
    return new Promise((resolve) => {
      confirmResolver = resolve;
    });
  }

  function openHelpModal() {
    $("help-modal").classList.remove("hidden");
    $("help-modal-ok").focus();
  }

  function closeHelpModal() {
    $("help-modal").classList.add("hidden");
  }

  function applyTheme(theme) {
    const t = theme === "dark" ? "dark" : "light";
    document.documentElement?.setAttribute("data-theme", t);
    try {
      if (typeof localStorage !== "undefined") localStorage.setItem("lfa_theme", t);
    } catch (_) {}
    const sel = $("setting-theme");
    if (sel) sel.value = t;
    document.querySelectorAll?.("[data-theme-choice]").forEach((btn) => {
      btn.classList?.toggle("active", btn.dataset.themeChoice === t);
    });
    const toggleBtn = $("theme-toggle-btn");
    if (toggleBtn) {
      toggleBtn.title = t === "dark" ? "当前：深色护眼（点击切换浅色）" : "当前：浅色明亮（点击切换深色）";
      toggleBtn.innerHTML = t === "dark"
        ? `<svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M15.8 12.6A6.5 6.5 0 0 1 7.4 4.2a6.6 6.6 0 1 0 8.4 8.4z"></path></svg>`
        : `<svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="10" cy="10" r="3.8"></circle><path d="M10 2.2v1.6M10 16.2v1.6M2.2 10h1.6M16.2 10h1.6M4.5 4.5l1.1 1.1M14.4 14.4l1.1 1.1M15.5 4.5l-1.1 1.1M5.6 14.4l-1.1 1.1"></path></svg>`;
    }
  }

  window.__lfaOnShow = function () {
    const hasPendingWork = Boolean(
      state.currentPlan
      || state.dedupChecked.size > 0
      || state.settingsDirty
      || state.hotkeyDirty
      || state.isScanning
      || state.dedupRunning
    );
    if (!hasPendingWork && state.view !== "search") {
      switchView("search");
    }
    refreshStatusAndConfig();
    if (state.view === "search") {
      const input = $("search-input");
      if (input) {
        input.focus();
        input.select();
      }
    }
  };

  window.__lfaOnScanStarted = function () {
    if (!state.isScanning) {
      state.scanBackgrounded = true;
      void startScanPolling(null, { announce: true });
    }
  };

  function switchView(viewName) {
    state.view = viewName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });
    if (viewName === "search") {
      setTimeout(() => $("search-input").focus(), 20);
    } else if (viewName === "rules") {
      updateNlRuleAvailability();
    } else if (viewName === "history") {
      loadHistory();
      void loadQuarantineStatus();
    } else if (viewName === "settings") {
      refreshStatusAndConfig();
    }
  }

  function aiStateLabel(st) {
    const map = {
      loaded: "已加载",
      running: "运行中",
      starting: "启动中",
      unloaded: "待命",
      standby: "已释放",
      unconfigured: "未配置",
      missing_dependency: "缺依赖",
      disabled: "已禁用",
    };
    return map[st] || st || "未知";
  }

  function isAiReadyState(st) {
    return ["loaded", "running", "starting", "unloaded", "standby"].includes(st);
  }

  function isLlmConfigured() {
    const llmState = state.status?.ai?.llm?.state;
    return Boolean(llmState && llmState !== "unconfigured" && llmState !== "disabled");
  }

  function translateSchedulerState(st) {
    const map = {
      processing: "处理中",
      idle: "空闲待命",
      paused_dnd: "勿扰已暂停",
      paused_memory: "可用内存不足，已暂停",
      paused_high_cpu: "CPU 限流暂停",
      stopped: "已停止",
    };
    return map[st] || st || "空闲";
  }

  function translateAiTaskType(taskType) {
    const map = {
      ocr: "离线文字识别 (OCR)",
      text_embed: "文本向量编码",
      text_passage: "长文档分段索引",
      image_embed: "图像向量编码",
    };
    return map[taskType] || taskType || "AI 任务";
  }

  function renderAiProgressModal(ai) {
    const sched = ai?.scheduler || {};
    const q = sched.queue || {};
    const pending = Number(q.pending || 0) + Number(q.running || 0);
    const completed = Number(q.completed || 0);
    const skipped = Number(q.skipped || 0);
    const failed = Number(q.failed || 0);
    const total = q.total !== undefined ? Number(q.total) : pending + completed + skipped + failed;
    const finished = q.finished !== undefined ? Number(q.finished) : completed + skipped + failed;
    const pct = total > 0 ? Math.max(0, Math.min(100, Number(q.percent ?? (finished / total) * 100))) : 100;
    const schedState = sched.state || "idle";
    const isPaused = ["paused_dnd", "paused_high_cpu", "paused_memory"].includes(schedState);

    const pillEl = $("ai-modal-state-pill");
    if (pillEl) {
      pillEl.textContent = translateSchedulerState(schedState);
      pillEl.className =
        schedState === "processing" ? "pill"
        : isPaused ? "pill warn"
        : schedState === "stopped" ? "pill err"
        : "pill ok";
    }

    const labelEl = $("ai-progress-label");
    if (labelEl) {
      if (total === 0) labelEl.textContent = "暂无已入队的 AI 索引任务";
      else if (pending > 0) labelEl.textContent = `已完成 ${finished} / ${total} 项（排队中 ${pending} 项）`;
      else labelEl.textContent = `全部 ${total} 项 AI 索引任务已处理完毕`;
    }

    const pctEl = $("ai-progress-percent");
    if (pctEl) pctEl.textContent = `${Math.round(pct)}%`;

    const trackEl = $("ai-progress-track");
    trackEl?.setAttribute?.("aria-valuenow", String(Math.round(pct)));
    const fillEl = $("ai-progress-fill");
    if (fillEl) {
      fillEl.classList?.toggle("indeterminate", schedState === "processing" && total > 0 && finished === 0);
      fillEl.classList?.toggle("is-done", pending === 0);
      fillEl.classList?.toggle("is-warn", isPaused && pending > 0);
      if (fillEl.style) fillEl.style.width = `${pct}%`;
    }

    const metaEl = $("ai-progress-meta");
    if (metaEl) {
      const cpu = Number(sched.cpu_percent ?? 0).toFixed(1);
      const thr = Number(sched.cpu_threshold_percent ?? 60);
      metaEl.textContent = `当前 CPU ${cpu}% / 限流阈值 ${thr}% · 本次启动已处理 ${Number(sched.processed_since_start || 0)} 项`;
    }

    const curTask = sched.current_task;
    const typeEl = $("ai-current-task-type");
    const nameEl = $("ai-current-task-name");
    const pathEl = $("ai-current-task-path");
    if (typeEl && nameEl && pathEl) {
      if (curTask) {
        typeEl.textContent = `正在执行：${translateAiTaskType(curTask.task_type)}`;
        const { name, dir } = splitPath(curTask.path || curTask.filename || "");
        nameEl.textContent = curTask.filename || name || "处理中…";
        pathEl.textContent = dir || curTask.path || "";
        pathEl.title = curTask.path || "";
      } else {
        typeEl.textContent = "当前任务";
        nameEl.textContent = isPaused ? translateSchedulerState(schedState) : (pending > 0 ? "等待下一轮调度…" : "空闲待命");
        pathEl.textContent = "";
        pathEl.title = "";
      }
    }

    const pEl = $("ai-stat-pending");
    if (pEl) pEl.textContent = String(pending);
    const cEl = $("ai-stat-completed");
    if (cEl) cEl.textContent = String(completed);
    const sEl = $("ai-stat-skipped");
    if (sEl) sEl.textContent = String(skipped);
    const fEl = $("ai-stat-failed");
    if (fEl) {
      fEl.textContent = String(failed);
      fEl.classList?.toggle("warn", failed > 0);
    }

    const noteEl = $("ai-modal-note");
    if (noteEl) {
      let note = "";
      if (schedState === "paused_dnd") {
        note = "当前处于勿扰模式，后台 OCR 与向量任务已暂停。关闭勿扰后自动恢复。";
      } else if (schedState === "paused_memory") {
        note = "系统可用内存不足，暂停后台 AI 任务并尝试释放空闲模型。内存充足后自动恢复。";
      } else if (schedState === "paused_high_cpu") {
        note = `当前系统 CPU 负载高于 ${sched.cpu_threshold_percent ?? 60}%，后台 AI 调度已自动让路，负载下降后恢复。`;
      }
      if (note) {
        noteEl.textContent = note;
        noteEl.classList?.remove("hidden");
      } else {
        noteEl.classList?.add("hidden");
      }
    }

    const dndBtn = $("ai-modal-dnd-btn");
    if (dndBtn) {
      const dnd = Boolean(sched.do_not_disturb);
      dndBtn.textContent = dnd ? "勿扰: 开" : "勿扰: 关";
      dndBtn.classList?.toggle("active", dnd);
    }
  }

  function stopAiStatusPolling() {
    if (aiPollTimer !== null && typeof clearTimeout === "function") {
      clearTimeout(aiPollTimer);
    }
    aiPollTimer = null;
  }

  async function toggleDnd() {
    const cur = Boolean(state.status?.ai?.scheduler?.do_not_disturb);
    try {
      const res = await apiFetch("/api/ai/dnd", { method: "POST", body: JSON.stringify({ enabled: !cur }) });
      const enabled = res.do_not_disturb;
      if (state.config) state.config.do_not_disturb = enabled;
      $("setting-dnd").checked = enabled;
      state.status ??= {};
      state.status.ai ??= {};
      state.status.ai.scheduler = res.scheduler;
      renderAiStatusBar(state.status);
      showToast(enabled ? "已开启勿扰模式，当前任务结束后暂停" : "已关闭勿扰模式", "info");
      void refreshAiStatusOnce();
    } catch (err) {
      showToast(`切换勿扰失败: ${err.message}`, "error");
    }
  }

  async function refreshAiStatusOnce() {
    const version = ++state.aiPollVersion;
    try {
      const ai = await apiFetch("/api/ai/status");
      if (version !== state.aiPollVersion) return;
      if (state.status) state.status.ai = ai;
      else state.status = { ai };
      renderAiStatusBar(state.status);
    } catch (_) {}
  }

  function scheduleAiStatusPolling(ai) {
    stopAiStatusPolling();
    if (typeof setTimeout !== "function") return;
    const sched = ai?.scheduler || {};
    const q = sched.queue || {};
    const pending = Number(q.pending || 0) + Number(q.running || 0);
    const shouldPoll =
      state.aiModalOpen
      || (pending > 0 && sched.running && !sched.do_not_disturb);
    if (!shouldPoll) return;
    const delay = state.aiModalOpen ? 1500 : 4000;
    aiPollTimer = setTimeout(() => {
      void refreshAiStatusOnce();
    }, delay);
  }

  function openAiProgressModal() {
    state.aiModalOpen = true;
    $("ai-progress-modal")?.classList?.remove("hidden");
    renderAiProgressModal(state.status?.ai || {});
    scheduleAiStatusPolling(state.status?.ai || {});
    $("ai-modal-done-btn")?.focus?.();
  }

  function closeAiProgressModal() {
    state.aiModalOpen = false;
    $("ai-progress-modal")?.classList?.add("hidden");
    scheduleAiStatusPolling(state.status?.ai || {});
  }

  function renderAiStatusBar(status) {
    const ai = status.ai || {};
    if (ai.semantic) {
      const { has_text, has_image, notice, text_embeddings, image_embeddings } = ai.semantic;
      const counts = $("settings-vector-counts");
      if (counts) counts.textContent = `文本 ${text_embeddings} · 分段 ${ai.semantic.text_passages ?? 0} · 图片 ${image_embeddings}`;
      // Refresh on readiness transitions, not on every new vector or poll.
      const signature = JSON.stringify([has_text, has_image, notice]);
      if (state.semanticSignature !== null && state.semanticSignature !== signature &&
          state.searchMode === "semantic" && !state.searchPending && state.displayedQuery) {
        void performSearch({ keepSelection: true, refreshPreview: false });
      }
      state.semanticSignature = signature;
    }
    const ocrState = ai.ocr?.state || "unconfigured";
    const textEmbState = ai.embedder?.text_embedder?.state || "unconfigured";
    const clipEmbState = ai.embedder?.clip_embedder?.state || "unconfigured";
    const vecState =
      textEmbState === "loaded" || clipEmbState === "loaded"
        ? "loaded"
        : textEmbState === "unloaded" || clipEmbState === "unloaded"
          ? "unloaded"
          : textEmbState === "missing_dependency"
            ? "missing_dependency"
            : "unconfigured";
    const llmState = ai.llm?.state || "unconfigured";
    const q = ai.scheduler?.queue || {};
    const pendingQueue = Number(q.pending || 0) + Number(q.running || 0);
    const totalQueue = q.total !== undefined ? Number(q.total) : (pendingQueue + Number(q.completed || 0) + Number(q.skipped || 0) + Number(q.failed || 0));
    const finishedQueue = q.finished !== undefined ? Number(q.finished) : (Number(q.completed || 0) + Number(q.skipped || 0) + Number(q.failed || 0));
    const queuePct = totalQueue > 0 ? Math.max(0, Math.min(100, Number(q.percent ?? (finishedQueue / totalQueue) * 100))) : 100;
    const anyConfigured = isAiReadyState(ocrState) || isAiReadyState(vecState) || isAiReadyState(llmState) || pendingQueue > 0 || totalQueue > 0;

    $("ai-controls-wrap").classList.toggle("hidden", !anyConfigured);

    const pillClass = (st) => (st === "loaded" || st === "running" ? "busy" : st === "unloaded" || st === "standby" ? "ready" : "");
    const schedState = ai.scheduler?.state || "idle";
    const isPaused = ["paused_dnd", "paused_high_cpu", "paused_memory"].includes(schedState);
    let queuePillHtml = "";
    if (pendingQueue > 0) {
      queuePillHtml = `<span class="ai-pill ${isPaused ? "warn" : "busy"}" title="点击查看 AI 后台索引队列进度">队列:${finishedQueue}/${totalQueue} (${Math.round(queuePct)}%)</span>`;
    } else if (totalQueue > 0) {
      queuePillHtml = `<span class="ai-pill ready" title="点击查看 AI 后台索引队列详情">队列:已完成</span>`;
    }

    const pillsEl = $("ai-status-pills");
    pillsEl.classList?.add("clickable");
    pillsEl.title = "点击查看 AI 后台索引队列详情";
    pillsEl.innerHTML = `
      <span class="ai-pill ${pillClass(ocrState)}" title="离线 OCR: ${escapeHtml(ai.ocr?.detail || "")}">OCR:${aiStateLabel(ocrState)}</span>
      <span class="ai-pill ${pillClass(vecState)}" title="ONNX 向量检索">向量:${aiStateLabel(vecState)}</span>
      <span class="ai-pill ${pillClass(llmState)}" title="按需 LLM: ${escapeHtml(ai.llm?.detail || "")}">LLM:${aiStateLabel(llmState)}</span>
      ${queuePillHtml}
    `;

    const dnd = Boolean(ai.scheduler?.do_not_disturb);
    const dndBtn = $("dnd-toggle-btn");
    dndBtn.classList.toggle("active", dnd);
    dndBtn.textContent = dnd ? "勿扰: 开" : "勿扰: 关";

    const badgeEl = $("advanced-ai-badge");
    if (badgeEl) {
      const enabledCount = [ocrState, vecState, llmState].filter(isAiReadyState).length;
      if (enabledCount > 0) {
        badgeEl.textContent = pendingQueue > 0 ? `已配置 ${enabledCount} 项 · 队列 ${finishedQueue}/${totalQueue}` : `已配置 ${enabledCount} 项 AI 能力`;
        badgeEl.className = "pill ok";
      } else {
        badgeEl.textContent = "未配置 AI 模型";
        badgeEl.className = "pill";
      }
    }

    const settingsBox = $("settings-ai-progress-box");
    if (settingsBox) {
      settingsBox.classList?.toggle("hidden", !anyConfigured);
      const sLabel = $("settings-ai-progress-label");
      const sPct = $("settings-ai-progress-pct");
      const sFill = $("settings-ai-progress-fill");
      const sSub = $("settings-ai-progress-sub");
      if (sLabel) {
        sLabel.textContent = pendingQueue > 0
          ? `后台 AI 索引队列 (${finishedQueue}/${totalQueue} · ${translateSchedulerState(schedState)})`
          : "后台 AI 索引队列（已完成）";
      }
      if (sPct) sPct.textContent = `${Math.round(queuePct)}%`;
      if (sFill) {
        sFill.classList?.toggle("is-done", pendingQueue === 0);
        sFill.classList?.toggle("is-warn", isPaused && pendingQueue > 0);
        if (sFill.style) sFill.style.width = `${queuePct}%`;
      }
      if (sSub) {
        const curTask = ai.scheduler?.current_task;
        sSub.textContent = curTask
          ? `当前：${translateAiTaskType(curTask.task_type)} - ${curTask.filename || curTask.path}`
          : (pendingQueue > 0 ? `待处理 ${pendingQueue} 项 · CPU ${ai.scheduler?.cpu_percent ?? 0}%` : `累计已完成 ${finishedQueue} 项`);
      }
    }

    if (state.aiModalOpen) {
      renderAiProgressModal(ai);
    }
    scheduleAiStatusPolling(ai);
  }

  function updateNlRuleAvailability() {
    const hint = $("nl-rule-hint");
    const btn = $("nl-rule-generate-btn");
    const input = $("nl-rule-input");
    const examples = $("nl-rule-examples");
    if (!hint || !btn || !input) return;

    const configured = isLlmConfigured();
    if (!configured && state.status) {
      hint.innerHTML = `未配置本地 AI 模型，请直接使用上方“常用整理模板”或“+ 自定义规则”（<button class="chip-btn" id="nl-open-ai-settings">前往配置</button>）`;
      btn.disabled = true;
      input.disabled = true;
      if (examples) examples.classList.add("hidden");
      $("nl-open-ai-settings")?.addEventListener("click", openAiSettingsSection);
    } else {
      hint.textContent = "输入想要怎么整理，自动生成规则并预览";
      btn.disabled = state.ruleGenerating || state.ruleExecuting;
      input.disabled = false;
      if (examples) examples.classList.remove("hidden");
    }
  }

  function openAiSettingsSection() {
    switchView("settings");
    const details = $("advanced-settings-details");
    if (details) {
      details.open = true;
      setTimeout(() => details.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
    }
  }

  function syncStatusBadge() {
    const badge = $("status-badge");
    const badgeText = $("status-badge-text");
    if (!badge || !badgeText) return;
    const watchDirs = state.config?.watch_dirs || [];
    const running = Boolean(state.status?.watcher?.running);
    badge.classList?.remove("active", "warn", "scanning");
    if (state.isScanning) {
      badge.classList?.add("scanning");
      badgeText.textContent = "扫描中…";
      badge.title = "正在扫描本地文件夹，点击查看进度";
    } else if (watchDirs.length === 0) {
      badge.classList?.add("warn");
      badgeText.textContent = "未选目录";
      badge.title = "点击添加要管理的文件夹";
    } else if (running) {
      badge.classList?.add("active");
      badgeText.textContent = "监听中";
      badge.title = `正在自动监听 ${watchDirs.length} 个文件夹，点击管理`;
    } else {
      badgeText.textContent = "已暂停";
      badge.title = `已管理 ${watchDirs.length} 个文件夹（自动监听已暂停），点击管理`;
    }
  }

  function syncSettingsDirtyVisuals() {
    const hkBtn = $("save-hotkey-btn");
    if (hkBtn) {
      hkBtn.classList?.toggle("btn-unsaved", Boolean(state.hotkeyDirty));
      hkBtn.title = state.hotkeyDirty ? "快捷键有未保存修改，点击保存生效" : "";
    }
    const advBtn = $("save-settings-btn");
    if (advBtn) {
      advBtn.classList?.toggle("btn-unsaved", Boolean(state.settingsDirty));
      advBtn.title = state.settingsDirty ? "高级设置有未保存修改，点击保存生效" : "";
    }
  }

  // ---------------- Status & Config ----------------
  async function refreshStatusAndConfig() {
    try {
      const [status, config, commonRes] = await Promise.all([
        apiFetch("/api/status"),
        apiFetch("/api/config"),
        apiFetch("/api/system/common-dirs").catch(() => ({ items: [] })),
      ]);
      const previousConfig = state.config;
      if (previousConfig && ["watch_dirs", "archive_dirs", "ignore_dirs"].some(
        (key) => JSON.stringify(previousConfig[key]) !== JSON.stringify(config[key])
      )) {
        invalidateRulePreview();
        state.dedupReportId = null;
        state.dedupGroups = [];
        state.dedupChecked.clear();
        renderDedupGroups();
        $("dedup-stats-text").textContent = "目录设置已改变，请重新查重";
      }
      state.status = status;
      state.config = config;
      const recycleOption = $("dedup-delete-mode")?.querySelector('option[value="trash"]');
      if (recycleOption) {
        recycleOption.disabled = config.recycle_available === false;
        recycleOption.textContent = recycleOption.disabled ? "系统回收站不可用" : "移入系统回收站";
        if (recycleOption.disabled) $("dedup-delete-mode").value = "quarantine";
      }
      state.commonDirs = commonRes.items || [];

      const watchDirs = config.watch_dirs || [];
      const running = Boolean(status.watcher?.running);
      syncStatusBadge();
      syncSettingsDirtyVisuals();

      const watcherBtn = $("toggle-watcher-btn");
      if (watcherBtn) {
        watcherBtn.textContent = running ? "自动监听：开启中" : "自动监听：已暂停";
      }

      const totalFiles = status.index?.total_files ?? 0;
      const totalBytes = status.index?.total_bytes ?? 0;
      $("statusbar-right").textContent = watchDirs.length === 0
        ? "未添加文件夹"
        : `已索引 ${totalFiles} 个文件 · ${formatBytes(totalBytes)}`;

      const settingsSum = $("settings-index-summary");
      if (settingsSum) {
        settingsSum.textContent = ` · 已管理 ${watchDirs.length} 个文件夹，共 ${totalFiles} 个文件 (${formatBytes(totalBytes)})`;
      }

      renderAiStatusBar(status);
      updateNlRuleAvailability();
      const cachedTheme = typeof localStorage !== "undefined" ? localStorage.getItem("lfa_theme") : null;
      applyTheme(config.theme || cachedTheme || "light");

      if (!previousConfig && state.rulePreviewVersion === 0 && Array.isArray(config.saved_rules) && config.saved_rules.length > 0) {
        state.rules = config.saved_rules;
        renderRules();
      }
      renderSearchDirFilter(watchDirs);
      renderExtraDirFilters(watchDirs);
      renderSettings(config, status);
      attachRunningScanIfAny(status);
    } catch (err) {
      showToast(`状态加载失败: ${err.message}`);
    }
  }

  function renderExtraDirFilters(watchDirs) {
    [
      { id: "rules-dir-filter", key: "rulesDir", label: "全部已管文件夹" },
      { id: "dedup-dir-filter", key: "dedupDir", label: "全部文件夹" },
    ].forEach(({ id, key, label }) => {
      const sel = $(id);
      if (!sel) return;
      if (!watchDirs || watchDirs.length <= 1) {
        sel.classList.add("hidden");
        state[key] = "";
        sel.value = "";
        return;
      }
      const prev = state[key];
      sel.innerHTML = `<option value="">${label} (${watchDirs.length})</option>`;
      watchDirs.forEach((d) => {
        const { name } = splitPath(d);
        const opt = document.createElement("option");
        opt.value = d;
        opt.textContent = name || d;
        opt.title = d;
        sel.appendChild(opt);
      });
      sel.value = watchDirs.includes(prev) ? prev : "";
      state[key] = sel.value;
      sel.classList.remove("hidden");
    });
  }

  function renderSearchDirFilter(watchDirs) {
    const sel = $("search-dir-filter");
    if (!sel) return;
    if (!watchDirs || watchDirs.length <= 1) {
      sel.classList.add("hidden");
      state.searchDir = "";
      sel.value = "";
      return;
    }
    const prev = state.searchDir;
    sel.innerHTML = `<option value="">全部文件夹 (${watchDirs.length})</option>`;
    watchDirs.forEach((d) => {
      const { name } = splitPath(d);
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = name || d;
      opt.title = d;
      sel.appendChild(opt);
    });
    sel.value = watchDirs.includes(prev) ? prev : "";
    state.searchDir = sel.value;
    sel.classList.remove("hidden");
  }

  function renderStorageSummary(stats) {
    $("storage-summary").textContent = `数据库 ${formatBytes(stats.database_bytes)} · 可复用空闲页 ${formatBytes(stats.free_bytes)}`;
  }

  function renderStorageDetails(stats) {
    renderStorageSummary(stats);
    const details = $("storage-details");
    const entries = [
      ["普通全文索引块", formatBytes(stats.files_fts_bytes)],
      ["紧凑全文索引块", formatBytes(stats.compact_fts_bytes)],
      ["文件文本向量块", formatBytes(stats.text_bytes)],
      ["图片向量块", formatBytes(stats.image_bytes)],
      ["共享片段向量", formatBytes(stats.passage_bytes)],
      ["写入日志（WAL）", formatBytes(stats.wal_bytes)],
      ["紧凑索引文件", String(stats.compact_files)],
      ["可转换旧文件", String(stats.legacy_files)],
    ];
    renderMetrics(details, entries);
  }

  function renderMetrics(details, entries) {
    details.innerHTML = entries.map(([label, value]) =>
      `<div class="kv-box"><div class="kv-label">${escapeHtml(label)}</div><div class="kv-value">${escapeHtml(value)}</div></div>`
    ).join("");
    details.classList.remove("hidden");
  }

  async function refreshPerformance() {
    const message = $("performance-message");
    try {
      const { search, scan, processed, history = [], slow = [], recovery } = await apiFetch("/api/diagnostics");
      const timing = s => s.count
        ? `${s.count} 次 · 平均 ${s.mean_ms} ms · P95 ${s.p95_ms} ms` : "暂无搜索记录";
      renderMetrics($("performance-details"), [
        ...(recovery ? [["启动恢复", recovery]] : []),
        ["快速搜索", timing(search.fast)],
        ["语义搜索", timing(search.semantic)],
        ["最近扫描", scan ? `${scan.scanned} 个文件 · 跳过 ${scan.skipped} 个 · ${scan.duration_ms} ms` : "暂无扫描记录"],
        ["扫描速度", scan?.duration_ms ? `${Math.round(scan.scanned * 1000 / scan.duration_ms)} 个文件/秒` : "暂无数据"],
        ["语义搜索降级", search.semantic.count ? `${search.semantic.degraded} / ${search.semantic.count} 次` : "暂无数据"],
        ["本次启动已处理的 AI 任务", `${processed} 个`],
        ...history.map(h => [h.ended + " · P95", `快速 ${h.fast_ms ?? "—"} / 语义 ${h.semantic_ms ?? "—"} ms`]),
        ...slow.map(s => [s.time + " · 慢查询", `${s.mode === "fast" ? "快速" : "语义"} ${s.ms} ms · ${s.total} 条 · 偏移 ${s.offset}${s.filtered ? " · 已筛选" : ""}${s.degraded ? " · 已降级" : ""}`]),
      ]);
      message.textContent = `${new Date().toLocaleTimeString()} 更新 · 本次启动每种模式最近 100 次搜索，95% 的搜索耗时不超过 P95。列出本次最近 5 条 ≥500 ms 的慢查询。正常退出时保留最近 7 次有搜索记录的会话 P95，不保存搜索词或路径。`;
    } catch (err) {
      message.textContent = "刷新失败，" + err.message;
    }
  }

  async function checkHealth(repair) {
    if (storageBusy) return;
    storageBusy = true;
    const message = $("health-message");
    const fix = $("health-repair");
    const check = $("health-check");
    check.disabled = fix.disabled = true;
    try {
      if (repair && !await openConfirmModal({
        title: "自动修复索引",
        message: "将重新检测并修复异常索引，清理失去文件关联的索引记录。缺失的正文需再次扫描提取。",
        note: "不会改动原文件。修复期间请勿退出，复检失败会回滚。",
        confirmText: "开始修复",
      })) return;
      fix.classList.add("hidden");
      message.textContent = repair ? "正在修复并复检，请勿退出…" : "正在检测，索引写入会等待…";
      const r = await apiFetch("/api/diagnostics/" + (repair ? "repair" : "check"), { method: "POST" });
      if (r.blocked) {
        message.textContent = r.blocked + " 已停用自动修复。";
        return;
      }
      const names = { fts: "全文校验异常", missing: "缺少全文记录", metadata: "文件信息不符",
        compact: "紧凑索引名称不符", files_fts: "孤立全文记录", compact_fts: "孤立紧凑记录", passages: "分段向量异常" };
      const summary = Object.entries(r.repaired || r.issues).filter(([, n]) => n)
        .map(([key, n]) => `${names[key]} ${n}`).join("、");
      const status = r.repaired ? "已修复并通过复检" : r.healthy ? "检查通过" : "发现异常";
      message.textContent = [status, summary, r.issues.passages == null ? "向量引擎不可用，已跳过向量检测" : "",
        `耗时 ${r.duration_ms} ms`, r.rescan ? `请重新扫描以恢复 ${r.rescan} 个文件的正文。` : ""].filter(Boolean).join(" · ");
      if (!r.healthy) fix.classList.remove("hidden");
    } catch (err) {
      message.textContent = err.message;
    } finally {
      check.disabled = fix.disabled = storageBusy = false;
    }
  }

  let storageBusy = false;
  async function manageStorage(action) {
    if (storageBusy) return;
    storageBusy = true;
    const message = $("storage-message");
    const buttons = ["refresh", "convert", "vacuum"].map(key => $("storage-" + key));
    buttons.forEach(btn => { btn.disabled = true; });
    try {
      message.textContent = "正在统计索引空间…";
      const stats = await apiFetch("/api/storage");
      renderStorageDetails(stats);
      message.textContent = "各项为数据块大小，不含原文、元数据及页面开销。空闲页可以复用，实际释放量以整理结果为准。";
      if (action === "refresh") return;
      const convert = action === "convert";
      if (convert && !stats.legacy_files) {
        message.textContent = "没有需要转换的旧索引。";
        return;
      }
      const confirmed = await openConfirmModal({
        title: convert ? "转换旧索引" : "整理数据库",
        message: convert
          ? `将 ${stats.legacy_files} 份代码、配置等文件转为紧凑索引。保留已提取的正文，搜索排序可能变化。完成后可再整理数据库。`
          : `数据库当前为 ${formatBytes(stats.database_bytes)}，其中空闲页 ${formatBytes(stats.free_bytes)}。将重新打包数据库以回收空间。`,
        note: `不改动原文件。请预留 ${formatBytes(stats.database_bytes * 2)} 磁盘空间。维护期间索引写入会等待，请勿退出程序。`,
        confirmText: convert ? "开始转换" : "开始整理",
      });
      if (!confirmed) return;
      message.textContent = convert ? "正在重建并校验全文索引，请勿退出…" : "正在整理数据库，请勿退出…";
      const { before, after, converted } = await apiFetch("/api/storage/" + action, { method: "POST" });
      renderStorageDetails(after);
      const saved = before.database_bytes - after.database_bytes;
      message.textContent = convert
        ? `已转换 ${converted} 份旧索引。可继续整理数据库以回收空闲页。`
        : `整理完成。数据库由 ${formatBytes(before.database_bytes)} 变为 ${formatBytes(after.database_bytes)}。` +
          (saved > 0 ? `减少 ${formatBytes(saved)}。` : "");
    } catch (err) {
      message.textContent = err.message;
      showToast(err.message, "error");
    } finally {
      storageBusy = false;
      buttons.forEach(btn => { btn.disabled = false; });
    }
  }

  function renderSettings(config, status) {
    const hotkeyVal = config.hotkey || "Alt+Space";
    if (!state.hotkeyDirty && !state.settingsDirty) {
      $("setting-hotkey").value = hotkeyVal;
      document.querySelectorAll?.("[data-hotkey-preset]").forEach((btn) => {
        btn.classList?.toggle("active", (btn.dataset.hotkeyPreset || "") === hotkeyVal);
      });
    }
    if (!state.settingsDirty) {
      $("setting-theme").value = config.theme || "light";
      $("setting-ignore-dirs").value = (config.ignore_dirs || []).join(", ");

      $("setting-scheduler-mode").value = config.scheduler_mode || "balanced";
      $("setting-cpu-threshold").value = config.scheduler_cpu_threshold_percent ?? 60;
      $("setting-llm-timeout").value = config.llm_idle_timeout_seconds ?? 180;
      $("setting-embed-timeout").value = config.embedder_idle_unload_seconds ?? 180;
      const maxParseEl = $("setting-max-parse-mb");
      if (maxParseEl) maxParseEl.value = Math.max(1, Math.round((config.max_parse_size_bytes || 20 * 1024 * 1024) / (1024 * 1024)));
      $("setting-dnd").checked = Boolean(config.do_not_disturb);
      const ocrEnabledEl = $("setting-ocr-enabled");
      if (ocrEnabledEl) ocrEnabledEl.checked = config.ocr_enabled !== false;
      const schedEnabledEl = $("setting-scheduler-enabled");
      if (schedEnabledEl) schedEnabledEl.checked = config.scheduler_enabled !== false;
      const ocrDetEl = $("setting-ocr-det-model");
      if (ocrDetEl) ocrDetEl.value = config.ocr_det_model_path || "";
      const ocrRecEl = $("setting-ocr-rec-model");
      if (ocrRecEl) ocrRecEl.value = config.ocr_rec_model_path || "";
      const ocrClsEl = $("setting-ocr-cls-model");
      if (ocrClsEl) ocrClsEl.value = config.ocr_cls_model_path || "";
      $("setting-text-embed-model").value = config.text_embedding_model_path || "";
      $("setting-text-embed-tok").value = config.text_embedding_tokenizer_path || "";
      $("setting-clip-text-model").value = config.clip_text_model_path || "";
      $("setting-clip-image-model").value = config.clip_image_model_path || "";
      $("setting-clip-tok").value = config.clip_tokenizer_path || "";
      $("setting-llama-bin").value = config.llama_server_bin || "";
      $("setting-llm-model").value = config.llm_model_path || "";
      const gpuEl = $("setting-llm-gpu-layers");
      if (gpuEl) gpuEl.value = config.llm_gpu_layers ?? 99;
      const ctxEl = $("setting-llm-ctx-size");
      if (ctxEl) ctxEl.value = config.llm_ctx_size ?? 4096;
      const portEl = $("setting-llm-port");
      if (portEl) portEl.value = config.llm_port ?? 18766;
    }

    const archList = $("archive-dirs-list");
    if (archList) {
      archList.innerHTML = "";
      (config.archive_dirs || []).forEach((dirPath, idx) => {
        const { name } = splitPath(dirPath);
        const li = document.createElement("li");
        li.className = "chip-item";
        li.innerHTML = `
          <div class="chip-dir-info">
            <span class="chip-dir-name">${escapeHtml(name || dirPath)}</span>
            <span class="chip-dir-path">${escapeHtml(dirPath)}</span>
          </div>
          <button class="ghost-btn compact" data-remove-archive="${idx}">移除</button>
        `;
        archList.appendChild(li);
      });
      if (!config.archive_dirs || config.archive_dirs.length === 0) {
        archList.innerHTML = `<li class="muted">未配置外部归档目录（默认仅允许在监听目录内整理或隔离）。</li>`;
      }
    }

    const commonBar = $("common-dirs-bar");
    if (commonBar) {
      commonBar.innerHTML = "";
      if (state.commonDirs.length === 0) {
        commonBar.innerHTML = `<span class="muted">请点击右上角“选择文件夹”添加常用目录</span>`;
      } else {
        state.commonDirs.forEach((cd) => {
          const btn = document.createElement("button");
          btn.className = cd.already_watched ? "chip-btn" : "ghost-btn compact";
          btn.disabled = cd.already_watched;
          btn.dataset.addCommonDir = cd.path;
          btn.title = cd.path;
          btn.textContent = cd.already_watched ? `✓ ${cd.label}` : `+ ${cd.label}`;
          commonBar.appendChild(btn);
        });
      }
    }

    const installNote = $("install-exclusion");
    if (installNote) installNote.textContent = config.excluded_install_dir
      ? "扫描、监听和整理会自动跳过安装目录 " + config.excluded_install_dir : "";
    const watchList = $("watch-dirs-list");
    watchList.innerHTML = "";
    (config.watch_dirs || []).forEach((dirPath, idx) => {
      const { name } = splitPath(dirPath);
      const li = document.createElement("li");
      li.className = "chip-item";
      li.innerHTML = `
        <div class="chip-dir-info">
          <span class="chip-dir-name">${escapeHtml(name || dirPath)}</span>
          <span class="chip-dir-path">${escapeHtml(dirPath)}</span>
        </div>
        <button class="ghost-btn compact" data-remove-watch="${idx}">移除</button>
      `;
      watchList.appendChild(li);
    });
    if (!config.watch_dirs || config.watch_dirs.length === 0) {
      watchList.innerHTML = `<li class="muted">暂未添加文件夹，点击上方常用位置或“+ 选择文件夹”即可开始。</li>`;
    }

    const ai = status.ai || {};
    const q = ai.scheduler?.queue || {};
    renderStorageSummary(status.sqlite);
    const lastScan = status.scanner?.last_scan_stats;
    const kv = $("settings-status-grid");
    kv.innerHTML = `
      <div class="kv-box"><div class="kv-label">本地数据库</div><div class="kv-value">${escapeHtml(status.sqlite.journal_mode)} · 向量引擎 ${status.index.vec_available ? "可用" : "不可用"}</div></div>
      <div class="kv-box"><div class="kv-label">最近扫描 · 监听根目录</div><div class="kv-value">${lastScan
        ? `USN 增量 ${Number(lastScan.journal_roots || 0)} · 完整遍历 ${Number(lastScan.full_roots || 0)} · 检查 ${Number(lastScan.scanned || 0)} 项${lastScan.cancelled ? "（已停止）" : ""}`
        : "本次运行尚无扫描记录"}</div></div>
      <div class="kv-box"><div class="kv-label">后台任务队列</div><div class="kv-value">CPU ${ai.scheduler?.cpu_percent ?? 0}% · 待处理 ${q.pending ?? 0}</div></div>
      <div class="kv-box"><div class="kv-label">已生成向量</div><div id="settings-vector-counts" class="kv-value">文本 ${status.index.text_embeddings ?? 0} · 分段 ${status.index.text_passages ?? 0} · 图片 ${status.index.image_embeddings ?? 0}</div></div>
      <div class="kv-box"><div class="kv-label">离线文字识别 (OCR)</div><div class="kv-value">${escapeHtml(ai.ocr?.detail || "-")}</div></div>
      <div class="kv-box"><div class="kv-label">语义向量模型</div><div class="kv-value">${escapeHtml(ai.embedder?.text_embedder?.detail || "-")}</div></div>
      <div class="kv-box"><div class="kv-label">本地大模型 (LLM)</div><div class="kv-value">${escapeHtml(ai.llm?.detail || "-")}</div></div>
    `;
  }

  function formatDurationMs(ms) {
    const totalSec = Math.max(0, Number(ms || 0) / 1000);
    if (totalSec < 10) return `${totalSec.toFixed(1)} 秒`;
    const rounded = Math.round(totalSec);
    if (rounded < 60) return `${rounded} 秒`;
    const mins = Math.floor(rounded / 60);
    const secs = rounded % 60;
    return secs > 0 ? `${mins} 分 ${secs} 秒` : `${mins} 分钟`;
  }

  function translateScanPhase(phase) {
    const map = {
      idle: "待命",
      starting: "准备中",
      discovering: "统计文件",
      indexing: "索引正文",
      reconciling: "同步记录",
      completed: "已完成",
      cancelled: "已停止",
      error: "出错",
    };
    return map[phase] || phase || "准备中";
  }

  function syncScanButtons(scanning) {
    const scanBtn = $("scan-now-btn");
    const miniScanBtn = $("quick-scan-mini-btn");
    const emptyScanBtn = $("empty-scan-now-btn");
    if (scanBtn) {
      scanBtn.disabled = Boolean(scanning);
      scanBtn.textContent = scanning ? "正在扫描…" : "立即扫描所有文件夹";
    }
    if (miniScanBtn) {
      miniScanBtn.disabled = Boolean(scanning);
      miniScanBtn.textContent = scanning ? "扫描中…" : "刷新索引";
    }
    if (emptyScanBtn && emptyScanBtn.isConnected !== false) {
      emptyScanBtn.disabled = Boolean(scanning);
      emptyScanBtn.textContent = scanning ? "正在扫描…" : "立即扫描文件";
    }
    syncStatusBadge();
  }

  function clearScanAutoCloseTimer() {
    if (scanAutoCloseTimer !== null && typeof clearTimeout === "function") {
      clearTimeout(scanAutoCloseTimer);
    }
    scanAutoCloseTimer = null;
  }

  function stopScanPolling() {
    scanPollToken += 1;
    if (scanPollTimer !== null && typeof clearTimeout === "function") {
      clearTimeout(scanPollTimer);
    }
    scanPollTimer = null;
  }

  function openScanProgressModal() {
    clearScanAutoCloseTimer();
    state.scanModalOpen = true;
    state.scanBackgrounded = false;
    $("scan-progress-modal")?.classList?.remove("hidden");
    if (state.scanProgress) {
      renderScanProgress(state.scanProgress);
    }
    const cancelBtn = $("scan-modal-cancel-btn");
    const doneBtn = $("scan-modal-done-btn");
    if (state.isScanning && cancelBtn && !cancelBtn.disabled) {
      cancelBtn.focus?.();
    } else if (!state.isScanning && doneBtn) {
      doneBtn.focus?.();
    }
  }

  function closeScanProgressModal({ minimize = false } = {}) {
    clearScanAutoCloseTimer();
    state.scanModalOpen = false;
    state.scanBackgrounded = Boolean(minimize && state.isScanning);
    $("scan-progress-modal")?.classList?.add("hidden");
  }

  function renderScanProgress(progress) {
    if (!progress) return;
    state.scanProgress = progress;
    const phase = progress.phase || "idle";
    const isRunning = Boolean(progress.is_scanning);
    const isIndeterminate = phase === "starting" || phase === "discovering";
    const totalFiles = Number(progress.total_files || 0);
    const processedFiles = Number(progress.processed_files || 0);
    const discoveredFiles = Number(progress.discovered_files || 0);
    const discoveredDirs = Number(progress.discovered_dirs || 0);
    const pct = phase === "completed" ? 100 : Math.max(0, Math.min(100, Number(progress.percent || 0)));
    const issues = Number(progress.locked || 0) + Number(progress.errors || 0);

    const titleEl = $("scan-modal-title");
    if (titleEl) {
      titleEl.textContent =
        phase === "completed" ? "扫描完成"
        : phase === "cancelled" ? "扫描已停止"
        : phase === "error" ? "扫描失败"
        : "正在扫描文件索引";
    }

    const phasePill = $("scan-phase-pill");
    if (phasePill) {
      phasePill.textContent = translateScanPhase(phase);
      phasePill.className =
        phase === "completed" ? "pill ok"
        : phase === "cancelled" ? "pill warn"
        : phase === "error" ? "pill err"
        : "pill";
    }

    let labelText = "正在准备扫描任务…";
    let percentText = "准备中";
    if (phase === "discovering") {
      labelText = `正在统计文件数量（已发现 ${discoveredFiles} 个文件，${discoveredDirs} 个目录）…`;
      percentText = "统计中…";
    } else if (phase === "indexing") {
      labelText = `正在检查与索引文件 (${processedFiles} / ${totalFiles})`;
      percentText = `${Math.round(pct)}%`;
    } else if (phase === "reconciling") {
      labelText = "正在清理已删除的文件记录…";
      percentText = `${Math.round(pct)}%`;
    } else if (phase === "completed") {
      labelText = `已完成，共检查 ${processedFiles} 个文件`;
      percentText = "100%";
    } else if (phase === "cancelled") {
      labelText = `已停止（已检查 ${processedFiles} / ${totalFiles || discoveredFiles} 个文件）`;
      percentText = `${Math.round(pct)}%`;
    } else if (phase === "error") {
      labelText = "扫描过程中出现错误";
      percentText = `${Math.round(pct)}%`;
    }

    if (progress.source === "startup") {
      const mode = progress.journal_roots && !progress.full_roots ? "USN 增量同步" : "启动同步";
      labelText = `${mode} · ${labelText}`;
    }
    const labelEl = $("scan-progress-label");
    if (labelEl) labelEl.textContent = labelText;
    const percentEl = $("scan-progress-percent");
    if (percentEl) percentEl.textContent = percentText;

    const trackEl = $("scan-progress-track");
    trackEl?.setAttribute?.("aria-valuenow", String(Math.round(pct)));
    const fillEl = $("scan-progress-fill");
    if (fillEl) {
      fillEl.classList?.toggle("indeterminate", isRunning && isIndeterminate);
      fillEl.classList?.toggle("is-done", phase === "completed");
      fillEl.classList?.toggle("is-warn", phase === "cancelled");
      fillEl.classList?.toggle("is-error", phase === "error");
      if (fillEl.style) {
        fillEl.style.width = isRunning && isIndeterminate ? "" : `${pct}%`;
      }
    }

    const metaEl = $("scan-progress-meta");
    if (metaEl) {
      const elapsedMs = Number(progress.elapsed_ms || 0);
      const elapsedStr = formatDurationMs(elapsedMs);
      if (phase === "indexing" && processedFiles >= 5 && elapsedMs >= 1000 && totalFiles > processedFiles) {
        const remainingMs = ((totalFiles - processedFiles) / processedFiles) * elapsedMs;
        metaEl.textContent = `已用 ${elapsedStr} · 预计还需 ${formatDurationMs(remainingMs)}`;
      } else if (Number(progress.roots_total || 0) > 1) {
        const activeRoot = Math.min(
          Number(progress.roots_completed || 0) + (isRunning ? 1 : 0),
          Number(progress.roots_total)
        );
        metaEl.textContent = `已用 ${elapsedStr} · 目录 ${activeRoot}/${progress.roots_total}`;
      } else {
        metaEl.textContent = `已用 ${elapsedStr}`;
      }
    }

    const curNameEl = $("scan-current-name");
    const curDirEl = $("scan-current-dir");
    if (curNameEl && curDirEl) {
      if (progress.current_path) {
        const { name, dir } = splitPath(progress.current_path);
        curNameEl.textContent = name || progress.current_path;
        curDirEl.textContent = dir || progress.current_root || "";
        curDirEl.title = progress.current_path;
      } else {
        curNameEl.textContent = isRunning ? "正在准备…" : (phase === "completed" ? "全部目录扫描完成" : "无");
        curDirEl.textContent = progress.current_root || "";
        curDirEl.title = progress.current_root || "";
      }
    }

    const scannedEl = $("scan-stat-scanned");
    if (scannedEl) {
      scannedEl.textContent = totalFiles > 0 ? `${processedFiles} / ${totalFiles}` : String(discoveredFiles || processedFiles);
    }
    const indexedEl = $("scan-stat-indexed");
    if (indexedEl) indexedEl.textContent = String(progress.indexed || 0);
    const unchangedEl = $("scan-stat-unchanged");
    if (unchangedEl) unchangedEl.textContent = String(progress.skipped_unchanged || 0);
    const issuesEl = $("scan-stat-issues");
    if (issuesEl) {
      issuesEl.textContent = String(issues);
      issuesEl.classList?.toggle("warn", issues > 0);
    }

    const noteEl = $("scan-modal-note");
    if (noteEl) {
      let noteText = "";
      if (phase === "error" && progress.error) {
        noteText = `扫描出错：${progress.error}`;
      } else if (phase === "cancelled") {
        noteText = "扫描已手动停止；已处理的文件已保存到本地索引，未扫描的文件记录保持不变。";
      } else if (phase === "completed" && (issues > 0 || Number(progress.removed || 0) > 0)) {
        const parts = [];
        if (Number(progress.removed || 0) > 0) parts.push(`已清理失效记录 ${progress.removed} 条`);
        if (issues > 0) parts.push(`有 ${issues} 个文件被占用或无法读取，将在下次扫描时重试`);
        noteText = parts.join("；");
      }
      if (noteText) {
        noteEl.textContent = noteText;
        noteEl.classList?.remove("hidden");
      } else {
        noteEl.classList?.add("hidden");
      }
    }

    const bgBtn = $("scan-modal-bg-btn");
    const cancelBtn = $("scan-modal-cancel-btn");
    const doneBtn = $("scan-modal-done-btn");
    bgBtn?.classList?.toggle("hidden", !isRunning);
    if (cancelBtn) {
      cancelBtn.classList?.toggle("hidden", !isRunning);
      const stopping = Boolean(progress.cancel_requested || state.scanCancelPending);
      cancelBtn.disabled = stopping;
      cancelBtn.textContent = stopping ? "正在停止…" : "停止扫描";
    }
    doneBtn?.classList?.toggle("hidden", isRunning);

    const banner = $("scan-top-banner");
    if (banner) {
      banner.classList?.toggle("hidden", !isRunning);
      const bannerFill = $("scan-banner-fill");
      if (bannerFill) {
        bannerFill.classList?.toggle("indeterminate", isRunning && isIndeterminate);
        if (bannerFill.style) {
          bannerFill.style.width = isIndeterminate ? "" : `${pct}%`;
        }
      }
      const bannerText = $("scan-banner-text");
      if (bannerText) {
        if (phase === "starting") bannerText.textContent = "准备扫描…";
        else if (phase === "discovering") bannerText.textContent = discoveredFiles > 0 ? `统计文件中 (${discoveredFiles})…` : "统计文件中…";
        else if (phase === "reconciling") bannerText.textContent = "更新索引记录中…";
        else bannerText.textContent = totalFiles > 0 ? `正在扫描 (${processedFiles}/${totalFiles})` : "扫描中…";
      }
      const bannerFile = $("scan-banner-file");
      if (bannerFile) {
        bannerFile.textContent = progress.current_path || "";
        bannerFile.title = progress.current_path || "";
      }
      const bannerPct = $("scan-banner-pct");
      if (bannerPct) {
        bannerPct.textContent = isIndeterminate ? "…" : `${Math.round(pct)}%`;
      }
      const bannerCancelBtn = $("scan-banner-cancel-btn");
      if (bannerCancelBtn) {
        const stopping = Boolean(progress.cancel_requested || state.scanCancelPending);
        bannerCancelBtn.disabled = stopping;
        bannerCancelBtn.textContent = stopping ? "停止中…" : "停止";
      }
    }
  }

  async function finishScanCycle(progress, { announce = true } = {}) {
    stopScanPolling();
    state.isScanning = false;
    state.scanCancelPending = false;
    syncScanButtons(false);
    renderScanProgress(progress);

    await refreshStatusAndConfig();
    await performSearch();

    if (announce) {
      if (progress.phase === "cancelled") {
        showToast(
          `已停止扫描（已检查 ${progress.processed_files || 0} 个文件，新收录 ${progress.indexed || 0} 个）`,
          "warn"
        );
      } else if (progress.phase === "error") {
        showToast(`扫描失败: ${progress.error || "未知错误"}`, "error");
      } else {
        const removedPart = Number(progress.removed || 0) > 0 ? `，清理失效 ${progress.removed} 个` : "";
        showToast(
          `扫描完成：共检查 ${progress.processed_files || 0} 个文件，新收录 ${progress.indexed || 0} 个${removedPart}`,
          "success"
        );
      }
    }

    const cleanCompletion =
      progress.phase === "completed"
      && Number(progress.errors || 0) === 0
      && Number(progress.locked || 0) === 0;
    if (state.scanModalOpen && !state.scanBackgrounded && cleanCompletion && typeof setTimeout === "function") {
      clearScanAutoCloseTimer();
      scanAutoCloseTimer = setTimeout(() => {
        scanAutoCloseTimer = null;
        if (!state.isScanning && state.scanModalOpen) {
          closeScanProgressModal({ minimize: false });
        }
      }, 900);
    }
  }

  async function pollScanProgressOnce(token, expectedScanId = null, { announce = true, failCount = 0 } = {}) {
    if (token !== scanPollToken) return;
    try {
      const progress = await apiFetch("/api/scan/progress");
      if (token !== scanPollToken) return;
      renderScanProgress(progress);
      const isTerminal =
        !progress.is_scanning
        && (
          expectedScanId == null
          || Number(progress.scan_id || 0) >= Number(expectedScanId)
          || ["completed", "cancelled", "error"].includes(progress.phase)
        );
      if (isTerminal) {
        await finishScanCycle(progress, { announce });
        return;
      }
      if (typeof setTimeout === "function") {
        scanPollTimer = setTimeout(() => {
          void pollScanProgressOnce(token, expectedScanId, { announce, failCount: 0 });
        }, 200);
      }
    } catch (err) {
      if (token !== scanPollToken) return;
      if (failCount < 2 && typeof setTimeout === "function") {
        scanPollTimer = setTimeout(() => {
          void pollScanProgressOnce(token, expectedScanId, { announce, failCount: failCount + 1 });
        }, 400);
        return;
      }
      stopScanPolling();
      state.isScanning = false;
      state.scanCancelPending = false;
      syncScanButtons(false);
      $("scan-top-banner")?.classList?.add("hidden");
      showToast(`读取扫描进度失败: ${err.message}`, "error");
    }
  }

  function startScanPolling(expectedScanId = null, { announce = true } = {}) {
    stopScanPolling();
    const token = scanPollToken;
    state.activeScanId = expectedScanId ?? state.activeScanId;
    state.isScanning = true;
    syncScanButtons(true);
    return pollScanProgressOnce(token, expectedScanId, { announce, failCount: 0 });
  }

  function attachRunningScanIfAny(status) {
    if (!status?.scanner?.is_scanning || state.isScanning) return;
    const progress = status.scanner.progress;
    if (progress) {
      renderScanProgress(progress);
    }
    state.scanBackgrounded = true;
    void startScanPolling(progress?.scan_id ?? null, { announce: true });
  }

  async function cancelActiveScan() {
    if (!state.isScanning || state.scanCancelPending) return;
    state.scanCancelPending = true;
    const cancelBtn = $("scan-modal-cancel-btn");
    const bannerCancelBtn = $("scan-banner-cancel-btn");
    if (cancelBtn) {
      cancelBtn.disabled = true;
      cancelBtn.textContent = "正在停止…";
    }
    if (bannerCancelBtn) {
      bannerCancelBtn.disabled = true;
      bannerCancelBtn.textContent = "停止中…";
    }
    try {
      const progress = await apiFetch("/api/scan/cancel", { method: "POST" });
      renderScanProgress(progress);
    } catch (err) {
      state.scanCancelPending = false;
      if (cancelBtn) {
        cancelBtn.disabled = false;
        cancelBtn.textContent = "停止扫描";
      }
      if (bannerCancelBtn) {
        bannerCancelBtn.disabled = false;
        bannerCancelBtn.textContent = "停止";
      }
      showToast(`停止扫描失败: ${err.message}`, "error");
    }
  }

  async function runScanAndRefresh(announce = true) {
    if ((state.config?.watch_dirs || []).length === 0) {
      if (announce) showToast("请先添加至少一个要管理的文件夹后再扫描", "warn");
      return;
    }
    if (state.isScanning) {
      openScanProgressModal();
      return;
    }
    state.isScanning = true;
    state.scanCancelPending = false;
    state.scanBackgrounded = false;
    syncScanButtons(true);
    renderScanProgress({
      scan_id: 0,
      is_scanning: true,
      phase: "starting",
      total_files: 0,
      processed_files: 0,
      discovered_files: 0,
      discovered_dirs: 0,
      indexed: 0,
      skipped_unchanged: 0,
      locked: 0,
      errors: 0,
      percent: 0,
      elapsed_ms: 0,
      current_path: "",
      current_root: "",
    });
    openScanProgressModal();

    try {
      const res = await apiFetch("/api/scan", { method: "POST", body: JSON.stringify({ background: true }) });
      if (res && (res.status === "started" || res.status === "already_running")) {
        if (res.status === "already_running") {
          showToast("检测到已有扫描正在进行，已接入当前扫描进度", "info");
        }
        if (res.progress) {
          renderScanProgress(res.progress);
        }
        state._scanPollingPromise = startScanPolling(res.scan_id ?? null, { announce });
        return;
      }

      const st = res?.stats || {};
      const completedProgress = res?.progress || {
        scan_id: res?.scan_id || 0,
        is_scanning: false,
        phase: st.cancelled ? "cancelled" : "completed",
        total_files: st.scanned || 0,
        processed_files: st.scanned || 0,
        discovered_files: st.scanned || 0,
        indexed: st.indexed || 0,
        skipped_unchanged: st.skipped_unchanged || 0,
        changed_during_scan: st.changed_during_scan || 0,
        removed: st.removed || 0,
        locked: st.locked || 0,
        errors: st.errors || 0,
        percent: 100,
        elapsed_ms: st.duration_ms || 0,
      };
      await finishScanCycle(completedProgress, { announce });
      if (typeof setTimeout !== "function") {
        closeScanProgressModal({ minimize: false });
      }
    } catch (err) {
      stopScanPolling();
      state.isScanning = false;
      state.scanCancelPending = false;
      syncScanButtons(false);
      $("scan-top-banner")?.classList?.add("hidden");
      closeScanProgressModal({ minimize: false });
      showToast(`扫描失败: ${err.message}`, "error");
    }
  }

  async function addWatchDirAndScan(rawDirPath, triggerBtn = null) {
    const val = String(rawDirPath || "").trim();
    if (!val) {
      showToast("请输入或选择一个文件夹路径", "warn");
      return;
    }
    if (!state.config) {
      showToast("配置尚未加载完成，请稍后重试", "warn");
      return;
    }
    const normVal = val.replace(/[\\/]+$/, "").toLowerCase();
    const existingDirs = state.config.watch_dirs || [];
    const alreadyExists = existingDirs.some((d) => String(d).replace(/[\\/]+$/, "").toLowerCase() === normVal);
    if (alreadyExists) {
      showToast("该文件夹已在管理列表中，正在重新扫描…", "info");
      await runScanAndRefresh(true);
      return;
    }
    await withButtonBusy(triggerBtn, "添加中…", async () => {
      const dirs = Array.from(new Set([...existingDirs, val]));
      try {
        await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ watch_dirs: dirs }) });
        const newInput = $("new-watch-dir-input");
        if (newInput) newInput.value = "";
        showToast("已添加文件夹，正在自动扫描文件…", "info");
        await refreshStatusAndConfig();
        await runScanAndRefresh(true);
      } catch (err) {
        showToast(`添加失败: ${err.message}`, "error");
      }
    });
  }

  // ---------------- Search & Quick Preview ----------------
  function getFileCategoryClass(ext) {
    const low = (ext || "").toLowerCase();
    if ([".pdf", ".docx", ".doc", ".rtf", ".odt"].includes(low)) return "ft-doc";
    if ([".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif", ".bmp", ".gif"].includes(low)) return "ft-img";
    if ([".xlsx", ".xls", ".csv", ".pptx", ".ppt"].includes(low)) return "ft-sheet";
    if ([".txt", ".md", ".json", ".py", ".js", ".ts", ".html", ".css", ".xml", ".yaml", ".yml", ".log"].includes(low)) return "ft-code";
    if ([".zip", ".rar", ".7z", ".tar", ".gz", ".exe", ".msi"].includes(low)) return "ft-archive";
    return "ft-other";
  }

  function getFileIconSvg(ext) {
    const low = (ext || "").toLowerCase();
    if ([".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif", ".bmp", ".gif"].includes(low)) {
      return `<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="3" y="4" width="14" height="12" rx="2"/><circle cx="7.5" cy="8" r="1.2"/><path d="M3.5 14l4-3.5 3 2.5 2.5-2 3.5 3"/></svg>`;
    }
    if ([".zip", ".rar", ".7z", ".tar", ".gz"].includes(low)) {
      return `<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4" y="3.5" width="12" height="13" rx="2"/><path d="M10 3.5v13M8.5 6.5h3M8.5 9.5h3M8.5 12.5h3"/></svg>`;
    }
    if ([".xlsx", ".xls", ".csv"].includes(low)) {
      return `<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="3.5" y="4" width="13" height="12" rx="1.8"/><path d="M3.5 8h13M3.5 12h13M8.5 4v12"/></svg>`;
    }
    return `<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M5 3.5h6.5L15 7v9.5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1v-12a1 1 0 0 1 1-1z"/><path d="M11.5 3.5V7H15"/></svg>`;
  }

  async function setSearchMode(mode, { announce = true } = {}) {
    const next = mode === "semantic" ? "semantic" : "fast";
    state.searchMode = next;
    $("mode-fast-btn")?.classList?.toggle("active", next === "fast");
    $("mode-semantic-btn")?.classList?.toggle("active", next === "semantic");
    const result = await performSearch();
    if (announce && result && next === state.searchMode) {
      if (next === "semantic") {
        if (result.degraded_reason) {
          showToast("智能语义搜索受限，请查看搜索栏下方提示", "warn");
        } else {
          showToast("已切换为智能语义搜索", "info");
        }
      } else {
        showToast("已切换为关键词搜索", "info");
      }
    }
  }

  function updateClearSearchButton() {
    const val = $("search-input").value;
    $("search-clear-btn").classList.toggle("hidden", val.length === 0);
    $("search-kbd-hint")?.classList?.toggle("hidden", val.length > 0);
  }

  function describeActiveSearchFilters() {
    const parts = [];
    if (state.searchExt) {
      const catNames = {
        ".pdf,.docx,.doc,.rtf,.odt": "文档",
        ".jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff": "图片",
        ".xlsx,.xls,.csv,.pptx,.ppt": "表格/PPT",
        ".txt,.md,.json,.py,.js,.ts,.html,.css,.xml,.yaml,.yml,.log": "文本/代码",
        ".zip,.rar,.7z,.tar,.gz,.exe,.msi": "压缩/安装包",
      };
      parts.push(`类型：${catNames[state.searchExt] || state.searchExt}`);
    }
    if (state.searchDir) {
      parts.push(`文件夹：${splitPath(state.searchDir).name || state.searchDir}`);
    }
    if (state.searchTag) {
      parts.push(`标签：${state.searchTag}`);
    }
    return parts;
  }

  async function performSearch({ keepSelection = false, append = false, refreshPreview = true } = {}) {
    if (typeof clearTimeout === "function") clearTimeout(searchTimer);
    if (searchComposing) return;
    const q = $("search-input").value.trim();
    const ext = state.searchExt;
    const dirPrefix = state.searchDir;
    const [sortBy, sortOrder] = String(state.searchSort || "relevance:desc").split(":");
    const offset = append ? state.searchItems.length : 0;
    const params = new URLSearchParams({ q, mode: state.searchMode, limit: "80" });
    if (ext) params.set("ext", ext);
    if (dirPrefix) params.set("dir_prefix", dirPrefix);
    if (state.searchTag) params.set("tag", state.searchTag);
    if (sortBy && sortBy !== "relevance") {
      params.set("sort_by", sortBy);
      params.set("sort_order", sortOrder || "desc");
    }

    const query = params.toString();
    if (append && (state.searchPending || query !== state.displayedQuery)) return;
    if (offset > 0) params.set("offset", String(offset));
    if (!append && state.searchMode === "fast" && Array.from(q).length < 3) params.set("defer_total", "true");
    searchController?.abort();
    searchController = typeof AbortController === "function" ? new AbortController() : null;
    const version = ++state.searchVersion;
    state.searchPending = true;
    if (!append) {
      state.displayedQuery = null;
      const more = $("search-load-more-btn");
      if (more) more.disabled = true;
    }
    if (typeof clearTimeout === "function") clearTimeout(searchLoadingTimer);
    if (!append && typeof setTimeout === "function") {
      searchLoadingTimer = setTimeout(() => {
        if (version === state.searchVersion) {
          $("search-list")?.classList?.add("is-loading");
        }
      }, 180);
    }

    try {
      const res = await apiFetch(`/api/search?${params.toString()}`, { signal: searchController?.signal });
      if (version !== state.searchVersion) return;
      state.displayedQuery = query;
      const prevSelected = keepSelection ? getSelectedSearchItem() : null;
      const prevSelectedPath = prevSelected?.path || null;
      const selectedId = prevSelected?.id ?? null;
      const newItems = res.items || [];
      state.searchItems = append ? [...state.searchItems, ...newItems] : newItems;
      state.searchTotal = Number(res.total ?? state.searchItems.length);
      const foundIndex = selectedId != null ? state.searchItems.map((item) => item.id).lastIndexOf(selectedId) : -1;
      state.selectedIndex = state.searchItems.length ? (keepSelection ? foundIndex : Math.max(0, foundIndex)) : -1;
      const keptItem = foundIndex >= 0 ? state.searchItems[foundIndex] : null;
      const keptPathChanged = Boolean(keptItem && prevSelectedPath && keptItem.path !== prevSelectedPath);

      const tagPill = $("search-tag-filter-pill");
      if (tagPill) {
        if (state.searchTag) {
          tagPill.textContent = `标签: ${state.searchTag} ×`;
          tagPill.classList?.remove("hidden");
        } else {
          tagPill.classList?.add("hidden");
        }
      }

      const countEl = $("search-count-text");
      if (countEl) {
        if ((state.config?.watch_dirs || []).length === 0) {
          countEl.textContent = "";
        } else if (q || ext || dirPrefix || state.searchTag) {
          countEl.textContent = `找到 ${state.searchTotal} 个文件`;
        } else {
          countEl.textContent = state.searchTotal > 0 ? `最近文件 (${state.searchItems.length}/${state.searchTotal})` : "";
        }
      }

      const banner = $("search-mode-banner");
      if (banner) {
        if (state.searchMode === "semantic" && res.degraded_reason) {
          banner.innerHTML = `
            <span>${escapeHtml(res.degraded_reason)}</span>
            <button class="chip-btn" id="banner-open-ai-settings">查看 AI 设置</button>
          `;
          banner.classList?.remove("hidden");
          $("banner-open-ai-settings")?.addEventListener("click", openAiSettingsSection);
        } else {
          banner.classList?.add("hidden");
        }
      }

      renderSearchResults();
      if (res.total_exact === false) {
        if (typeof clearTimeout === "function") clearTimeout(searchLoadingTimer);
        $("search-list")?.classList?.remove("is-loading");
        if (countEl) countEl.textContent = `已显示 ${newItems.length} 个文件，正在统计…`;
        // Keep the rendered rows and selection usable during the exact count.
        params.delete("defer_total");
        let exact;
        try {
          exact = await apiFetch(`/api/search?${params.toString()}`, { signal: searchController?.signal });
        } catch (err) {
          if (version !== state.searchVersion) return;
          if (countEl) countEl.textContent = `已显示 ${newItems.length} 个文件，统计失败`;
          throw err;
        }
        if (version !== state.searchVersion) return;
        if (exact.items.length !== newItems.length || exact.items.some((item, i) => item.id !== newItems[i].id)) {
          const selected = getSelectedSearchItem()?.id;
          state.searchItems = exact.items;
          state.selectedIndex = exact.items.findIndex(item => item.id === selected);
          state.searchTotal = exact.total;
          renderSearchResults();
        } else {
          state.searchTotal = exact.total;
          renderSearchMore($("search-list"));
        }
        if (countEl) countEl.textContent = q || ext || dirPrefix || state.searchTag
          ? `找到 ${exact.total} 个文件` : `最近文件 (${exact.items.length}/${exact.total})`;
        Object.assign(res, exact);
      }
      if (state.previewOpen && state.selectedIndex < 0) {
        closePreview();
      } else if (refreshPreview && state.previewOpen && state.selectedIndex >= 0 && (!append || keptPathChanged)) {
        loadPreviewForSelected();
      }
      return res;
    } catch (err) {
      if (version === state.searchVersion) showToast(`搜索失败: ${err.message}`, "error");
    } finally {
      if (version === state.searchVersion) {
        searchController = null;
        state.searchPending = false;
        if (typeof clearTimeout === "function") clearTimeout(searchLoadingTimer);
        $("search-list")?.classList?.remove("is-loading");
      }
    }
  }

  function renderOnboardingCard(list) {
    const commonHtml = state.commonDirs
      .map((cd) => `
        <button class="quick-dir-btn" data-onboard-dir="${escapeHtml(cd.path)}">
          <span class="quick-dir-label">
            <span>+ ${escapeHtml(cd.label)}</span>
            <span class="pill">一键添加</span>
          </span>
          <span class="quick-dir-path">${escapeHtml(cd.path)}</span>
        </button>
      `)
      .join("");

    const manualHtml = hasPyWebView()
      ? `<button id="onboard-pick-folder" class="primary-btn">+ 选择其他文件夹</button>`
      : `<div class="inline-form" style="flex:1;">
           <input id="onboard-manual-dir" class="text-input" type="text" placeholder="输入文件夹路径，例如 D:\\Documents" />
           <button id="onboard-add-manual" class="primary-btn">添加并扫描</button>
         </div>`;

    list.innerHTML = `
      <div class="onboarding-card">
        <div class="onboarding-head">
          <h3>欢迎使用本地文件助手，先选一个要管的文件夹</h3>
          <p>选择后会自动建立本地索引，马上就能搜索文档内容、查找重复文件或一键归类整理。</p>
        </div>
        ${commonHtml ? `<div class="quick-dir-grid">${commonHtml}</div>` : ""}
        <div class="onboarding-actions">
          ${manualHtml}
          <button id="onboard-goto-settings" class="ghost-btn">打开设置页</button>
        </div>
        <div class="onboarding-trust">
          <span>✓ 100% 本地运行，绝不联网上传</span>
          <span>✓ 默认只读搜索，整理前先预览</span>
          <span>✓ 支持一键撤销还原</span>
        </div>
      </div>
    `;

    list.querySelectorAll("[data-onboard-dir]").forEach((btn) => {
      btn.addEventListener("click", () => addWatchDirAndScan(btn.dataset.onboardDir, btn));
    });
    $("onboard-pick-folder")?.addEventListener("click", async () => {
      const btn = $("onboard-pick-folder");
      const picked = await withButtonBusy(btn, "选择中…", async () => {
        try {
          return await window.pywebview.api.pick_folder();
        } catch (err) {
          showToast(`选择文件夹失败: ${err.message}`, "error");
          return null;
        }
      });
      if (picked) await addWatchDirAndScan(picked, btn);
    });
    $("onboard-add-manual")?.addEventListener("click", () => {
      addWatchDirAndScan($("onboard-manual-dir")?.value, $("onboard-add-manual"));
    });
    $("onboard-manual-dir")?.addEventListener("keydown", (e) => {
      if (isImeEvent(e)) return;
      if (e.key === "Enter") {
        e.preventDefault();
        e.stopPropagation();
        addWatchDirAndScan($("onboard-manual-dir")?.value, $("onboard-add-manual"));
      }
    });
    $("onboard-goto-settings")?.addEventListener("click", () => switchView("settings"));
  }

  function renderSearchResults() {
    const list = $("search-list");
    const watchDirs = state.config?.watch_dirs || [];
    const totalIndexed = state.status?.index?.total_files ?? 0;
    const hasQueryOrFilter = Boolean($("search-input").value.trim() || state.searchExt || state.searchDir || state.searchTag);

    if (state.searchItems.length === 0) {
      if (watchDirs.length === 0 && !hasQueryOrFilter) {
        renderOnboardingCard(list);
        return;
      }
      if (watchDirs.length > 0 && totalIndexed === 0 && !hasQueryOrFilter) {
        list.innerHTML = `
          <div class="onboarding-card">
            <div class="onboarding-head">
              <h3>文件夹已添加，点击立即扫描建立索引</h3>
              <p>已选择 ${watchDirs.length} 个文件夹，扫描完成后即可秒搜文件与文档正文。</p>
            </div>
            <div class="onboarding-actions">
              <button id="empty-scan-now-btn" class="primary-btn">立即扫描文件</button>
              <button id="empty-goto-settings-btn" class="ghost-btn">管理文件夹</button>
            </div>
          </div>
        `;
        $("empty-scan-now-btn")?.addEventListener("click", () => runScanAndRefresh(true));
        $("empty-goto-settings-btn")?.addEventListener("click", () => switchView("settings"));
        return;
      }
      const activeFilters = describeActiveSearchFilters();
      const filterHintHtml = activeFilters.length > 0
        ? `<div class="empty-state-sub">当前筛选：${escapeHtml(activeFilters.join(" · "))}</div>`
        : "";
      list.innerHTML = `
        <div class="empty-state">
          <div>没有找到匹配的文件</div>
          ${filterHintHtml}
          ${hasQueryOrFilter ? `<button id="reset-search-filters-btn" class="ghost-btn compact">清空搜索与筛选条件</button>` : ""}
        </div>
      `;
      $("reset-search-filters-btn")?.addEventListener("click", () => {
        $("search-input").value = "";
        updateClearSearchButton();
        state.searchExt = "";
        state.searchDir = "";
        state.searchTag = "";
        document.querySelectorAll(".cat-pill").forEach((b) => b.classList.toggle("active", b.dataset.catExt === ""));
        const dirSel = $("search-dir-filter");
        if (dirSel) dirSel.value = "";
        performSearch();
        showToast("已清空搜索与筛选条件", "info");
      });
      return;
    }

    list.innerHTML = "";
    state.searchItems.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "search-row" + (idx === state.selectedIndex ? " selected" : "");
      row.dataset.index = String(idx);
      const rel = item.relative_path || item.path;
      const { dir: relDir } = splitPath(rel);
      const displayDir = relDir || "根目录";
      const tagsHtml = (item.tags || [])
        .slice(0, 3)
        .map((t) => `<button type="button" class="tag-chip tag-chip-clickable" data-filter-tag="${escapeHtml(t)}" title="按标签筛选">${escapeHtml(t)}</button>`)
        .join("");
      const sourceText = (item.match_sources || []).map(source =>
        source === "vector" && item.passage_number ? `语义第 ${item.passage_number} 段` : translateMatchSource(source)
      ).join(" + ");
      const catClass = getFileCategoryClass(item.ext);

      row.innerHTML = `
        <div class="search-row-left">
          <span class="file-type-icon ${catClass}">${getFileIconSvg(item.ext)}</span>
          <div class="search-row-text">
            <div class="search-row-title">
              ${escapeHtml(item.filename)}
              ${tagsHtml ? `<span class="row-tags">${tagsHtml}</span>` : ""}
            </div>
            ${item.snippet ? `<div class="search-row-snippet">${renderSnippetHtml(item.snippet)}</div>` : ""}
            <div class="search-row-path" title="${escapeHtml(item.path)}">${escapeHtml(displayDir)}</div>
          </div>
        </div>
        <div class="search-row-right">
          <div class="row-actions">
            <button class="row-action-btn" data-row-act="preview" data-row-idx="${idx}" title="在右侧预览">预览</button>
            <button class="row-action-btn" data-row-act="open" data-row-idx="${idx}" title="用系统默认程序打开">打开</button>
            <button class="row-action-btn" data-row-act="reveal" data-row-idx="${idx}" title="在资源管理器中定位">位置</button>
          </div>
          <div class="search-row-meta">
            <span>${formatBytes(item.size)}</span>
            <span>${sourceText ? `${escapeHtml(sourceText)} · ` : ""}${formatRelativeTimeNs(item.mtime_ns)}</span>
          </div>
        </div>
      `;

      row.addEventListener("click", (e) => {
        const tagBtn = e.target.closest("[data-filter-tag]");
        if (tagBtn) {
          e.stopPropagation();
          const chosenTag = tagBtn.dataset.filterTag || "";
          state.searchTag = chosenTag;
          performSearch();
          if (chosenTag) showToast(`已按标签「${chosenTag}」筛选`, "info");
          return;
        }
        const actBtn = e.target.closest("[data-row-act]");
        if (actBtn) {
          e.stopPropagation();
          state.selectedIndex = Number(actBtn.dataset.rowIdx);
          updateSelectedRowVisual();
          const act = actBtn.dataset.rowAct;
          if (act === "preview" || state.previewOpen) loadPreviewForSelected();
          if (act === "open") openSelectedFile();
          else if (act === "reveal") revealSelectedFile();
          return;
        }
        state.selectedIndex = idx;
        updateSelectedRowVisual();
        if (state.previewOpen) loadPreviewForSelected();
      });
      row.addEventListener("dblclick", () => openSelectedFile());
      list.appendChild(row);
    });

    renderSearchMore(list);
  }

  function renderSearchMore(list) {
    if (state.displayedQuery && state.searchItems.length < state.searchTotal) {
      const wrap = document.createElement("div");
      wrap.className = "load-more-wrap";
      wrap.innerHTML = `<button id="search-load-more-btn" class="ghost-btn compact">加载更多 (${state.searchItems.length} / ${state.searchTotal})</button>`;
      list.appendChild(wrap);
      $("search-load-more-btn")?.addEventListener("click", () => {
        withButtonBusy($("search-load-more-btn"), "加载中…", () => performSearch({ append: true, keepSelection: true }));
      });
    }
  }

  function updateSelectedRowVisual() {
    const rows = $("search-list").querySelectorAll(".search-row");
    rows.forEach((row, idx) => {
      const active = idx === state.selectedIndex;
      row.classList.toggle("selected", active);
      if (active) row.scrollIntoView({ block: "nearest" });
    });
  }

  function getSelectedSearchItem() {
    if (state.selectedIndex < 0 || state.selectedIndex >= state.searchItems.length) return null;
    return state.searchItems[state.selectedIndex];
  }

  async function openSelectedFile({ silentIfEmpty = false } = {}) {
    const item = getSelectedSearchItem();
    if (!item) {
      if (!silentIfEmpty) showToast("请先选择一个文件", "warn");
      return;
    }
    try {
      if (hasPyWebView()) {
        await window.pywebview.api.open_file(item.path);
      } else {
        await apiFetch("/api/files/open", { method: "POST", body: JSON.stringify({ path: item.path }) });
      }
      showToast(`已调用系统程序打开：${item.filename || splitPath(item.path).name}`, "success");
    } catch (err) {
      showToast(`打开失败: ${err.message}`, "error");
    }
  }

  async function revealSelectedFile({ silentIfEmpty = false } = {}) {
    const item = getSelectedSearchItem();
    if (!item) {
      if (!silentIfEmpty) showToast("请先选择一个文件", "warn");
      return;
    }
    try {
      if (hasPyWebView()) {
        await window.pywebview.api.reveal_in_explorer(item.path);
      } else {
        await apiFetch("/api/files/reveal", { method: "POST", body: JSON.stringify({ path: item.path }) });
      }
      showToast(`已在资源管理器中定位：${item.filename || splitPath(item.path).name}`, "success");
    } catch (err) {
      showToast(`定位失败: ${err.message}`, "error");
    }
  }

  function syncPreviewToggleVisual() {
    const btn = $("toggle-preview-btn");
    if (!btn) return;
    btn.classList?.toggle("active", Boolean(state.previewOpen));
    btn.setAttribute?.("aria-pressed", state.previewOpen ? "true" : "false");
  }

  async function loadPreviewForSelected() {
    const item = getSelectedSearchItem();
    if (!item) return;
    const version = ++state.previewVersion;
    state.previewOpen = true;
    syncPreviewToggleVisual();
    state.previewData = null;
    $("preview-drawer").classList.remove("hidden");
    $("preview-filename").textContent = item.filename;
    $("preview-relpath").textContent = item.relative_path || item.path;
    $("preview-content").textContent = "正在加载预览…";
    try {
      if (tagWrites.has(item.id)) await tagWrites.get(item.id);
      if (version !== state.previewVersion) return;
      const data = await apiFetch("/api/files/" + item.id + "/preview");
      if (version !== state.previewVersion || getSelectedSearchItem()?.id !== item.id) return;
      state.previewData = data;
      $("preview-filename").textContent = data.filename;
      $("preview-relpath").textContent = data.relative_path;

      const metaRows = [
        ["文件大小", formatBytes(data.size)],
        ["修改时间", formatTimeNs(data.mtime_ns)],
        ["索引状态", translateIndexState(data.index_state)],
      ];
      const meta = data.metadata || {};
      if (meta.width && meta.height) metaRows.push(["图片尺寸", `${meta.width} × ${meta.height}`]);
      if (meta.taken_at) metaRows.push(["拍摄时间", meta.taken_at]);
      if (meta.camera_make || meta.camera_model) {
        metaRows.push(["拍摄设备", `${meta.camera_make || ""} ${meta.camera_model || ""}`.trim()]);
      }
      if (meta.page_count) metaRows.push(["文档页数", String(meta.page_count)]);
      if (meta.ocr_done) metaRows.push(["文字识别", `${meta.ocr_line_count ?? 0} 行`]);

      let html = "";
      const fileMissing = data.exists === false;
      const openBtn = $("preview-open-btn");
      const revealBtn = $("preview-reveal-btn");
      if (openBtn) {
        openBtn.disabled = fileMissing;
        openBtn.title = fileMissing ? "原文件在磁盘上已不存在" : "";
      }
      if (revealBtn) {
        revealBtn.disabled = fileMissing;
        revealBtn.title = fileMissing ? "原文件在磁盘上已不存在" : "";
      }
      if (fileMissing) {
        html += `<div class="notice-banner warn">该文件在磁盘上已不存在或被移动，建议点击底部“刷新索引”同步最新状态。</div>`;
      }
      if (data.thumbnail_url) {
        html += `<img class="preview-thumb" alt="${escapeHtml(data.filename)}" />`;
      }
      const tagsList = data.tags || [];
      html += `<div class="kv-box">
        <div class="kv-label">AI 摘要与文件标签</div>
        ${data.summary ? `<div style="margin-top:4px;">${escapeHtml(data.summary)}</div>` : ""}
        <div class="row-tags" id="preview-tags-list" style="margin:6px 0 0;">
          ${tagsList.map((t) => `<span class="tag-chip">${escapeHtml(t)}<button type="button" class="tag-remove-btn" data-remove-tag="${escapeHtml(t)}" title="移除标签">×</button></span>`).join("")}
        </div>
        <div class="preview-tags-editor">
          <input id="preview-tag-input" class="text-input" type="text" placeholder="添加自定义标签，回车或点添加" />
          <button id="preview-tag-add-btn" class="ghost-btn compact" type="button">添加标签</button>
        </div>
      </div>`;
      html += `<div class="kv-grid" style="grid-template-columns: repeat(2, minmax(0, 1fr));">
        ${metaRows.map(([k, v]) => `<div class="kv-box"><div class="kv-label">${escapeHtml(k)}</div><div class="kv-value">${escapeHtml(v)}</div></div>`).join("")}
      </div>`;
      if (item.passage_number && item.passage_text) {
        html += `<div class="kv-label">语义命中 · 第 ${escapeHtml(String(item.passage_number))} 段（索引时的正文）</div>
          <pre class="preview-excerpt">${escapeHtml(item.passage_text)}</pre>`;
      }
      if (data.content_excerpt) {
        if (data.preview_type === "markdown") {
          html += `<div class="preview-markdown">${renderMarkdownSafe(data.content_excerpt)}</div>`;
        } else {
          html += `<pre class="preview-excerpt">${escapeHtml(data.content_excerpt)}</pre>`;
        }
      } else if (!data.thumbnail_url) {
        html += `<div class="muted">该文件类型暂不支持文本内容预览，可点击下方“打开文件”查看。</div>`;
      }
      $("preview-content").innerHTML = html;

      const renderTagChips = () => {
        const box = $("preview-tags-list");
        if (!box) return;
        box.innerHTML = (data.tags || [])
          .map((t) => `<span class="tag-chip">${escapeHtml(t)}<button type="button" class="tag-remove-btn" data-remove-tag="${escapeHtml(t)}" title="移除标签">×</button></span>`)
          .join("");
        box.querySelectorAll?.("[data-remove-tag]")?.forEach((btn) => {
          btn.addEventListener("click", () => {
            saveTags((tags) => tags.filter((t) => t !== btn.dataset.removeTag));
          });
        });
      };
      renderTagChips();

      const saveTags = (edit) => {
        const previous = tagWrites.get(data.id);
        const write = (async () => {
          if (previous) await previous;
          try {
            const updated = await apiFetch("/api/files/" + data.id + "/tags", {
              method: "PUT",
              body: JSON.stringify({ tags: edit(data.tags || []) }),
            });
            data.tags = updated.tags || [];
            if (version !== state.previewVersion) return;
            renderTagChips();
            if (tagWrites.get(data.id) === write) {
              void performSearch({ keepSelection: true, refreshPreview: false });
              showToast("文件标签已更新", "success");
            }
          } catch (err) {
            showToast("更新标签失败 " + err.message, "error");
          }
        })();
        tagWrites.set(data.id, write);
        write.finally(() => {
          if (tagWrites.get(data.id) === write) tagWrites.delete(data.id);
        });
      };
      $("preview-tag-add-btn")?.addEventListener("click", () => {
        const raw = $("preview-tag-input")?.value.trim();
        if (!raw) return;
        const additions = raw.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
        $("preview-tag-input").value = "";
        saveTags((tags) => Array.from(new Set([...tags, ...additions])));
      });
      $("preview-tag-input")?.addEventListener("keydown", (e) => {
        if (isImeEvent(e)) return;
        if (e.key === "Enter") {
          e.preventDefault();
          $("preview-tag-add-btn")?.click();
        }
      });

      const aiBtn = $("preview-ai-summarize-btn");
      if (aiBtn) {
        aiBtn.title = isLlmConfigured()
          ? "使用本地 AI 为该文件生成一句话摘要与标签"
          : "需先在“设置 → 高级设置”配置本地 LLM 模型后可用";
      }

      if (data.thumbnail_url) {
        const img = $("preview-content").querySelector(".preview-thumb");
        try {
          const response = await requestLocal(data.thumbnail_url);
          const blob = await response.blob();
          if (version === state.previewVersion && img?.isConnected) {
            const url = URL.createObjectURL(blob);
            img.onload = img.onerror = () => URL.revokeObjectURL(url);
            img.src = url;
          }
        } catch (_) {
          if (version === state.previewVersion && img?.isConnected) {
            const fallback = document.createElement("div");
            fallback.className = "preview-thumb-fallback";
            fallback.textContent = "图片缩略图无法预览，可点击下方“打开文件”查看。";
            img.replaceWith(fallback);
          }
        }
      }
    } catch (err) {
      if (version === state.previewVersion) {
        const content = $("preview-content");
        if (content) {
          content.innerHTML = `
            <div class="preview-error-box">
              <div>预览加载失败：${escapeHtml(err.message)}</div>
              <button type="button" class="ghost-btn compact" id="preview-retry-btn">重试</button>
            </div>
          `;
          $("preview-retry-btn")?.addEventListener("click", () => loadPreviewForSelected());
        }
        showToast(`预览加载失败: ${err.message}`);
      }
    }
  }

  async function summarizeSelectedFile() {
    const item = getSelectedSearchItem();
    if (!item) {
      showToast("请先选择一个文件", "warn");
      return;
    }
    if (!isLlmConfigured()) {
      showToast("尚未配置本地大模型，请在“设置 → 高级设置”中配置后再生成摘要", "warn");
      return;
    }
    const targetId = item.id;
    const targetName = item.filename || splitPath(item.path).name;
    const btn = $("preview-ai-summarize-btn");
    if (btn?.dataset?.summarizing === "1") return;
    if (btn?.dataset) btn.dataset.summarizing = "1";
    if (btn) {
      btn.disabled = true;
      btn.textContent = "生成中…";
    }
    try {
      await apiFetch(`/api/ai/summarize/${targetId}`, { method: "POST" });
      await refreshStatusAndConfig();
      const stillSelected = getSelectedSearchItem()?.id === targetId;
      performSearch({ keepSelection: true, refreshPreview: stillSelected });
      showToast(`已为「${targetName}」生成 AI 摘要与标签`, "success");
    } catch (err) {
      showToast(`AI 摘要失败: ${err.message}`, "error");
    } finally {
      if (btn?.dataset) delete btn.dataset.summarizing;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "AI 摘要";
      }
    }
  }

  function closePreview() {
    state.previewVersion++;
    state.previewData = null;
    state.previewOpen = false;
    const openBtn = $("preview-open-btn");
    const revealBtn = $("preview-reveal-btn");
    if (openBtn) { openBtn.disabled = false; openBtn.title = ""; }
    if (revealBtn) { revealBtn.disabled = false; revealBtn.title = ""; }
    syncPreviewToggleVisual();
    $("preview-drawer").classList.add("hidden");
  }

  function togglePreview() {
    if (state.previewOpen) {
      closePreview();
    } else if (getSelectedSearchItem()) {
      loadPreviewForSelected();
    } else {
      showToast("当前没有可预览的文件，请先搜索或选中一个文件", "warn");
    }
  }

  // ---------------- Rules & Diff Preview ----------------
  function getBaseWatchDir() {
    return state.config?.watch_dirs?.[0] || "";
  }

  function createPresetRule(presetKey) {
    const base = getBaseWatchDir();
    if (presetKey === "photos-ym") {
      return {
        name: "照片按年月归类",
        enabled: true,
        condition: {
          extensions: [".jpg", ".jpeg", ".png", ".webp"],
          min_size_bytes: null,
          max_size_bytes: null,
          older_than_days: null,
          filename_regex: null,
          has_exif_date: null,
          logic: "all",
        },
        action: {
          type: "archive",
          target_dir: base ? joinWinPath(base, "归档\\{year}\\{month}") : "",
          filename_template: "{stem}{ext_dot}",
          date_source: "exif_or_mtime",
          conflict_policy: "rename",
        },
      };
    }
    if (presetKey === "docs-year") {
      return {
        name: "文档按年份归档",
        enabled: true,
        condition: {
          extensions: [".pdf", ".docx", ".doc", ".xlsx", ".pptx"],
          min_size_bytes: null,
          max_size_bytes: null,
          older_than_days: null,
          filename_regex: null,
          has_exif_date: null,
          logic: "all",
        },
        action: {
          type: "archive",
          target_dir: base ? joinWinPath(base, "文档归档\\{year}") : "",
          filename_template: "{stem}{ext_dot}",
          date_source: "mtime",
          conflict_policy: "rename",
        },
      };
    }
    if (presetKey === "old-installers") {
      return {
        name: "清理 30 天前安装包",
        enabled: true,
        condition: {
          extensions: [".exe", ".msi", ".zip", ".rar", ".7z"],
          min_size_bytes: null,
          max_size_bytes: null,
          older_than_days: 30,
          filename_regex: null,
          has_exif_date: null,
          logic: "all",
        },
        action: {
          type: "quarantine",
          target_dir: null,
          filename_template: null,
          date_source: "exif_or_mtime",
          conflict_policy: "rename",
        },
      };
    }
    return {
      name: "清理 90 天前日志/备份",
      enabled: true,
      condition: {
        extensions: [".log", ".bak", ".old"],
        min_size_bytes: null,
        max_size_bytes: null,
        older_than_days: 90,
        filename_regex: null,
        has_exif_date: null,
        logic: "all",
      },
      action: {
        type: "quarantine",
        target_dir: null,
        filename_template: null,
        date_source: "mtime",
        conflict_policy: "rename",
      },
    };
  }

  function defaultRule() {
    return createPresetRule("photos-ym");
  }

  function inferArchivePattern(targetDir) {
    const t = String(targetDir || "");
    if (t.includes("{year}") && t.includes("{month}")) return "ym";
    if (t.includes("{year}")) return "y";
    return "flat";
  }

  function inferExtPresetValue(exts) {
    const list = (exts || []).map((e) => e.toLowerCase()).join(",");
    const presets = {
      ".jpg,.jpeg,.png,.webp": ".jpg,.jpeg,.png,.webp",
      ".pdf,.docx,.doc,.xlsx,.pptx": ".pdf,.docx,.doc,.xlsx,.pptx",
      ".exe,.msi,.zip,.rar,.7z": ".exe,.msi,.zip,.rar,.7z",
      ".log,.bak,.old": ".log,.bak,.old",
    };
    return presets[list] || "custom";
  }

  function updateRuleCardFieldVisibility(card, actionType) {
    const needsTarget = actionType === "archive" || actionType === "move";
    const isArchive = actionType === "archive";
    const isRename = actionType === "rename";
    const targetWrap = card.querySelector("[data-rule-target-wrap]");
    const patternWrap = card.querySelector("[data-rule-pattern-wrap]");
    const advDetails = card.querySelector(".rule-advanced-details");
    if (targetWrap) targetWrap.classList?.toggle("hidden", !needsTarget);
    if (patternWrap) patternWrap.classList?.toggle("hidden", !isArchive);
    if (isRename && advDetails) advDetails.open = true;
  }

  function summarizeRuleConditions(cond) {
    const pills = [];
    if (Array.isArray(cond?.extensions) && cond.extensions.length > 0) {
      pills.push(`格式: ${cond.extensions.join(" ")}`);
    }
    if (cond?.min_size_bytes != null) pills.push(`≥ ${formatBytes(cond.min_size_bytes)}`);
    if (cond?.max_size_bytes != null) pills.push(`≤ ${formatBytes(cond.max_size_bytes)}`);
    if (cond?.older_than_days != null) pills.push(`${cond.older_than_days}天前`);
    if (cond?.newer_than_days != null) pills.push(`${cond.newer_than_days}天内`);
    if (cond?.filename_regex) pills.push(`正则: ${cond.filename_regex}`);
    if (cond?.path_prefix) pills.push(`路径: ${splitPath(cond.path_prefix).name}`);
    if (cond?.has_exif_date === true) pills.push("需含 EXIF");
    if (cond?.has_exif_date === false) pills.push("需无 EXIF");
    if (cond?.logic === "any") pills.push("任一满足");
    return pills.map((p) => `<span class="pill">${escapeHtml(p)}</span>`).join("");
  }

  function renderRules() {
    const container = $("rules-visual-panel");
    container.innerHTML = "";
    if (state.rules.length === 0) {
      container.innerHTML = `<div class="empty-state">暂无整理规则，点击上方“常用整理模板”或“+ 自定义规则”即可快速创建。</div>`;
    }
    state.rules.forEach((rule, idx) => {
      const card = document.createElement("div");
      card.className = "rule-card";
      const extensionFilter = rule.condition?.extensions;
      const extsList = Array.isArray(extensionFilter) ? extensionFilter : [];
      const exts = extsList.join(", ");
      const emptyExtHint = hasEmptyExtensionFilter(extensionFilter)
        ? "空列表：不匹配任何文件" : ".jpg, .pdf（留空表示全部）";
      const actionType = rule.action?.type || "archive";
      const targetDir = rule.action?.target_dir || "";
      const archPattern = inferArchivePattern(targetDir);
      const extPreset = inferExtPresetValue(extsList);
      const cond = rule.condition || {};
      const minKb = cond.min_size_bytes != null ? cond.min_size_bytes / 1024 : "";
      const maxKb = cond.max_size_bytes != null ? cond.max_size_bytes / 1024 : "";
      const exifVal = cond.has_exif_date === true ? "true" : cond.has_exif_date === false ? "false" : "";
      const logicVal = cond.logic === "any" ? "any" : "all";
      const ciVal = cond.case_insensitive ? "true" : "";
      const condPillsHtml = summarizeRuleConditions(cond);

      card.innerHTML = `
        <div class="rule-card-head">
          <div class="btn-group">
            <label class="inline-check">
              <input type="checkbox" data-rule-enabled="${idx}" ${rule.enabled !== false ? "checked" : ""} />
              <span>启用</span>
            </label>
            <input class="text-input" data-rule-name="${idx}" value="${escapeHtml(rule.name || "")}" placeholder="规则名称" style="width:220px;" />
            ${condPillsHtml ? `<div class="rule-cond-pills">${condPillsHtml}</div>` : ""}
          </div>
          <div class="btn-group">
            <button class="ghost-btn compact" type="button" data-rule-move-up="${idx}" ${idx === 0 ? "disabled" : ""} title="上移优先级">↑</button>
            <button class="ghost-btn compact" type="button" data-rule-move-down="${idx}" ${idx === state.rules.length - 1 ? "disabled" : ""} title="下移优先级">↓</button>
            <button class="ghost-btn compact" data-rule-delete="${idx}">删除规则</button>
          </div>
        </div>
        <div class="rule-grid">
          <div class="rule-field">
            <label>文件类型快速选择</label>
            <select class="ext-select" data-rule-ext-preset="${idx}">
              <option value="custom" ${extPreset === "custom" ? "selected" : ""}>自定义格式</option>
              <option value=".jpg,.jpeg,.png,.webp" ${extPreset === ".jpg,.jpeg,.png,.webp" ? "selected" : ""}>照片图片 (.jpg/.png/.webp)</option>
              <option value=".pdf,.docx,.doc,.xlsx,.pptx" ${extPreset === ".pdf,.docx,.doc,.xlsx,.pptx" ? "selected" : ""}>办公文档 (.pdf/.docx/.xlsx)</option>
              <option value=".exe,.msi,.zip,.rar,.7z" ${extPreset === ".exe,.msi,.zip,.rar,.7z" ? "selected" : ""}>安装包与压缩包</option>
              <option value=".log,.bak,.old" ${extPreset === ".log,.bak,.old" ? "selected" : ""}>日志与备份文件</option>
            </select>
          </div>
          <div class="rule-field">
            <label>文件格式后缀（逗号分隔）</label>
            <input class="text-input" data-rule-exts="${idx}" value="${escapeHtml(exts)}" placeholder="${emptyExtHint}" />
          </div>
          <div class="rule-field">
            <label>超过几天未修改</label>
            <input class="text-input" type="number" min="0" data-rule-days="${idx}" value="${escapeHtml(cond.older_than_days)}" placeholder="不限制（例如填 30）" />
          </div>
          <div class="rule-field">
            <label>整理方式</label>
            <select class="ext-select" data-rule-action="${idx}">
              <option value="archive" ${actionType === "archive" ? "selected" : ""}>按日期归档</option>
              <option value="move" ${actionType === "move" ? "selected" : ""}>移动到指定文件夹</option>
              <option value="quarantine" ${actionType === "quarantine" ? "selected" : ""}>移入安全隔离区（可撤销）</option>
              <option value="trash" ${state.config?.recycle_available === false ? "disabled" : ""} ${actionType === "trash" ? "selected" : ""}>移入系统回收站</option>
              <option value="rename" ${actionType === "rename" ? "selected" : ""}>仅批量重命名</option>
            </select>
          </div>
          <div class="rule-field" data-rule-pattern-wrap>
            <label>归档目录结构</label>
            <select class="ext-select" data-rule-arch-pattern="${idx}">
              <option value="ym" ${archPattern === "ym" ? "selected" : ""}>按 年份 / 月份 分目录</option>
              <option value="y" ${archPattern === "y" ? "selected" : ""}>仅按 年份 分目录</option>
              <option value="flat" ${archPattern === "flat" ? "selected" : ""}>不分子目录</option>
            </select>
          </div>
          <div class="rule-field" style="grid-column: span 3;" data-rule-target-wrap>
            <label>整理到哪个文件夹（支持 {year} 年、{month} 月、{day} 日）</label>
            <div class="inline-form">
              <input class="text-input" data-rule-target="${idx}" value="${escapeHtml(targetDir)}" placeholder="例如 D:\\Documents\\归档\\{year}\\{month}" />
              <button class="ghost-btn compact" type="button" data-rule-pick-target="${idx}">选择目录</button>
            </div>
          </div>
        </div>
        <details class="rule-advanced-details" ${actionType === "rename" ? "open" : ""}>
          <summary>更多选项（大小/时间/路径条件、重命名模板、冲突处理）</summary>
          <div class="rule-grid">
            <div class="rule-field">
              <label>文件名正则过滤（可选）</label>
              <input class="text-input" data-rule-regex="${idx}" value="${escapeHtml(cond.filename_regex || "")}" placeholder="例如 ^IMG_.*$" />
            </div>
            <div class="rule-field">
              <label>正则大小写</label>
              <select class="ext-select" data-rule-case-insensitive="${idx}">
                <option value="" ${ciVal === "" ? "selected" : ""}>区分大小写</option>
                <option value="true" ${ciVal === "true" ? "selected" : ""}>忽略大小写</option>
              </select>
            </div>
            <div class="rule-field">
              <label>重命名模板</label>
              <input class="text-input" data-rule-tpl="${idx}" value="${escapeHtml(rule.action?.filename_template || "")}" placeholder="{stem}{ext_dot}" />
            </div>
            <div class="rule-field">
              <label>日期依据</label>
              <select class="ext-select" data-rule-datesrc="${idx}">
                <option value="exif_or_mtime" ${(rule.action?.date_source || "exif_or_mtime") === "exif_or_mtime" ? "selected" : ""}>优先拍摄日期，否则修改时间</option>
                <option value="mtime" ${rule.action?.date_source === "mtime" ? "selected" : ""}>文件修改时间</option>
                <option value="exif_only" ${rule.action?.date_source === "exif_only" ? "selected" : ""}>仅照片 EXIF 拍摄日期</option>
              </select>
            </div>
            <div class="rule-field">
              <label>遇到同名文件时</label>
              <select class="ext-select" data-rule-conflict="${idx}">
                <option value="rename" ${(rule.action?.conflict_policy || "rename") === "rename" ? "selected" : ""}>自动加序号保留（推荐）</option>
                <option value="skip" ${rule.action?.conflict_policy === "skip" ? "selected" : ""}>跳过不处理</option>
                <option value="quarantine_existing" ${rule.action?.conflict_policy === "quarantine_existing" ? "selected" : ""}>将原文件移入隔离区</option>
              </select>
            </div>
            <div class="rule-field">
              <label>最小体积 (KiB)</label>
              <input class="text-input" type="number" min="0" step="any" data-rule-min-kb="${idx}" value="${escapeHtml(minKb)}" placeholder="不限制" />
            </div>
            <div class="rule-field">
              <label>最大体积 (KiB)</label>
              <input class="text-input" type="number" min="0" step="any" data-rule-max-kb="${idx}" value="${escapeHtml(maxKb)}" placeholder="不限制" />
            </div>
            <div class="rule-field">
              <label>几天内修改（可选）</label>
              <input class="text-input" type="number" min="0" data-rule-newer-days="${idx}" value="${escapeHtml(cond.newer_than_days)}" placeholder="不限制" />
            </div>
            <div class="rule-field">
              <label>EXIF 拍摄日期</label>
              <select class="ext-select" data-rule-has-exif="${idx}">
                <option value="" ${exifVal === "" ? "selected" : ""}>不限</option>
                <option value="true" ${exifVal === "true" ? "selected" : ""}>必须含 EXIF 日期</option>
                <option value="false" ${exifVal === "false" ? "selected" : ""}>仅无 EXIF 日期</option>
              </select>
            </div>
            <div class="rule-field">
              <label>条件组合逻辑</label>
              <select class="ext-select" data-rule-logic="${idx}">
                <option value="all" ${logicVal === "all" ? "selected" : ""}>全部条件同时满足</option>
                <option value="any" ${logicVal === "any" ? "selected" : ""}>满足任意一条即可</option>
              </select>
            </div>
            <div class="rule-field" style="grid-column: span 2;">
              <label>限定子目录路径前缀（可选）</label>
              <input class="text-input" data-rule-path-prefix="${idx}" value="${escapeHtml(cond.path_prefix || "")}" placeholder="不限制（例如 D:\\Downloads\\Temp）" />
            </div>
          </div>
        </details>
      `;
      updateRuleCardFieldVisibility(card, actionType);
      container.appendChild(card);
    });
    $("rules-json-editor").value = JSON.stringify(state.rules, null, 2);
  }

  function hasEmptyExtensionFilter(extensions) {
    return Array.isArray(extensions) && extensions.every((ext) => typeof ext === "string" && !ext.trim());
  }

  function syncRulesFromVisual() {
    const oldRules = state.currentPlan ? JSON.stringify(state.rules) : null;
    if (state.jsonMode) {
      const rules = JSON.parse($("rules-json-editor").value || "[]");
      if (!Array.isArray(rules) || rules.some((rule) => !rule || typeof rule !== "object" || Array.isArray(rule))) {
        throw new Error("规则必须是 JSON 对象数组");
      }
      state.rules = rules;
      if (oldRules !== null && oldRules !== JSON.stringify(rules)) invalidateRulePreview();
      return;
    }
    const panel = $("rules-visual-panel");
    state.rules.forEach((rule, idx) => {
      rule.enabled = Boolean(panel.querySelector(`[data-rule-enabled="${idx}"]`)?.checked);
      rule.name = panel.querySelector(`[data-rule-name="${idx}"]`)?.value.trim() || `整理规则 ${idx + 1}`;
      const extsRaw = panel.querySelector(`[data-rule-exts="${idx}"]`)?.value || "";
      const exts = extsRaw.split(",").map((s) => s.trim()).filter(Boolean);
      rule.condition = rule.condition || {};
      rule.condition.extensions = exts.length > 0 || hasEmptyExtensionFilter(rule.condition.extensions) ? exts : null;
      const regexVal = panel.querySelector(`[data-rule-regex="${idx}"]`)?.value.trim() || "";
      rule.condition.filename_regex = regexVal || null;
      const ciVal = panel.querySelector(`[data-rule-case-insensitive="${idx}"]`)?.value || "";
      rule.condition.case_insensitive = ciVal === "true";
      const daysVal = panel.querySelector(`[data-rule-days="${idx}"]`)?.value.trim() || "";
      rule.condition.older_than_days = daysVal ? Number(daysVal) : null;
      const newerVal = panel.querySelector(`[data-rule-newer-days="${idx}"]`)?.value.trim() || "";
      rule.condition.newer_than_days = newerVal ? Number(newerVal) : null;
      const minKbVal = panel.querySelector(`[data-rule-min-kb="${idx}"]`)?.value.trim() || "";
      rule.condition.min_size_bytes = minKbVal ? Math.round(Number(minKbVal) * 1024) : null;
      const maxKbVal = panel.querySelector(`[data-rule-max-kb="${idx}"]`)?.value.trim() || "";
      rule.condition.max_size_bytes = maxKbVal ? Math.round(Number(maxKbVal) * 1024) : null;
      const exifSelVal = panel.querySelector(`[data-rule-has-exif="${idx}"]`)?.value || "";
      rule.condition.has_exif_date = exifSelVal === "true" ? true : exifSelVal === "false" ? false : null;
      const logicSelVal = panel.querySelector(`[data-rule-logic="${idx}"]`)?.value || "";
      rule.condition.logic = logicSelVal === "any" ? "any" : "all";
      const prefixVal = panel.querySelector(`[data-rule-path-prefix="${idx}"]`)?.value.trim() || "";
      rule.condition.path_prefix = prefixVal || null;

      rule.action = rule.action || {};
      rule.action.type = panel.querySelector(`[data-rule-action="${idx}"]`)?.value || "archive";
      const targetVal = panel.querySelector(`[data-rule-target="${idx}"]`)?.value.trim() || "";
      rule.action.target_dir = (rule.action.type === "quarantine" || rule.action.type === "trash" || rule.action.type === "rename")
        ? null
        : (targetVal || null);
      const tplVal = panel.querySelector(`[data-rule-tpl="${idx}"]`)?.value.trim() || "";
      rule.action.filename_template = tplVal || null;
      rule.action.date_source = panel.querySelector(`[data-rule-datesrc="${idx}"]`)?.value || "exif_or_mtime";
      rule.action.conflict_policy = panel.querySelector(`[data-rule-conflict="${idx}"]`)?.value || "rename";
    });
    $("rules-json-editor").value = JSON.stringify(state.rules, null, 2);
    if (oldRules !== null && oldRules !== JSON.stringify(state.rules)) invalidateRulePreview();
  }

  function invalidateRulePreview() {
    state.rulePreviewVersion += 1;
    state.currentPlan = null;
    state.planFilter = "all";
    state.planSelectedIndices = null;
    $("plan-preview-panel").classList.add("hidden");
    const dryBtn = $("dry-run-btn");
    if (dryBtn && dryBtn.textContent === "计算预览中…") {
      dryBtn.textContent = "预览整理效果";
      if (!state.ruleExecuting) dryBtn.disabled = false;
    }
    const selAllBtn = $("plan-select-all-btn");
    if (selAllBtn) {
      selAllBtn.textContent = "全选";
      selAllBtn.title = "全选所有可整理文件";
    }
    const unselAllBtn = $("plan-unselect-all-btn");
    if (unselAllBtn) {
      unselAllBtn.textContent = "取消全选";
      unselAllBtn.title = "取消勾选所有文件";
    }
    const execBtn = $("execute-plan-btn");
    if (execBtn) {
      execBtn.disabled = true;
      execBtn.textContent = "确认整理选中项";
    }
    return state.rulePreviewVersion;
  }

  async function generateRulesFromNL() {
    if (state.ruleGenerating || state.ruleExecuting) return;
    const instruction = $("nl-rule-input").value.trim();
    if (!instruction) {
      showToast("请输入你想要怎么整理文件");
      return;
    }
    const previewVersion = invalidateRulePreview();
    state.ruleGenerating = true;
    const btn = $("nl-rule-generate-btn");
    btn.disabled = true;
    btn.textContent = "生成中…";
    try {
      const res = await apiFetch("/api/ai/rules/generate", {
        method: "POST",
        body: JSON.stringify({ instruction, auto_plan: true, dir_prefix: state.rulesDir || null }),
      });
      if (previewVersion !== state.rulePreviewVersion) return;
      state.rules = res.rules || [];
      renderRules();
      if (res.plan) {
        state.currentPlan = res.plan;
        renderPlanPreview(res.plan);
      }
      showToast("已生成整理规则并完成预览，请核对下方结果");
      await refreshStatusAndConfig();
    } catch (err) {
      if (previewVersion === state.rulePreviewVersion) showToast(`生成规则失败: ${err.message}`);
    } finally {
      state.ruleGenerating = false;
      updateNlRuleAvailability();
      btn.textContent = "生成规则并预览";
    }
  }

  function renderRulePlanProgress(progress) {
    const card = $("rule-plan-progress-card");
    if (!card || !progress) return;
    card.classList?.remove("hidden");
    const total = Number(progress.total_files || 0);
    const processed = Number(progress.processed_files || 0);
    const matched = Number(progress.matched_files || 0);
    const pct = Math.max(0, Math.min(100, Number(progress.percent || 0)));
    const isIndeterminate = progress.phase === "loading" || (progress.is_running && total === 0);

    const labelEl = $("rule-plan-progress-label");
    if (labelEl) {
      labelEl.textContent = progress.phase === "loading"
        ? "正在读取已索引文件列表…"
        : `正在匹配整理规则 (${processed} / ${total}) · 已匹配 ${matched} 项`;
    }
    const pctEl = $("rule-plan-progress-pct");
    if (pctEl) pctEl.textContent = isIndeterminate ? "…" : `${Math.round(pct)}%`;

    const fillEl = $("rule-plan-progress-fill");
    if (fillEl) {
      fillEl.classList?.toggle("indeterminate", isIndeterminate);
      if (fillEl.style) fillEl.style.width = isIndeterminate ? "" : `${pct}%`;
    }
    const fileEl = $("rule-plan-progress-file");
    if (fileEl) {
      fileEl.textContent = progress.current_path || "准备评估规则…";
      fileEl.title = progress.current_path || "";
    }
    const metaEl = $("rule-plan-progress-meta");
    if (metaEl) metaEl.textContent = `已用 ${formatDurationMs(progress.elapsed_ms || 0)}`;
  }

  function renderTxProgressBanner(bannerEl, label, progress) {
    if (!bannerEl) return;
    const total = Number(progress?.total_items || 0);
    const processed = Number(progress?.processed_items || 0);
    const pct = Math.max(0, Math.min(100, Number(progress?.percent || 0)));
    const indeterminate = !progress || !progress.is_running && total === 0 || (progress.is_running && total === 0);
    const fillStyle = indeterminate ? "" : `width:${pct}%`;
    const subText = progress && total > 0
      ? `成功 ${progress.succeeded_items || 0} · 跳过 ${progress.skipped_items || 0} · 失败 ${progress.failed_items || 0}${progress.current_path ? ` · ${splitPath(progress.current_path).name}` : ""}`
      : "正在处理中，请稍候…";
    bannerEl.className = "notice-banner";
    bannerEl.innerHTML = `
      <div class="inline-progress-banner">
        <div class="inline-progress-head">
          <span class="scan-progress-label">${escapeHtml(total > 0 ? `${label} (${processed} / ${total})` : label)}</span>
          <span class="scan-progress-percent">${indeterminate ? "…" : `${Math.round(pct)}%`}</span>
        </div>
        <div class="scan-progress-track" aria-hidden="true">
          <div class="scan-progress-fill ${indeterminate ? "indeterminate" : ""}" style="${fillStyle}"></div>
        </div>
        <div class="muted">${escapeHtml(subText)}</div>
      </div>
    `;
    bannerEl.classList?.remove("hidden");
  }

  function startTxPolling(bannerEl, label) {
    let active = true;
    let timer = null;
    renderTxProgressBanner(bannerEl, label, null);
    if (typeof setTimeout === "function") {
      const tick = async () => {
        if (!active) return;
        try {
          const prog = await apiFetch("/api/tx/progress");
          if (!active) return;
          if (prog && (prog.is_running || Number(prog.total_items || 0) > 0)) {
            renderTxProgressBanner(bannerEl, label, prog);
          }
        } catch (_) {}
        if (active) timer = setTimeout(() => { void tick(); }, 180);
      };
      timer = setTimeout(() => { void tick(); }, 120);
    }
    return () => {
      active = false;
      if (timer !== null && typeof clearTimeout === "function") clearTimeout(timer);
    };
  }

  async function runDryPlan() {
    if (state.ruleExecuting) {
      showToast("正在执行整理，请稍候…", "warn");
      return;
    }
    const previewVersion = invalidateRulePreview();
    const dryBtn = $("dry-run-btn");
    let rulePollActive = true;
    let rulePollTimer = null;
    try {
      syncRulesFromVisual();
      if (state.rules.length === 0) {
        showToast("请先点击一个整理模板，或添加一条规则", "warn");
        return;
      }
      if ((state.config?.watch_dirs || []).length === 0) {
        showToast("请先在“设置”中添加要管理的文件夹", "warn");
        return;
      }
      if (dryBtn) {
        dryBtn.disabled = true;
        dryBtn.textContent = "计算预览中…";
      }
      renderRulePlanProgress({ is_running: true, phase: "loading", total_files: 0, processed_files: 0, matched_files: 0, percent: 0, elapsed_ms: 0 });
      if (typeof setTimeout === "function") {
        const tick = async () => {
          if (!rulePollActive || previewVersion !== state.rulePreviewVersion) return;
          try {
            const prog = await apiFetch("/api/rules/plan/progress");
            if (!rulePollActive || previewVersion !== state.rulePreviewVersion) return;
            if (prog && prog.is_running) renderRulePlanProgress(prog);
          } catch (_) {}
          if (rulePollActive && previewVersion === state.rulePreviewVersion) {
            rulePollTimer = setTimeout(() => { void tick(); }, 180);
          }
        };
        rulePollTimer = setTimeout(() => { void tick(); }, 140);
      }

      const plan = await apiFetch("/api/rules/plan", {
        method: "POST",
        body: JSON.stringify({ rules: state.rules, dir_prefix: state.rulesDir || null, persist: true }),
      });
      if (previewVersion !== state.rulePreviewVersion) return;
      state.currentPlan = plan;
      renderPlanPreview(plan);
      $("plan-preview-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
      if ((plan.total_matched || 0) === 0) {
        showToast("预览完成：未匹配到符合当前规则的文件", "info");
      } else {
        showToast(`预览完成：匹配 ${plan.total_matched} 个文件，可执行 ${plan.executable_count} 项`, "success");
      }
    } catch (err) {
      if (previewVersion === state.rulePreviewVersion) showToast(`生成预览失败: ${err.message}`, "error");
    } finally {
      rulePollActive = false;
      if (rulePollTimer !== null && typeof clearTimeout === "function") clearTimeout(rulePollTimer);
      $("rule-plan-progress-card")?.classList?.add("hidden");
      if (dryBtn && previewVersion === state.rulePreviewVersion) {
        dryBtn.disabled = Boolean(state.ruleExecuting);
        dryBtn.textContent = "预览整理效果";
      }
    }
  }

  function matchesPlanFilter(item, filterKey) {
    if (!filterKey || filterKey === "all") return true;
    if (filterKey === "executable") return Boolean(item.will_execute);
    if (filterKey === "skipped") return !item.will_execute;
    if (filterKey === "conflict") return (item.conflict || "none") !== "none";
    if (filterKey.startsWith("conflict:")) {
      return (item.conflict || "none") === filterKey.slice("conflict:".length);
    }
    if (filterKey.startsWith("op:")) {
      return item.op_type === filterKey.slice("op:".length);
    }
    return true;
  }

  function buildPlanFilterModel(plan) {
    const items = Array.isArray(plan?.items) ? plan.items : [];
    const totalCount = items.length;
    const executableCount = items.filter((item) => Boolean(item.will_execute)).length;
    const skippedCount = totalCount - executableCount;
    const conflictCounts = new Map();
    const opCounts = new Map();
    for (const item of items) {
      const c = item.conflict || "none";
      conflictCounts.set(c, (conflictCounts.get(c) || 0) + 1);
      if (item.op_type) {
        opCounts.set(item.op_type, (opCounts.get(item.op_type) || 0) + 1);
      }
    }
    const normalCount = conflictCounts.get("none") || 0;
    const conflictCount = totalCount - normalCount;
    const conflictSubtypes = ["disk_exists", "batch_collision", "no_op"]
      .filter((key) => (conflictCounts.get(key) || 0) > 0);
    for (const key of conflictCounts.keys()) {
      if (key !== "none" && !conflictSubtypes.includes(key)) {
        conflictSubtypes.push(key);
      }
    }
    const opTypes = ["move", "rename", "archive", "quarantine", "trash"]
      .filter((op) => (opCounts.get(op) || 0) > 0);
    for (const key of opCounts.keys()) {
      if (!opTypes.includes(key)) opTypes.push(key);
    }

    const groups = [];
    const primary = [];
    if (totalCount > 0) {
      primary.push({
        key: "all",
        label: "全部",
        count: totalCount,
        tone: "neutral",
        title: "显示全部匹配文件",
      });
    }
    primary.push({
      key: "executable",
      label: "准备整理",
      count: totalCount > 0 ? executableCount : Number(plan?.executable_count || 0),
      tone: "ok",
      title: "仅查看准备执行整理的文件",
    });
    if (normalCount > 0 && conflictCount > 0) {
      primary.push({
        key: "conflict:none",
        label: "正常无冲突",
        count: normalCount,
        tone: "ok",
        title: "仅查看检查结果为正常的文件",
      });
    }
    if (skippedCount > 0) {
      primary.push({
        key: "skipped",
        label: "跳过",
        count: skippedCount,
        tone: "neutral",
        title: "仅查看已跳过、不会执行的文件",
      });
    }
    if (conflictCount > 0) {
      const conflictLabel = conflictSubtypes.length === 1
        ? `需留意冲突（${translateConflict(conflictSubtypes[0])}）`
        : "需留意冲突";
      primary.push({
        key: "conflict",
        label: conflictLabel,
        count: conflictCount,
        tone: "warn",
        title: "仅查看存在冲突或需留意提醒的文件",
      });
    }
    groups.push(primary);

    if (conflictSubtypes.length > 1) {
      groups.push(
        conflictSubtypes.map((c) => ({
          key: `conflict:${c}`,
          label: translateConflict(c),
          count: conflictCounts.get(c),
          tone: "warn",
          title: `仅查看检查结果为「${translateConflict(c)}」的文件`,
        }))
      );
    }

    if (opTypes.length > 1) {
      groups.push(
        opTypes.map((op) => ({
          key: `op:${op}`,
          label: translateOpType(op),
          count: opCounts.get(op),
          tone: "neutral",
          title: `仅查看操作为「${translateOpType(op)}」的文件`,
        }))
      );
    }

    const validKeys = new Set(groups.flat().map((g) => g.key));
    return { groups, validKeys, totalCount, conflictCount, conflictSubtypes, opTypes };
  }

  function resolvePlanFilterKey(plan, requestedKey) {
    if (!requestedKey || requestedKey === "all") return "all";
    const model = buildPlanFilterModel(plan);
    if (model.validKeys.has(requestedKey)) return requestedKey;
    if (requestedKey.startsWith("conflict:")) {
      const subtype = requestedKey.slice("conflict:".length);
      if (subtype === "none") return model.validKeys.has("conflict:none") ? "conflict:none" : "all";
      if (model.conflictCount > 0 && model.conflictSubtypes.includes(subtype)) return "conflict";
    }
    return "all";
  }

  function getFilteredPlanEntries(plan, filterKey = state.planFilter) {
    const items = Array.isArray(plan?.items) ? plan.items : [];
    const entries = [];
    for (let idx = 0; idx < items.length; idx += 1) {
      if (matchesPlanFilter(items[idx], filterKey)) {
        entries.push({ item: items[idx], idx });
      }
    }
    return entries;
  }

  function updatePlanSelectionButtons() {
    const isFiltered = Boolean(state.currentPlan && state.planFilter && state.planFilter !== "all");
    const selAllBtn = $("plan-select-all-btn");
    if (selAllBtn) {
      selAllBtn.textContent = isFiltered ? "全选当前" : "全选";
      selAllBtn.title = isFiltered ? "勾选当前筛选展示的可整理文件" : "全选所有可整理文件";
    }
    const unselAllBtn = $("plan-unselect-all-btn");
    if (unselAllBtn) {
      unselAllBtn.textContent = isFiltered ? "取消当前" : "取消全选";
      unselAllBtn.title = isFiltered ? "取消勾选当前筛选展示的文件（保留其余已选项）" : "取消勾选所有文件";
    }
  }

  function updatePlanExecuteButton() {
    const execBtn = $("execute-plan-btn");
    if (!execBtn) return;
    if (!state.currentPlan || state.ruleExecuting) {
      execBtn.disabled = true;
      execBtn.textContent = state.ruleExecuting ? "整理中…" : "确认整理选中项";
      return;
    }
    let checkedCount = 0;
    if (state.planSelectedIndices instanceof Set) {
      checkedCount = state.planSelectedIndices.size;
    } else {
      const tbody = $("plan-diff-tbody");
      if (typeof tbody?.querySelectorAll === "function") {
        tbody.querySelectorAll("input[type=checkbox]:not(:disabled)").forEach((cb) => {
          if (cb.checked) checkedCount += 1;
        });
      } else {
        checkedCount = Number(state.currentPlan.executable_count || 0);
      }
    }
    execBtn.disabled = checkedCount === 0;
    execBtn.textContent = checkedCount > 0 ? `确认整理选中项 (${checkedCount})` : "确认整理选中项";
  }

  function highlightRuleCardAt(index) {
    const panel = $("rules-visual-panel");
    if (typeof panel?.querySelectorAll !== "function") return;
    const cards = panel.querySelectorAll(".rule-card");
    const target = cards[index];
    if (!target) return;
    target.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
    target.classList?.add("rule-card-highlight");
    if (typeof setTimeout === "function") {
      setTimeout(() => target.classList?.remove("rule-card-highlight"), 1100);
    }
  }

  function highlightLastRuleCard() {
    const panel = $("rules-visual-panel");
    if (typeof panel?.querySelectorAll !== "function") return;
    const cards = panel.querySelectorAll(".rule-card");
    if (cards.length > 0) highlightRuleCardAt(cards.length - 1);
  }

  function renderPlanFilterBadges(plan, filteredEntries) {
    const badges = $("plan-summary-badges");
    if (!badges) return;
    const model = buildPlanFilterModel(plan);
    const activeFilter = state.planFilter || "all";
    const isInteractive = model.totalCount > 0;
    const parts = [];
    model.groups.forEach((group, groupIdx) => {
      if (groupIdx > 0) {
        parts.push(`<span class="summary-badges-divider" aria-hidden="true"></span>`);
      }
      group.forEach((cat) => {
        const isActive = isInteractive && activeFilter === cat.key;
        const toneCls = cat.tone === "ok" ? " ok" : cat.tone === "warn" ? " warn" : "";
        const activeCls = isActive ? " active" : "";
        const dimCls = isInteractive && activeFilter !== "all" && !isActive ? " dimmed" : "";
        parts.push(
          `<button type="button" class="pill filter-pill${toneCls}${activeCls}${dimCls}" data-plan-filter="${escapeHtml(cat.key)}" aria-pressed="${isActive ? "true" : "false"}" title="${escapeHtml(cat.title)}"${isInteractive ? "" : " disabled"}>${isActive ? '<span class="filter-pill-check" aria-hidden="true">&#10003;</span>' : ""}${escapeHtml(cat.label)}：${cat.count} 项</button>`
        );
      });
    });

    if (isInteractive) {
      if (activeFilter === "all") {
        parts.push(`<span class="plan-filter-hint">点击分类标签可筛选排查</span>`);
      } else {
        const visibleSelectedCount = filteredEntries.filter(
          ({ item, idx }) => item.will_execute && state.planSelectedIndices?.has(idx)
        ).length;
        parts.push(
          `<span class="plan-filter-meta"><span>当前显示 <strong>${filteredEntries.length}</strong> / ${model.totalCount} 项（已选 ${visibleSelectedCount} 项）</span><button type="button" class="plan-filter-reset-btn" data-plan-filter="all">显示全部</button></span>`
        );
      }
    }

    badges.innerHTML = parts.join("");
    badges.classList.remove("hidden");
  }

  function renderPlanDiffTable(plan, { resetScroll = false } = {}) {
    const tbody = $("plan-diff-tbody");
    const items = Array.isArray(plan?.items) ? plan.items : [];
    const filteredEntries = getFilteredPlanEntries(plan, state.planFilter);
    renderPlanFilterBadges(plan, filteredEntries);
    updatePlanSelectionButtons();

    tbody.innerHTML = "";
    if (items.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="muted">没有找到符合当前规则的文件（可尝试调整文件格式或天数条件）。</td></tr>`;
      updatePlanExecuteButton();
      return;
    }
    if (filteredEntries.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="muted">当前分类下没有匹配的文件，可点击「全部」查看完整列表。</td></tr>`;
      updatePlanExecuteButton();
      return;
    }

    const model = buildPlanFilterModel(plan);
    const canFilterOp = model.opTypes.length > 1;
    const canFilterNormal = model.conflictCount > 0;
    const frag = typeof document.createDocumentFragment === "function" ? document.createDocumentFragment() : null;

    filteredEntries.forEach(({ item, idx }) => {
      const tr = document.createElement("tr");
      const conflictKey = item.conflict || "none";
      const conflictText = translateConflict(conflictKey);
      const conflictTarget = resolvePlanFilterKey(plan, `conflict:${conflictKey}`);
      const canFilterConflict = conflictKey === "none" ? canFilterNormal : true;
      const conflictTone = conflictKey === "none" ? "ok" : "warn";
      const conflictBadge = canFilterConflict
        ? `<button type="button" class="pill ${conflictTone} pill-inline-filter" data-plan-filter="${escapeHtml(conflictTarget)}" title="点击仅查看「${escapeHtml(conflictText)}」的文件">${escapeHtml(conflictText)}</button>`
        : `<span class="pill ${conflictTone}">${escapeHtml(conflictText)}</span>`;
      const opText = translateOpType(item.op_type);
      const opBadge = canFilterOp
        ? `<button type="button" class="pill pill-inline-filter" data-plan-filter="op:${escapeHtml(item.op_type)}" title="点击仅查看「${escapeHtml(opText)}」操作">${escapeHtml(opText)}</button>`
        : `<span class="pill">${escapeHtml(opText)}</span>`;
      const dstDisplay = item.resolved_dst_path || item.dst_path || (item.op_type === "trash" ? "系统回收站" : "安全隔离区");
      const isChecked = item.will_execute && (state.planSelectedIndices ? state.planSelectedIndices.has(idx) : true);
      tr.innerHTML = `
        <td><input type="checkbox" data-plan-idx="${idx}" ${item.will_execute ? (isChecked ? "checked" : "") : "disabled"} /></td>
        <td>${opBadge}</td>
        <td class="mono-path">
          <div>${escapeHtml(item.src_path)}</div>
          <div class="muted">&rarr; ${escapeHtml(dstDisplay)}</div>
          ${item.note ? `<div class="muted">${escapeHtml(item.note)}</div>` : ""}
        </td>
        <td>${conflictBadge}</td>
      `;
      if (frag) frag.appendChild(tr);
      else tbody.appendChild(tr);
    });
    if (frag) tbody.appendChild(frag);
    if (resetScroll) {
      const scroller = $("plan-table-scroll");
      if (scroller) scroller.scrollTop = 0;
    }
    updatePlanExecuteButton();
  }

  function setPlanFilter(filterKey, { toggle = true } = {}) {
    const plan = state.currentPlan;
    if (!plan || !Array.isArray(plan.items) || plan.items.length === 0) return;
    const resolved = resolvePlanFilterKey(plan, filterKey);
    const nextFilter = toggle && resolved === state.planFilter && resolved !== "all" ? "all" : resolved;
    state.planFilter = nextFilter;
    renderPlanDiffTable(plan, { resetScroll: true });
  }

  function setPlanCheckboxState(idx, checked) {
    const plan = state.currentPlan;
    if (!plan || !Array.isArray(plan.items)) return;
    const item = plan.items[idx];
    if (!item || !item.will_execute) return;
    if (!(state.planSelectedIndices instanceof Set)) {
      state.planSelectedIndices = new Set(
        plan.items.map((it, i) => (it.will_execute ? i : -1)).filter((i) => i >= 0)
      );
    }
    if (checked) state.planSelectedIndices.add(idx);
    else state.planSelectedIndices.delete(idx);
    if (state.planFilter && state.planFilter !== "all") {
      renderPlanFilterBadges(plan, getFilteredPlanEntries(plan, state.planFilter));
    }
    updatePlanExecuteButton();
  }

  function setFilteredPlanSelection(checked) {
    const plan = state.currentPlan;
    if (!plan || !Array.isArray(plan.items)) {
      showToast(checked ? "当前预览没有可执行的项目" : "当前预览没有可勾选的项目", "info");
      return;
    }
    if (!(state.planSelectedIndices instanceof Set)) {
      state.planSelectedIndices = new Set(
        plan.items.map((it, i) => (it.will_execute ? i : -1)).filter((i) => i >= 0)
      );
    }
    const isFiltered = Boolean(state.planFilter && state.planFilter !== "all");
    const filteredEntries = getFilteredPlanEntries(plan, state.planFilter);
    const execEntries = filteredEntries.filter(({ item }) => item.will_execute);
    if (execEntries.length === 0) {
      showToast(
        isFiltered
          ? "当前筛选结果中没有可勾选执行的项目"
          : (checked ? "当前预览没有可执行的项目" : "当前预览没有可勾选的项目"),
        "info"
      );
      return;
    }
    execEntries.forEach(({ idx }) => {
      if (checked) state.planSelectedIndices.add(idx);
      else state.planSelectedIndices.delete(idx);
    });
    const tbody = $("plan-diff-tbody");
    if (typeof tbody?.querySelectorAll === "function") {
      tbody.querySelectorAll("input[type=checkbox]:not(:disabled)").forEach((cb) => {
        cb.checked = checked;
      });
    }
    if (isFiltered) {
      renderPlanFilterBadges(plan, filteredEntries);
    }
    updatePlanExecuteButton();
    const totalSelected = state.planSelectedIndices.size;
    if (isFiltered) {
      showToast(
        checked
          ? `已勾选当前筛选的 ${execEntries.length} 项（共选中 ${totalSelected} 项）`
          : `已取消勾选当前筛选的 ${execEntries.length} 项（共选中 ${totalSelected} 项）`,
        "info"
      );
    } else {
      showToast(checked ? `已全选 ${execEntries.length} 项可整理文件` : "已取消全选", "info");
    }
  }

  function renderPlanPreview(plan) {
    const items = Array.isArray(plan?.items) ? plan.items : [];
    state.planFilter = "all";
    state.planSelectedIndices = new Set(
      items.map((item, idx) => (item.will_execute ? idx : -1)).filter((idx) => idx >= 0)
    );
    $("execute-plan-btn").disabled = plan.executable_count === 0;
    setPlanActionButtonsDisabled(false);
    $("plan-preview-panel").classList.remove("hidden");
    $("plan-progress-bar").classList.add("hidden");
    $("plan-summary-text").textContent = ` · 共匹配 ${plan.total_matched} 个文件，可执行 ${plan.executable_count} 个`;

    const warnBanner = $("plan-warnings-banner");
    if (warnBanner) {
      if (Array.isArray(plan.warnings) && plan.warnings.length > 0) {
        warnBanner.className = "notice-banner warn";
        warnBanner.textContent = plan.warnings.join("；");
        warnBanner.classList?.remove("hidden");
      } else {
        warnBanner.classList?.add("hidden");
      }
    }

    renderPlanDiffTable(plan, { resetScroll: true });
  }

  function markPlanExecuted({ failed = false } = {}) {
    state.planFilter = "all";
    state.planSelectedIndices = null;
    const tbody = $("plan-diff-tbody");
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="4" class="muted">该预览已${failed ? "执行失败" : "执行完毕"}，旧的路径清单已失效。请前往“撤销历史”查看执行结果，或点击“预览整理效果”生成新的预览后再操作。</td></tr>`;
    }
    const badges = $("plan-summary-badges");
    if (badges) badges.classList.add("hidden");
    const summary = $("plan-summary-text");
    if (summary) summary.textContent = failed ? " · 上次执行失败，请重新预览" : " · 上次预览已执行完毕";
    updatePlanSelectionButtons();
    updatePlanExecuteButton();
  }

  function setPlanActionButtonsDisabled(disabled) {
    ["dry-run-btn", "plan-select-all-btn", "plan-unselect-all-btn"].forEach((id) => {
      const btn = $(id);
      if (btn) btn.disabled = Boolean(disabled);
    });
  }

  async function executeSelectedPlan() {
    if (!state.currentPlan || state.ruleExecuting) return;
    const plan = state.currentPlan;
    const useStateSelection = state.planSelectedIndices instanceof Set;
    const selected = plan.items.filter((item, idx) => {
      if (!item.will_execute) return false;
      if (useStateSelection) return state.planSelectedIndices.has(idx);
      const cb = $("plan-diff-tbody").querySelector(`[data-plan-idx="${idx}"]`);
      return Boolean(cb?.checked);
    });
    const selectedSeqs = selected.map((item) => item.seq);
    if (!selectedSeqs.length) {
      showToast("请先勾选至少一个要整理的文件", "warn");
      return;
    }
    const trashCount = selected.filter((item) => item.op_type === "trash").length;
    if (trashCount && state.config?.recycle_available === false) {
      showToast("系统回收站不可用，请改用隔离区", "warn");
      return;
    }
    const ok = await openConfirmModal({
      title: "确认执行文件整理",
      message: trashCount
        ? `即将整理 ${selectedSeqs.length} 个文件，其中 ${trashCount} 个将移入系统回收站。`
        : `即将整理选中的 ${selectedSeqs.length} 个文件。`,
      note: trashCount ? "请在系统回收站中还原这些文件。其他操作可在应用的操作历史中撤销。"
        : "可以在操作历史中撤销此批次的移动、重命名和隔离操作。",
      confirmText: `确认整理 (${selectedSeqs.length})`,
      danger: trashCount > 0,
    });
    if (!ok) return;
    if (state.currentPlan !== plan || state.ruleExecuting) {
      showToast("预览已变更，请生成新预览并重新确认", "warn");
      return;
    }
    state.currentPlan = null;
    state.planFilter = "all";
    state.planSelectedIndices = null;
    updatePlanSelectionButtons();
    state.ruleExecuting = true;
    const execBtn = $("execute-plan-btn");
    if (execBtn) {
      execBtn.disabled = true;
      execBtn.textContent = "整理中…";
    }
    setPlanActionButtonsDisabled(true);
    updateNlRuleAvailability();

    const banner = $("plan-progress-bar");
    const stopTxPoll = startTxPolling(banner, "正在安全整理文件");
    try {
      const res = await apiFetch("/api/rules/execute", {
        method: "POST",
        body: JSON.stringify({ plan_id: plan.plan_id, selected_seqs: selectedSeqs }),
      });
      stopTxPoll();
      banner.className = `notice-banner ${res.failed_items > 0 ? "error" : "success"}`;
      banner.innerHTML = `
        <span>整理完成：成功 ${res.succeeded_items} 个，跳过 ${res.skipped_items} 个，失败 ${res.failed_items} 个</span>
        <button class="ghost-btn compact" id="jump-to-history-btn">查看操作记录</button>
      `;
      $("jump-to-history-btn")?.addEventListener("click", () => switchView("history"));
      showToast(
        `整理完成：成功 ${res.succeeded_items} 个，失败 ${res.failed_items} 个`,
        res.failed_items > 0 ? "warn" : "success"
      );
      markPlanExecuted();
      await refreshStatusAndConfig();
      await performSearch({ keepSelection: true });
    } catch (err) {
      stopTxPoll();
      banner.className = "notice-banner error";
      banner.textContent = `整理失败: ${err.message}`;
      banner.classList?.remove("hidden");
      markPlanExecuted({ failed: true });
      showToast(`整理失败: ${err.message}`, "error");
      await refreshStatusAndConfig().catch(() => {});
      await performSearch({ keepSelection: true }).catch(() => {});
    } finally {
      stopTxPoll();
      state.ruleExecuting = false;
      setPlanActionButtonsDisabled(false);
      updatePlanExecuteButton();
      updateNlRuleAvailability();
    }
  }

  // ---------------- Deduplication ----------------
  function stopDedupPolling() {
    dedupPollToken += 1;
    if (dedupPollTimer !== null && typeof clearTimeout === "function") {
      clearTimeout(dedupPollTimer);
    }
    dedupPollTimer = null;
  }

  function syncDedupButtons(running) {
    const btn = $("run-dedup-btn");
    if (btn) {
      btn.disabled = Boolean(running);
      btn.textContent = running ? "查找中…" : "开始查找重复文件";
    }
  }

  function translateDedupPhase(phase) {
    const map = {
      idle: "待命",
      starting: "准备中",
      grouping: "按大小分组",
      quick_hash: "抽样指纹",
      full_hash: "全文校验",
      completed: "已完成",
      cancelled: "已停止",
      error: "出错",
    };
    return map[phase] || phase || "分组中";
  }

  function renderDedupProgress(progress) {
    if (!progress) return;
    state.dedupProgress = progress;
    const card = $("dedup-progress-card");
    if (!card) return;
    card.classList?.remove("hidden");

    const phase = progress.phase || "starting";
    const isRunning = Boolean(progress.is_running);
    const isIndeterminate = phase === "starting" || phase === "grouping";
    const pct = phase === "completed" ? 100 : Math.max(0, Math.min(100, Number(progress.percent || 0)));

    const titleEl = $("dedup-progress-title");
    if (titleEl) {
      titleEl.textContent =
        phase === "completed" ? "重复文件查找完成"
        : phase === "cancelled" ? "查找已停止"
        : phase === "error" ? "查找失败"
        : "正在查找重复文件";
    }
    const pillEl = $("dedup-phase-pill");
    if (pillEl) {
      pillEl.textContent = translateDedupPhase(phase);
      pillEl.className =
        phase === "completed" ? "pill ok"
        : phase === "cancelled" ? "pill warn"
        : phase === "error" ? "pill err"
        : "pill";
    }
    const pctEl = $("dedup-progress-percent");
    if (pctEl) pctEl.textContent = isIndeterminate ? "…" : `${Math.round(pct)}%`;

    const trackEl = $("dedup-progress-track");
    trackEl?.setAttribute?.("aria-valuenow", String(Math.round(pct)));
    const fillEl = $("dedup-progress-fill");
    if (fillEl) {
      fillEl.classList?.toggle("indeterminate", isRunning && isIndeterminate);
      fillEl.classList?.toggle("is-done", phase === "completed");
      fillEl.classList?.toggle("is-warn", phase === "cancelled");
      fillEl.classList?.toggle("is-error", phase === "error");
      if (fillEl.style) fillEl.style.width = isRunning && isIndeterminate ? "" : `${pct}%`;
    }

    const fileEl = $("dedup-current-file");
    if (fileEl) {
      fileEl.textContent = progress.current_path
        ? `正在比对：${progress.current_path}`
        : (phase === "grouping" ? "正在筛选同大小候选文件…" : "准备比对文件指纹…");
      fileEl.title = progress.current_path || "";
    }

    const metaEl = $("dedup-progress-meta");
    if (metaEl) {
      const elapsedMs = Number(progress.elapsed_ms || 0);
      const elapsedStr = formatDurationMs(elapsedMs);
      const bytesTotal = Number(progress.bytes_total || 0);
      const bytesHashed = Number(progress.bytes_hashed || 0);
      if (phase === "full_hash" && bytesTotal > bytesHashed && bytesHashed >= 1024 * 1024 && elapsedMs >= 800) {
        const remMs = ((bytesTotal - bytesHashed) / bytesHashed) * elapsedMs;
        metaEl.textContent = `已用 ${elapsedStr} · 预计还需 ${formatDurationMs(remMs)}`;
      } else {
        metaEl.textContent = `已用 ${elapsedStr}`;
      }
    }

    const candEl = $("dedup-stat-candidates");
    if (candEl) candEl.textContent = String(progress.stage1_candidates || 0);
    const qEl = $("dedup-stat-qhash");
    if (qEl) {
      const qt = Number(progress.quick_hash_total || 0);
      qEl.textContent = qt > 0 ? `${progress.quick_hash_processed || 0}/${qt}` : String(progress.quick_hash_processed || 0);
    }
    const fEl = $("dedup-stat-fhash");
    if (fEl) {
      const ft = Number(progress.full_hash_total || 0);
      fEl.textContent = ft > 0 ? `${progress.full_hash_processed || 0}/${ft}` : String(progress.full_hash_processed || 0);
    }
    const bEl = $("dedup-stat-bytes");
    if (bEl) {
      bEl.textContent = Number(progress.bytes_total || 0) > 0
        ? `${formatBytes(progress.bytes_hashed || 0)} / ${formatBytes(progress.bytes_total)}`
        : formatBytes(progress.bytes_hashed || 0);
    }

    const cancelBtn = $("dedup-cancel-btn");
    if (cancelBtn) {
      cancelBtn.classList?.toggle("hidden", !isRunning);
      const stopping = Boolean(progress.cancel_requested || state.dedupCancelPending);
      cancelBtn.disabled = stopping;
      cancelBtn.textContent = stopping ? "正在停止…" : "停止查找";
    }
  }

  function applyDedupReport(report, { announce = true } = {}) {
    state.dedupReportId = report.report_id;
    state.dedupGroups = report.groups || [];
    state.dedupChecked.clear();
    $("dedup-stats-text").textContent = report.total_groups > 0
      ? `找到 ${report.total_groups} 组完全相同的文件（共 ${report.total_duplicate_files} 个，最多可释放 ${formatBytes(report.wasted_bytes)}）`
      : "扫描完成，没有发现内容重复的文件";
    const warnings = report.warnings || [];
    const warningBox = $("dedup-warnings");
    if (warningBox) {
      warningBox.textContent = warnings.join("\n");
      warningBox.classList.toggle("hidden", !warnings.length);
    }
    renderDedupGroups();
    if (warnings.length) {
      $("dedup-stats-text").textContent = "部分文件未检查，已发现 " + report.total_groups + " 组重复文件";
      if (announce) showToast("有文件未能检查，请查看查重提示", "warn");
      return;
    }
    if (announce) {
      if (report.total_groups > 0) {
        showToast(`找到 ${report.total_groups} 组重复文件，最多可释放 ${formatBytes(report.wasted_bytes)}`, "success");
      } else {
        showToast("扫描完成，未发现内容重复的文件", "info");
      }
    }
  }

  async function pollDedupProgressOnce(token, expectedJobId = null, { announce = true, failCount = 0 } = {}) {
    if (token !== dedupPollToken) return;
    try {
      const res = await apiFetch("/api/dedup/progress");
      if (token !== dedupPollToken) return;
      const prog = res.progress || res;
      renderDedupProgress(prog);
      const isTerminal =
        !prog.is_running
        && (
          expectedJobId == null
          || Number(prog.job_id || 0) >= Number(expectedJobId)
          || ["completed", "cancelled", "error"].includes(prog.phase)
        );
      if (isTerminal) {
        stopDedupPolling();
        state.dedupRunning = false;
        state.dedupCancelPending = false;
        syncDedupButtons(false);
        if (prog.phase === "cancelled") {
          $("dedup-stats-text").textContent = "已停止重复文件查找，可重新点击右上角按钮继续";
          if (announce) showToast("已停止重复文件查找", "warn");
        } else if (prog.phase === "error") {
          $("dedup-stats-text").textContent = `查找失败: ${prog.error || "未知错误"}`;
          if (announce) showToast(`查找重复失败: ${prog.error || "未知错误"}`, "error");
        } else if (res.report) {
          applyDedupReport(res.report, { announce });
          $("dedup-progress-card")?.classList?.add("hidden");
        }
        return;
      }
      if (typeof setTimeout === "function") {
        dedupPollTimer = setTimeout(() => {
          void pollDedupProgressOnce(token, expectedJobId, { announce, failCount: 0 });
        }, 200);
      }
    } catch (err) {
      if (token !== dedupPollToken) return;
      if (failCount < 2 && typeof setTimeout === "function") {
        dedupPollTimer = setTimeout(() => {
          void pollDedupProgressOnce(token, expectedJobId, { announce, failCount: failCount + 1 });
        }, 400);
        return;
      }
      stopDedupPolling();
      state.dedupRunning = false;
      state.dedupCancelPending = false;
      syncDedupButtons(false);
      $("dedup-progress-card")?.classList?.add("hidden");
      showToast(`读取查重进度失败: ${err.message}`, "error");
    }
  }

  function startDedupPolling(expectedJobId = null, { announce = true } = {}) {
    stopDedupPolling();
    const token = dedupPollToken;
    state.dedupJobId = expectedJobId ?? state.dedupJobId;
    state.dedupRunning = true;
    syncDedupButtons(true);
    return pollDedupProgressOnce(token, expectedJobId, { announce, failCount: 0 });
  }

  async function cancelActiveDedup() {
    if (!state.dedupRunning || state.dedupCancelPending) return;
    state.dedupCancelPending = true;
    const cancelBtn = $("dedup-cancel-btn");
    if (cancelBtn) {
      cancelBtn.disabled = true;
      cancelBtn.textContent = "正在停止…";
    }
    try {
      const progress = await apiFetch("/api/dedup/cancel", { method: "POST" });
      renderDedupProgress(progress);
    } catch (err) {
      state.dedupCancelPending = false;
      if (cancelBtn) {
        cancelBtn.disabled = false;
        cancelBtn.textContent = "停止查找";
      }
      showToast(`停止查重失败: ${err.message}`, "error");
    }
  }

  async function runDedup({ announce = true } = {}) {
    if ((state.config?.watch_dirs || []).length === 0) {
      if (announce) showToast("请先在“设置”中添加要管理的文件夹", "warn");
      return;
    }
    if (state.dedupRunning) {
      if (announce) showToast("正在查找重复文件，请稍候…", "info");
      return;
    }
    $("dedup-stats-text").textContent = "正在精确比对文件大小与内容指纹…";
    const minSize = Number(state.dedupMinSize || 1);
    const includeEmpty = Boolean(state.dedupIncludeEmpty);
    const dirPrefix = state.dedupDir || null;
    if (!announce) {
      syncDedupButtons(true);
      try {
        const isDefaultQuery = !dirPrefix && minSize === 1 && !includeEmpty;
        let url = "/api/dedup";
        if (!isDefaultQuery) {
          const params = new URLSearchParams({
            min_size: String(minSize),
            include_empty: includeEmpty ? "true" : "false",
          });
          if (dirPrefix) params.set("dir_prefix", dirPrefix);
          url = `/api/dedup?${params.toString()}`;
        }
        const report = await apiFetch(url);
        applyDedupReport(report, { announce: false });
      } catch (err) {
        showToast(`刷新重复列表失败: ${err.message}`, "error");
      } finally {
        syncDedupButtons(false);
      }
      return;
    }

    state.dedupRunning = true;
    state.dedupCancelPending = false;
    syncDedupButtons(true);
    renderDedupProgress({
      job_id: 0,
      is_running: true,
      phase: "starting",
      stage1_candidates: 0,
      quick_hash_total: 0,
      quick_hash_processed: 0,
      full_hash_total: 0,
      full_hash_processed: 0,
      bytes_hashed: 0,
      bytes_total: 0,
      percent: 0,
      elapsed_ms: 0,
    });
    try {
      const payload = { min_size: minSize, include_empty: includeEmpty };
      if (dirPrefix) payload.dir_prefix = dirPrefix;
      const res = await apiFetch("/api/dedup/start", { method: "POST", body: JSON.stringify(payload) });
      if (res && (res.status === "started" || res.status === "already_running")) {
        if (res.status === "already_running") {
          showToast("检测到正在进行的重复查找，已接入当前进度", "info");
        }
        if (res.progress) renderDedupProgress(res.progress);
        state._dedupPollingPromise = startDedupPolling(res.job_id ?? null, { announce });
        return;
      }
      state.dedupRunning = false;
      syncDedupButtons(false);
      $("dedup-progress-card")?.classList?.add("hidden");
      applyDedupReport(res, { announce });
    } catch (err) {
      stopDedupPolling();
      state.dedupRunning = false;
      state.dedupCancelPending = false;
      syncDedupButtons(false);
      $("dedup-progress-card")?.classList?.add("hidden");
      showToast(`查找重复失败: ${err.message}`, "error");
    }
  }

  function renderDedupGroups() {
    const container = $("dedup-groups-list");
    container.innerHTML = "";
    if (state.dedupGroups.length === 0) {
      container.innerHTML = `<div class="empty-state">目前没有内容完全相同的重复文件。</div>`;
      updateDedupExecuteButton();
      return;
    }
    state.dedupGroups.forEach((grp, gIdx) => {
      const card = document.createElement("div");
      card.className = "group-card";
      card.innerHTML = `
        <div class="group-card-head">
          <span><strong>第 ${gIdx + 1} 组 · ${grp.count} 份完全相同</strong> · 单份 ${formatBytes(grp.size)} · 清理后可省 ${formatBytes(grp.wasted_bytes)}</span>
          <span class="muted">每组至少保留 1 份</span>
        </div>
        <div class="group-files">
          ${grp.files
            .map((f) => {
              const checked = state.dedupChecked.has(f.path);
              const { name, dir } = splitPath(f.path);
              const statusBadge = checked
                ? `<span class="pill warn">将清理</span>`
                : `<span class="pill ok">保留</span>`;
              return `
                <label class="group-file-row">
                  <span class="group-file-left">
                    <input type="checkbox" data-dedup-group="${gIdx}" data-dedup-path="${escapeHtml(f.path)}" ${checked ? "checked" : ""} />
                    <span class="group-file-info">
                      <span class="group-file-name">${escapeHtml(name)}</span>
                      <span class="group-file-dir">${escapeHtml(dir || f.path)}</span>
                    </span>
                  </span>
                  <span class="group-file-right">
                    <span class="muted">${formatRelativeTimeNs(f.mtime_ns)}</span>
                    ${statusBadge}
                    <button class="row-action-btn" type="button" data-dedup-open="${escapeHtml(f.path)}" title="用默认程序打开">打开</button>
                    <button class="row-action-btn" type="button" data-dedup-reveal="${escapeHtml(f.path)}" title="在资源管理器中查看">定位</button>
                  </span>
                </label>
              `;
            })
            .join("")}
        </div>
      `;
      container.appendChild(card);
    });
    updateDedupExecuteButton();
  }

  function selectDedupStrategy(mode) {
    if (state.dedupGroups.length === 0) {
      showToast("请先点击“开始查找重复文件”", "warn");
      return;
    }
    state.dedupChecked.clear();
    state.dedupGroups.forEach((grp) => {
      if (!grp.files || grp.files.length < 2) return;
      let keeper;
      if (mode === "shortest") {
        keeper = [...grp.files].sort((a, b) => (a.path.length - b.path.length) || a.path.localeCompare(b.path))[0];
      } else {
        const sorted = [...grp.files].sort((a, b) => a.mtime_ns - b.mtime_ns);
        keeper = mode === "oldest" ? sorted[0] : sorted[sorted.length - 1];
      }
      grp.files.forEach((f) => {
        if (f.path !== keeper.path) state.dedupChecked.add(f.path);
      });
    });
    renderDedupGroups();
    const label = mode === "oldest" ? "保留最早" : mode === "shortest" ? "保留最短路径" : "保留最新";
    showToast(`已按“${label}”勾选 ${state.dedupChecked.size} 个重复副本`, "info");
  }

  function clearDedupSelection() {
    const prevCount = state.dedupChecked.size;
    if (prevCount === 0) {
      showToast("当前没有已勾选的重复文件", "info");
      return;
    }
    state.dedupChecked.clear();
    renderDedupGroups();
    showToast(`已清空 ${prevCount} 个勾选项`, "info");
  }

  function updateDedupExecuteButton() {
    const btn = $("dedup-execute-btn");
    if (!btn) return;
    if (state.dedupExecuting) {
      btn.disabled = true;
      btn.textContent = "清理中…";
      return;
    }
    const count = state.dedupChecked.size;
    let totalSaved = 0;
    state.dedupGroups.forEach((grp) => {
      grp.files.forEach((f) => {
        if (state.dedupChecked.has(f.path)) totalSaved += Number(grp.size || 0);
      });
    });
    btn.disabled = count === 0;
    btn.textContent = count > 0 ? `安全清理 ${count} 个文件 (可省 ${formatBytes(totalSaved)})` : "安全清理选中项";
  }

  async function executeDedupCleanup() {
    if (state.dedupExecuting) return;
    const paths = Array.from(state.dedupChecked);
    if (paths.length === 0) {
      showToast("请先勾选要清理的重复文件", "warn");
      return;
    }
    const deleteMode = $("dedup-delete-mode").value;
    const modeDesc = deleteMode === "quarantine"
      ? "移入安全隔离区（可在“撤销历史”里随时恢复）"
      : "移入系统回收站（可在 Windows 回收站中找回）";

    if (deleteMode === "trash" && state.config?.recycle_available === false) return;
    const reportId = state.dedupReportId;
    state.dedupExecuting = true;
    updateDedupExecuteButton();
    const banner = $("dedup-result-banner");
    let stopTxPoll = () => {};
    try {
      const plan = await apiFetch("/api/dedup/plan", {
        method: "POST",
        body: JSON.stringify({ paths, delete_mode: deleteMode, report_id: reportId }),
      });
      if (reportId !== state.dedupReportId) return;
      const ok = await openConfirmModal({
        title: "确认清理重复文件",
        message: "即将把选中的 " + paths.length + " 个重复文件" + modeDesc + "。",
        note: plan.items.map((item) => "处理 " + item.src_path + "\n保留 " + item.retained_path).join("\n\n"),
        confirmText: "确认清理 (" + paths.length + ")",
        danger: deleteMode === "trash",
      });
      if (!ok || reportId !== state.dedupReportId) return;
      stopTxPoll = startTxPolling(banner, "正在安全清理重复文件");
      const res = await apiFetch("/api/rules/execute", {
        method: "POST",
        body: JSON.stringify({ plan_id: plan.plan_id }),
      });
      stopTxPoll();
      banner.className = `notice-banner ${res.failed_items > 0 ? "error" : "success"}`;
      banner.innerHTML = `
        <span>已处理 ${res.succeeded_items} 个重复文件，失败 ${res.failed_items} 个</span>
        <button class="ghost-btn compact" id="dedup-goto-history">查看撤销历史</button>
      `;
      banner.classList.remove("hidden");
      $("dedup-goto-history")?.addEventListener("click", () => switchView("history"));
      showToast(
        `已清理 ${res.succeeded_items} 个重复文件${res.failed_items > 0 ? `，失败 ${res.failed_items} 个` : ""}`,
        res.failed_items > 0 ? "warn" : "success"
      );
      await runDedup({ announce: false });
      await refreshStatusAndConfig();
      await performSearch({ keepSelection: true });
    } catch (err) {
      stopTxPoll();
      banner.className = "notice-banner error";
      banner.textContent = `清理失败: ${err.message}`;
      banner.classList.remove("hidden");
      showToast(`清理失败: ${err.message}`, "error");
      await refreshStatusAndConfig().catch(() => {});
      await performSearch({ keepSelection: true }).catch(() => {});
    } finally {
      stopTxPoll();
      state.dedupExecuting = false;
      updateDedupExecuteButton();
    }
  }

  // ---------------- History & Rollback ----------------
  async function loadQuarantineStatus() {
    try {
      const q = await apiFetch("/api/quarantine");
      state.quarantineStatus = q;
      const sumEl = $("quarantine-summary-text");
      const purgeBtn = $("purge-quarantine-btn");
      const listEl = $("quarantine-batches-list");
      if (sumEl) {
        sumEl.textContent = q.total_files > 0
          ? ` · 当前占用 ${formatBytes(q.total_bytes)}（共 ${q.total_files} 个隔离文件，${(q.batches || []).length} 个批次）`
          : " · 隔离区当前为空，无需清理";
      }
      if (purgeBtn) purgeBtn.disabled = state.config?.recycle_available === false || Number(q.total_files || 0) === 0;
      if (listEl) {
        const batches = q.batches || [];
        if (batches.length === 0) {
          listEl.innerHTML = "";
          listEl.classList?.add("hidden");
        } else {
          listEl.innerHTML = batches.map((b) => `
            <div class="quarantine-batch-row">
              <span><strong>${escapeHtml(b.summary || b.batch_id)}</strong> · ${b.file_count} 个文件 · ${formatBytes(b.total_bytes)}</span>
              <button class="ghost-btn compact" type="button" ${state.config?.recycle_available === false ? "disabled" : ""} data-purge-quarantine-batch="${escapeHtml(b.batch_id)}">移至回收站</button>
            </div>
          `).join("");
          listEl.classList?.remove("hidden");
        }
      }
    } catch (_) {}
  }

  async function purgeQuarantineBatch(batchId = null, triggerBtn = null) {
    const q = state.quarantineStatus;
    const msg = batchId
      ? "将该批次的隔离文件移入 Windows 系统回收站。"
      : `将隔离区全部 ${q?.total_files || 0} 个文件（${formatBytes(q?.total_bytes || 0)}）移入 Windows 系统回收站。`;
    const ok = await openConfirmModal({
      title: "确认清理隔离区",
      message: msg,
      note: "清理后可在系统回收站彻底清空以释放磁盘空间；对应记录将不再支持应用内一键撤销。",
      confirmText: "移至回收站",
      danger: true,
    });
    if (!ok) return;
    await withButtonBusy(triggerBtn, "清理中…", async () => {
      try {
        const res = await apiFetch("/api/quarantine/purge", {
          method: "POST",
          body: JSON.stringify({ batch_id: batchId }),
        });
        showToast(`已将 ${res.freed_files} 个隔离文件移至系统回收站（${formatBytes(res.freed_bytes)}）`, "success");
        await loadQuarantineStatus();
        await loadHistory();
      } catch (err) {
        showToast(`清理隔离区失败: ${err.message}`, "error");
      }
    });
  }

  let historyLoadToken = 0;

  function renderHistoryList() {
    const container = $("history-list");
    if (!container) return;
    container.innerHTML = "";
    const items = state.historyItems || [];
    if (items.length === 0) {
      container.innerHTML = `<div class="empty-state">还没有执行过自动整理或重复清理操作。</div>`;
      return;
    }
    items.forEach((b) => {
      const card = document.createElement("div");
      card.className = "history-card";
      const canRollback = b.can_rollback;
      const statusClass =
        b.status === "completed" || b.status === "rolled_back"
          ? "ok"
          : b.status.includes("failed")
            ? "err"
            : "warn";
      const expanded = state.expandedBatches.get(b.batch_id);
      card.innerHTML = `
        <div class="history-card-head">
          <div>
            <strong>${escapeHtml(b.summary)}</strong>
            <span class="pill ${statusClass}">${escapeHtml(translateBatchStatus(b.status))}</span>
            <div class="muted">${formatIsoTime(b.created_at)} · 成功 ${b.succeeded_items} 项 / 跳过 ${b.skipped_items} 项 / 失败 ${b.failed_items} 项</div>
          </div>
          <div class="btn-group">
            <button class="ghost-btn compact" data-expand-batch="${escapeHtml(b.batch_id)}">${expanded ? "收起明细" : "查看明细"}</button>
            ${canRollback ? `<button class="primary-btn compact" data-rollback-batch="${escapeHtml(b.batch_id)}">一键撤销</button>` : ""}
          </div>
        </div>
        ${expanded ? renderBatchLogsTable(expanded.logs || []) : ""}
      `;
      container.appendChild(card);
    });
    if (items.length < state.historyTotal) {
      const wrap = document.createElement("div");
      wrap.className = "load-more-wrap";
      wrap.innerHTML = `<button id="history-load-more-btn" class="ghost-btn compact">加载更多 (${items.length} / ${state.historyTotal})</button>`;
      container.appendChild(wrap);
      $("history-load-more-btn")?.addEventListener("click", () => loadHistory({ append: true }));
    }
  }

  async function loadHistory({ announce = false, append = false } = {}) {
    if (append && state.historyLoadingMore) return;
    const token = append ? historyLoadToken : ++historyLoadToken;
    if (append) state.historyLoadingMore = true;
    const refreshBtn = $("refresh-history-btn");
    try {
      return await withButtonBusy(announce ? refreshBtn : null, "刷新中…", async () => {
      try {
        const offset = append ? state.historyItems.length : 0;
        const url = offset > 0 ? `/api/tx/history?limit=50&offset=${offset}` : "/api/tx/history?limit=50";
        const res = await apiFetch(url);
        if (token !== historyLoadToken) return;
        const fetched = res.items || [];
        state.historyItems = append ? [...state.historyItems, ...fetched] : fetched;
        state.historyTotal = Number(res.total ?? state.historyItems.length);
        renderHistoryList();
        if (state.historyItems.length === 0) {
          if (announce) showToast("已刷新，暂无操作记录", "info");
          return;
        }
        if (announce) showToast(`已刷新，共 ${state.historyTotal} 条操作记录`, "success");
      } catch (err) {
        showToast(`历史记录加载失败: ${err.message}`, "error");
      }
      });
    } finally {
      if (append) state.historyLoadingMore = false;
    }
  }

  function renderBatchLogsTable(logs) {
    return `
      <div class="table-scroll" style="border:none;border-radius:0;">
        <table class="data-table">
          <thead>
            <tr><th style="width:45px;">#</th><th style="width:100px;">操作</th><th>路径变更</th><th style="width:110px;">状态</th></tr>
          </thead>
          <tbody>
            ${logs
              .map(
                (l) => `
              <tr>
                <td>${l.seq}</td>
                <td><span class="pill">${escapeHtml(translateOpType(l.op_type))}</span></td>
                <td class="mono-path">
                  <div>${escapeHtml(l.src_path)}</div>
                  ${l.dst_path ? `<div class="muted">&rarr; ${escapeHtml(l.dst_path)}</div>` : ""}
                  ${l.restored_path ? `<div>恢复至 ${escapeHtml(l.restored_path)}</div>` : ""}
                  ${l.restored_backup_path ? `<div>备份恢复至 ${escapeHtml(l.restored_backup_path)}</div>` : ""}
                  ${l.error_message ? `<div class="muted">${escapeHtml(l.error_message)}</div>` : ""}
                </td>
                <td><span class="pill">${escapeHtml(translateLogStatus(l.status))}</span></td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  async function toggleBatchDetail(batchId, triggerBtn = null) {
    if (state.expandedBatches.has(batchId)) {
      state.expandedBatches.delete(batchId);
      renderHistoryList();
      return;
    }
    await withButtonBusy(triggerBtn, "加载中…", async () => {
      try {
        const detail = await apiFetch(`/api/tx/history/${encodeURIComponent(batchId)}`);
        state.expandedBatches.set(batchId, detail);
        renderHistoryList();
      } catch (err) {
        showToast(`读取明细失败: ${err.message}`, "error");
      }
    });
  }

  async function rollbackBatch(batchId, triggerBtn = null) {
    if (state.rollingBack) {
      showToast("正在撤销还原中，请稍候…", "info");
      return;
    }
    const policy = $("rollback-conflict-policy")?.value === "rename_restored" ? "rename_restored" : "skip";
    const ok = await openConfirmModal({
      title: "确认一键撤销",
      message: "将把这一批次移动或隔离的文件按原样放回原来的文件夹。",
      note: policy === "rename_restored"
        ? "如果原位置已有同名文件，将自动加序号改名恢复，不会覆盖现有文件。"
        : "如果原位置已经有其他同名文件，会自动跳过以保护现有文件不被覆盖。",
      confirmText: "立即撤销还原",
    });
    if (!ok) return;

    state.rollingBack = true;
    const banner = $("history-banner");
    const stopTxPoll = startTxPolling(banner, "正在撤销并还原文件");
    try {
      await withButtonBusy(triggerBtn, "撤销中…", async () => {
        const res = await apiFetch(`/api/tx/rollback/${encodeURIComponent(batchId)}`, {
          method: "POST",
          body: JSON.stringify({ conflict_policy: policy }),
        });
        stopTxPoll();
        banner.className = `notice-banner ${res.failed_items > 0 ? "error" : "success"}`;
        banner.textContent = `撤销完成（${translateBatchStatus(res.status)}）：已恢复 ${res.restored_items} 个文件，跳过 ${res.skipped_items} 个，失败 ${res.failed_items} 个。`;
        banner.classList.remove("hidden");
        showToast(
          `撤销完成：已恢复 ${res.restored_items} 个文件${res.failed_items > 0 ? `，失败 ${res.failed_items} 个` : ""}`,
          res.failed_items > 0 ? "warn" : "success"
        );
        state.expandedBatches.delete(batchId);
        await loadHistory();
        void loadQuarantineStatus();
        await refreshStatusAndConfig();
        await performSearch({ keepSelection: true });
      });
    } catch (err) {
      stopTxPoll();
      banner.className = "notice-banner error";
      banner.textContent = `撤销失败: ${err.message}`;
      banner.classList.remove("hidden");
      showToast(`撤销失败: ${err.message}`, "error");
      await refreshStatusAndConfig().catch(() => {});
      await performSearch({ keepSelection: true }).catch(() => {});
    } finally {
      stopTxPoll();
      state.rollingBack = false;
    }
  }

  // ---------------- Event Wiring ----------------
  function wireSearchInput() {
    // An IME can pause for seconds between keystrokes before committing a word.
    function scheduleSearch(event) {
      state.searchVersion++;
      searchController?.abort();
      state.searchPending = false;
      clearTimeout(searchLoadingTimer);
      $("search-list")?.classList?.remove("is-loading");
      state.displayedQuery = null;
      const more = $("search-load-more-btn");
      if (more) more.disabled = true;
      updateClearSearchButton();
      clearTimeout(searchTimer);
      if (searchComposing || event.isComposing) return;
      const short = Array.from($("search-input").value.trim()).length < 3;
      searchTimer = setTimeout(performSearch, short ? 180 : 100);
    }
    $("search-input").addEventListener("compositionstart", event => {
      searchComposing = true;
      scheduleSearch(event);
    });
    $("search-input").addEventListener("compositionend", event => {
      searchComposing = false;
      scheduleSearch(event);
    });
    $("search-input").addEventListener("input", scheduleSearch);
  }

  function wireEvents() {
    document.querySelector(".nav-tabs")?.addEventListener("mousedown", (e) => e.stopPropagation());
    document.querySelector(".topbar-actions")?.addEventListener("mousedown", (e) => e.stopPropagation());

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    $("status-badge").addEventListener("click", () => {
      if (state.isScanning) {
        openScanProgressModal();
        return;
      }
      const dirsCount = state.config?.watch_dirs?.length || 0;
      const running = Boolean(state.status?.watcher?.running);
      const statusMsg = dirsCount === 0
        ? "尚未选择要管理的文件夹，请在下方添加"
        : running
          ? `正在自动监听 ${dirsCount} 个文件夹`
          : `已管理 ${dirsCount} 个文件夹（自动监听已暂停）`;
      if (state.view !== "settings") {
        switchView("settings");
      } else {
        $("watch-dirs-list")?.closest(".panel-card")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      showToast(statusMsg, dirsCount === 0 ? "warn" : "info");
    });

    const toastEl = $("toast");
    toastEl?.addEventListener("mouseenter", () => {
      toastHovered = true;
      if (typeof clearTimeout === "function") clearTimeout(toastTimer);
    });
    toastEl?.addEventListener("mouseleave", () => {
      toastHovered = false;
      if (!toastEl.classList?.contains("hidden")) scheduleToastHide(1400);
    });
    toastEl?.addEventListener("click", () => {
      toastHovered = false;
      if (typeof clearTimeout === "function") clearTimeout(toastTimer);
      toastEl.classList?.add("hidden");
    });
    $("help-btn").addEventListener("click", openHelpModal);
    $("help-modal-close").addEventListener("click", closeHelpModal);
    $("help-modal-ok").addEventListener("click", closeHelpModal);
    $("help-modal").addEventListener("click", (e) => {
      if (e.target === $("help-modal")) closeHelpModal();
    });

    $("confirm-modal-ok").addEventListener("click", () => closeConfirmModal(true));
    $("confirm-modal-cancel").addEventListener("click", () => closeConfirmModal(false));
    $("confirm-modal-close").addEventListener("click", () => closeConfirmModal(false));
    $("confirm-modal").addEventListener("click", (e) => {
      if (e.target === $("confirm-modal")) closeConfirmModal(false);
    });

    $("scan-banner-detail-btn").addEventListener("click", openScanProgressModal);
    $("scan-banner-cancel-btn").addEventListener("click", cancelActiveScan);
    $("scan-modal-close").addEventListener("click", () => closeScanProgressModal({ minimize: state.isScanning }));
    $("scan-modal-bg-btn").addEventListener("click", () => {
      closeScanProgressModal({ minimize: true });
      showToast("扫描已在后台继续，可点击顶部进度条随时查看", "info");
    });
    $("scan-modal-cancel-btn").addEventListener("click", cancelActiveScan);
    $("scan-modal-done-btn").addEventListener("click", () => closeScanProgressModal({ minimize: false }));
    $("scan-progress-modal").addEventListener("click", (e) => {
      if (e.target === $("scan-progress-modal")) {
        closeScanProgressModal({ minimize: state.isScanning });
      }
    });

    $("ai-status-pills").addEventListener("click", openAiProgressModal);
    $("settings-open-ai-modal-btn").addEventListener("click", openAiProgressModal);
    $("ai-modal-close").addEventListener("click", closeAiProgressModal);
    $("ai-modal-done-btn").addEventListener("click", closeAiProgressModal);
    $("ai-progress-modal").addEventListener("click", (e) => {
      if (e.target === $("ai-progress-modal")) closeAiProgressModal();
    });
    $("ai-modal-dnd-btn").addEventListener("click", () => $("dnd-toggle-btn").click());
    $("ai-modal-enqueue-btn").addEventListener("click", () => $("enqueue-ai-btn").click());

    $("theme-toggle-btn").addEventListener("click", async () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      showToast(next === "dark" ? "已切换为深色护眼主题" : "已切换为浅色明亮主题", "success");
      try {
        await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ theme: next }) });
      } catch (err) {
        showToast(`主题已切换，但保存配置失败: ${err.message}`, "warn");
      }
    });

    const syncDesktopControls = () => {
      const desktop = hasPyWebView();
      document.querySelectorAll?.(".desktop-only").forEach((el) => el.classList?.toggle("hidden", !desktop));
    };
    syncDesktopControls();
    $("minimize-window-btn")?.addEventListener("click", () => {
      if (hasPyWebView()) window.pywebview.api.minimize_window?.();
    });
    $("maximize-window-btn")?.addEventListener("click", async () => {
      if (!hasPyWebView()) return;
      try {
        const res = await window.pywebview.api.toggle_maximize?.();
        const maxBtn = $("maximize-window-btn");
        if (maxBtn && res && typeof res.maximized === "boolean") {
          maxBtn.title = res.maximized ? "还原窗口" : "最大化窗口";
          maxBtn.innerHTML = res.maximized
            ? `<svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4" y="6.5" width="9" height="9" rx="1.2"></rect><path d="M7 6.5V5a1.2 1.2 0 0 1 1.2-1.2H15A1.2 1.2 0 0 1 16.2 5v6.8A1.2 1.2 0 0 1 15 13h-2"></path></svg>`
            : `<svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4.5" y="4.5" width="11" height="11" rx="1.5"></rect></svg>`;
        }
      } catch (_) {}
    });
    $("hide-window-btn").addEventListener("click", async () => {
      if (!hasPyWebView()) {
        showToast("浏览器模式不支持隐藏到托盘，请直接关闭标签页（桌面端支持隐藏至托盘）", "info");
        return;
      }
      try {
        await window.pywebview.api.hide_window();
      } catch (err) {
        showToast(`隐藏窗口失败: ${err.message}`, "error");
      }
    });

    window.addEventListener?.("pywebviewready", () => {
      syncDesktopControls();
      if (state.view === "search" && (state.config?.watch_dirs || []).length === 0) {
        renderSearchResults();
      }
    });

    wireSearchInput();
    $("search-clear-btn").addEventListener("click", () => {
      $("search-input").value = "";
      updateClearSearchButton();
      performSearch();
      $("search-input").focus();
    });
    $("mode-fast-btn").addEventListener("click", () => setSearchMode("fast"));
    $("mode-semantic-btn").addEventListener("click", () => setSearchMode("semantic"));
    document.querySelectorAll(".cat-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.searchExt = btn.dataset.catExt || "";
        document.querySelectorAll(".cat-pill").forEach((b) => b.classList.toggle("active", b === btn));
        performSearch();
      });
    });
    $("search-dir-filter").addEventListener("change", (e) => {
      state.searchDir = e.target.value || "";
      performSearch();
    });
    $("search-sort-select")?.addEventListener("change", (e) => {
      state.searchSort = e.target.value || "relevance:desc";
      performSearch();
    });
    $("search-tag-filter-pill")?.addEventListener("click", () => {
      state.searchTag = "";
      performSearch();
      showToast("已取消标签筛选", "info");
    });
    $("rules-dir-filter")?.addEventListener("change", (e) => {
      state.rulesDir = e.target.value || "";
      invalidateRulePreview();
    });
    $("toggle-preview-btn").addEventListener("click", togglePreview);
    $("close-preview-btn").addEventListener("click", closePreview);
    $("preview-copy-path-btn").addEventListener("click", () => {
      copyToClipboard(state.previewData?.path || getSelectedSearchItem()?.path, $("preview-copy-path-btn"));
    });
    $("preview-open-btn").addEventListener("click", openSelectedFile);
    $("preview-reveal-btn").addEventListener("click", revealSelectedFile);
    $("preview-ai-summarize-btn").addEventListener("click", summarizeSelectedFile);

    // Search list keyboard handling
    $("search-list").addEventListener("keydown", (e) => {
      if (e.key === " ") {
        const target = e.target;
        const targetTag = target?.tagName?.toUpperCase?.();
        const isNativeControl =
          targetTag === "BUTTON" ||
          targetTag === "INPUT" ||
          targetTag === "TEXTAREA" ||
          targetTag === "SELECT" ||
          targetTag === "A" ||
          Boolean(target?.isContentEditable);
        if (isNativeControl) return;
        e.preventDefault();
        togglePreview();
      } else if (e.key.length === 1 && !e.ctrlKey && !e.altKey && !e.metaKey) {
        const target = e.target;
        const targetTag = target?.tagName?.toUpperCase?.();
        if (targetTag === "INPUT" || targetTag === "TEXTAREA" || targetTag === "SELECT" || Boolean(target?.isContentEditable)) return;
        $("search-input").focus();
      }
    });

    document.addEventListener("keydown", (e) => {
      if (isImeEvent(e)) return;
      if (e.key === "Escape") {
        if (!$("confirm-modal").classList.contains("hidden")) {
          e.preventDefault();
          closeConfirmModal(false);
          return;
        }
        if (!$("help-modal").classList.contains("hidden")) {
          e.preventDefault();
          closeHelpModal();
          return;
        }
        if (!$("scan-progress-modal").classList.contains("hidden")) {
          e.preventDefault();
          closeScanProgressModal({ minimize: state.isScanning });
          return;
        }
        if (!$("ai-progress-modal").classList.contains("hidden")) {
          e.preventDefault();
          closeAiProgressModal();
          return;
        }
      }

      if (
        !$("confirm-modal").classList.contains("hidden")
        || !$("help-modal").classList.contains("hidden")
        || !$("scan-progress-modal").classList.contains("hidden")
        || !$("ai-progress-modal").classList.contains("hidden")
      ) {
        return;
      }

      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (state.view !== "search") switchView("search");
        const input = $("search-input");
        if (input) {
          input.focus();
          input.select?.();
        }
        return;
      }

      const isOtherFormTarget = (el) => {
        const tag = el?.tagName?.toUpperCase?.();
        if (!tag) return false;
        if (tag === "INPUT") return el !== $("search-input");
        return tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON" || Boolean(el?.isContentEditable);
      };

      if (state.view === "search" && !isOtherFormTarget(document.activeElement)) {
        if (e.key === "ArrowDown") {
          e.preventDefault();
          if (state.searchItems.length > 0) {
            state.selectedIndex = Math.min(state.searchItems.length - 1, state.selectedIndex + 1);
            updateSelectedRowVisual();
            if (document.activeElement === $("search-input")) {
              $("search-list").focus();
            }
            if (state.previewOpen) loadPreviewForSelected();
          }
          return;
        }
        if (e.key === "ArrowUp") {
          e.preventDefault();
          if (state.selectedIndex <= 0) {
            $("search-input").focus();
          } else {
            state.selectedIndex -= 1;
            updateSelectedRowVisual();
            if (state.previewOpen) loadPreviewForSelected();
          }
          return;
        }
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
          e.preventDefault();
          revealSelectedFile({ silentIfEmpty: true });
          return;
        }
        if (e.key === "Enter") {
          const active = document.activeElement;
          const tag = active?.tagName?.toUpperCase();
          const isOtherFormControl =
            tag === "BUTTON" ||
            tag === "SELECT" ||
            tag === "TEXTAREA" ||
            (tag === "INPUT" && active !== $("search-input"));
          if (!isOtherFormControl) {
            e.preventDefault();
            openSelectedFile({ silentIfEmpty: true });
          }
          return;
        }
        if (e.altKey && e.key.toLowerCase() === "p") {
          e.preventDefault();
          togglePreview();
          return;
        }
      }

      if (e.key === "Escape") {
        if (state.view === "search" && state.previewOpen) {
          e.preventDefault();
          closePreview();
        } else if (hasPyWebView()) {
          e.preventDefault();
          window.pywebview.api.hide_window();
        }
      }
    });

    // Rules presets, NL, and visual editor
    $("rules-visual-panel").addEventListener("input", invalidateRulePreview);
    $("rules-json-editor").addEventListener("input", invalidateRulePreview);
    $("nl-rule-input").addEventListener("input", () => {
      if (state.ruleGenerating) invalidateRulePreview();
    });
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.jsonMode) {
          try {
            syncRulesFromVisual();
          } catch (err) {
            showToast(`当前 JSON 格式有误，请先修正后再添加模板: ${err.message}`, "error");
            return;
          }
        } else {
          try {
            syncRulesFromVisual();
          } catch (_) {}
        }
        const rule = createPresetRule(btn.dataset.preset);
        state.rules.push(rule);
        invalidateRulePreview();
        if (state.jsonMode) {
          state.jsonMode = false;
          $("rules-visual-panel").classList.remove("hidden");
          $("rules-json-panel").classList.add("hidden");
          $("toggle-json-btn").textContent = "高级：JSON";
        }
        renderRules();
        highlightLastRuleCard();
        showToast(`已添加“${rule.name}”，点击右上角“预览整理效果”即可查看影响范围`, "success");
      });
    });

    document.querySelectorAll("[data-nl-example]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.ruleGenerating) invalidateRulePreview();
        $("nl-rule-input").value = btn.dataset.nlExample || "";
        $("nl-rule-input").focus();
        showToast("已填入示例描述，点击“生成规则并预览”即可生成", "info");
      });
    });

    $("nl-rule-input").addEventListener("keydown", (e) => {
      if (isImeEvent(e)) return;
      if (e.key === "Enter") {
        e.preventDefault();
        generateRulesFromNL();
      }
    });
    $("nl-rule-generate-btn").addEventListener("click", generateRulesFromNL);
    $("add-rule-btn").addEventListener("click", () => {
      if (state.jsonMode) {
        try {
          syncRulesFromVisual();
        } catch (err) {
          showToast(`当前 JSON 格式有误，请先修正后再新增规则: ${err.message}`, "error");
          return;
        }
      } else {
        try {
          syncRulesFromVisual();
        } catch (_) {}
      }
      if (state.jsonMode) {
        state.jsonMode = false;
        $("rules-visual-panel").classList.remove("hidden");
        $("rules-json-panel").classList.add("hidden");
        $("toggle-json-btn").textContent = "高级：JSON";
      }
      state.rules.push(defaultRule());
      invalidateRulePreview();
      renderRules();
      highlightLastRuleCard();
      showToast(`已新增 1 条自定义规则（当前共 ${state.rules.length} 条）`, "success");
    });
    $("toggle-json-btn").addEventListener("click", () => {
      try {
        syncRulesFromVisual();
      } catch (err) {
        showToast(`JSON 格式错误: ${err.message}`, "error");
        return;
      }
      state.jsonMode = !state.jsonMode;
      $("rules-visual-panel").classList.toggle("hidden", state.jsonMode);
      $("rules-json-panel").classList.toggle("hidden", !state.jsonMode);
      $("toggle-json-btn").textContent = state.jsonMode ? "返回可视化" : "高级：JSON";
      if (!state.jsonMode) renderRules();
      showToast(state.jsonMode ? "已切换为 JSON 高级编辑模式" : "已返回可视化规则编辑", "info");
    });

    $("rules-visual-panel").addEventListener("click", async (e) => {
      const upBtn = e.target.closest("[data-rule-move-up]");
      if (upBtn) {
        try { syncRulesFromVisual(); } catch (_) {}
        const idx = Number(upBtn.dataset.ruleMoveUp);
        if (idx > 0) {
          [state.rules[idx - 1], state.rules[idx]] = [state.rules[idx], state.rules[idx - 1]];
          invalidateRulePreview();
          renderRules();
          highlightRuleCardAt(idx - 1);
        }
        return;
      }
      const downBtn = e.target.closest("[data-rule-move-down]");
      if (downBtn) {
        try { syncRulesFromVisual(); } catch (_) {}
        const idx = Number(downBtn.dataset.ruleMoveDown);
        if (idx >= 0 && idx < state.rules.length - 1) {
          [state.rules[idx], state.rules[idx + 1]] = [state.rules[idx + 1], state.rules[idx]];
          invalidateRulePreview();
          renderRules();
          highlightRuleCardAt(idx + 1);
        }
        return;
      }
      const delBtn = e.target.closest("[data-rule-delete]");
      if (delBtn) {
        try {
          syncRulesFromVisual();
        } catch (_) {}
        const idx = Number(delBtn.dataset.ruleDelete);
        const removedName = state.rules[idx]?.name || `规则 ${idx + 1}`;
        state.rules.splice(idx, 1);
        invalidateRulePreview();
        renderRules();
        showToast(`已删除规则「${removedName}」`, "info");
        return;
      }
      const pickBtn = e.target.closest("[data-rule-pick-target]");
      if (pickBtn) {
        if (!hasPyWebView()) {
          showToast("仅桌面客户端支持系统文件夹选择器，请直接输入路径", "warn");
          return;
        }
        await withButtonBusy(pickBtn, "选择中…", async () => {
          try {
            const card = pickBtn.closest(".rule-card");
            const picked = await window.pywebview.api.pick_folder();
            if (picked && card?.isConnected) {
              const idx = Number(pickBtn.dataset.rulePickTarget);
              const panel = $("rules-visual-panel");
              const actionSel = panel.querySelector(`[data-rule-action="${idx}"]`);
              const patternSel = panel.querySelector(`[data-rule-arch-pattern="${idx}"]`);
              const targetInput = panel.querySelector(`[data-rule-target="${idx}"]`);
              let finalTarget = picked;
              if (actionSel?.value === "archive") {
                const pat = patternSel?.value || "ym";
                if (pat === "ym") finalTarget = joinWinPath(picked, "{year}\\{month}");
                else if (pat === "y") finalTarget = joinWinPath(picked, "{year}");
              }
              if (targetInput) {
                targetInput.value = finalTarget;
                invalidateRulePreview();
                showToast(`已选择目标目录：${finalTarget}`, "success");
              }
            }
          } catch (err) {
            showToast(`选择目录失败: ${err.message}`, "error");
          }
        });
      }
    });

    $("rules-visual-panel").addEventListener("change", (e) => {
      invalidateRulePreview();
      const panel = $("rules-visual-panel");
      const presetSel = e.target.closest("[data-rule-ext-preset]");
      if (presetSel) {
        const idx = Number(presetSel.dataset.ruleExtPreset);
        if (presetSel.value !== "custom") {
          const extInput = panel.querySelector(`[data-rule-exts="${idx}"]`);
          if (extInput) extInput.value = presetSel.value.split(",").join(", ");
        }
        return;
      }
      const actionSel = e.target.closest("[data-rule-action]");
      if (actionSel) {
        const card = actionSel.closest(".rule-card");
        if (card) updateRuleCardFieldVisibility(card, actionSel.value);
        return;
      }
      const patternSel = e.target.closest("[data-rule-arch-pattern]");
      if (patternSel) {
        const idx = Number(patternSel.dataset.ruleArchPattern);
        const targetInput = panel.querySelector(`[data-rule-target="${idx}"]`);
        if (targetInput) {
          const baseClean = targetInput.value
            .replace(/[\\/]+\{year\}[\\/]+\{month\}[\\/]*$/i, "")
            .replace(/[\\/]+\{year\}[\\/]*$/i, "")
            || (getBaseWatchDir() ? joinWinPath(getBaseWatchDir(), "归档") : "");
          if (baseClean) {
            if (patternSel.value === "ym") targetInput.value = joinWinPath(baseClean, "{year}\\{month}");
            else if (patternSel.value === "y") targetInput.value = joinWinPath(baseClean, "{year}");
            else targetInput.value = baseClean;
          }
        }
      }
    });

    $("save-rules-btn").addEventListener("click", () => withButtonBusy($("save-rules-btn"), "保存中…", async () => {
      try {
        syncRulesFromVisual();
        await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ saved_rules: state.rules }) });
        showToast("整理规则已保存", "success");
      } catch (err) {
        showToast(`保存规则失败: ${err.message}`, "error");
      }
    }));
    $("dry-run-btn").addEventListener("click", runDryPlan);
    $("plan-summary-badges")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-plan-filter]");
      if (!btn || btn.disabled) return;
      const key = btn.dataset.planFilter;
      setPlanFilter(key, { toggle: !btn.classList.contains("plan-filter-reset-btn") });
    });
    $("plan-diff-tbody").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-plan-filter]");
      if (!btn) return;
      setPlanFilter(btn.dataset.planFilter, { toggle: true });
    });
    $("plan-diff-tbody").addEventListener("change", (e) => {
      if (e.target.matches("input[type=checkbox]")) {
        const idx = Number(e.target.dataset.planIdx);
        if (!Number.isNaN(idx)) setPlanCheckboxState(idx, e.target.checked);
        else updatePlanExecuteButton();
      }
    });
    $("plan-select-all-btn").addEventListener("click", () => setFilteredPlanSelection(true));
    $("plan-unselect-all-btn").addEventListener("click", () => setFilteredPlanSelection(false));
    $("execute-plan-btn").addEventListener("click", executeSelectedPlan);

    // Dedup
    $("run-dedup-btn").addEventListener("click", () => runDedup({ announce: true }));
    $("dedup-cancel-btn").addEventListener("click", cancelActiveDedup);
    const notifyDedupFilterChanged = () => {
      if (state.dedupGroups.length > 0 && !state.dedupRunning) {
        const statsEl = $("dedup-stats-text");
        if (statsEl) statsEl.textContent = "筛选条件已变更，请点击右上角“开始查找重复文件”重新扫描";
        showToast("筛选条件已变更，请点击“开始查找重复文件”重新扫描", "info");
      }
    };
    $("dedup-dir-filter")?.addEventListener("change", (e) => {
      state.dedupDir = e.target.value || "";
      notifyDedupFilterChanged();
    });
    $("dedup-min-size")?.addEventListener("change", (e) => {
      state.dedupMinSize = Number(e.target.value || 1);
      notifyDedupFilterChanged();
    });
    $("dedup-include-empty")?.addEventListener("change", (e) => {
      state.dedupIncludeEmpty = Boolean(e.target.checked);
      notifyDedupFilterChanged();
    });
    $("dedup-keep-oldest-btn").addEventListener("click", () => selectDedupStrategy("oldest"));
    $("dedup-keep-newest-btn").addEventListener("click", () => selectDedupStrategy("newest"));
    $("dedup-keep-shortest-btn")?.addEventListener("click", () => selectDedupStrategy("shortest"));
    $("dedup-clear-sel-btn").addEventListener("click", clearDedupSelection);
    $("dedup-groups-list").addEventListener("click", async (e) => {
      const openBtn = e.target.closest("[data-dedup-open]");
      if (openBtn) {
        e.preventDefault();
        e.stopPropagation();
        const p = openBtn.dataset.dedupOpen;
        try {
          if (hasPyWebView()) await window.pywebview.api.open_file(p);
          else await apiFetch("/api/files/open", { method: "POST", body: JSON.stringify({ path: p }) });
          showToast(`已调用系统程序打开：${splitPath(p).name}`, "success");
        } catch (err) {
          showToast(`打开失败: ${err.message}`, "error");
        }
        return;
      }
      const revBtn = e.target.closest("[data-dedup-reveal]");
      if (revBtn) {
        e.preventDefault();
        e.stopPropagation();
        const p = revBtn.dataset.dedupReveal;
        try {
          if (hasPyWebView()) await window.pywebview.api.reveal_in_explorer(p);
          else await apiFetch("/api/files/reveal", { method: "POST", body: JSON.stringify({ path: p }) });
          showToast(`已在资源管理器中定位：${splitPath(p).name}`, "success");
        } catch (err) {
          showToast(`定位失败: ${err.message}`, "error");
        }
      }
    });
    $("dedup-groups-list").addEventListener("change", (e) => {
      const cb = e.target.closest("[data-dedup-path]");
      if (!cb) return;
      const p = cb.dataset.dedupPath;
      const gIdx = Number(cb.dataset.dedupGroup);
      const grp = state.dedupGroups[gIdx];
      if (cb.checked && grp) {
        const wouldCheckAll = grp.files.every((f) => f.path === p || state.dedupChecked.has(f.path));
        if (wouldCheckAll) {
          cb.checked = false;
          showToast("每组至少保留 1 份文件，防止误删全部副本", "warn");
          return;
        }
        state.dedupChecked.add(p);
      } else {
        state.dedupChecked.delete(p);
      }
      const row = cb.closest(".group-file-row");
      const badge = row?.querySelector(".group-file-right .pill");
      if (badge) {
        badge.className = cb.checked ? "pill warn" : "pill ok";
        badge.textContent = cb.checked ? "将清理" : "保留";
      }
      updateDedupExecuteButton();
    });
    $("dedup-execute-btn").addEventListener("click", executeDedupCleanup);

    // History & Quarantine
    $("refresh-history-btn").addEventListener("click", () => {
      void loadQuarantineStatus();
      return loadHistory({ announce: true });
    });
    $("open-quarantine-btn")?.addEventListener("click", () => withButtonBusy($("open-quarantine-btn"), "打开中…", async () => {
      try {
        await apiFetch("/api/quarantine/open", { method: "POST" });
        showToast("已在资源管理器中打开隔离目录", "success");
      } catch (err) {
        showToast(`打开隔离目录失败: ${err.message}`, "error");
      }
    }));
    $("purge-quarantine-btn")?.addEventListener("click", () => purgeQuarantineBatch(null, $("purge-quarantine-btn")));
    $("quarantine-batches-list")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-purge-quarantine-batch]");
      if (btn) void purgeQuarantineBatch(btn.dataset.purgeQuarantineBatch, btn);
    });
    $("history-list").addEventListener("click", (e) => {
      const expBtn = e.target.closest("[data-expand-batch]");
      if (expBtn) return toggleBatchDetail(expBtn.dataset.expandBatch, expBtn);
      const rbBtn = e.target.closest("[data-rollback-batch]");
      if (rbBtn) return rollbackBatch(rbBtn.dataset.rollbackBatch, rbBtn);
    });

    // Statusbar DND, Unload & Mini Scan
    $("quick-scan-mini-btn").addEventListener("click", () => runScanAndRefresh(true));
    $("dnd-toggle-btn").addEventListener("click", () => withButtonBusy($("dnd-toggle-btn"), "切换中…", toggleDnd));

    function triggerUnloadAll(triggerBtn) {
      return withButtonBusy(triggerBtn, "释放中…", async () => {
        try {
          await apiFetch("/api/ai/unload", { method: "POST" });
          await refreshStatusAndConfig();
          showToast("已卸载 ONNX 模型并释放本地 LLM 显存", "success");
        } catch (err) {
          showToast(`释放失败: ${err.message}`, "error");
        }
      });
    }
    $("unload-ai-btn").addEventListener("click", () => triggerUnloadAll($("unload-ai-btn")));
    $("unload-ai-settings-btn").addEventListener("click", () => triggerUnloadAll($("unload-ai-settings-btn")));
    $("ai-modal-unload-btn").addEventListener("click", () => triggerUnloadAll($("ai-modal-unload-btn")));

    // Settings: folders, theme cards, hotkey, advanced
    $("pick-folder-btn").addEventListener("click", async () => {
      const btn = $("pick-folder-btn");
      if (!hasPyWebView()) {
        showToast("请直接在下方输入框粘贴文件夹路径后点击“添加并扫描”", "info");
        $("new-watch-dir-input").focus();
        return;
      }
      const picked = await withButtonBusy(btn, "选择中…", async () => {
        try {
          return await window.pywebview.api.pick_folder();
        } catch (err) {
          showToast(`选择文件夹失败: ${err.message}`, "error");
          return null;
        }
      });
      if (picked) await addWatchDirAndScan(picked, btn);
    });
    $("common-dirs-bar").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-add-common-dir]");
      if (!btn || btn.disabled) return;
      addWatchDirAndScan(btn.dataset.addCommonDir, btn);
    });
    $("add-watch-dir-btn").addEventListener("click", () => {
      addWatchDirAndScan($("new-watch-dir-input").value, $("add-watch-dir-btn"));
    });
    $("new-watch-dir-input").addEventListener("keydown", (e) => {
      if (isImeEvent(e)) return;
      if (e.key === "Enter") {
        e.preventDefault();
        addWatchDirAndScan($("new-watch-dir-input").value, $("add-watch-dir-btn"));
      }
    });
    $("watch-dirs-list").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-remove-watch]");
      if (!btn) return;
      if (!state.config) {
        showToast("配置尚未加载完成，请稍后重试", "warn");
        return;
      }
      await withButtonBusy(btn, "移除中…", async () => {
        const idx = Number(btn.dataset.removeWatch);
        const dirs = (state.config.watch_dirs || []).filter((_, i) => i !== idx);
        try {
          await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ watch_dirs: dirs }) });
          closePreview();
          await refreshStatusAndConfig();
          await performSearch();
          showToast("已移除文件夹", "info");
        } catch (err) {
          showToast(`移除失败: ${err.message}`, "error");
        }
      });
    });

    document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const t = btn.dataset.themeChoice === "dark" ? "dark" : "light";
        applyTheme(t);
        showToast(t === "dark" ? "已切换为深色护眼主题" : "已切换为浅色明亮主题", "success");
        try {
          await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ theme: t }) });
        } catch (err) {
          showToast(`切换主题成功，但保存失败: ${err.message}`, "warn");
        }
      });
    });

    document.querySelectorAll("[data-hotkey-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.dataset.hotkeyPreset || "Alt+Space";
        $("setting-hotkey").value = preset;
        state.hotkeyDirty = true;
        syncSettingsDirtyVisuals();
        document.querySelectorAll("[data-hotkey-preset]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        $("setting-hotkey").focus();
        showToast(`已填入快捷键「${preset}」，点击“保存快捷键”生效`, "info");
      });
    });
    $("setting-hotkey").addEventListener("keydown", (e) => {
      if (isImeEvent(e)) return;
      if (e.key === "Enter") {
        e.preventDefault();
        $("save-hotkey-btn").click();
      }
    });
    const markSettingFieldDirty = (e) => {
      const id = e.target?.id;
      if (!id || !id.startsWith("setting-")) return;
      if (id === "setting-hotkey") state.hotkeyDirty = true;
      else state.settingsDirty = true;
      syncSettingsDirtyVisuals();
    };
    $("view-settings")?.addEventListener("input", markSettingFieldDirty);
    $("view-settings")?.addEventListener("change", markSettingFieldDirty);

    const addArchiveDir = async (rawDir, triggerBtn = null) => {
      const val = String(rawDir || "").trim();
      if (!val) {
        showToast("请输入或选择一个外部目录路径", "warn");
        return;
      }
      if (!state.config) return;
      await withButtonBusy(triggerBtn, "添加中…", async () => {
        const nextDirs = Array.from(new Set([...(state.config.archive_dirs || []), val]));
        try {
          await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ archive_dirs: nextDirs }) });
          const inp = $("new-archive-dir-input");
          if (inp) inp.value = "";
          await refreshStatusAndConfig();
          showToast("已添加外部归档目录", "success");
        } catch (err) {
          showToast(`添加失败: ${err.message}`, "error");
        }
      });
    };
    $("pick-archive-dir-btn")?.addEventListener("click", async () => {
      const btn = $("pick-archive-dir-btn");
      if (!hasPyWebView()) {
        showToast("请在下方输入框粘贴路径后点击“添加外部归档目录”", "info");
        $("new-archive-dir-input")?.focus();
        return;
      }
      const picked = await withButtonBusy(btn, "选择中…", async () => {
        try { return await window.pywebview.api.pick_folder(); }
        catch (err) { showToast(`选择目录失败: ${err.message}`, "error"); return null; }
      });
      if (picked) await addArchiveDir(picked, btn);
    });
    $("add-archive-dir-btn")?.addEventListener("click", () => addArchiveDir($("new-archive-dir-input")?.value, $("add-archive-dir-btn")));
    $("new-archive-dir-input")?.addEventListener("keydown", (e) => {
      if (isImeEvent(e)) return;
      if (e.key === "Enter") {
        e.preventDefault();
        addArchiveDir($("new-archive-dir-input")?.value, $("add-archive-dir-btn"));
      }
    });
    $("archive-dirs-list")?.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-remove-archive]");
      if (!btn || !state.config) return;
      await withButtonBusy(btn, "移除中…", async () => {
        const idx = Number(btn.dataset.removeArchive);
        const dirs = (state.config.archive_dirs || []).filter((_, i) => i !== idx);
        try {
          await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ archive_dirs: dirs }) });
          closePreview();
          await refreshStatusAndConfig();
          await performSearch();
          showToast("已移除外部归档目录", "info");
        } catch (err) {
          showToast(`移除失败: ${err.message}`, "error");
        }
      });
    });

    $("save-hotkey-btn").addEventListener("click", () => withButtonBusy($("save-hotkey-btn"), "保存中…", async () => {
      const hotkey = $("setting-hotkey").value.trim();
      if (!hotkey) {
        showToast("请输入快捷键，例如 Alt+Space", "warn");
        return;
      }
      try {
        await apiFetch("/api/config", { method: "PUT", body: JSON.stringify({ hotkey }) });
        state.hotkeyDirty = false;
        syncSettingsDirtyVisuals();
        await refreshStatusAndConfig();
        showToast(`快捷键已更新为 ${hotkey}`, "success");
      } catch (err) {
        showToast(`快捷键格式无效: ${err.message}`, "error");
      }
    }));

    $("save-settings-btn").addEventListener("click", () => withButtonBusy($("save-settings-btn"), "保存中…", async () => {
      const hotkey = $("setting-hotkey").value.trim();
      const theme = $("setting-theme").value;
      const ignoreDirs = $("setting-ignore-dirs").value.split(",").map((s) => s.trim()).filter(Boolean);
      const maxParseMb = Number($("setting-max-parse-mb")?.value);
      const gpuLayers = Number($("setting-llm-gpu-layers")?.value);
      const ctxSize = Number($("setting-llm-ctx-size")?.value);
      const llmPort = Number($("setting-llm-port")?.value);
      const payload = {
        ...(hotkey ? { hotkey } : {}),
        theme,
        ignore_dirs: ignoreDirs,
        scheduler_mode: $("setting-scheduler-mode").value || "balanced",
        scheduler_cpu_threshold_percent: Number($("setting-cpu-threshold").value) || 60,
        llm_idle_timeout_seconds: Number($("setting-llm-timeout").value) || 180,
        embedder_idle_unload_seconds: Number($("setting-embed-timeout").value) || 180,
        do_not_disturb: $("setting-dnd").checked,
        ocr_enabled: $("setting-ocr-enabled") ? $("setting-ocr-enabled").checked : undefined,
        scheduler_enabled: $("setting-scheduler-enabled") ? $("setting-scheduler-enabled").checked : undefined,
        max_parse_size_bytes: !Number.isNaN(maxParseMb) && maxParseMb >= 1 ? Math.round(maxParseMb * 1024 * 1024) : undefined,
        ocr_det_model_path: $("setting-ocr-det-model")?.value,
        ocr_rec_model_path: $("setting-ocr-rec-model")?.value,
        ocr_cls_model_path: $("setting-ocr-cls-model")?.value,
        text_embedding_model_path: $("setting-text-embed-model").value,
        text_embedding_tokenizer_path: $("setting-text-embed-tok").value,
        clip_text_model_path: $("setting-clip-text-model").value,
        clip_image_model_path: $("setting-clip-image-model").value,
        clip_tokenizer_path: $("setting-clip-tok").value,
        llm_model_path: $("setting-llm-model").value,
        llm_gpu_layers: !Number.isNaN(gpuLayers) ? gpuLayers : undefined,
        llm_ctx_size: !Number.isNaN(ctxSize) && ctxSize >= 512 ? ctxSize : undefined,
        llm_port: !Number.isNaN(llmPort) && llmPort >= 1024 ? llmPort : undefined,
      };
      try {
        await apiFetch("/api/config", { method: "PUT", body: JSON.stringify(payload) });
        state.settingsDirty = false;
        if (hotkey) state.hotkeyDirty = false;
        syncSettingsDirtyVisuals();
        await refreshStatusAndConfig();
        await performSearch({ keepSelection: true });
        showToast("高级设置已保存", "success");
      } catch (err) {
        showToast(`保存失败: ${err.message}`, "error");
      }
    }));
    $("toggle-watcher-btn").addEventListener("click", () => withButtonBusy($("toggle-watcher-btn"), "切换中…", async () => {
      if ((state.config?.watch_dirs || []).length === 0) {
        showToast("请先添加至少一个文件夹，再开启后台自动监听", "warn");
        return;
      }
      try {
        const res = await apiFetch("/api/watcher/toggle", { method: "POST", body: JSON.stringify({ action: "toggle" }) });
        await refreshStatusAndConfig();
        showToast(res.running ? "后台自动监听已开启" : "后台自动监听已暂停", res.running ? "success" : "info");
      } catch (err) {
        showToast(`操作失败: ${err.message}`, "error");
      }
    }));
    $("scan-now-btn").addEventListener("click", () => runScanAndRefresh(true));
    $("performance-refresh").addEventListener("click", () => withButtonBusy($("performance-refresh"), "刷新中…", refreshPerformance));
    $("health-check").addEventListener("click", () => checkHealth(false));
    $("health-repair").addEventListener("click", () => checkHealth(true));
    for (const action of ["refresh", "convert", "vacuum"]) {
      $("storage-" + action).addEventListener("click", () => manageStorage(action));
    }
    $("enqueue-ai-btn").addEventListener("click", () => withButtonBusy($("enqueue-ai-btn"), "入队中…", async () => {
      try {
        const res = await apiFetch("/api/ai/queue/enqueue", { method: "POST" });
        await refreshStatusAndConfig();
        if (res.enqueued > 0) {
          showToast(`已入队 ${res.enqueued} 个离线 OCR/向量任务`, "success");
        } else {
          showToast("暂无需要补充的 AI 索引任务（可能未配置本地 OCR/向量模型，或文件均已处理）", "info");
        }
      } catch (err) {
        showToast(`入队失败: ${err.message}`, "error");
      }
    }));
  }

  document.addEventListener("DOMContentLoaded", async () => {
    const cachedTheme = localStorage.getItem("lfa_theme");
    if (cachedTheme) applyTheme(cachedTheme);
    wireEvents();
    renderRules();
    await refreshStatusAndConfig();
    await performSearch();
    $("search-input").focus();
  });
})();
