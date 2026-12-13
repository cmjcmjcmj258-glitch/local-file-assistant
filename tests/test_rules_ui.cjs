const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const app = fs.readFileSync(path.join(__dirname, "../ui/app.js"), "utf8");

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((done, fail) => { resolve = done; reject = fail; });
  return { promise, resolve, reject };
}

function ruleUi() {
  const nodes = new Map();
  const requests = [];
  const confirmations = [];
  const elements = [];
  const toasts = [];
  const document = {
    addEventListener() {},
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, this.createElement());
      return nodes.get(id);
    },
    createElement() {
      const classes = new Set();
      let html = "";
      const node = {
        dataset: {},
        value: "",
        style: {},
        attrs: {},
        children: [],
        addEventListener(type, fn) { this["on" + type] = fn; },
        focus() {},
        setAttribute(k, v) { this.attrs[k] = v; },
        classList: {
          add(...cls) { cls.forEach((c) => classes.add(c)); },
          remove(...cls) { cls.forEach((c) => classes.delete(c)); },
          toggle(c, force) {
            if (force === undefined) {
              if (classes.has(c)) classes.delete(c);
              else classes.add(c);
            } else if (force) classes.add(c);
            else classes.delete(c);
          },
          contains(c) { return classes.has(c); },
        },
        querySelector() { return { checked: true, value: "", classList: { toggle() {} } }; },
        appendChild(child) { this.children.push(child); return child; },
        scrollIntoView() {},
        get innerHTML() { return html; },
        set innerHTML(val) {
          html = String(val);
          this.children = [];
        },
      };
      elements.push(node);
      return node;
    },
  };
  const context = vm.createContext({
    document,
    window: {},
    AbortController,
    URLSearchParams,
    location: { hash: "" },
    sessionStorage: { getItem() { return null; } },
    localStorage: { getItem() { return null; }, setItem() {} },
  });
  vm.runInContext(app.replace(/\}\)\(\);\s*$/, `
      apiFetch = (...args) => recordRequest(...args);
      openConfirmModal = (options) => recordConfirmation(options);
      showToast = (msg, type = "info") => recordToast(msg, type);
      globalThis.ruleUi = { state, wireSearchInput, manageStorage, checkHealth, refreshPerformance, renderRules, syncRulesFromVisual, runDryPlan,
        renderPlanPreview, setPlanFilter, setPlanCheckboxState, setFilteredPlanSelection, buildPlanFilterModel,
        invalidateRulePreview, executeSelectedPlan, performSearch, loadPreviewForSelected, closePreview,
        togglePreview, openSelectedFile, revealSelectedFile, setSearchMode, selectDedupStrategy,
        clearDedupSelection, loadHistory, withButtonBusy, addWatchDirAndScan, runDedup, executeDedupCleanup,
        runScanAndRefresh, pollScanProgressOnce, openScanProgressModal, closeScanProgressModal,
        cancelActiveScan, renderScanProgress, refreshStatusAndConfig,
        runDedup, pollDedupProgressOnce, cancelActiveDedup, renderDedupProgress,
        renderRulePlanProgress, renderTxProgressBanner, openAiProgressModal, closeAiProgressModal, renderAiProgressModal,
        translateIndexState, translateBatchStatus, translateLogStatus, renderMarkdownSafe,
        createPresetRule, summarizeSelectedFile, toggleBatchDetail, renderHistoryList, isImeEvent,
        describeActiveSearchFilters, syncStatusBadge, syncSettingsDirtyVisuals, renderAiStatusBar, toggleDnd, refreshAiStatusOnce };
    })();
  `), Object.assign(context, {
    recordRequest(url, options) {
      const pending = deferred();
      requests.push({ url, options, ...pending });
      return pending.promise;
    },
    recordConfirmation(options) {
      const pending = deferred();
      confirmations.push({ options, ...pending });
      return pending.promise;
    },
    recordToast(msg, type) {
      toasts.push({ msg, type });
    },
  }));
  context.ruleUi.state.config = { watch_dirs: ["fixture"] };
  context.ruleUi.state.rules = [{ name: "Fixture", condition: {}, action: { type: "move" } }];
  return {
    context,
    ...context.ruleUi,
    requests,
    confirmations,
    elements,
    nodes,
    toasts,
    node: (id) => document.getElementById(id),
  };
}

function plan(id, op = "move") {
  return { plan_id: id, executable_count: 1, items: [{ seq: 1, will_execute: true, op_type: op }] };
}

test("IME composition and rapid edits schedule only the committed query", async () => {
  const ui = ruleUi();
  const timers = new Map();
  let seq = 0;
  ui.context.clearTimeout = id => timers.delete(id);
  ui.context.setTimeout = fn => { timers.set(++seq, fn); return seq; };
  ui.wireSearchInput();
  const input = ui.node("search-input");
  input.oncompositionstart({});
  input.value = "yu";
  input.oninput({ isComposing: true });
  assert.equal(timers.size, 0);
  input.value = "预";
  input.oncompositionend({});
  input.oninput({});
  input.value = "预算";
  input.oninput({});
  assert.equal(timers.size, 1);
  const pending = [...timers.values()][0]();
  assert.equal(ui.requests.length, 1);
  assert.equal(new URL(ui.requests[0].url, "http://localhost").searchParams.get("q"), "预算");
  ui.requests[0].resolve({ total: 0, items: [] });
  await pending;
});

test("first page paints before count and ignores a superseded count", async () => {
  const ui = ruleUi();
  const old = ui.performSearch();
  assert.match(ui.requests[0].url, /defer_total=true/);
  ui.requests[0].resolve({ total: 1, total_exact: false, items: [{ id: 1, filename: "first.txt" }] });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ui.state.searchItems[0].id, 1);
  assert.doesNotMatch(ui.requests[1].url, /defer_total/);
  ui.node("search-input").value = "next";
  const fresh = ui.performSearch();
  assert.equal(ui.requests[1].options.signal.aborted, true);
  ui.requests[2].resolve({ total: 0, items: [] });
  await fresh;
  ui.requests[1].resolve({ total: 999, items: [] });
  await old;
  assert.equal(ui.state.searchTotal, 0);
});

test("the latest search determines the result list", async () => {
  const ui = ruleUi();
  const older = ui.performSearch();
  ui.node("search-input").value = "new";
  const latest = ui.performSearch();
  ui.requests[1].resolve({ total: 1, items: [{ id: 2, path: "new.txt", filename: "new.txt" }] });
  await latest;
  ui.requests[0].resolve({ total: 0, items: [] });
  await older;
  assert.equal(ui.state.searchItems[0].id, 2);
  assert.equal(ui.nodes.get("search-count-text").textContent, "找到 1 个文件");
});

test("selecting another file or closing the drawer discards pending previews", async () => {
  const ui = ruleUi();
  ui.state.searchItems = [{ id: 1, filename: "one" }, { id: 2, filename: "two" }];
  ui.state.selectedIndex = 0;
  const older = ui.loadPreviewForSelected();
  ui.state.selectedIndex = 1;
  const latest = ui.loadPreviewForSelected();
  ui.requests[1].resolve(ui.state.searchItems[1]);
  await latest;
  ui.requests[0].resolve(ui.state.searchItems[0]);
  await older;
  assert.equal(ui.nodes.get("preview-filename").textContent, "two");
  const pending = ui.loadPreviewForSelected();
  ui.closePreview();
  ui.requests[2].resolve(ui.state.searchItems[1]);
  await pending;
  assert.equal(ui.state.previewOpen, false);
  assert.equal(ui.state.previewData, null);
});

test("failed or out-of-order previews cannot restore an outdated plan", async () => {
  const ui = ruleUi();
  ui.state.currentPlan = plan("previous");
  const first = ui.runDryPlan();
  assert.equal(ui.state.currentPlan, null);
  const second = ui.runDryPlan();
  ui.requests[1].reject(new Error("Preview failed"));
  await second;
  ui.requests[0].resolve(plan("older response"));
  await first;
  assert.equal(ui.state.currentPlan, null);
  assert.equal(ui.nodes.get("execute-plan-btn").disabled, true);
});

test("a changed preview cancels a pending execution confirmation", async () => {
  const ui = ruleUi();
  ui.state.currentPlan = plan("recycle sample", "trash");
  const attempted = ui.executeSelectedPlan();
  assert.match(ui.confirmations[0].options.message, /系统回收站/);
  assert.equal(ui.confirmations[0].options.danger, true);
  ui.invalidateRulePreview();
  ui.confirmations[0].resolve(true);
  await attempted;
  assert.equal(ui.requests.length, 0);
});

test("the visual editor preserves empty filters and escapes numeric-field text", () => {
  const ui = ruleUi();
  ui.state.rules[0].condition = { extensions: [], older_than_days: '100"&' };
  ui.renderRules();
  assert(ui.elements.some((element) => element.innerHTML.includes('value="100&quot;&amp;"')));
  ui.syncRulesFromVisual();
  assert.equal(ui.state.rules[0].condition.extensions.length, 0);
});

test("togglePreview warns when no file is selected and syncs active state when previewing", async () => {
  const ui = ruleUi();
  ui.togglePreview();
  assert.equal(ui.toasts.length, 1);
  assert.equal(ui.toasts[0].type, "warn");
  assert.match(ui.toasts[0].msg, /没有可预览的文件/);

  ui.state.searchItems = [{ id: 10, filename: "demo.txt", path: "D:\\demo.txt" }];
  ui.state.selectedIndex = 0;
  const loading = ui.loadPreviewForSelected();
  assert.equal(ui.nodes.get("toggle-preview-btn").classList.contains("active"), true);
  assert.equal(ui.nodes.get("toggle-preview-btn").attrs["aria-pressed"], "true");
  ui.requests[0].resolve({ id: 10, filename: "demo.txt", relative_path: "demo.txt", size: 12, mtime_ns: 1, index_state: "indexed" });
  await loading;
  ui.closePreview();
  assert.equal(ui.nodes.get("toggle-preview-btn").classList.contains("active"), false);
  assert.equal(ui.nodes.get("toggle-preview-btn").attrs["aria-pressed"], "false");
});

test("openSelectedFile and revealSelectedFile provide success and empty-selection feedback", async () => {
  const ui = ruleUi();
  await ui.openSelectedFile();
  assert.equal(ui.toasts[0].type, "warn");

  ui.state.searchItems = [{ id: 1, filename: "notes.md", path: "D:\\notes.md" }];
  ui.state.selectedIndex = 0;
  const opening = ui.openSelectedFile();
  ui.requests[0].resolve({ ok: true });
  await opening;
  assert.equal(ui.toasts[1].type, "success");
  assert.match(ui.toasts[1].msg, /notes\.md/);

  const revealing = ui.revealSelectedFile();
  ui.requests[1].resolve({ ok: true });
  await revealing;
  assert.equal(ui.toasts[2].type, "success");
  assert.match(ui.toasts[2].msg, /notes\.md/);
});

test("setSearchMode notifies user and shows semantic fallback banner when unconfigured", async () => {
  const ui = ruleUi();
  ui.state.status = { ai: { embedder: { text_embedder: { state: "unconfigured" }, clip_embedder: { state: "unconfigured" } } } };
  const searching = ui.setSearchMode("semantic");
  ui.requests[0].resolve({ total: 0, items: [], degraded_reason: "no_model" });
  await searching;
  assert.equal(ui.toasts[0].type, "warn");
  assert.match(ui.toasts[0].msg, /智能语义搜索/);
  assert.equal(ui.nodes.get("search-mode-banner").classList.contains("hidden"), false);
});

test("semantic banner follows empty, paused and ready indexes even with an empty query", async () => {
  const ui = ruleUi();
  const status = { ai: { semantic: { has_text: false, has_image: false, notice: "勿扰模式已暂停语义索引", text_embeddings: 0, image_embeddings: 0 } } };
  ui.renderAiStatusBar(status);
  const searching = ui.setSearchMode("semantic");
  ui.requests[0].resolve({ total: 0, items: [], degraded_reason: status.ai.semantic.notice });
  await searching;
  assert.match(ui.node("search-mode-banner").innerHTML, /勿扰/);
  assert.equal(ui.toasts[0].type, "warn");
  Object.assign(status.ai.semantic, { has_text: true, notice: null, text_embeddings: 1 });
  ui.renderAiStatusBar(status);
  ui.requests[1].resolve({ total: 0, items: [], degraded_reason: null });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ui.node("search-mode-banner").classList.contains("hidden"), true);
  status.ai.semantic.text_embeddings++;
  ui.renderAiStatusBar(status);
  assert.equal(ui.requests.length, 2);
  assert.match(ui.node("settings-vector-counts").textContent, /文本 2/);
});

test("DND updates immediately and ignores a late status poll", async () => {
  const ui = ruleUi();
  const poll = ui.refreshAiStatusOnce();
  const toggle = ui.toggleDnd();
  assert.equal(ui.requests[1].url, "/api/ai/dnd");
  ui.requests[1].resolve({ do_not_disturb: true, scheduler: { do_not_disturb: true } });
  await toggle;
  assert.equal(ui.node("setting-dnd").checked, true);
  assert.equal(ui.node("dnd-toggle-btn").textContent, "勿扰: 开");
  ui.requests[0].resolve({ scheduler: { do_not_disturb: false } });
  await poll;
  assert.equal(ui.node("dnd-toggle-btn").textContent, "勿扰: 开");
  assert.equal(ui.requests[2].url, "/api/ai/status");
  ui.requests[2].resolve({ scheduler: { do_not_disturb: true } });
});

test("dedup helpers and loadHistory announce give feedback", async () => {
  const ui = ruleUi();
  ui.selectDedupStrategy("newest");
  assert.equal(ui.toasts[0].type, "warn");
  ui.clearDedupSelection();
  assert.equal(ui.toasts[1].type, "info");

  ui.state.dedupGroups = [{ size: 100, files: [{ path: "a.txt", mtime_ns: 10 }, { path: "b.txt", mtime_ns: 20 }] }];
  ui.selectDedupStrategy("newest");
  assert.equal(ui.state.dedupChecked.size, 1);
  assert.match(ui.toasts[2].msg, /保留最新/);
  ui.clearDedupSelection();
  assert.equal(ui.state.dedupChecked.size, 0);
  assert.match(ui.toasts[3].msg, /清空 1 个勾选项/);

  const loading = ui.loadHistory({ announce: true });
  assert.equal(ui.nodes.get("refresh-history-btn").disabled, true);
  ui.requests[0].resolve({ items: [] });
  await loading;
  assert.equal(ui.nodes.get("refresh-history-btn").disabled, false);
  assert.match(ui.toasts[4].msg, /暂无操作记录/);
});

test("withButtonBusy preserves updated labels, restores on error, and handles pill children", async () => {
  const ui = ruleUi();
  const toggleBtn = { dataset: {}, textContent: "自动监听：开启中", disabled: false, isConnected: true };
  await ui.withButtonBusy(toggleBtn, "切换中…", async () => {
    toggleBtn.textContent = "自动监听：已暂停";
  });
  assert.equal(toggleBtn.textContent, "自动监听：已暂停");
  assert.equal(toggleBtn.disabled, false);

  const failBtn = { dataset: {}, textContent: "保存", disabled: false, isConnected: true };
  await assert.rejects(() => ui.withButtonBusy(failBtn, "保存中…", async () => {
    throw new Error("boom");
  }), /boom/);
  assert.equal(failBtn.textContent, "保存");
  assert.equal(failBtn.disabled, false);

  const pill = { textContent: "一键添加" };
  const quickBtn = {
    dataset: {},
    disabled: false,
    isConnected: true,
    children: [pill],
    querySelector(sel) { return sel === ".pill" ? pill : null; },
  };
  let seenDuringBusy = null;
  await ui.withButtonBusy(quickBtn, "添加中…", async () => {
    seenDuringBusy = pill.textContent;
  });
  assert.equal(seenDuringBusy, "添加中…");
  assert.equal(pill.textContent, "一键添加");
  assert.equal(quickBtn.disabled, false);
});

test("invalidateRulePreview resets dry-run button text and silentIfEmpty suppresses empty enter toast", async () => {
  const ui = ruleUi();
  ui.node("dry-run-btn").textContent = "计算预览中…";
  ui.invalidateRulePreview();
  assert.equal(ui.node("dry-run-btn").textContent, "预览整理效果");

  await ui.openSelectedFile({ silentIfEmpty: true });
  await ui.revealSelectedFile({ silentIfEmpty: true });
  assert.equal(ui.toasts.length, 0);
});

test("executeDedupCleanup keeps cleanup summary toast after silent refresh", async () => {
  const ui = ruleUi();
  ui.state.dedupGroups = [{ size: 50, files: [{ path: "a.txt", mtime_ns: 1 }, { path: "b.txt", mtime_ns: 2 }] }];
  ui.state.dedupChecked.add("a.txt");
  ui.node("dedup-delete-mode").value = "quarantine";
  const running = ui.executeDedupCleanup();
  assert.equal(ui.confirmations.length, 0);
  ui.requests[0].resolve({ plan_id: "p1", items: [{ src_path: "a.txt", retained_path: "b.txt" }] });
  await new Promise((r) => setImmediate(r));
  assert.match(ui.confirmations[0].options.note, /保留 b.txt/);
  ui.confirmations[0].resolve(true);
  let done = false;
  running.finally(() => { done = true; });
  for (let i = 0; i < 20 && !done; i += 1) {
    await new Promise((r) => setImmediate(r));
    for (const req of ui.requests) {
      if (req._settled) continue;
      req._settled = true;
      if (req.url === "/api/dedup/plan") req.resolve({ plan_id: "p1" });
      else if (req.url === "/api/rules/execute") req.resolve({ succeeded_items: 1, failed_items: 0 });
      else if (req.url === "/api/dedup") req.resolve({ total_groups: 0, total_duplicate_files: 0, wasted_bytes: 0, groups: [] });
      else if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 0, total_bytes: 0 }, watcher: { running: false }, ai: {} });
      else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"] });
      else req.resolve({ items: [] });
    }
  }
  await running;
  assert.equal(ui.toasts.length, 1);
  assert.match(ui.toasts[0].msg, /已清理 1 个重复文件/);
});

test("sequential pick_folder then addWatchDirAndScan persists config and scans", async () => {
  const ui = ruleUi();
  const btn = { dataset: {}, textContent: "+ 选择文件夹", disabled: false, isConnected: true };
  const picked = await ui.withButtonBusy(btn, "选择中…", async () => "D:\\TestDir");
  const adding = ui.addWatchDirAndScan(picked, btn);
  let done = false;
  adding.finally(() => { done = true; });
  for (let i = 0; i < 30 && !done; i += 1) {
    await new Promise((r) => setImmediate(r));
    for (const req of ui.requests) {
      if (req._settled) continue;
      req._settled = true;
      if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture", "D:\\TestDir"] });
      else if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 1, total_bytes: 10 }, watcher: { running: false }, ai: {} });
      else if (req.url === "/api/system/common-dirs") req.resolve({ items: [] });
      else if (req.url === "/api/scan") req.resolve({ stats: { scanned: 1, indexed: 1 } });
      else if (req.url.startsWith("/api/search")) req.resolve({ total: 0, items: [] });
      else req.resolve({});
    }
  }
  await adding;
  assert.equal(done, true);
  assert.ok(ui.requests.some((r) => r.url === "/api/config" && r.options?.method === "PUT"));
  assert.ok(ui.requests.some((r) => r.url === "/api/scan" && r.options?.method === "POST"));
  assert.equal(btn.disabled, false);
  assert.equal(btn.textContent, "+ 选择文件夹");
});

test("background scan opens progress modal, polls updates, and completes refresh", async () => {
  const ui = ruleUi();
  const scanPromise = ui.runScanAndRefresh(true);
  assert.equal(ui.state.isScanning, true);
  assert.equal(ui.state.scanModalOpen, true);
  assert.equal(ui.node("scan-progress-modal").classList.contains("hidden"), false);

  assert.equal(ui.requests[0].url, "/api/scan");
  ui.requests[0].resolve({
    status: "started",
    scan_id: 7,
    progress: { scan_id: 7, is_scanning: true, phase: "discovering", discovered_files: 3, discovered_dirs: 1, elapsed_ms: 120 },
  });
  await scanPromise;

  assert.equal(ui.requests[1].url, "/api/scan/progress");
  ui.requests[1].resolve({
    scan_id: 7,
    is_scanning: true,
    phase: "indexing",
    total_files: 10,
    processed_files: 4,
    indexed: 2,
    skipped_unchanged: 2,
    locked: 0,
    errors: 0,
    percent: 40,
    elapsed_ms: 500,
    current_path: "D:\\Docs\\report.pdf",
    current_root: "D:\\Docs",
  });
  await new Promise((r) => setImmediate(r));

  assert.equal(ui.node("scan-progress-percent").textContent, "40%");
  assert.equal(ui.node("scan-progress-fill").style.width, "40%");
  assert.equal(ui.node("scan-current-name").textContent, "report.pdf");
  assert.equal(ui.node("scan-stat-scanned").textContent, "4 / 10");
  assert.equal(ui.node("scan-top-banner").classList.contains("hidden"), false);
  assert.equal(ui.node("scan-banner-fill").style.width, "40%");
  assert.equal(ui.node("scan-banner-pct").textContent, "40%");

  const nextPoll = ui.pollScanProgressOnce(1, 7, { announce: true });
  ui.requests[2].resolve({
    scan_id: 7,
    is_scanning: false,
    phase: "completed",
    total_files: 10,
    processed_files: 10,
    indexed: 3,
    skipped_unchanged: 7,
    removed: 0,
    locked: 0,
    errors: 0,
    percent: 100,
    elapsed_ms: 1200,
  });
  for (let i = 0; i < 15; i += 1) {
    await new Promise((r) => setImmediate(r));
    for (const req of ui.requests) {
      if (req._settled) continue;
      req._settled = true;
      if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 10, total_bytes: 1024 }, watcher: { running: false }, ai: {} });
      else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"] });
      else if (req.url === "/api/system/common-dirs") req.resolve({ items: [] });
      else if (req.url.startsWith("/api/search")) req.resolve({ total: 10, items: [] });
      else req.resolve({});
    }
  }
  await nextPoll;

  assert.equal(ui.state.isScanning, false);
  assert.equal(ui.node("scan-progress-percent").textContent, "100%");
  assert.equal(ui.node("scan-top-banner").classList.contains("hidden"), true);
  assert.equal(ui.node("scan-modal-done-btn").classList.contains("hidden"), false);
  assert.match(ui.toasts[0].msg, /扫描完成/);
});

test("minimizing scan modal keeps statusbar progress bar visible until reopened", () => {
  const ui = ruleUi();
  ui.state.isScanning = true;
  ui.openScanProgressModal();
  ui.renderScanProgress({
    scan_id: 2,
    is_scanning: true,
    phase: "indexing",
    total_files: 20,
    processed_files: 10,
    percent: 50,
    elapsed_ms: 800,
  });
  ui.closeScanProgressModal({ minimize: true });
  assert.equal(ui.state.scanModalOpen, false);
  assert.equal(ui.state.scanBackgrounded, true);
  assert.equal(ui.node("scan-progress-modal").classList.contains("hidden"), true);
  assert.equal(ui.node("scan-top-banner").classList.contains("hidden"), false);
  assert.equal(ui.node("scan-banner-text").textContent, "正在扫描 (10/20)");
  assert.equal(ui.node("scan-banner-pct").textContent, "50%");

  ui.openScanProgressModal();
  assert.equal(ui.state.scanModalOpen, true);
  assert.equal(ui.state.scanBackgrounded, false);
  assert.equal(ui.node("scan-progress-modal").classList.contains("hidden"), false);
});

test("cancelActiveScan calls cancel endpoint and refreshStatusAndConfig attaches to running scan", async () => {
  const ui = ruleUi();
  ui.state.isScanning = true;
  const cancelling = ui.cancelActiveScan();
  assert.equal(ui.node("scan-modal-cancel-btn").disabled, true);
  assert.equal(ui.node("scan-modal-cancel-btn").textContent, "正在停止…");
  assert.equal(ui.requests[0].url, "/api/scan/cancel");
  ui.requests[0].resolve({
    scan_id: 3,
    is_scanning: true,
    phase: "indexing",
    total_files: 5,
    processed_files: 2,
    percent: 40,
    cancel_requested: true,
  });
  await cancelling;
  assert.equal(ui.state.scanProgress.cancel_requested, true);

  const ui2 = ruleUi();
  const refresh = ui2.refreshStatusAndConfig();
  for (let i = 0; i < 10; i += 1) {
    await new Promise((r) => setImmediate(r));
    for (const req of ui2.requests) {
      if (req._settled) continue;
      req._settled = true;
      if (req.url === "/api/status") {
        req.resolve({
          sqlite: { journal_mode: "wal" },
          index: { total_files: 0, total_bytes: 0 },
          watcher: { running: false },
          scanner: {
            is_scanning: true,
            progress: { scan_id: 9, is_scanning: true, phase: "indexing", total_files: 8, processed_files: 3, percent: 37.5 },
          },
          ai: {},
        });
      } else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"] });
      else if (req.url === "/api/system/common-dirs") req.resolve({ items: [] });
      else if (req.url === "/api/scan/progress") {
        req.resolve({ scan_id: 9, is_scanning: true, phase: "indexing", total_files: 8, processed_files: 4, percent: 50 });
      } else req.resolve({});
    }
  }
  await refresh;
  assert.equal(ui2.state.isScanning, true);
  assert.equal(ui2.state.scanBackgrounded, true);
  assert.equal(ui2.state.scanModalOpen, false);
  assert.equal(ui2.state.scanBackgrounded, true);
  assert.equal(ui2.node("scan-top-banner").classList.contains("hidden"), false);
});

test("background dedup shows progress card, polls updates, and supports cancel", async () => {
  const ui = ruleUi();
  const dedupStart = ui.runDedup({ announce: true });
  assert.equal(ui.state.dedupRunning, true);
  assert.equal(ui.node("dedup-progress-card").classList.contains("hidden"), false);
  assert.equal(ui.requests[0].url, "/api/dedup/start");

  ui.requests[0].resolve({
    status: "started",
    job_id: 4,
    progress: { job_id: 4, is_running: true, phase: "grouping", percent: 0, elapsed_ms: 20 },
  });
  await dedupStart;

  assert.equal(ui.requests[1].url, "/api/dedup/progress");
  ui.requests[1].resolve({
    progress: {
      job_id: 4,
      is_running: true,
      phase: "full_hash",
      stage1_candidates: 6,
      quick_hash_total: 6,
      quick_hash_processed: 6,
      full_hash_total: 4,
      full_hash_processed: 2,
      bytes_hashed: 2048,
      bytes_total: 4096,
      percent: 75,
      elapsed_ms: 450,
      current_path: "D:\\Docs\\large.iso",
    },
  });
  await new Promise((r) => setImmediate(r));

  assert.equal(ui.node("dedup-progress-percent").textContent, "75%");
  assert.equal(ui.node("dedup-progress-fill").style.width, "75%");
  assert.equal(ui.node("dedup-stat-candidates").textContent, "6");
  assert.equal(ui.node("dedup-stat-fhash").textContent, "2/4");

  const cancelling = ui.cancelActiveDedup();
  assert.equal(ui.requests[2].url, "/api/dedup/cancel");
  ui.requests[2].resolve({
    job_id: 4,
    is_running: true,
    phase: "full_hash",
    percent: 75,
    cancel_requested: true,
  });
  await cancelling;
  assert.equal(ui.node("dedup-cancel-btn").disabled, true);

  const finalPoll = ui.pollDedupProgressOnce(1, 4, { announce: true });
  ui.requests[3].resolve({
    progress: {
      job_id: 4,
      is_running: false,
      phase: "completed",
      stage1_candidates: 6,
      quick_hash_total: 6,
      quick_hash_processed: 6,
      full_hash_total: 4,
      full_hash_processed: 4,
      bytes_hashed: 4096,
      bytes_total: 4096,
      percent: 100,
      elapsed_ms: 900,
    },
    report: { total_groups: 1, total_duplicate_files: 2, wasted_bytes: 2048, groups: [] },
  });
  await finalPoll;

  assert.equal(ui.state.dedupRunning, false);
  assert.equal(ui.node("dedup-progress-card").classList.contains("hidden"), true);
  assert.match(ui.toasts[0].msg, /找到 1 组重复文件/);
});

test("renderRulePlanProgress, renderTxProgressBanner, and AI queue modal update progress views", () => {
  const ui = ruleUi();
  ui.renderRulePlanProgress({
    is_running: true,
    phase: "evaluating",
    total_files: 100,
    processed_files: 35,
    matched_files: 8,
    percent: 35,
    current_path: "D:\\Docs\\a.pdf",
    elapsed_ms: 300,
  });
  assert.equal(ui.node("rule-plan-progress-card").classList.contains("hidden"), false);
  assert.equal(ui.node("rule-plan-progress-pct").textContent, "35%");
  assert.equal(ui.node("rule-plan-progress-fill").style.width, "35%");

  const banner = ui.node("plan-progress-bar");
  ui.renderTxProgressBanner(banner, "正在安全整理文件", {
    is_running: true,
    total_items: 10,
    processed_items: 6,
    succeeded_items: 5,
    skipped_items: 1,
    failed_items: 0,
    percent: 60,
    current_path: "D:\\Docs\\b.pdf",
  });
  assert.equal(banner.classList.contains("hidden"), false);
  assert.match(banner.innerHTML, /6 \/ 10/);
  assert.match(banner.innerHTML, /60%/);

  ui.state.status = {
    ai: {
      scheduler: {
        state: "processing",
        cpu_percent: 24.5,
        cpu_threshold_percent: 60,
        do_not_disturb: false,
        processed_since_start: 12,
        current_task: { task_type: "ocr", filename: "scan.png", path: "D:\\scan.png" },
        queue: { pending: 5, running: 1, completed: 10, skipped: 2, failed: 0, total: 18, finished: 12, percent: 66.7 },
      },
    },
  };
  ui.openAiProgressModal();
  assert.equal(ui.state.aiModalOpen, true);
  assert.equal(ui.node("ai-progress-modal").classList.contains("hidden"), false);
  assert.equal(ui.node("ai-progress-percent").textContent, "67%");
  assert.equal(ui.node("ai-progress-fill").style.width, "66.7%");
  assert.equal(ui.node("ai-current-task-name").textContent, "scan.png");
  assert.equal(ui.node("ai-stat-pending").textContent, "6");
  assert.equal(ui.node("ai-stat-completed").textContent, "10");

  ui.closeAiProgressModal();
  assert.equal(ui.state.aiModalOpen, false);
  assert.equal(ui.node("ai-progress-modal").classList.contains("hidden"), true);
});

test("rename rules clear target_dir, translations cover backend enums, and markdown escapes HTML", () => {
  const ui = ruleUi();
  ui.state.rules = [{
    name: "Rename Only",
    enabled: true,
    condition: {},
    action: { type: "rename", target_dir: "D:\\OldTarget", filename_template: "{stem}_v2{ext_dot}" },
  }];
  ui.renderRules();
  const prevQuery = ui.node("rules-visual-panel").querySelector;
  ui.node("rules-visual-panel").querySelector = (sel) => {
    if (sel === '[data-rule-action="0"]') return { value: "rename", checked: true };
    if (sel === '[data-rule-target="0"]') return { value: "D:\\OldTarget", checked: true };
    if (sel === '[data-rule-tpl="0"]') return { value: "{stem}_v2{ext_dot}", checked: true };
    return prevQuery.call(ui.node("rules-visual-panel"), sel);
  };
  ui.syncRulesFromVisual();
  assert.equal(ui.state.rules[0].action.target_dir, null);

  assert.equal(ui.translateLogStatus("applied"), "已执行");
  assert.equal(ui.translateLogStatus("backup_pending"), "原目标已隔离待恢复");
  assert.equal(ui.translateLogStatus("needs_attention"), "中断待核查");
  assert.equal(ui.translateIndexState("unsupported"), "仅索引路径");
  assert.equal(ui.translateIndexState("skipped_too_large"), "超大小跳过");
  assert.equal(ui.translateIndexState("locked"), "文件被占用");
  assert.equal(ui.translateBatchStatus("rolling_back"), "撤销中");

  const md = ui.renderMarkdownSafe("# <script>alert(1)</script>\n- **bold**");
  assert.doesNotMatch(md, /<script>/);
  assert.match(md, /&lt;script&gt;/);
  assert.match(md, /<strong>bold<\/strong>/);
});

test("settingsDirty protects unsaved setting inputs from background refresh", async () => {
  const ui = ruleUi();
  ui.state.settingsDirty = true;
  ui.node("setting-hotkey").value = "Ctrl+Alt+K";
  const refreshing = ui.refreshStatusAndConfig();
  for (let i = 0; i < 10; i += 1) {
    await new Promise((r) => setImmediate(r));
    for (const req of ui.requests) {
      if (req._settled) continue;
      req._settled = true;
      if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 0, total_bytes: 0 }, watcher: { running: false }, ai: {} });
      else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"], hotkey: "Alt+Space", theme: "light" });
      else req.resolve({ items: [] });
    }
  }
  await refreshing;
  assert.equal(ui.node("setting-hotkey").value, "Ctrl+Alt+K");
});

test("plan preview category pills filter rows, map single conflict subtype, and toggle back to all", () => {
  const ui = ruleUi();
  const samplePlan = {
    plan_id: "p-filter-1",
    total_matched: 4,
    executable_count: 3,
    skipped_count: 1,
    conflict_count: 2,
    warnings: [],
    items: [
      { seq: 1, op_type: "move", src_path: "D:\\a.jpg", resolved_dst_path: "D:\\arch\\a.jpg", conflict: "none", will_execute: true },
      { seq: 2, op_type: "move", src_path: "D:\\b.jpg", resolved_dst_path: "D:\\arch\\b_1.jpg", conflict: "batch_collision", will_execute: true, note: "Auto-renamed" },
      { seq: 3, op_type: "move", src_path: "D:\\c.jpg", resolved_dst_path: null, conflict: "disk_exists", will_execute: false, note: "Skipped" },
      { seq: 4, op_type: "quarantine", src_path: "D:\\old.zip", resolved_dst_path: "D:\\q\\old.zip", conflict: "none", will_execute: true },
    ],
  };
  ui.state.currentPlan = samplePlan;
  ui.renderPlanPreview(samplePlan);

  const badgesHtml = ui.node("plan-summary-badges").innerHTML;
  assert.match(badgesHtml, /data-plan-filter="all"/);
  assert.match(badgesHtml, /data-plan-filter="executable"/);
  assert.match(badgesHtml, /data-plan-filter="conflict:none"/);
  assert.match(badgesHtml, /data-plan-filter="skipped"/);
  assert.match(badgesHtml, /data-plan-filter="conflict"/);
  assert.match(badgesHtml, /data-plan-filter="conflict:batch_collision"/);
  assert.match(badgesHtml, /data-plan-filter="conflict:disk_exists"/);
  assert.match(badgesHtml, /data-plan-filter="op:move"/);
  assert.match(badgesHtml, /data-plan-filter="op:quarantine"/);
  assert.equal(ui.node("plan-diff-tbody").children.length, 4);
  assert.equal(ui.node("plan-select-all-btn").textContent, "全选");

  ui.setPlanFilter("conflict");
  assert.equal(ui.state.planFilter, "conflict");
  assert.equal(ui.node("plan-diff-tbody").children.length, 2);
  assert.match(ui.node("plan-diff-tbody").children[0].innerHTML, /b\.jpg/);
  assert.match(ui.node("plan-diff-tbody").children[1].innerHTML, /c\.jpg/);
  assert.equal(ui.node("plan-select-all-btn").textContent, "全选当前");
  assert.equal(ui.node("plan-unselect-all-btn").textContent, "取消当前");
  assert.match(ui.node("plan-summary-badges").innerHTML, /当前显示 <strong>2<\/strong> \/ 4 项（已选 1 项）/);

  ui.setPlanFilter("conflict:batch_collision");
  assert.equal(ui.state.planFilter, "conflict:batch_collision");
  assert.equal(ui.node("plan-diff-tbody").children.length, 1);
  assert.match(ui.node("plan-diff-tbody").children[0].innerHTML, /b\.jpg/);

  // Clicking the active filter toggles back to all
  ui.setPlanFilter("conflict:batch_collision");
  assert.equal(ui.state.planFilter, "all");
  assert.equal(ui.node("plan-diff-tbody").children.length, 4);
  assert.equal(ui.node("plan-select-all-btn").textContent, "全选");

  // Single conflict subtype collapses conflict:<subtype> onto "conflict" with descriptive label
  const singleConflictPlan = {
    plan_id: "p-filter-2",
    total_matched: 2,
    executable_count: 2,
    skipped_count: 0,
    conflict_count: 1,
    warnings: [],
    items: [
      { seq: 1, op_type: "move", src_path: "D:\\ok.webp", resolved_dst_path: "D:\\arch\\ok.webp", conflict: "none", will_execute: true },
      { seq: 2, op_type: "move", src_path: "D:\\dup.webp", resolved_dst_path: "D:\\arch\\dup_1.webp", conflict: "batch_collision", will_execute: true },
    ],
  };
  ui.state.currentPlan = singleConflictPlan;
  ui.renderPlanPreview(singleConflictPlan);
  assert.match(ui.node("plan-summary-badges").innerHTML, /需留意冲突（本次整理重名）：1 项/);
  ui.setPlanFilter("conflict:batch_collision");
  assert.equal(ui.state.planFilter, "conflict");
  assert.equal(ui.node("plan-diff-tbody").children.length, 1);
  assert.match(ui.node("plan-diff-tbody").children[0].innerHTML, /dup\.webp/);
});

test("scoped selection and checkbox edits persist across preview filters and drive execution payload", async () => {
  const ui = ruleUi();
  const samplePlan = {
    plan_id: "p-sel-1",
    total_matched: 3,
    executable_count: 3,
    skipped_count: 0,
    conflict_count: 1,
    warnings: [],
    items: [
      { seq: 10, op_type: "move", src_path: "D:\\one.jpg", resolved_dst_path: "D:\\arch\\one.jpg", conflict: "none", will_execute: true },
      { seq: 20, op_type: "move", src_path: "D:\\two.jpg", resolved_dst_path: "D:\\arch\\two.jpg", conflict: "none", will_execute: true },
      { seq: 30, op_type: "move", src_path: "D:\\dup.jpg", resolved_dst_path: "D:\\arch\\dup_1.jpg", conflict: "batch_collision", will_execute: true },
    ],
  };
  ui.state.currentPlan = samplePlan;
  ui.renderPlanPreview(samplePlan);
  assert.equal(ui.node("execute-plan-btn").textContent, "确认整理选中项 (3)");

  // Filter to conflict and unselect only the conflict item
  ui.setPlanFilter("conflict");
  ui.setFilteredPlanSelection(false);
  assert.equal(ui.state.planSelectedIndices.size, 2);
  assert.equal(ui.state.planSelectedIndices.has(2), false);
  assert.equal(ui.node("execute-plan-btn").textContent, "确认整理选中项 (2)");

  // Switch to normal and verify both normal items remain checked, then uncheck index 0
  ui.setPlanFilter("conflict:none");
  assert.equal(ui.node("plan-diff-tbody").children.length, 2);
  assert.match(ui.node("plan-diff-tbody").children[0].innerHTML, /checked/);
  ui.setPlanCheckboxState(0, false);
  assert.equal(ui.state.planSelectedIndices.size, 1);
  assert.equal(ui.node("execute-plan-btn").textContent, "确认整理选中项 (1)");

  // Execute while still filtered on conflict:none -> should submit only seq 20
  const running = ui.executeSelectedPlan();
  assert.match(ui.confirmations[0].options.message, /选中的 1 个文件/);
  ui.confirmations[0].resolve(true);
  let done = false;
  running.finally(() => { done = true; });
  for (let i = 0; i < 15 && !done; i += 1) {
    await new Promise((r) => setImmediate(r));
    for (const req of ui.requests) {
      if (req._settled) continue;
      req._settled = true;
      if (req.url === "/api/rules/execute") req.resolve({ succeeded_items: 1, skipped_items: 0, failed_items: 0 });
      else if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 3, total_bytes: 10 }, watcher: { running: false }, ai: {} });
      else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"] });
      else req.resolve({ items: [] });
    }
  }
  await running;
  const execReq = ui.requests.find((r) => r.url === "/api/rules/execute");
  assert.ok(execReq);
  assert.deepEqual(JSON.parse(execReq.options.body), { plan_id: "p-sel-1", selected_seqs: [20] });
  assert.equal(ui.node("plan-select-all-btn").textContent, "全选");
});

test("performSearch keepSelection keeps existing id, drops missing selection, and defaults to first otherwise", async () => {
  const ui = ruleUi();
  ui.node("search-input").value = "q";
  ui.state.searchItems = [{ id: 1, path: "a.txt", filename: "a" }, { id: 2, path: "b.txt", filename: "b" }];
  ui.state.selectedIndex = 1;

  const keep = ui.performSearch({ keepSelection: true });
  ui.requests[0].resolve({ total: 2, items: [{ id: 3, path: "c.txt" }, { id: 2, path: "b2.txt" }] });
  await keep;
  assert.equal(ui.state.selectedIndex, 1);
  assert.equal(ui.state.searchItems[1].path, "b2.txt");

  const missing = ui.performSearch({ keepSelection: true });
  ui.requests[1].resolve({ total: 1, items: [{ id: 9, path: "x.txt" }] });
  await missing;
  assert.equal(ui.state.selectedIndex, -1);

  const fresh = ui.performSearch();
  ui.requests[2].resolve({ total: 1, items: [{ id: 9, path: "x.txt" }] });
  await fresh;
  assert.equal(ui.state.selectedIndex, 0);
});

test("a kept selection whose path changed reloads the preview instead of keeping a stale path", async () => {
  const ui = ruleUi();
  ui.node("search-input").value = "q";
  ui.state.searchItems = [{ id: 5, path: "keep.txt", filename: "a" }];
  ui.state.selectedIndex = 0;
  ui.state.previewOpen = true;
  ui.state.previewData = { id: 5, path: "keep.txt" };

  ui.state.displayedQuery = "q=q&mode=fast&limit=80";
  const p = ui.performSearch({ keepSelection: true, append: true });
  ui.requests[0].resolve({ total: 3, items: [{ id: 2, path: "b.txt" }, { id: 5, path: "moved.txt" }] });
  await p;
  assert.equal(ui.state.searchItems[ui.state.selectedIndex].path, "moved.txt");
  assert.equal(ui.requests.length, 2);
  assert.equal(ui.requests[1].url, "/api/files/5/preview");
});

test("background search refreshes can preserve the tag editor and current preview", async () => {
  const ui = ruleUi();
  ui.state.searchItems = [{ id: 5, path: "keep.txt", filename: "a" }];
  ui.state.selectedIndex = 0;
  ui.state.previewOpen = true;
  ui.state.previewData = { id: 5, path: "keep.txt", tags: ["existing"] };
  const previewVersion = ui.state.previewVersion;

  const pending = ui.performSearch({ keepSelection: true, refreshPreview: false });
  ui.requests[0].resolve({ total: 1, items: [{ id: 5, path: "keep.txt", filename: "a", tags: ["existing", "new"] }] });
  await pending;
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.state.previewVersion, previewVersion);
  assert.equal(ui.state.previewData.tags.length, 1);
  assert.deepEqual(ui.state.searchItems[0].tags, ["existing", "new"]);
});

test("executing a plan clears the stale diff table, and failure cannot leave operable leftovers", async () => {
  const ui = ruleUi();
  ui.state.currentPlan = { plan_id: "p-ok", executable_count: 1, total_matched: 1, items: [{ seq: 1, will_execute: true, op_type: "move", src_path: "a.txt", conflict: "none" }] };
  ui.renderPlanPreview(ui.state.currentPlan);
  assert.equal(ui.node("execute-plan-btn").disabled, false);

  const executing = ui.executeSelectedPlan();
  ui.confirmations[0].resolve(true);
  const settleLoop = async (respond) => {
    let done = false;
    executing.finally(() => { done = true; });
    for (let i = 0; i < 20 && !done; i += 1) {
      await new Promise((r) => setImmediate(r));
      for (const req of ui.requests) {
        if (req._settled) continue;
        req._settled = true;
        respond(req);
      }
    }
    await executing;
  };
  await settleLoop((req) => {
    if (req.url === "/api/rules/execute") req.resolve({ succeeded_items: 1, skipped_items: 0, failed_items: 0 });
    else if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 1, total_bytes: 10 }, watcher: { running: false }, ai: {} });
    else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"] });
    else req.resolve({ items: [] });
  });
  assert.match(ui.node("plan-diff-tbody").innerHTML, /已执行完毕/);
  assert.equal(ui.node("execute-plan-btn").disabled, true);
  assert.equal(ui.node("dry-run-btn").disabled, false);

  // The next preview restores the action buttons.
  ui.state.currentPlan = { plan_id: "p-next", executable_count: 1, total_matched: 1, items: [{ seq: 1, will_execute: true, op_type: "move", src_path: "b.txt", conflict: "none" }] };
  ui.renderPlanPreview(ui.state.currentPlan);
  assert.equal(ui.node("execute-plan-btn").disabled, false);
  assert.equal(ui.node("dry-run-btn").disabled, false);

  // Failure path: stale table is also cleared and marked as failed.
  ui.state.currentPlan = { plan_id: "p-bad", executable_count: 1, total_matched: 1, items: [{ seq: 1, will_execute: true, op_type: "move", src_path: "c.txt", conflict: "none" }] };
  ui.renderPlanPreview(ui.state.currentPlan);
  const failing = ui.executeSelectedPlan();
  ui.confirmations[1].resolve(true);
  ui.requests.length = 0;
  const settleBad = async () => {
    let done = false;
    failing.finally(() => { done = true; });
    for (let i = 0; i < 20 && !done; i += 1) {
      await new Promise((r) => setImmediate(r));
      for (const req of ui.requests) {
        if (req._settled) continue;
        req._settled = true;
        if (req.url === "/api/rules/execute") req.reject(new Error("disk full"));
        else if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 1, total_bytes: 10 }, watcher: { running: false }, ai: {} });
        else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"] });
        else req.resolve({ items: [] });
      }
    }
    await failing;
  };
  await settleBad();
  assert.match(ui.node("plan-diff-tbody").innerHTML, /执行失败/);
  assert.equal(ui.node("execute-plan-btn").disabled, true);
});

test("scan and dedup already_running responses attach to the existing job instead of completing", async () => {
  const ui = ruleUi();
  const scanPromise = ui.runScanAndRefresh(true);
  ui.requests[0].resolve({ status: "already_running", scan_id: 9, progress: { scan_id: 9, is_scanning: true, phase: "indexing" } });
  await scanPromise;
  assert.equal(ui.state.isScanning, true);
  assert.equal(ui.requests[1].url, "/api/scan/progress");
  assert.ok(ui.toasts.some((t) => /已有扫描正在进行/.test(t.msg)));

  const dedupPromise = ui.runDedup({ announce: true });
  ui.requests[2].resolve({ status: "already_running", job_id: 5, progress: { job_id: 5, is_running: true, phase: "grouping" } });
  await dedupPromise;
  assert.equal(ui.state.dedupRunning, true);
  assert.equal(ui.requests[3].url, "/api/dedup/progress");
});

test("history load-more ignores duplicate triggers while a page is still loading", async () => {
  const ui = ruleUi();
  const batch = (id) => ({ batch_id: id, summary: `summary ${id}`, status: "completed", succeeded_items: 1, skipped_items: 0, failed_items: 0, created_at: "2026-01-01T00:00:00" });
  const first = ui.loadHistory();
  ui.requests[0].resolve({ items: [batch("b1")], total: 3 });
  await first;
  assert.equal(ui.state.historyItems.length, 1);

  const more1 = ui.loadHistory({ append: true });
  const dup = ui.loadHistory({ append: true });
  await dup;
  assert.equal(ui.requests.length, 2);
  ui.requests[1].resolve({ items: [batch("b2")], total: 3 });
  await more1;
  assert.equal(ui.state.historyItems.length, 2);
  assert.equal(ui.state.historyItems.filter((i) => i.batch_id === "b2").length, 1);

  // A fresh reload wins over a late append response.
  const staleAppend = ui.loadHistory({ append: true });
  const fresh = ui.loadHistory();
  ui.requests[3].resolve({ items: [batch("b1")], total: 3 });
  await fresh;
  ui.requests[2].resolve({ items: [batch("bX")], total: 3 });
  await staleAppend;
  assert.equal(ui.state.historyItems.length, 1);
  assert.equal(ui.state.historyItems[0].batch_id, "b1");
});

test("preview binds existing tag remove buttons immediately on initial load", async () => {
  const ui = ruleUi();
  const removeListeners = [];
  const tagsBox = ui.node("preview-tags-list");
  tagsBox.querySelectorAll = (sel) => {
    if (sel !== "[data-remove-tag]") return [];
    const matches = [...tagsBox.innerHTML.matchAll(/data-remove-tag="([^"]+)"/g)];
    return matches.map((m) => ({
      dataset: { removeTag: m[1] },
      addEventListener(evt, fn) {
        if (evt === "click") removeListeners.push({ tag: m[1], fn });
      },
    }));
  };

  ui.state.searchItems = [{ id: 42, filename: "contract.pdf", path: "D:\\contract.pdf" }];
  ui.state.selectedIndex = 0;
  const loading = ui.loadPreviewForSelected();
  ui.requests[0].resolve({
    id: 42,
    filename: "contract.pdf",
    relative_path: "contract.pdf",
    size: 120,
    mtime_ns: 1,
    index_state: "indexed",
    tags: ["合同", "重要"],
  });
  await loading;

  assert.equal(removeListeners.length, 2);
  assert.deepEqual(removeListeners.map((x) => x.tag), ["合同", "重要"]);

  removeListeners[0].fn();
  assert.equal(ui.requests[1].url, "/api/files/42/tags");
  assert.equal(ui.requests[1].options.method, "PUT");
  assert.deepEqual(JSON.parse(ui.requests[1].options.body), { tags: ["重要"] });
});

test("old-logs preset excludes .tmp and summarizeSelectedFile guards selection changes", async () => {
  const ui = ruleUi();
  const preset = ui.createPresetRule("old-logs");
  assert.deepEqual([...preset.condition.extensions], [".log", ".bak", ".old"]);
  assert.ok(!preset.condition.extensions.includes(".tmp"));

  ui.state.status = { ai: { llm: { state: "standby" } } };
  ui.state.searchItems = [
    { id: 1, filename: "a.txt", path: "D:\\a.txt" },
    { id: 2, filename: "b.txt", path: "D:\\b.txt" },
  ];
  ui.state.selectedIndex = 0;
  ui.state.previewOpen = true;

  const summarizing = ui.summarizeSelectedFile();
  assert.equal(ui.requests[0].url, "/api/ai/summarize/1");
  // User switches selection while LLM is running
  ui.state.selectedIndex = 1;

  ui.requests[0].resolve({ file_id: 1, summary: "摘要", tags: ["t1"] });
  await new Promise((r) => setImmediate(r));
  for (const req of ui.requests.slice(1)) {
    if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 2, total_bytes: 20 }, watcher: { running: false }, ai: { llm: { state: "standby" } } });
    else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"] });
    else if (req.url === "/api/system/common-dirs") req.resolve({ items: [] });
  }
  await summarizing;

  const searchReq = ui.requests.find((r) => r.url.startsWith("/api/search"));
  assert.ok(searchReq);
  searchReq.resolve({ total: 2, items: ui.state.searchItems });
  await new Promise((r) => setImmediate(r));
  // Because selection changed to id 2, summarize completion should NOT trigger an extra preview reload for id 2
  assert.ok(!ui.requests.some((r) => r.url.includes("/preview")));
  assert.ok(ui.toasts.some((t) => /a\.txt/.test(t.msg)));
});

test("toggleBatchDetail preserves loaded history pagination without re-fetching page 1", async () => {
  const ui = ruleUi();
  const batch = (id) => ({
    batch_id: id,
    summary: `summary ${id}`,
    status: "completed",
    succeeded_items: 1,
    skipped_items: 0,
    failed_items: 0,
    created_at: "2026-01-01T00:00:00",
  });
  const first = ui.loadHistory();
  ui.requests[0].resolve({ items: [batch("b1")], total: 2 });
  await first;

  const more = ui.loadHistory({ append: true });
  ui.requests[1].resolve({ items: [batch("b2")], total: 2 });
  await more;
  assert.equal(ui.state.historyItems.length, 2);

  // Expanding b2 fetches only its detail and keeps both pages intact
  const expanding = ui.toggleBatchDetail("b2");
  assert.equal(ui.requests.length, 3);
  assert.equal(ui.requests[2].url, "/api/tx/history/b2");
  ui.requests[2].resolve({ batch_id: "b2", logs: [{ seq: 1, op_type: "move", src_path: "a", dst_path: "b", status: "applied" }] });
  await expanding;
  assert.equal(ui.requests.length, 3);
  assert.equal(ui.state.historyItems.length, 2);
  assert.equal(ui.state.expandedBatches.has("b2"), true);

  // Collapsing b2 makes no network request and preserves both pages
  await ui.toggleBatchDetail("b2");
  assert.equal(ui.requests.length, 3);
  assert.equal(ui.state.historyItems.length, 2);
  assert.equal(ui.state.expandedBatches.has("b2"), false);
});

test("hotkeyDirty isolates hotkey field from advanced settings, isImeEvent detects IME, and dry-run disables button", async () => {
  const ui = ruleUi();
  assert.equal(ui.isImeEvent({ isComposing: true, keyCode: 13 }), true);
  assert.equal(ui.isImeEvent({ isComposing: false, keyCode: 229 }), true);
  assert.equal(ui.isImeEvent({ isComposing: false, keyCode: 13 }), false);

  // hotkeyDirty protects hotkey while still allowing non-dirty advanced settings to refresh
  ui.state.hotkeyDirty = true;
  ui.state.settingsDirty = false;
  ui.node("setting-hotkey").value = "Alt+F";
  ui.node("setting-ignore-dirs").value = "stale";
  const refreshing = ui.refreshStatusAndConfig();
  for (let i = 0; i < 10; i += 1) {
    await new Promise((r) => setImmediate(r));
    for (const req of ui.requests) {
      if (req._settled) continue;
      req._settled = true;
      if (req.url === "/api/status") req.resolve({ sqlite: { journal_mode: "wal" }, index: { total_files: 0, total_bytes: 0 }, watcher: { running: false }, ai: {} });
      else if (req.url === "/api/config") req.resolve({ watch_dirs: ["fixture"], hotkey: "Alt+Space", ignore_dirs: [".git"], theme: "light" });
      else req.resolve({ items: [] });
    }
  }
  await refreshing;
  assert.equal(ui.node("setting-hotkey").value, "Alt+F");
  assert.equal(ui.node("setting-ignore-dirs").value, ".git");

  // dry-run button is disabled while previewing and re-enabled on completion
  ui.requests.length = 0;
  const preview = ui.runDryPlan();
  assert.equal(ui.node("dry-run-btn").disabled, true);
  ui.requests[0].resolve({ plan_id: "p-ok", total_matched: 0, executable_count: 0, items: [] });
  await preview;
  assert.equal(ui.node("dry-run-btn").disabled, false);
});

test("empty search explains active filters, missing preview disables actions, and status/dirty visuals sync", async () => {
  const ui = ruleUi();
  ui.state.config = { watch_dirs: ["D:\\Docs"] };
  ui.state.status = { watcher: { running: true }, index: { total_files: 10, total_bytes: 100 } };

  // 1) Status badge reflects scanning vs watcher running
  ui.state.isScanning = true;
  ui.syncStatusBadge();
  assert.equal(ui.node("status-badge-text").textContent, "扫描中…");
  assert.equal(ui.node("status-badge").classList.contains("scanning"), true);
  ui.state.isScanning = false;
  ui.syncStatusBadge();
  assert.equal(ui.node("status-badge-text").textContent, "监听中");
  assert.equal(ui.node("status-badge").classList.contains("active"), true);

  // 2) Settings dirty indicators toggle independently
  ui.state.hotkeyDirty = true;
  ui.state.settingsDirty = false;
  ui.syncSettingsDirtyVisuals();
  assert.equal(ui.node("save-hotkey-btn").classList.contains("btn-unsaved"), true);
  assert.equal(ui.node("save-settings-btn").classList.contains("btn-unsaved"), false);
  ui.state.hotkeyDirty = false;
  ui.state.settingsDirty = true;
  ui.syncSettingsDirtyVisuals();
  assert.equal(ui.node("save-hotkey-btn").classList.contains("btn-unsaved"), false);
  assert.equal(ui.node("save-settings-btn").classList.contains("btn-unsaved"), true);

  // 3) Empty search displays active filter hint
  ui.state.searchExt = ".jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff";
  ui.state.searchTag = "发票";
  const searching = ui.performSearch();
  ui.requests[0].resolve({ total: 0, items: [] });
  await searching;
  assert.match(ui.node("search-list").innerHTML, /类型：图片/);
  assert.match(ui.node("search-list").innerHTML, /标签：发票/);

  // 4) Preview for missing disk file shows warning and disables open/reveal buttons until closed
  ui.state.searchItems = [{ id: 9, filename: "gone.txt", path: "D:\\Docs\\gone.txt" }];
  ui.state.selectedIndex = 0;
  const previewing = ui.loadPreviewForSelected();
  ui.requests[1].resolve({
    id: 9,
    filename: "gone.txt",
    relative_path: "gone.txt",
    size: 12,
    mtime_ns: 1,
    index_state: "indexed",
    exists: false,
    tags: [],
  });
  await previewing;
  assert.match(ui.node("preview-content").innerHTML, /已不存在或被移动/);
  assert.equal(ui.node("preview-open-btn").disabled, true);
  assert.equal(ui.node("preview-reveal-btn").disabled, true);

  ui.closePreview();
  assert.equal(ui.node("preview-open-btn").disabled, false);
  assert.equal(ui.node("preview-reveal-btn").disabled, false);
});

test("replacement searches abort the previous fetch", async () => {
  const ui = ruleUi();
  const old = ui.performSearch();
  const fresh = ui.performSearch();
  assert.equal(ui.requests[0].options.signal.aborted, true);
  assert.equal(ui.requests[1].options.signal.aborted, false);
  ui.requests[0].reject(new Error("aborted"));
  ui.requests[1].resolve({total: 0, items: []});
  await Promise.all([old, fresh]);
  assert.equal(ui.state.searchPending, false);
});

test("pagination cannot replace a pending first page", async () => {
  const ui = ruleUi();
  const first = ui.performSearch();
  ui.requests[0].resolve({ total: 81, items: [{id: 1, filename: "old"}] });
  await first;
  ui.node("search-input").value = "new";
  await ui.performSearch({append: true});
  assert.equal(ui.requests.length, 1);
  const fresh = ui.performSearch();
  await ui.performSearch({append: true});
  assert.equal(ui.requests.length, 2);
  ui.requests[1].resolve({ total: 1, items: [{id: 2, filename: "new"}] });
  await fresh;
  assert.equal(ui.state.searchItems.length, 1);
  assert.equal(ui.state.searchItems[0].id, 2);
});

test("tag additions and removals serialize per file", async () => {
  const ui = ruleUi();
  ui.state.searchItems = [{ id: 1, filename: "sample" }];
  ui.state.selectedIndex = 0;
  let add, remove;
  ui.node("preview-tag-add-btn").addEventListener = (_, fn) => { add = fn; };
  ui.node("preview-tags-list").querySelectorAll = () => [
    {dataset: {removeTag: "X"}, addEventListener: (_, fn) => { remove = fn; }}
  ];
  const preview = ui.loadPreviewForSelected();
  ui.requests[0].resolve({id: 1, filename: "sample", tags: ["X"]});
  await preview;
  for (const val of ["Y", "Z"]) {
    ui.node("preview-tag-input").value = val;
    add();
  }
  remove();
  assert.equal(ui.requests.length, 2);
  for (const [i, tags] of [[1, ["X", "Y"]], [2, ["X", "Y", "Z"]], [3, ["Y", "Z"]]]) {
    assert.deepEqual(JSON.parse(ui.requests[i].options.body).tags, tags);
    ui.requests[i].resolve({tags});
    await new Promise((r) => setImmediate(r));
  }
  assert.deepEqual(ui.state.previewData.tags, ["Y", "Z"]);
});

test("KiB fields represent exact byte thresholds", () => {
  const ui = ruleUi();
  ui.state.rules[0].condition = {min_size_bytes: 1, max_size_bytes: 1600};
  ui.renderRules();
  const html = ui.elements.map(el => el.innerHTML).join("");
  for (const [field, bytes] of [["min", 1], ["max", 1600]]) {
    const match = html.match(new RegExp('data-rule-' + field + '-kb="0" value="([^"]*)"'));
    assert.equal(Number(match[1]) * 1024, bytes);
  }
});

test("semantic preview shows an escaped passage beyond the initial excerpt", async () => {
  const ui = ruleUi();
  ui.state.searchItems = [{ id: 1, filename: "a.txt", passage_number: 25, passage_text: "<img>条款" }];
  ui.state.selectedIndex = 0;
  const preview = ui.loadPreviewForSelected();
  ui.requests[0].resolve({ id: 1, filename: "a.txt", content_excerpt: "正文" });
  await preview;
  const html = ui.node("preview-content").innerHTML;
  assert.match(html, /第 25 段/);
  assert.match(html, /&lt;img&gt;条款/);
  assert.doesNotMatch(html, /<img>条款/);
});

test("storage shows details, rejects duplicate jobs, and waits for confirmation", async () => {
  const ui = ruleUi();
  const stats = { database_bytes: 4096, free_bytes: 1024, legacy_files: 7, compact_files: 3 };
  const job = ui.manageStorage("convert");
  await ui.manageStorage("vacuum");
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.node("storage-vacuum").disabled, true);
  ui.requests[0].resolve(stats);
  await new Promise(resolve => setImmediate(resolve));
  assert.match(ui.confirmations[0].options.message, /7 份/);
  assert.match(ui.node("storage-details").innerHTML, /紧凑全文索引块/);
  ui.confirmations[0].resolve(true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ui.requests[1].url, "/api/storage/convert");
  assert.equal(ui.requests[1].options.method, "POST");
  ui.requests[1].resolve({ before: stats, after: { ...stats, legacy_files: 0 }, converted: 7 });
  await job;
  assert.match(ui.node("storage-message").textContent, /已转换 7/);
  assert.equal(ui.node("storage-vacuum").disabled, false);
  const cancelled = ui.manageStorage("vacuum");
  ui.requests[2].resolve(stats);
  await new Promise(resolve => setImmediate(resolve));
  ui.confirmations[1].resolve(false);
  await cancelled;
  assert.equal(ui.requests.length, 3);
});

test("diagnostics separates performance from checks and confirms repair", async () => {
  const ui = ruleUi();
  const refresh = ui.refreshPerformance();
  ui.requests[0].resolve({ search: { fast: { count: 1, mean_ms: 8, p95_ms: 8 }, semantic: { count: 0 } }, processed: 3 });
  await refresh;
  assert.match(ui.node("performance-details").innerHTML, /P95 8 ms/);
  const check = ui.checkHealth(false);
  const issues = { missing: 1, passages: 0 };
  ui.requests[1].resolve({ healthy: false, issues, duration_ms: 7 });
  await check;
  assert.match(ui.node("health-message").textContent, /缺少全文记录 1/);
  const repair = ui.checkHealth(true);
  assert.equal(ui.requests.length, 2);
  ui.confirmations[0].resolve(true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ui.requests[2].url, "/api/diagnostics/repair");
  ui.requests[2].resolve({ healthy: true, repaired: issues, issues: { passages: 0 }, rescan: 1 });
  await repair;
  assert.match(ui.node("health-message").textContent, /复检.*重新扫描/);
});

test("startup scan identifies journal synchronization", () => {
  const ui = ruleUi();
  ui.renderScanProgress({ source: "startup", journal_roots: 1, full_roots: 0,
    phase: "completed", processed_files: 2, total_files: 2 });
  assert.match(ui.node("scan-progress-label").textContent, /USN 增量同步.*2/);
});
