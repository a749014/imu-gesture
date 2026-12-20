const $ = (id) => document.getElementById(id);

const state = {
  file: null,
  payload: null,
  results: [],
  page: 1,
  pageSize: 30,
  selectedRow: null,
  filterClass: "all",
  search: "",
  loadingSample: false,
};

async function init() {
  bindControls();
  await Promise.all([loadHealth(), loadModelInfo()]);
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    $("serverDot").className = data.ok ? "dot on" : "dot off";
    $("serverText").textContent = I18N.t(data.ok ? "模型服务已连接" : "模型服务异常");
    $("deviceText").textContent = I18N.t("设备 {dev}", { dev: String(data.device || "—").toUpperCase() });
    $("modelDevice").textContent = String(data.device || "—").toUpperCase();
  } catch {
    $("serverDot").className = "dot off";
    $("serverText").textContent = I18N.t("服务连接失败");
  }
}

async function loadModelInfo() {
  try {
    const res = await fetch("/api/model_info");
    const info = await res.json();
    if (!info.ok) throw new Error(I18N.t("模型信息读取失败"));
    const m = info.metrics || {};
    $("testAcc").textContent = m.test_accuracy == null ? "—" : `${(m.test_accuracy * 100).toFixed(2)}%`;
    $("testF1").textContent = m.test_macro_f1 == null ? "—" : m.test_macro_f1.toFixed(4);
    $("classTotal").textContent = String((info.classes || []).length);
    $("bestEpoch").textContent = info.best_epoch ?? "—";
    $("modelDevice").textContent = String(info.device || "—").toUpperCase();
  } catch (err) {
    toast(err.message || I18N.t("模型信息不可用"));
  }
}

function bindControls() {
  $("chooseBtn").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) setFile(e.target.files[0]);
  });
  $("dropzone").addEventListener("dragover", (e) => {
    e.preventDefault();
    $("dropzone").classList.add("drag");
  });
  $("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("drag"));
  $("dropzone").addEventListener("drop", (e) => {
    e.preventDefault();
    $("dropzone").classList.remove("drag");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) setFile(file);
  });
  $("runBtn").addEventListener("click", () => {
    if (state.file) predictFile(state.file);
  });
  $("sampleBtn").addEventListener("click", loadSample);
  $("exportBtn").addEventListener("click", exportResults);
  $("classFilter").addEventListener("change", (e) => {
    state.filterClass = e.target.value;
    state.page = 1;
    renderTable();
  });
  $("rowSearch").addEventListener("input", (e) => {
    state.search = e.target.value.trim();
    state.page = 1;
    renderTable();
  });
  $("prevPage").addEventListener("click", () => {
    state.page = Math.max(1, state.page - 1);
    renderTable();
  });
  $("nextPage").addEventListener("click", () => {
    state.page += 1;
    renderTable();
  });
}

function setFile(file) {
  if (!file.name.toLowerCase().endsWith(".zip")) {
    showError(I18N.t("请上传 ZIP 格式的特征包。原始六轴 CSV 不能直接用于当前 ResNet-1D。"));
    return;
  }
  state.file = file;
  $("fileName").textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
  $("runBtn").disabled = false;
  hideError();
  toast(I18N.t("特征包已就绪"));
}

async function loadSample() {
  state.loadingSample = true;
  try {
    $("sampleBtn").disabled = true;
    $("sampleBtn").textContent = I18N.t("正在加载样例…");
    const res = await fetch("/sample_features.zip");
    if (!res.ok) throw new Error(I18N.t("内置样例读取失败"));
    const blob = await res.blob();
    const file = new File([blob], "sample_features_10_rows.zip", { type: "application/zip" });
    setFile(file);
    await predictFile(file);
  } catch (err) {
    showError(err.message || I18N.t("样例加载失败"));
  } finally {
    state.loadingSample = false;
    $("sampleBtn").disabled = false;
    $("sampleBtn").textContent = I18N.t("加载内置样例（10 条）");
  }
}

async function predictFile(file) {
  hideError();
  $("runBtn").disabled = true;
  $("exportBtn").disabled = true;
  $("progressWrap").classList.remove("hidden");
  $("progressBar").style.width = "35%";
  $("progressText").textContent = I18N.t("正在读取并识别 {file}…", { file: file.name });
  try {
    const res = await fetch("/api/predict_features", {
      method: "POST",
      headers: {
        "Content-Type": "application/zip",
        "X-Filename": encodeURIComponent(file.name),
      },
      body: file,
    });
    $("progressBar").style.width = "78%";
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || I18N.t("识别失败"));
    state.payload = data;
    state.results = data.results || [];
    state.page = 1;
    state.selectedRow = state.results.length ? state.results[0].row_index : null;
    renderResults();
    $("progressBar").style.width = "100%";
    $("progressText").textContent = I18N.t("完成：{n} 条样本", { n: data.n });
    toast(I18N.t("识别完成：{n} 条样本", { n: data.n }));
  } catch (err) {
    showError(err.message || I18N.t("识别失败"));
  } finally {
    $("runBtn").disabled = !state.file;
    $("exportBtn").disabled = state.results.length === 0;
    setTimeout(() => $("progressWrap").classList.add("hidden"), 800);
  }
}

function renderResults() {
  const d = state.payload;
  $("resultsSection").classList.remove("hidden");
  $("resultFile").textContent = d.file_name || state.file?.name || I18N.t("上传文件");
  $("resultCount").textContent = I18N.t("{n} 条样本", { n: d.n });
  $("sampleCount").textContent = Number(d.n).toLocaleString("zh-CN");
  $("avgConfidence").textContent = `${(d.average_confidence * 100).toFixed(1)}%`;
  $("predClassCount").textContent = String(Object.values(d.class_counts || {}).filter(v => v > 0).length);
  if (d.has_labels && d.label_match_rate != null) {
    $("labelStat").classList.remove("hidden");
    $("labelMatch").textContent = `${(d.label_match_rate * 100).toFixed(2)}%`;
    $("labelNotice").classList.remove("hidden");
    $("trueHeader").textContent = I18N.t("文件标签");
    $("correctHeader").textContent = I18N.t("对照");
  } else {
    $("labelStat").classList.add("hidden");
    $("labelNotice").classList.add("hidden");
    $("trueHeader").textContent = I18N.t("文件标签");
    $("correctHeader").textContent = I18N.t("对照");
  }
  renderDistribution(d.class_counts || {});
  populateClassFilter(d.classes || []);
  renderSelected();
  renderTable();
}

function populateClassFilter(classes) {
  const sel = $("classFilter");
  const current = state.filterClass;
  sel.innerHTML = '<option value="all">' + I18N.t("全部类别") + '</option>' +
    classes.map(c => `<option value="${c}">MovementId ${c}</option>`).join("");
  sel.value = [...sel.options].some(o => o.value === current) ? current : "all";
  state.filterClass = sel.value;
}

function renderDistribution(counts) {
  const values = Object.entries(counts).map(([id, count]) => [Number(id), Number(count)]);
  const max = Math.max(1, ...values.map(x => x[1]));
  $("classDistribution").innerHTML = `<div class="dist-list">${
    values.map(([id, count]) => `
      <div class="dist-row">
        <span>MovementId ${id}</span>
        <div class="dist-track"><div class="dist-fill" style="width:${(count / max * 100).toFixed(1)}%"></div></div>
        <span class="dist-count">${count}</span>
      </div>`).join("")
  }</div>`;
}

function renderSelected() {
  const item = state.results.find(r => r.row_index === state.selectedRow);
  if (!item) {
    $("selectedClass").textContent = "MovementId —";
    $("selectedMeta").textContent = I18N.t("暂无选中样本");
    $("top3Bars").innerHTML = '<div class="muted small">' + I18N.t("暂无结果") + '</div>';
    return;
  }
  $("selectedClass").textContent = `MovementId ${item.predicted_MovementId}`;
  const actual = item.true_MovementId != null ? I18N.t(" · 文件标签 {id}", { id: item.true_MovementId }) : "";
  $("selectedMeta").textContent = I18N.t("样本行 {row} · 置信度 {conf}%{actual}", { row: item.row_index + 1, conf: (item.confidence * 100).toFixed(2), actual });
  $("top3Bars").innerHTML = (item.top3 || []).map((p, i) => `
    <div class="prob-row">
      <span>MovementId ${p.movement_id}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${(p.probability * 100).toFixed(1)}%"></div></div>
      <span class="prob-val">${(p.probability * 100).toFixed(1)}%</span>
    </div>`).join("");
}

function filteredResults() {
  return state.results.filter(r => {
    const classOk = state.filterClass === "all" || String(r.predicted_MovementId) === state.filterClass;
    const searchOk = !state.search || String(r.row_index + 1).includes(state.search);
    return classOk && searchOk;
  });
}

function renderTable() {
  const all = filteredResults();
  const totalPages = Math.max(1, Math.ceil(all.length / state.pageSize));
  state.page = Math.min(state.page, totalPages);
  const start = (state.page - 1) * state.pageSize;
  const rows = all.slice(start, start + state.pageSize);
  const body = $("resultRows");
  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="5" class="empty-cell">' + I18N.t("没有符合筛选条件的记录") + '</td></tr>';
  } else {
    body.innerHTML = rows.map(r => {
      const selected = r.row_index === state.selectedRow ? "selected" : "";
      const hasLabel = r.true_MovementId != null;
      const correct = hasLabel ? (r.correct ? `<span class="good">${I18N.t("一致")}</span>` : `<span class="bad">${I18N.t("不一致")}</span>`) : "—";
      return `<tr class="${selected}" data-row="${r.row_index}">
        <td class="mono-cell">${r.row_index + 1}</td>
        <td><span class="class-tag">MovementId ${r.predicted_MovementId}</span></td>
        <td class="mono-cell">${(r.confidence * 100).toFixed(2)}%</td>
        <td>${hasLabel ? `MovementId ${r.true_MovementId}` : "—"}</td>
        <td>${correct}</td>
      </tr>`;
    }).join("");
    body.querySelectorAll("tr[data-row]").forEach(tr => {
      tr.addEventListener("click", () => {
        state.selectedRow = Number(tr.dataset.row);
        renderSelected();
        renderTable();
      });
    });
  }
  $("pageInfo").textContent = I18N.t("{total} 条记录 · 第 {page} / {pages} 页", { total: all.length, page: state.page, pages: totalPages });
  $("prevPage").disabled = state.page <= 1;
  $("nextPage").disabled = state.page >= totalPages;
}

function exportResults() {
  if (!state.results.length) return;
  const header = ["row_index", "predicted_MovementId", "confidence", "true_MovementId", "correct", "top1", "top1_probability", "top2", "top2_probability", "top3", "top3_probability"];
  const lines = [header.join(",")];
  for (const r of state.results) {
    const top = r.top3 || [];
    const vals = [
      r.row_index,
      r.predicted_MovementId,
      r.confidence,
      r.true_MovementId ?? "",
      r.correct ?? "",
      top[0]?.movement_id ?? "", top[0]?.probability ?? "",
      top[1]?.movement_id ?? "", top[1]?.probability ?? "",
      top[2]?.movement_id ?? "", top[2]?.probability ?? "",
    ];
    lines.push(vals.join(","));
  }
  const blob = new Blob(["\ufeff" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "resnet1d_predictions.csv";
  a.click();
  URL.revokeObjectURL(url);
}

function showError(message) {
  $("errorBox").textContent = message;
  $("errorBox").classList.remove("hidden");
  toast(message);
}

function hideError() {
  $("errorBox").classList.add("hidden");
  $("errorBox").textContent = "";
}

let toastTimer = null;
function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2400);
}

/* Re-render server-driven and state-driven text after a language switch. */
function refreshI18n() {
  loadHealth();
  loadModelInfo();
  if (state.file) {
    $("fileName").textContent = `${state.file.name} · ${(state.file.size / 1024 / 1024).toFixed(2)} MB`;
  } else {
    $("fileName").textContent = I18N.t("尚未选择文件");
  }
  $("sampleBtn").textContent = state.loadingSample ? I18N.t("正在加载样例…") : I18N.t("加载内置样例（10 条）");
  if (state.payload) renderResults();
}
I18N.onChange(refreshI18n);

init();
