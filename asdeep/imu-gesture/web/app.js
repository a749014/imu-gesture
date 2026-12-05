const MAX_POINTS = 600;           // 3 s @ 200 Hz
const COLORS = ["#4ade80", "#60a5fa", "#f472b6"];

const state = {
  gestures: [],
  acc: [],
  gyro: [],
  lastT: 0,
  playing: false,
  tileEls: [],
  bars: [],
};

const $ = (id) => document.getElementById(id);

/* ------------------------------ 初始化 ------------------------------ */
async function init() {
  await loadGestures();
  await loadModelInfo();
  buildTiles();
  buildBars();
  buildSelect();
  connectStream();
  bindControls();
  requestAnimationFrame(loop);
}

async function loadGestures() {
  const res = await fetch("/api/gestures");
  const data = await res.json();
  state.gestures = data.gestures;
}

async function loadModelInfo() {
  try {
    const res = await fetch("/api/model_info");
    const info = await res.json();
    const m = info.metrics || {};
    const f1 = m.test_macro_f1 != null ? m.test_macro_f1.toFixed(3) : "—";
    const lat = m.latency_ms_per_window != null ? m.latency_ms_per_window.toFixed(2) : "—";
    $("modelInfo").textContent = `macro-F1 ${f1} · ${lat} ms/窗口`;
  } catch (e) {
    $("modelInfo").textContent = "模型信息不可用";
  }
}

/* ------------------------------ 手势卡片 ---------------------------- */
function actionText(action) {
  if (!action) return "";
  const map = {
    key: () => `按键 ${action.key}`,
    media: () => `媒体 ${action.key}`,
    hotkey: () => (action.keys || []).join("+"),
    url: () => `打开 ${action.target}`,
    cmd: () => `执行 ${action.target}`,
    open: () => `启动 ${action.target}`,
  };
  return (map[action.type] || (() => action.type))();
}

function buildTiles() {
  const root = $("tiles");
  root.innerHTML = "";
  state.tileEls = {};
  state.gestures.forEach((g, i) => {
    if (g.is_idle) return; // 静止是拒绝类，不作为操作卡片展示
    const el = document.createElement("div");
    el.className = "tile";
    el.innerHTML = `
      <div class="idx">${String(i + 1).padStart(2, "0")}</div>
      <div class="name">${g.label}</div>
      <div class="cmd">${actionText(g.action)}</div>`;
    el.title = g.desc || g.label;
    el.onclick = () => playDemo(g.name);
    root.appendChild(el);
    state.tileEls[i] = el;
  });
}

function buildBars() {
  const root = $("bars");
  root.innerHTML = "";
  state.bars = [];
  for (let i = 0; i < 3; i++) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="bar-label muted">—</span>
      <div class="bar-track"><div class="bar-fill"></div></div>
      <span class="bar-val">0%</span>`;
    root.appendChild(row);
    state.bars.push({
      row,
      label: row.querySelector(".bar-label"),
      fill: row.querySelector(".bar-fill"),
      val: row.querySelector(".bar-val"),
    });
  }
}

function buildSelect() {
  const sel = $("gestureSelect");
  sel.innerHTML = state.gestures
    .map((g) => `<option value="${g.name}">${g.label}</option>`)
    .join("");
}

/* ------------------------------ SSE 流 ------------------------------ */
function connectStream() {
  const es = new EventSource("/api/stream");

  es.onopen = () => {
    $("conn").className = "dot on";
    $("connText").textContent = "已连接";
  };
  es.onerror = () => {
    $("conn").className = "dot off";
    $("connText").textContent = "重连中…";
  };
  es.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    handleEvent(msg);
  };
}

function handleEvent(msg) {
  if (msg.kind === "start") {
    state.acc = [];
    state.gyro = [];
    $("timeLabel").textContent = "0.00 s";
    setPlaying(true);
  } else if (msg.kind === "samples") {
    for (let i = 0; i < msg.acc.length; i++) {
      state.acc.push(msg.acc[i]);
      state.gyro.push(msg.gyro[i]);
    }
    if (state.acc.length > MAX_POINTS) {
      state.acc.splice(0, state.acc.length - MAX_POINTS);
      state.gyro.splice(0, state.gyro.length - MAX_POINTS);
    }
    $("timeLabel").textContent = `${msg.t.toFixed(2)} s`;
    if (msg.probs) updateBars(msg.probs);
  } else if (msg.kind === "detect") {
    showDetection(msg);
  } else if (msg.kind === "end") {
    setPlaying(false);
    toast("回放结束");
  }
}

function updateBars(probs) {
  const order = probs
    .map((p, i) => ({ p, i }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 3);
  order.forEach((item, k) => {
    const bar = state.bars[k];
    const g = state.gestures[item.i];
    if (!g) return;
    bar.label.textContent = g.label;
    bar.fill.style.width = `${(item.p * 100).toFixed(1)}%`;
    bar.val.textContent = `${(item.p * 100).toFixed(0)}%`;
  });
}

let bannerTimer = null;
function showDetection(msg) {
  const banner = $("banner");
  banner.classList.remove("idle");
  banner.classList.add("hit");
  $("bannerLabel").textContent = msg.label;
  $("bannerProb").textContent = `${(msg.prob * 100).toFixed(0)}%`;
  $("bannerSub").textContent = msg.action
    ? `已执行：${msg.action}`
    : `映射指令：${actionText(state.gestures[msg.gesture_id]?.action)}`;

  Object.entries(state.tileEls).forEach(([id, el]) =>
    el.classList.toggle("active", Number(id) === msg.gesture_id)
  );
  clearTimeout(bannerTimer);
  bannerTimer = setTimeout(() => {
    banner.classList.remove("hit");
    banner.classList.add("idle");
    Object.values(state.tileEls).forEach((el) => el.classList.remove("active"));
  }, 1400);
}

/* ------------------------------ 播放控制 ---------------------------- */
function setPlaying(on) {
  state.playing = on;
  $("playBtn").disabled = on;
  $("stopBtn").disabled = !on;
}

async function playDemo(name) {
  if (state.playing) return;
  const res = await fetch("/api/demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      gesture: name || $("gestureSelect").value,
      speed: parseFloat($("speedSelect").value),
      execute: $("executeChk").checked,
    }),
  });
  const data = await res.json();
  if (!data.ok) toast(data.error || "启动失败");
  else if (data.gesture) toast(`播放示例：${data.gesture}`);
}

async function uploadCsv(file) {
  const text = await file.text();
  const url = `/api/replay_csv?execute=${$("executeChk").checked ? 1 : 0}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "text/plain; charset=utf-8" },
    body: text,
  });
  const data = await res.json();
  if (!data.ok) toast(data.error || "CSV 解析失败");
  else toast(`已载入 ${data.n} 个采样点（${data.fs.toFixed(0)} Hz）`);
}

function bindControls() {
  $("playBtn").onclick = () => playDemo();
  $("stopBtn").onclick = () => fetch("/api/stop", { method: "POST" });
  $("csvInput").onchange = (e) => {
    if (e.target.files[0]) uploadCsv(e.target.files[0]);
  };
  $("executeChk").onchange = (e) => {
    if (e.target.checked) toast("注意：将真实控制电脑（音量/翻页等）");
  };
}

/* ------------------------------ 绘制 -------------------------------- */
function loop() {
  drawPlot("accCanvas", state.acc, 2.0);
  drawPlot("gyroCanvas", state.gyro, 1.0);
  requestAnimationFrame(loop);
}

function drawPlot(id, data, minRange) {
  const canvas = $(id);
  const H = id === "accCanvas" ? 150 : 120;
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 600;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.height = H + "px";
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0a0f19";
  ctx.fillRect(0, 0, W, H);

  // 网格
  ctx.strokeStyle = "rgba(35, 48, 74, 0.8)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = (H / 4) * i;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }

  if (data.length < 2) return;

  let maxAbs = minRange;
  for (const row of data) {
    for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));
  }
  const mid = H / 2;
  const scale = (H / 2 - 8) / maxAbs;

  ctx.strokeStyle = "rgba(120, 140, 170, 0.25)";
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(W, mid);
  ctx.stroke();

  const step = W / (MAX_POINTS - 1);
  const offset = W - (data.length - 1) * step;
  for (let ch = 0; ch < 3; ch++) {
    ctx.strokeStyle = COLORS[ch];
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < data.length; i++) {
      const x = offset + i * step;
      const y = mid - data[i][ch] * scale;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

/* ------------------------------ 杂项 -------------------------------- */
let toastTimer = null;
function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
}

init();
