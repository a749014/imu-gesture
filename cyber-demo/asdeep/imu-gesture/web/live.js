/* 实时手势页面：Web Bluetooth 连 WT9011 系列 IMU，2 秒窗口滚动识别。
 *
 * 数据流：
 *   蓝牙通知 -> 0x55 帧解析 -> 原始 int16 样本（加速度 g / 角速度 °/s）
 *   -> 按量程换算成 m/s²、rad/s -> 批量 POST /api/live -> 服务端推入模型
 *   -> 回包里的 probs/detections 直接渲染。
 *
 * 刷新节奏：等上一批 POST 返回后立刻把积压的样本再发出去，
 * 所以刷新间隔 = 网络 + 推理耗时（页面上「刷新间隔」是实测值）。
 */
'use strict';

// 浏览器只允许访问 requestDevice 时声明过的服务，所以这里把所有常见候选都列上，
// 连上之后再逐个探测设备实际暴露了哪些服务/特征值。
// 注意：维特（WitMotion）部分模组用的是「非标准基址」 0000...9a34fb，
// 不是常见的 ...9b34fb，所以两种基址都要声明，否则浏览器会报
// “No Services matching UUID 0000ffe5-...9b34fb found”。
const WIT_BASE_A = '0000ffe5-0000-1000-8000-00805f9a34fb';   // WT901BLE67 实测
const WIT_CHR_NOTIFY_A = '0000ffe4-0000-1000-8000-00805f9a34fb';
const WIT_CHR_WRITE_A = '0000ffe9-0000-1000-8000-00805f9a34fb';
const CANDIDATE_SERVICES = [
  WIT_BASE_A,
  '0000ffe5-0000-1000-8000-00805f9b34fb',   // 维特 / 常见透传
  '0000ffe0-0000-1000-8000-00805f9b34fb',   // HC-08 / 多数 BLE 串口模块
  '0000fff0-0000-1000-8000-00805f9b34fb',
  '0000ff00-0000-1000-8000-00805f9b34fb',
  '0000fee0-0000-1000-8000-00805f9b34fb',
  '0000ffe9-0000-1000-8000-00805f9b34fb',
  '6e400001-b5a3-f393-e0a9-e50e24dcca9e',   // Nordic UART
  '49535343-fe7d-4ae5-8fa9-9fafd205e455',   // Microchip 透传
  '00001800-0000-1000-8000-00805f9b34fb',
  '00001801-0000-1000-8000-00805f9b34fb',
  '0000180a-0000-1000-8000-00805f9b34fb',
];
// 各服务下“已知”的通知/写特征，枚举不到时按 UUID 直接取
const KNOWN_CHARS = {
  [WIT_BASE_A]: { notify: WIT_CHR_NOTIFY_A, write: WIT_CHR_WRITE_A },
  '0000ffe5-0000-1000-8000-00805f9b34fb': {
    notify: '0000ffe4-0000-1000-8000-00805f9b34fb',
    write: '0000ffe9-0000-1000-8000-00805f9b34fb',
  },
  '0000ffe0-0000-1000-8000-00805f9b34fb': {
    notify: '0000ffe1-0000-1000-8000-00805f9b34fb',
    write: '0000ffe1-0000-1000-8000-00805f9b34fb',
  },
};
const ACC_G = 9.80665;
const DEG2RAD = Math.PI / 180;

const S = {
  running: false,
  device: null,
  char: null,
  writeChar: null,
  mode: null,          // 'ble' | 'sim'
  raw: new Uint8Array(0),
  pendingAcc: null,
  pendingGyro: null,
  samples: [],         // {t, a:[3], g:[3]} 单位 g / °/s
  out: [],             // 待发送
  estFs: 200,          // 由蓝牙到达节奏估计的真实采样率
  bytesIn: 0,          // 收到多少字节（诊断用）
  framesIn: 0,         // 解析出多少帧（诊断用）
  firstHex: '',
  tSynth: 0,           // 合成时间轴（毫秒），BLE 帧没有可靠时间戳
  lastNotifyAt: 0,
  fs: 200,
  sens: 1.2,           // 灵敏度倍数：>1 更容易触发
  ring: [],            // 最近 2 秒，画波形用
  nTotal: 0,
  windowSize: 400,
  labels: [],
  conf: 0.5,
  lastFetchDone: 0,
  lastInterval: 0,
  lastDetectionAt: 0,
  timer: null,
};

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* ------------------------------ 帧解析 ------------------------------ */
/* 维特 BLE 5.0 协议（默认上传 flag=0x61）：
 *   0x55 0x61 + acc(6) + gyro(6) + angle(6) = 20 字节，没有校验字节。
 * 串口风格的 0x51/0x52/0x53 是 11 字节（含 1 字节和校验）。
 */
const FRAME_LEN = { 0x51: 11, 0x52: 11, 0x53: 11, 0x54: 11, 0x61: 20 };

function le16(frame, i) {
  const v = frame[i] | (frame[i + 1] << 8);
  return v >= 32768 ? v - 65536 : v;
}
function sumOk(frame) {
  let s = 0;
  for (let i = 0; i < frame.length - 1; i++) s = (s + frame[i]) & 0xff;
  return s === frame[frame.length - 1];
}

function handleFrame(f) {
  const type = f[1];
  const now = performance.now();
  if (type === 0x61) {
    // 默认帧：加速度 + 角速度 + 角度，18 字节数据，无校验
    // 角度（roll/pitch/yaw）用来精确减重力：服务端拿它算重力方向，
    // 比互补滤波稳，且和采集端（用姿态角减重力）走同一条路。
    emitSample({
      t: null,
      a: [le16(f, 2), le16(f, 4), le16(f, 6)],
      g: [le16(f, 8), le16(f, 10), le16(f, 12)],
      ang: [le16(f, 14) / 32768 * 180, le16(f, 16) / 32768 * 180, le16(f, 18) / 32768 * 180],
    });
    return;
  }
  if (type === 0x51) {
    S.pendingAcc = { a: [le16(f, 2), le16(f, 4), le16(f, 6)], wall: now };
  } else if (type === 0x52) {
    S.pendingGyro = { g: [le16(f, 2), le16(f, 4), le16(f, 6)], wall: now };
  } else {
    return; // 角度/磁场帧不用
  }

  if (S.pendingAcc && S.pendingGyro) {
    const a = S.pendingAcc, g = S.pendingGyro;
    if (Math.abs(a.wall - g.wall) < 60) {
      emitSample({ t: null, a: a.a, g: g.g });
      S.pendingAcc = S.pendingGyro = null;
    } else if (a.wall > g.wall) {
      S.pendingGyro = null;
    } else {
      S.pendingAcc = null;
    }
  }
}

function parseBuffer() {
  const b = S.raw;
  let i = 0;
  let frames = 0;
  while (i < b.length) {
    if (b[i] !== 0x55) { i++; continue; }
    if (i + 1 >= b.length) break;
    const type = b[i + 1];
    const len = FRAME_LEN[type];
    if (!len) { i++; continue; }
    if (i + len > b.length) break;
    const frame = b.subarray(i, i + len);
    // 0x61 没有校验位，直接按固定长度收；其余检查累加和
    const ok = type === 0x61 ? true : sumOk(frame);
    if (ok) {
      handleFrame(frame);
      i += len;
      frames++;
    } else {
      i++; // 校验失败，后移一个字节重新找帧头
    }
  }
  S.raw = b.slice(i);
  if (S.raw.length > 4096) S.raw = S.raw.slice(-1024);
  S.framesIn += frames;

  // 用“每次通知里有多少帧 + 通知间隔”估计真实采样率（BLE 会一次捎带多帧）
  const now = performance.now();
  if (frames > 0) {
    if (S.lastNotifyAt) {
      const per = (now - S.lastNotifyAt) / frames;
      if (per > 0.1 && per < 500) {
        const est = Math.min(400, Math.max(20, 1000 / per));
        S.estFs = S.estFs * 0.85 + est * 0.15;
      }
    }
    S.lastNotifyAt = now;
  }
}

/* ------------------------------ 样本缓冲 ------------------------------ */
function emitSample(s) {
  // BLE 帧没有可靠时间戳，用估计出的采样率铺一条合成时间轴
  S.tSynth += 1000 / S.estFs;
  const item = { t: S.tSynth, a: s.a, g: s.g, ang: s.ang || null };
  S.out.push(item);
  S.ring.push(item);
  S.nTotal++;
  const cut = item.t - 2000;
  while (S.ring.length && S.ring[0].t < cut) S.ring.shift();
  if (S.out.length > 600) S.out.splice(0, S.out.length - 600);
}

/* ------------------------------ 发送 + 渲染 ------------------------------ */
function scaled(item) {
  // 量程下拉框的值 = 满量程物理量（±16 g / ±2000 °/s），原始 int16 满量程固定 32768
  const ar = Number($('accRange').value) / 32768 * ACC_G;      // 每个 raw 计数对应的 m/s²
  const gr = Number($('gyroRange').value) / 32768 * DEG2RAD;  // 每个 raw 计数对应的 rad/s
  return [...item.a.map((v) => v * ar), ...item.g.map((v) => v * gr)];
}

async function post(path, body) {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

async function loop() {
  // 最小间隔：页面不是越刷越快越好，20ms（≈50 次/秒）已经够密，再快只会把 CPU 打满
  const MIN_INTERVAL = 20;
  while (S.running) {
    if (!S.out.length) { await sleep(12); continue; }
    const batch = S.out.splice(0, 120);
    const body = {
      samples: batch.map(scaled),
      times: batch.map((s) => s.t),
      fs: S.estFs,
      sens: S.sens,
    };
    // 只有整批都带角度才发，否则服务端退回互补滤波
    if (batch.every((s) => s.ang)) body.angles = batch.map((s) => s.ang);
    const t0 = performance.now();
    try {
      const res = await post('/api/live', body);
      const done = performance.now();
      S.lastInterval = done - S.lastFetchDone;
      S.lastFetchDone = done;
      render(res, done - t0);
      const spent = performance.now() - t0;
      if (spent < MIN_INTERVAL) await sleep(MIN_INTERVAL - spent);
    } catch (e) {
      $('err').textContent = String(e.message || e);
      await sleep(300);
    }
  }
}

function render(res, roundTrip) {
  if (!res || !res.ok) return;
  $('kvN').textContent = res.n;
  $('kvLatency').textContent = `${res.latency_ms} ms`;
  $('kvInterval').textContent = `${S.lastInterval.toFixed(0)} ms`;
  $('kvFs').textContent = `${S.estFs.toFixed(1)} Hz`;
  $('kvWindow').textContent = res.window ? '已填满' : '正在填充';
  if (res.gravity_on !== undefined) {
    const by = res.gravity_by;
    $('kvGrav').textContent = by === 'angle'
      ? '开（用设备角度精确减重力）'
      : by === 'filter'
        ? '开（互补滤波兜底）'
        : '关（数据本身已是线性加速度）';
    $('kvAcc').textContent = res.acc_norm !== undefined ? `${res.acc_norm.toFixed(2)} m/s²` : '—';
    $('kvGyro').textContent = res.gyro_rms !== undefined ? `${res.gyro_rms.toFixed(2)} rad/s` : '—';
  }

  const probs = res.probs;
  const labels = res.labels || [];
  const top = $('topList');
  if (probs && labels.length) {
    const order = probs.map((p, i) => [p, i]).sort((x, y) => y[0] - x[0]).slice(0, 3);
    top.innerHTML = order.map(([p, i]) => `
      <div class="prob">
        <div class="name"><span>${labels[i]}</span><span>${(p * 100).toFixed(1)}%</span></div>
        <div class="bar"><div class="fill" style="width:${Math.max(1, p * 100).toFixed(1)}%"></div></div>
      </div>`).join('');
    const best = order[0];
    const cur = $('curLabel');
    if (res.window && best[0] >= S.conf) {
      cur.textContent = labels[best[1]];
      cur.classList.remove('idle');
      $('curMeta').textContent = `置信度 ${(best[0] * 100).toFixed(1)}%（单次往返 ${roundTrip.toFixed(1)} ms）`;
    } else {
      cur.textContent = res.window ? '无明显手势' : '—';
      cur.classList.add('idle');
      $('curMeta').textContent = res.window ? `最高 ${(best[0] * 100).toFixed(1)}%，低于阈值` : '正在填充 2 秒窗口';
    }
  }

  for (const d of res.detections || []) {
    const key = S.nameByLabel && S.nameByLabel[d.label];
    if (key) stagePlay(key);
    const box = $('logs');
    if (box.firstElementChild && box.firstElementChild.className === 'meta') box.innerHTML = '';
    const row = document.createElement('div');
    row.innerHTML = `<span>${d.label}</span><span class="t">${(d.prob * 100).toFixed(0)}% · ${new Date().toLocaleTimeString()}</span>`;
    box.prepend(row);
    while (box.children.length > 40) box.removeChild(box.lastChild);
  }
}

/* ------------------------------ 波形 ------------------------------ */
const COLORS = ['#5b8cff', '#37d399', '#ffb547', '#7f8db5', '#a06bff', '#ff7a9c'];

function draw() {
  const cv = $('wave');
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = '#1b2440';
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const y = (h - 20) * k / 4 + 10;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  const data = S.ring;
  if (data.length < 2) {
    ctx.fillStyle = '#6b7ba3';
    ctx.font = '13px "Microsoft YaHei"';
    ctx.fillText('等待数据…', 14, h / 2);
    return;
  }
  const t1 = data[data.length - 1].t;
  const t0 = t1 - 2000;
  const ar = Number($('accRange').value) / 32768 * ACC_G;
  const gr = Number($('gyroRange').value) / 32768 * DEG2RAD;
  const accScale = 20;   // m/s² 显示范围 ±20
  const gyroScale = 10;  // rad/s 显示范围 ±10

  const drawSeries = (getter, scale, color, dash) => {
    ctx.beginPath();
    let started = false;
    for (const s of data) {
      if (s.t < t0) continue;
      const x = ((s.t - t0) / 2000) * w;
      const v = getter(s);
      const y = h / 2 - Math.max(-1, Math.min(1, v / scale)) * (h / 2 - 12);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.setLineDash(dash || []);
    ctx.stroke();
    ctx.setLineDash([]);
  };

  // 加速度三轴（实线）与角速度三轴（虚线）
  for (let k = 0; k < 3; k++) drawSeries((s) => s.a[k] * ar, accScale, COLORS[k], []);
  for (let k = 0; k < 3; k++) drawSeries((s) => s.g[k] * gr, gyroScale, COLORS[k + 3], [4, 3]);

  $('waveMeta').textContent =
    `加速度 X/Y/Z 实线（±${accScale} m/s²）· 角速度 X/Y/Z 虚线（±${gyroScale} rad/s）`;
}

/* ------------------------------ 蓝牙连接 ------------------------------ */

/** 连上后枚举设备实际暴露的服务/特征值，挑出通知与写特征，并把结果打到页面上。
 *  设备要求加密链路时 getCharacteristics() 会失败（AccessDenied / SecurityError），
 *  这时按 KNOWN_CHARS 里的已知 UUID 直接 getCharacteristic() 再试一次。 */
async function discover(server) {
  const services = await server.getPrimaryServices();
  const rows = [];
  let notify = null;
  let write = null;
  let notifySvc = null;
  const short = (u) => (u || '').slice(4, 8);

  for (const svc of services) {
    const known = KNOWN_CHARS[svc.uuid];
    let chars = [];
    try {
      chars = await svc.getCharacteristics();
    } catch (e) {
      rows.push(`${short(svc.uuid)}  (枚举特征值失败: ${e.name || e}${known ? '，改用已知 UUID 重试' : ''})`);
    }
    for (const ch of chars) {
      const p = ch.properties || {};
      const props = [
        p.notify ? 'notify' : '', p.indicate ? 'indicate' : '',
        p.read ? 'read' : '', p.write ? 'write' : '',
        p.writeWithoutResponse ? 'writeNoResp' : '',
      ].filter(Boolean).join(',');
      rows.push(`${short(svc.uuid)} / ${short(ch.uuid)}  ${props}`);
      if (!notify && (p.notify || p.indicate)) { notify = ch; notifySvc = svc; }
      if (!write && (p.write || p.writeWithoutResponse)) write = ch;
    }
    if (known) {
      if (!notify) {
        try {
          notify = await svc.getCharacteristic(known.notify);
          notifySvc = svc;
          rows.push(`${short(svc.uuid)} / ${short(known.notify)}  (按已知 UUID 取到 notify)`);
        } catch (e) {
          rows.push(`${short(svc.uuid)} 已知通知特征 ${short(known.notify)} 取不到: ${e.name || e}`);
        }
      }
      if (!write) {
        try { write = await svc.getCharacteristic(known.write); } catch (e) { /* 只发指令时才需要 */ }
      }
    }
  }
  if (!write && notifySvc) {
    try {
      const chars = await notifySvc.getCharacteristics();
      write = chars.find((c) => c.properties.write || c.properties.writeWithoutResponse) || null;
    } catch (e) { /* ignore */ }
  }
  return { rows, notify, write };
}

function renderDiag(rows, note) {
  const box = $('diag');
  if (!box) return;
  box.innerHTML = (note ? `<div class="diag-note">${note}</div>` : '') +
    rows.map((r) => `<div>${r}</div>`).join('');
}

/** 把 Web Bluetooth 的报错翻译成能照着做的提示。 */
function describeError(e) {
  const name = (e && e.name) ? e.name : 'Error';
  const msg = (e && e.message) ? e.message : String(e);
  const map = {
    NotFoundError: '选择器里没选中设备，或设备此刻没在广播（确认 IMU 已开机，且没被手机 App 占着）。',
    SecurityError: '浏览器要求安全上下文：用 http://127.0.0.1 或 http://localhost 打开本页。',
    NetworkError: 'GATT 连接失败：设备被别的程序占着（手机 App、维特上位机、另一个浏览器标签），或距离太远。先关掉那些程序，再把 IMU 断电重启，然后重试。',
    NotSupportedError: '系统/浏览器不支持这一步（蓝牙适配器不支持 BLE，或页面不在安全上下文）。',
    InvalidStateError: '该设备已在连接中，先断开再重试。',
    AbortError: '连接被取消。',
    NotAllowedError: '浏览器拒绝了请求（弹窗被关掉，或蓝牙权限被禁用）。',
  };
  return `${name}: ${msg}` + (map[name] ? `\n提示：${map[name]}` : '');
}

async function connectBLE() {
  const err = $('err');
  err.textContent = '';
  renderDiag([], '正在连接…');
  if (!navigator.bluetooth) {
    err.textContent = '这个浏览器不支持 Web Bluetooth，请用 Chrome/Edge 打开。';
    return;
  }
  try {
    const device = await navigator.bluetooth.requestDevice({
      acceptAllDevices: true,
      optionalServices: CANDIDATE_SERVICES,
    });
    S.device = device;
    device.addEventListener('gattserverdisconnected', onDisconnect);
    let server = null;
    for (let attempt = 1; attempt <= 2 && !server; attempt++) {
      try {
        server = await device.gatt.connect();
      } catch (e) {
        if (attempt === 2) throw e;
        renderDiag([], `第 ${attempt} 次连接失败（${e.name || e}），1 秒后重试…`);
        await new Promise((r) => setTimeout(r, 1000));
      }
    }
    const { rows, notify, write } = await discover(server);
    renderDiag(rows, `已连接 ${device.name || '(未命名)'}，发现 ${rows.length} 个特征值`);

    if (!notify) {
      err.textContent = rows.length
        ? '连上了，但在设备的服务里没找到「会主动推数据」的特征值（notify/indicate）。把面板里那几行发我。'
        : '连上了，但一个服务都没看到——设备的服务 UUID 不在候选列表里。请发我 chrome://bluetooth-internals 里的服务列表。';
      return;
    }

    S.mode = 'ble';
    S.char = notify;
    S.writeChar = write;
    S.raw = new Uint8Array(0);
    S.ring = [];
    S.tSynth = 0;
    S.estFs = 200;
    S.lastNotifyAt = 0;
    S.bytesIn = 0;
    S.framesIn = 0;
    S.firstHex = '';
    S.out = [];

    try {
      await notify.startNotifications();
    } catch (e) {
      const n = e && e.name;
      err.textContent = (n === 'SecurityError' || n === 'NotSupportedError' || n === 'NetworkError')
        ? `订阅通知失败（${n}）。这个设备的 ffe4 特征在电脑侧是可以直接订阅的（不需要 Windows 配对），所以多半是链路被占用或刚断过：把 IMU 断电重启，关掉别的蓝牙程序，再点一次连接；仍然失败就把面板内容发我。`
        : `订阅通知失败：${n}: ${e && e.message}`;
      renderDiag([], '设备上报了服务，但订阅通知被拒绝。');
      return;
    }
    notify.addEventListener('characteristicvaluechanged', (ev) => {
      const dv = ev.target.value;
      const chunk = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);
      S.bytesIn += chunk.length;
      if (!S.firstHex) {
        S.firstHex = Array.from(chunk.slice(0, 48)).map((b) => b.toString(16).padStart(2, '0')).join(' ');
        const box = $('diag');
        if (box) box.insertAdjacentHTML('beforeend', `<div class="diag-note">首包字节: ${S.firstHex}</div>`);
      }
      const merged = new Uint8Array(S.raw.length + chunk.length);
      merged.set(S.raw, 0);
      merged.set(chunk, S.raw.length);
      S.raw = merged;
      parseBuffer();
    });

    // 连上 3 秒还解析不出 0x55 帧，就提示协议可能不同
    setTimeout(() => {
      if (S.mode === 'ble' && S.bytesIn > 0 && S.framesIn === 0) {
        const box = $('diag');
        if (box) box.insertAdjacentHTML('beforeend',
          '<div class="diag-note">已收到字节但没解析出 0x55 帧：把上面「首包字节」发我，我按实际协议改解析。</div>');
      }
    }, 3000);

    $('kvDev').textContent = device.name || 'WT 设备';
    $('dot').classList.add('on');
    $('btnConnect').disabled = true;
    $('btnSim').disabled = true;
    $('btnRate').disabled = !S.writeChar;
    $('btnStop').disabled = false;
    await startLoop();
  } catch (e) {
    err.textContent = describeError(e);
    renderDiag([], '连接失败。不用去 Windows 设置里配对——这个设备的数据通道不需要配对（已在电脑侧验证：ffe5 服务下 ffe4 可订阅、ffe9 可写）。先关掉手机 App/上位机等占用，给 IMU 断电重启，再试一次。');
    $('dot').classList.remove('on');
  }
}

function onDisconnect() {
  $('dot').classList.remove('on');
  $('kvDev').textContent = '已断开';
  $('err').textContent = '设备断开了，重新点「连接设备」。';
  stop();
  $('btnConnect').disabled = false;
  $('btnSim').disabled = false;
}

/* ------------------------------ 模拟数据 ------------------------------ */
async function sendRate() {
  if (!S.writeChar) {
    $('err').textContent = '这台设备的写特征不可用，没法发指令。';
    return;
  }
  try {
    // 维特 BLE 指令：FF AA 03 RATE 00（0x0A = 200Hz）
    const cmd = new Uint8Array([0xff, 0xaa, 0x03, 0x0a, 0x00]);
    if (S.writeChar.writeValueWithResponse) {
      await S.writeChar.writeValueWithResponse(cmd);
    } else {
      await S.writeChar.writeValue(cmd);
    }
    $('err').textContent = '已发送：输出速率设为 200Hz（可能需要重新上电生效）';
  } catch (e) {
    $('err').textContent = `指令发送失败：${e.message || e}`;
  }
}

function simStart() {
  S.mode = 'sim';
  S.estFs = 200;
  S.tSynth = 0;
  S.ring = [];
  $('kvDev').textContent = '模拟数据（无设备）';
  $('dot').classList.add('on');
  $('btnConnect').disabled = true;
  $('btnSim').disabled = true;
  $('btnStop').disabled = false;
  let t = 0;
  S.timer = setInterval(() => {
    const n = 4; // ≈200Hz
    for (let i = 0; i < n; i++) {
      t += 5;
      const phase = (t % 3000) / 3000;
      const burst = phase < 0.35 ? Math.sin(phase / 0.35 * Math.PI) : 0;
      const a = [
        Math.round(2400 * burst * Math.sin(2 * Math.PI * 1.1 * t / 1000)),
        Math.round(2400 * burst * Math.cos(2 * Math.PI * 1.1 * t / 1000)),
        Math.round(16384 + 600 * burst),
      ];
      const g = [
        Math.round(3000 * burst * Math.cos(2 * Math.PI * 1.1 * t / 1000)),
        Math.round(-3000 * burst * Math.sin(2 * Math.PI * 1.1 * t / 1000)),
        0,
      ];
      emitSample({ t, a, g });
    }
  }, 20);
  startLoop();
}

async function startLoop() {
  S.running = true;
  await post('/api/live/reset', {});
  loop();
}

function stop() {
  S.running = false;
  if (S.timer) { clearInterval(S.timer); S.timer = null; }
  if (S.char) { try { S.char.stopNotifications(); } catch (e) {} S.char = null; }
  if (S.device && S.device.gatt && S.device.gatt.connected) {
    try { S.device.gatt.disconnect(); } catch (e) {}
  }
  $('dot').classList.remove('on');
  $('btnConnect').disabled = false;
  $('btnSim').disabled = false;
  $('btnRate').disabled = true;
  $('btnStop').disabled = true;
}

/* ---------------------- 手势演示舞台 ---------------------- */
const STAGE_ACTIONS = {
  swipe_up:        { cls: 'jump',     text: '↑ 向上滑 · 舞台上升',       fx: ['⬆️', '✨'], n: 8 },
  swipe_down:      { cls: 'crouch',   text: '↓ 向下滑 · 舞台下降',       fx: ['⬇️', '💨'], n: 8 },
  circle_cw:       { cls: 'spin-cw',  text: '↻ 顺时针画圈 · 舞台右旋',   fx: ['🌀', '✨'], n: 10 },
  circle_ccw:      { cls: 'spin-ccw', text: '↺ 逆时针画圈 · 舞台左旋',   fx: ['🌀', '✨'], n: 10 },
  double_tap:      { cls: 'shake',    text: '👏 双击 · 撒花庆祝',        fx: ['🎉', '✨', '💗'], n: 20 },
  single_tap:      { cls: 'pop',      text: '👋 单击 · 打招呼',          fx: ['👋', '✨'], n: 8 },
  swipe_left:      { cls: 'lean-l',   text: '← 向左滑 · 画面左移',       fx: ['⬅️', '✨'], n: 8 },
  swipe_right:     { cls: 'lean-r',   text: '→ 向右滑 · 画面右移',       fx: ['➡️', '✨'], n: 8 },
  swipe_back_forth:{ cls: 'patting',  text: '🥚 彩蛋 · 摸摸赛马娘的头',   fx: ['💗', '✨', '🌸', '🩷'], n: 28, egg: true },
};
let stageTimer = 0, eggTimer = 0;

function stageBurst(emojis, n) {
  const layer = $('fx');
  if (!layer) return;
  const w = layer.clientWidth || 600;
  for (let i = 0; i < n; i++) {
    const s = document.createElement('span');
    s.textContent = emojis[Math.floor(Math.random() * emojis.length)];
    const x = 20 + Math.random() * (w - 60);
    s.style.left = `${x}px`;
    s.style.bottom = `${10 + Math.random() * 40}px`;
    s.style.setProperty('--x', '0px');
    s.style.setProperty('--dx', `${(Math.random() - 0.5) * 90}px`);
    s.style.animationDelay = `${Math.random() * 0.25}s`;
    s.style.fontSize = `${16 + Math.random() * 16}px`;
    layer.appendChild(s);
    setTimeout(() => s.remove(), 1900);
  }
}

function stagePlay(key) {
  const a = STAGE_ACTIONS[key];
  if (!a) return;
  const chara = $('chara'), stage = $('stage'), now = $('stageNow');
  if (!chara || !stage) return;
  chara.className = '';
  stage.classList.remove('pat');
  void chara.offsetWidth;               // 强制重排，保证动画能重播
  chara.classList.add(a.cls);
  if (a.egg) {
    stage.classList.add('pat');
    stageBurst(['💗', '💕', '✨', '🌸'], 18);
    $('egg').classList.add('show');
    clearTimeout(eggTimer);
    eggTimer = setTimeout(() => $('egg').classList.remove('show'), 2600);
    stageTimer = setTimeout(() => stage.classList.remove('pat'), 2600);
  }
  if (a.fx) stageBurst(a.fx, a.n);
  if (now) now.textContent = `${a.text} · ${new Date().toLocaleTimeString()}`;
}

function stageAuto() {
  const keys = Object.keys(STAGE_ACTIONS);
  let i = 0;
  const btn = $('btnAuto');
  const tick = () => {
    stagePlay(keys[i % keys.length]);
    i++;
  };
  btn.classList.add('on');
  btn.textContent = '⏸ 停止演示';
  tick();
  const id = setInterval(tick, 1600);
  btn.onclick = () => {
    clearInterval(id);
    btn.classList.remove('on');
    btn.textContent = '▶ 自动演示';
    btn.onclick = stageAuto;
  };
}

function initStage() {
  document.querySelectorAll('#vbtns .vbtn[data-g]').forEach((b) => {
    b.onclick = () => stagePlay(b.dataset.g);
  });
  const auto = $('btnAuto');
  if (auto) auto.onclick = stageAuto;
}

/* ------------------------------ 启动 ------------------------------ */
async function init() {
  try {
    const g = await (await fetch('/api/gestures')).json();
    S.labels = g.gestures.map((x) => x.label);
    S.nameByLabel = {};
    g.gestures.forEach((x) => { S.nameByLabel[x.label] = x.name; });
    S.conf = (g.inference && g.inference.confidence) || 0.5;
    if (g.window_size) {
      S.windowSize = g.window_size;
      $('modelBadge').textContent = `窗口 ${g.window_size} 点 / ${(g.window_size / (g.sample_rate || 200)).toFixed(2)} 秒`;
    }
    const mi = await (await fetch('/api/model_info')).json();
    const f1 = mi.metrics && (mi.metrics.test_macro_f1 ?? mi.metrics.macro_f1_all);
    $('modelBadge').textContent += ` · 模型 ${mi.run}${f1 ? ` · macro-F1 ${Number(f1).toFixed(3)}` : ''}`;
  } catch (e) {
    $('modelBadge').textContent = '模型信息读取失败';
  }
  setInterval(draw, 60);
  initStage();
  $('btnConnect').onclick = connectBLE;
  $('btnSim').onclick = simStart;
  $('btnRate').onclick = sendRate;
  $('btnStop').onclick = stop;

  // 灵敏度滑杆：>1 更容易触发（服务端按倍数降低置信度阈值）
  const sensEl = $('sens');
  S.sens = Number(sensEl.value);
  $('sensVal').textContent = S.sens.toFixed(1);
  sensEl.oninput = () => {
    S.sens = Number(sensEl.value);
    $('sensVal').textContent = S.sens.toFixed(1);
  };

  // 蓝牙适配器状态：关着就直接告诉用户，省得反复点连接
  if (navigator.bluetooth && navigator.bluetooth.getAvailability) {
    navigator.bluetooth.getAvailability().then((ok) => {
      if (!ok) $('err').textContent = '浏览器报告蓝牙不可用：确认笔记本蓝牙已打开，或用的是外接 USB 蓝牙适配器。';
    }).catch(() => {});
  }
}

init();
