/* WT9011DCL-BT50 live gesture recognition.
 *
 * BLE 5.0 data path (official WitMotion layout):
 *   service 0000FFE5-...9B34FB, notify 0000FFE4-..., write 0000FFE9-...
 *   stream 0x55 0x61 (20 bytes): acc xyz, gyro xyz, angle xyz (int16 LE)
 *   legacy 0x55 0x51/0x52/0x53 (11 bytes, checksum) is merged into one sample
 *
 * The browser only parses BLE frames. A causal finger-contact detector in
 * server.py gates the stream; only a complete landing -> drawing -> lift cycle
 * reaches the unchanged 2 s / 200 Hz ResNet feature and inference path.
 */
'use strict';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const DEG2RAD = Math.PI / 180;

/* ---------------- client-side motion gate (web/motion.js) ---------------- */
/**
 * Feed one IMU sample to the browser-side motion gate.
 *
 * @param {number} t Sample timestamp in ms.
 * @param {number[]} a Acceleration in g.
 * @param {number[]} g Angular velocity in deg/s.
 * @returns {void}
 * @example feedMotionGate(sample.t, acc, gyro);
 */
function feedMotionGate(t, a, g) {
  if (window.motionGate) window.motionGate.sample({ t, a, g });
}

/**
 * Enable the motion gate only when the server start/end gate and window
 * cropping are both disabled; otherwise it stays transparent.
 *
 * Window cropping is only meaningful while the start/end gate is running, so
 * `gate_enabled === false` is exactly the "both off" sliding-window mode.
 *
 * @param {object} payload Any JSON response carrying gate_enabled/window_enabled.
 * @returns {void}
 * @example syncMotionGate(res);
 */
function syncMotionGate(payload) {
  if (!window.motionGate || !payload) return;
  if (payload.gate_enabled == null) return;
  window.motionGate.setEnabled(payload.gate_enabled === false);
}

const WIT_SERVICE = '0000ffe5-0000-1000-8000-00805f9b34fb';
const WIT_SERVICE_ALT = '0000ffe5-0000-1000-8000-00805f9a34fb';
const WIT_NOTIFY = '0000ffe4-0000-1000-8000-00805f9b34fb';
const WIT_WRITE = '0000ffe9-0000-1000-8000-00805f9b34fb';
const WIT_NOTIFY_ALT = '0000ffe4-0000-1000-8000-00805f9a34fb';
const WIT_WRITE_ALT = '0000ffe9-0000-1000-8000-00805f9a34fb';

// Web Bluetooth only grants access to services declared here. The two WitMotion
// bases are listed separately because some batches use 9a34fb instead of the
// standard Bluetooth base 9b34fb.
const CANDIDATE_SERVICES = [
  WIT_SERVICE,
  WIT_SERVICE_ALT,
  '0000ffe0-0000-1000-8000-00805f9b34fb',
  '0000fff0-0000-1000-8000-00805f9b34fb',
  '0000ff00-0000-1000-8000-00805f9b34fb',
  '0000fee0-0000-1000-8000-00805f9b34fb',
  '6e400001-b5a3-f393-e0a9-e50e24dcca9e',
  '49535343-fe7d-4ae5-8fa9-9fafd205e455',
  '00001800-0000-1000-8000-00805f9b34fb',
  '00001801-0000-1000-8000-00805f9b34fb',
  '0000180a-0000-1000-8000-00805f9b34fb',
];

const KNOWN_CHARS = [
  { service: WIT_SERVICE, notify: WIT_NOTIFY, write: WIT_WRITE },
  { service: WIT_SERVICE_ALT, notify: WIT_NOTIFY_ALT, write: WIT_WRITE_ALT },
  {
    service: '0000ffe0-0000-1000-8000-00805f9b34fb',
    notify: '0000ffe1-0000-1000-8000-00805f9b34fb',
    write: '0000ffe1-0000-1000-8000-00805f9b34fb',
  },
  {
    service: '6e400001-b5a3-f393-e0a9-e50e24dcca9e',
    notify: '6e400003-b5a3-f393-e0a9-e50e24dcca9e',
    write: '6e400002-b5a3-f393-e0a9-e50e24dcca9e',
  },
];

const FRAME_LEN = { 0x51: 11, 0x52: 11, 0x53: 11, 0x54: 11, 0x61: 20 };

const S = {
  mode: null, // 'ble' | 'sim'
  running: false,
  paused: false,
  connecting: false,
  disconnecting: false,
  device: null,
  notifyChar: null,
  writeChar: null,
  notifyUuid: '',
  writeUuid: '',
  raw: new Uint8Array(0),
  pending: null,
  pendingTimer: null,
  bytes: 0,
  frames: 0,
  samples: 0,
  firstHex: '',
  tSynth: 0,
  lastNotifyAt: 0,
  rate: 100,
  rateEst: 100,
  out: [],
  wave: [],
  nWindows: 0,
  lastDetection: null,
  lastInterval: 0,
  session: '',
  simTimer: null,
  simTime: 0,
  simPrevAng: null,
  classes: [],
  step: 0.1,
  threshold: 0.55,
  gravityMode: 'auto',
  windowNorm: false,
  active: null,
  gate: null,
  motion: null,
  configTimer: null,
  server: null,
};

/* ------------------------------ startup ------------------------------ */
async function init() {
  bindControls();
  updateStepLabels(0.1);
  setInterval(draw, 80);
  setInterval(pollStatus, 2000);
  await Promise.all([loadHealth(), loadModelInfo(), loadLiveConfig()]);
  if (!navigator.bluetooth) {
    showServerBleBox(true);
    diagNote(I18N.t('当前浏览器不支持 Web Bluetooth；连接时将自动改用服务端蓝牙组件 BWT901BLE5.0_python_sdk。'));
  } else if (!window.isSecureContext) {
    showServerBleBox(true);
    diagNote(I18N.t('当前页面不是安全上下文；Web Bluetooth 不可用，连接时将自动改用服务端蓝牙组件 BWT901BLE5.0_python_sdk。'));
  }
  window.addEventListener('beforeunload', () => {
    try {
      if (S.mode === 'srv' && navigator.sendBeacon) {
        navigator.sendBeacon('/api/ble/disconnect');
      }
      if (S.notifyChar) S.notifyChar.stopNotifications();
      if (S.device && S.device.gatt && S.device.gatt.connected) S.device.gatt.disconnect();
    } catch (err) {
      /* ignore */
    }
  });
}

async function loadHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    $('srvText').textContent = I18N.t(data.ok ? '模型服务已连接' : '模型服务异常');
    $('srvText').style.color = data.ok ? 'var(--accent)' : 'var(--bad)';
  } catch {
    $('srvText').textContent = I18N.t('服务连接失败');
    $('srvText').style.color = 'var(--bad)';
  }
}

async function loadModelInfo() {
  try {
    const res = await fetch('/api/model_info');
    const info = await res.json();
    if (!info.ok) throw new Error(I18N.t('模型信息读取失败'));
    const m = info.metrics || {};
    S.classes = info.classes || [];
    $('testAcc').textContent = m.test_accuracy == null ? '—' : `${(m.test_accuracy * 100).toFixed(2)}%`;
    $('testF1').textContent = m.test_macro_f1 == null ? '—' : m.test_macro_f1.toFixed(4);
    $('classTotal').textContent = String(S.classes.length || 10);
    $('modelDevice').textContent = String(info.device || '—').toUpperCase();
    $('modelBadge').textContent = I18N.t('已加载 · {dev}', { dev: String(info.device || 'CPU').toUpperCase() });
  } catch (err) {
    $('modelBadge').textContent = I18N.t('读取失败');
    toast(err.message || I18N.t('模型信息不可用'));
  }
}

async function loadLiveConfig() {
  try {
    const res = await fetch('/api/live/config');
    const cfg = await res.json();
    if (!cfg.ok) return;
    S.step = Number(cfg.step_sec) || 0.1;
    S.threshold = Number(cfg.threshold) || 0.55;
    S.gravityMode = cfg.gravity_by || 'auto';
    S.windowNorm = Boolean(cfg.window_norm);
    if (document.activeElement !== $('stepInput')) $('stepInput').value = S.step.toFixed(2);
    if (document.activeElement !== $('confInput')) $('confInput').value = S.threshold.toFixed(2);
    $('gravMode').value = S.gravityMode;
    if ($('windowNorm') && document.activeElement !== $('windowNorm')) {
      $('windowNorm').checked = S.windowNorm;
    }
    updateStepLabels(S.step);
    applyActivePayload(cfg);
    applyGatePayload(cfg);
    applyMotionPayload(cfg);
  } catch {
    /* the health check already reports a dead server */
  }
}

/* ------------------------------ controls ------------------------------ */
function bindControls() {
  $('connectBtn').addEventListener('click', connectBLE);
  $('simBtn').addEventListener('click', startSimulation);
  $('rateBtn').addEventListener('click', () => {
    sendOutputRate(true).catch((err) => showError(I18N.t('设置速率失败：{msg}', { msg: err.message })));
  });
  $('saveBtn').addEventListener('click', () => {
    saveSettings().catch((err) => showError(I18N.t('保存设置失败：{msg}', { msg: err.message })));
  });
  $('pauseBtn').addEventListener('click', togglePause);
  $('stopBtn').addEventListener('click', () => stopAll(true));
  $('clearLog').addEventListener('click', () => {
    $('logList').innerHTML = '<div class="log-empty">' + I18N.t('每次完成“落桌—动作—抬指”流程后生成一条记录。') + '</div>';
  });
  $('stepInput').addEventListener('input', scheduleConfig);
  $('confInput').addEventListener('input', scheduleConfig);
  $('gravMode').addEventListener('change', scheduleConfig);
  if ($('windowNorm')) $('windowNorm').addEventListener('change', scheduleConfig);
  $('actApplyBtn').addEventListener('click', () => {
    pushActive(false).catch((err) => showError(I18N.t('临时应用失败：{msg}', { msg: err.message })));
  });
  $('actSaveBtn').addEventListener('click', () => {
    pushActive(true).catch((err) => showError(I18N.t('永久保存失败：{msg}', { msg: err.message })));
  });
  $('actResetBtn').addEventListener('click', () => {
    resetActive().catch((err) => showError(I18N.t('恢复初始值失败：{msg}', { msg: err.message })));
  });
  $('gateApplyBtn').addEventListener('click', () => {
    pushGate(false).catch((err) => showError(I18N.t('门控临时应用失败：{msg}', { msg: err.message })));
  });
  $('gateSaveBtn').addEventListener('click', () => {
    pushGate(true).catch((err) => showError(I18N.t('门控永久保存失败：{msg}', { msg: err.message })));
  });
  $('gateResetBtn').addEventListener('click', () => {
    resetGate().catch((err) => showError(I18N.t('门控恢复失败：{msg}', { msg: err.message })));
  });
  $('gateEnabled').addEventListener('change', () => {
    // Window cropping is inert while the gate is off, so keep both switches in
    // the state the client-side motion gate expects (both off -> gate active).
    $('windowEnabled').checked = $('gateEnabled').checked;
    syncGateToggles();
    pushGate(false).catch((err) => showError(I18N.t('切换门控失败：{msg}', { msg: err.message })));
  });
  $('windowEnabled').addEventListener('change', () => {
    pushGate(false).catch((err) => showError(I18N.t('切换窗口失败：{msg}', { msg: err.message })));
  });
  // Browser-side motion gate thresholds (see web/motion.js).
  for (const id of ['mgQuiet', 'mgMove', 'mgHigh', 'mgLead']) {
    const input = $(id);
    if (input) input.addEventListener('input', applyMotionConfig);
  }
  applyMotionConfig();
  if ($('motionApplyBtn')) {
    $('motionApplyBtn').addEventListener('click', () => {
      pushMotion(false).catch((err) => showError(I18N.t('动作门控临时应用失败：{msg}', { msg: err.message })));
    });
  }
  if ($('motionSaveBtn')) {
    $('motionSaveBtn').addEventListener('click', () => {
      pushMotion(true).catch((err) => showError(I18N.t('动作门控永久保存失败：{msg}', { msg: err.message })));
    });
  }
  if ($('motionResetBtn')) {
    $('motionResetBtn').addEventListener('click', () => {
      resetMotion().catch((err) => showError(I18N.t('动作门控恢复初始值失败：{msg}', { msg: err.message })));
    });
  }
  $('outRate').addEventListener('change', () => {
    S.rate = Number($('outRate').value) === 10 ? 200 : 100;
    $('rateBtn').textContent = I18N.t('设为 {rate} Hz', { rate: S.rate });
    diagNote(I18N.t('速率下拉框已切换为 {rate} Hz，点“设为 {rate} Hz”写入设备。', { rate: S.rate }));
  });
  $('accRange').addEventListener('change', () => {
    diagNote(I18N.t('加速度量程改为 ±{v} g，请确认与设备设置一致。', { v: $('accRange').value }));
  });
  $('gyroRange').addEventListener('change', () => {
    diagNote(I18N.t('角速度量程改为 ±{v} °/s，请确认与设备设置一致。', { v: $('gyroRange').value }));
  });
}

function updateStepLabels(step) {
  const text = `${Number(step).toFixed(2)} s`;
  $('heroStep').textContent = text;
  // stepStat shows the classification window. Only heroStep shows the sliding step.
}

/* --------------------- activity (start/end) thresholds --------------------- */
function fillActiveInputs(active) {
  if (!active) return;
  const set = (id, value, digits) => {
    if (document.activeElement !== $(id)) $(id).value = Number(value).toFixed(digits);
  };
  set('actAccThr', active.acc_thr_g, 3);
  set('actGyroThr', active.gyro_thr_dps, 1);
  set('actRelFrac', active.rel_frac, 2);
  set('actCloseSec', active.close_sec, 2);
  if (document.activeElement !== $('actMinSamples')) $('actMinSamples').value = String(active.min_samples);
}

function readActiveInputs() {
  const values = {
    acc_thr_g: Number($('actAccThr').value),
    gyro_thr_dps: Number($('actGyroThr').value),
    rel_frac: Number($('actRelFrac').value),
    close_sec: Number($('actCloseSec').value),
    min_samples: Number($('actMinSamples').value),
  };
  for (const [key, value] of Object.entries(values)) {
    if (!Number.isFinite(value)) throw new Error(I18N.t('阈值 {key} 不是有效数字', { key }));
  }
  return values;
}

function describeActive(active) {
  if (!active) return '—';
  return `acc ${Number(active.acc_thr_g).toFixed(3)} g · gyro ${Number(active.gyro_thr_dps).toFixed(1)} °/s · rel ${Number(active.rel_frac).toFixed(2)} · close ${Number(active.close_sec).toFixed(2)} s · min ${active.min_samples}`;
}

function applyActivePayload(res) {
  if (!res) return;
  S.activeRes = res;
  if (res.active) {
    S.active = res.active;
    fillActiveInputs(res.active);
  }
  const note = $('activeNote');
  if (!note) return;
  const saved = res.active_saved;
  const parts = [I18N.t('生效：{v}', { v: describeActive(res.active) })];
  if (saved && JSON.stringify(saved) === JSON.stringify(res.active)) {
    parts.push(I18N.t('已永久保存'));
  } else if (saved) {
    parts.push(I18N.t('已保存值：{v}', { v: describeActive(saved) }));
    parts.push(I18N.t('当前为临时值'));
  } else {
    parts.push(I18N.t('尚未永久保存（重启后回到初始值）'));
  }
  parts.push(I18N.t('文件：{p}', { p: res.active_path || 'config/active_thresholds.json' }));
  note.textContent = parts.join(I18N.t('；'));
}

async function pushActive(persist) {
  const res = await postJSON('/api/live/config', { active: readActiveInputs(), persist });
  if (!res.ok) throw new Error(res.error || I18N.t('阈值更新失败'));
  applyActivePayload(res);
  toast(I18N.t(persist ? '活动段阈值已永久保存' : '活动段阈值已临时应用'));
}

async function resetActive() {
  const res = await postJSON('/api/live/config', { active_reset: true, persist: true });
  if (!res.ok) throw new Error(res.error || I18N.t('恢复初始值失败'));
  applyActivePayload(res);
  toast(I18N.t('已恢复初始阈值并保存'));
}

/* ----------------------- start/end gate thresholds ----------------------- */
const GATE_FIELDS = {
  gatePeak: ['impact_peak_min_g', 2],
  gateWidth: ['impact_width_max_sec', 3],
  gateVertical: ['impact_vertical_ratio_min', 2],
  gateHf: ['impact_hf_ratio_min', 2],
  gatePostQuiet: ['impact_post_quiet_frac', 2],
  gatePersist: ['persist_sec', 2],
  gateMinPersist: ['min_persist_frac', 2],
  gateScore: ['start_score_thr', 2],
  gateEndConfirm: ['end_confirm_sec', 2],
  gateLiftVar: ['lift_pre_vertical_var_max', 1],
  gateLiftSpeed: ['lift_start_speed_max', 2],
  gateLiftDisp: ['lift_min_displacement_cm', 1],
  gateMerge: ['merge_window_sec', 2],
  gateMinGesture: ['min_gesture_sec', 2],
  gateMaxGesture: ['max_gesture_sec', 2],
};

function fillGateInputs(gate) {
  if (!gate) return;
  for (const [id, [key, digits]] of Object.entries(GATE_FIELDS)) {
    if (document.activeElement !== $(id) && gate[key] != null) {
      $(id).value = Number(gate[key]).toFixed(digits);
    }
  }
}

function syncGateToggles() {
  const gateOn = $('gateEnabled').checked;
  $('windowEnabled').disabled = !gateOn;
}

function readGateInputs() {
  const values = {};
  for (const [id, [key]] of Object.entries(GATE_FIELDS)) {
    const value = Number($(id).value);
    if (!Number.isFinite(value)) throw new Error(I18N.t('门控参数 {key} 不是有效数字', { key }));
    values[key] = value;
  }
  if (values.min_gesture_sec >= values.max_gesture_sec) {
    throw new Error(I18N.t('最短手势必须小于最长手势'));
  }
  return values;
}

function describeGate(gate) {
  if (!gate) return '—';
  return I18N.t('落桌 {peak} g · 半高宽 {width} ms · 持续 {persist} s · 静息 {end} s · 合并 {merge} s', {
    peak: Number(gate.impact_peak_min_g).toFixed(2),
    width: (Number(gate.impact_width_max_sec) * 1000).toFixed(0),
    persist: Number(gate.persist_sec).toFixed(2),
    end: Number(gate.end_confirm_sec).toFixed(2),
    merge: Number(gate.merge_window_sec).toFixed(2),
  });
}

function applyGatePayload(res) {
  if (!res) return;
  S.gateRes = res;
  if (res.gate) {
    S.gate = res.gate;
    fillGateInputs(res.gate);
  }
  if (res.gate_enabled != null) $('gateEnabled').checked = Boolean(res.gate_enabled);
  if (res.window_enabled != null) $('windowEnabled').checked = Boolean(res.window_enabled);
  // A stored config may carry window_enabled=true with the gate disabled; the
  // switch has no effect then, so show it off to match the real behaviour.
  if (!$('gateEnabled').checked) $('windowEnabled').checked = false;
  syncGateToggles();
  syncMotionGate(res);
  const note = $('gateNote');
  if (!note) return;
  const mode = I18N.t(res.gate_enabled
    ? (res.window_enabled ? '门控开启 · 截取起止窗口' : '门控开启 · 2 s 滑窗投票（运动段加权）')
    : '门控关闭 · 固定滑窗识别');
  const saved = res.gate_saved;
  const flagsMatch =
    res.gate_saved_enabled === res.gate_enabled &&
    res.gate_saved_window_enabled === res.window_enabled;
  const parts = [mode, I18N.t('生效：{v}', { v: describeGate(res.gate) })];
  if (saved && flagsMatch && JSON.stringify(saved) === JSON.stringify(res.gate)) {
    parts.push(I18N.t('已永久保存'));
  } else if (saved) {
    parts.push(I18N.t('已保存值：{v}', { v: describeGate(saved) }));
    parts.push(I18N.t('当前为临时值'));
  } else {
    parts.push(I18N.t('尚未永久保存（重启后回到初始值）'));
  }
  parts.push(I18N.t('文件：{p}', { p: res.gate_path || 'config/gate_thresholds.json' }));
  note.textContent = parts.join(I18N.t('；'));
}

async function pushGate(persist) {
  const res = await postJSON('/api/live/config', {
    gate: readGateInputs(),
    gate_enabled: $('gateEnabled').checked,
    window_enabled: $('windowEnabled').checked,
    persist,
  });
  if (!res.ok) throw new Error(res.error || I18N.t('门控更新失败'));
  applyGatePayload(res);
  toast(I18N.t(persist ? '起止门控设置已永久保存' : '起止门控设置已临时应用'));
}

async function resetGate() {
  const res = await postJSON('/api/live/config', { gate_reset: true, persist: true });
  if (!res.ok) throw new Error(res.error || I18N.t('恢复门控初始值失败'));
  applyGatePayload(res);
  toast(I18N.t('已恢复门控初始阈值并保存'));
}

/* ------------------- client-side motion gate thresholds ------------------- */
// Panel input id -> server JSON key. The server stores the values as-is; only
// web/motion.js consumes them, so they never reach the model pipeline.
const MOTION_FIELDS = {
  mgQuiet: ['quiet_ms', 350],
  mgMove: ['max_move_ms', 5000],
  mgHigh: ['start_high_ms', 20],
  mgLead: ['min_lead_ms', 100],
};

/**
 * Push the four browser-side motion gate thresholds from the panel inputs.
 * They only affect the fixed sliding-window mode (server gate off); default
 * values are 350 / 5000 / 20 / 100 ms.
 *
 * @returns {void}
 * @example applyMotionConfig();
 */
function applyMotionConfig() {
  if (!window.motionGate) return;
  const read = (id, fallback) => {
    const input = $(id);
    const value = Number(input && input.value);
    return Number.isFinite(value) && value >= 0 ? value : fallback;
  };
  window.motionGate.configure({
    quietMs: read('mgQuiet', 350),
    maxMoveMs: read('mgMove', 5000),
    startHighMs: read('mgHigh', 20),
    minLeadMs: read('mgLead', 100),
  });
}

/**
 * Write server-side motion thresholds into the panel without stealing focus.
 *
 * @param {object} motion Motion dict with the four millisecond keys.
 * @returns {void}
 * @example fillMotionInputs(res.motion);
 */
function fillMotionInputs(motion) {
  if (!motion) return;
  for (const [id, [key]] of Object.entries(MOTION_FIELDS)) {
    const input = $(id);
    if (!input || document.activeElement === input || motion[key] == null) continue;
    input.value = String(Math.round(Number(motion[key])));
  }
}

/**
 * Read and validate the four motion thresholds from the panel.
 *
 * @returns {object} Dict keyed like the server JSON (``quiet_ms`` ...).
 * @throws {Error} When an input is not a non-negative number.
 * @example const values = readMotionInputs();
 */
function readMotionInputs() {
  const values = {};
  for (const [id, [key]] of Object.entries(MOTION_FIELDS)) {
    const value = Number($(id).value);
    if (!Number.isFinite(value) || value < 0) throw new Error(I18N.t('动作门控参数 {key} 不是有效数字', { key }));
    values[key] = value;
  }
  return values;
}

/**
 * One-line human summary used by the status note under the inputs.
 *
 * @param {object} motion Motion dict in milliseconds.
 * @returns {string} Readable Chinese summary.
 * @example describeMotion(res.motion);
 */
function describeMotion(motion) {
  if (!motion) return '—';
  return I18N.t('静止 {quiet} ms · 最长动作 {move} ms · 起始持续 {high} ms · 提前量 {lead} ms', {
    quiet: Number(motion.quiet_ms).toFixed(0),
    move: Number(motion.max_move_ms).toFixed(0),
    high: Number(motion.start_high_ms).toFixed(0),
    lead: Number(motion.min_lead_ms).toFixed(0),
  });
}

/**
 * Apply a config response: update state, inputs, the live gate and the note.
 *
 * @param {object} res Response carrying ``motion``/``motion_saved`` fields.
 * @returns {void}
 * @example applyMotionPayload(cfg);
 */
function applyMotionPayload(res) {
  if (!res || !res.motion) return;
  S.motionRes = res;
  S.motion = res.motion;
  fillMotionInputs(res.motion);
  applyMotionConfig();
  const note = $('motionNote');
  if (!note) return;
  const parts = [I18N.t('生效：{v}', { v: describeMotion(res.motion) })];
  if (res.motion_saved && JSON.stringify(res.motion_saved) === JSON.stringify(res.motion)) {
    parts.push(I18N.t('已永久保存'));
  } else if (res.motion_saved) {
    parts.push(I18N.t('已保存值：{v}', { v: describeMotion(res.motion_saved) }));
    parts.push(I18N.t('当前为临时值'));
  } else {
    parts.push(I18N.t('尚未永久保存（重启后回到初始值）'));
  }
  parts.push(I18N.t('文件：{p}', { p: res.motion_path || 'config/motion_thresholds.json' }));
  note.textContent = parts.join(I18N.t('；'));
}

/**
 * Send the panel values to the server, optionally writing the JSON file.
 *
 * @param {boolean} persist True for a permanent save, false for temporary.
 * @returns {Promise<void>} Resolves after the response is applied.
 * @example await pushMotion(true);
 */
async function pushMotion(persist) {
  const res = await postJSON('/api/live/config', { motion: readMotionInputs(), persist });
  if (!res.ok) throw new Error(res.error || I18N.t('动作门控更新失败'));
  applyMotionPayload(res);
  toast(I18N.t(persist ? '动作门控阈值已永久保存' : '动作门控阈值已临时应用'));
}

/**
 * Restore the initial motion thresholds from ``motion_thresholds.default.json``
 * and keep the restored values on disk.
 *
 * @returns {Promise<void>} Resolves after the response is applied.
 * @example await resetMotion();
 */
async function resetMotion() {
  const res = await postJSON('/api/live/config', { motion_reset: true, persist: true });
  if (!res.ok) throw new Error(res.error || I18N.t('恢复动作门控初始值失败'));
  applyMotionPayload(res);
  toast(I18N.t('已恢复动作门控初始值并保存'));
}

function scheduleConfig() {
  clearTimeout(S.configTimer);
  S.configTimer = setTimeout(applyConfig, 220);
}

async function applyConfig() {
  const step = Math.min(1.5, Math.max(0.05, Number($('stepInput').value) || 0.1));
  const threshold = Math.min(0.99, Math.max(0.1, Number($('confInput').value) || 0.55));
  const gravity = $('gravMode').value || 'auto';
  const windowNorm = $('windowNorm') ? $('windowNorm').checked : false;
  S.step = step;
  S.threshold = threshold;
  S.gravityMode = gravity;
  S.windowNorm = windowNorm;
  $('stepInput').value = step.toFixed(2);
  $('confInput').value = threshold.toFixed(2);
  updateStepLabels(step);
  try {
    const res = await postJSON('/api/live/config', {
      step_sec: step,
      threshold,
      gravity_by: gravity,
      window_norm: windowNorm,
    });
    if (!res.ok) throw new Error(res.error || I18N.t('配置失败'));
    toast(I18N.t('已应用：滑窗间隔 {step} s · 阈值 {thr} · 逐窗口归一化 {norm}', { step: step.toFixed(2), thr: threshold.toFixed(2), norm: I18N.t(windowNorm ? '开' : '关') }));
  } catch (err) {
    showError(I18N.t('配置失败：{msg}', { msg: err.message }));
  }
}

/* --------------------------- BLE connection --------------------------- */
function hasWebBluetooth() {
  return Boolean(navigator.bluetooth) && Boolean(window.isSecureContext);
}

function showServerBleBox(visible) {
  const box = $('serverBleBox');
  const note = $('bleModeNote');
  if (box) box.hidden = !visible;
  if (note) note.hidden = !visible;
  const button = $('connectBtn');
  if (visible && button) button.textContent = I18N.t('连接设备（服务端蓝牙）');
}

async function connectBLE() {
  if (S.connecting) return;
  clearError();
  if (!hasWebBluetooth()) return connectServerBLE();
  return connectWebBLE();
}

async function connectWebBLE() {
  if (S.connecting) return;
  clearError();
  if (!navigator.bluetooth) {
    return connectServerBLE();
  }
  if (!window.isSecureContext) {
    return connectServerBLE();
  }
  if (S.running) await stopAll(true);
  S.connecting = true;
  setButtons();
  renderDiag([I18N.t('正在打开蓝牙设备选择器…')], I18N.t('请在弹窗中选择 WT9011DCL-BT50'));

  try {
    const device = await navigator.bluetooth.requestDevice({
      acceptAllDevices: true,
      optionalServices: CANDIDATE_SERVICES,
    });
    S.device = device;
    device.addEventListener('gattserverdisconnected', onDisconnected);

    let server = null;
    for (let attempt = 1; attempt <= 2 && !server; attempt += 1) {
      try {
        server = await device.gatt.connect();
      } catch (err) {
        if (attempt === 2) throw err;
        renderDiag([I18N.t('第 {n} 次连接失败：{err}', { n: attempt, err: describeError(err) })], I18N.t('1 秒后自动重试…'));
        await sleep(1000);
      }
    }

    const found = await discover(server);
    renderDiag(found.rows, I18N.t('已连接 {name}，发现 {count} 个特征值', { name: device.name || I18N.t('(未命名设备)'), count: found.rows.length }));
    if (!found.notify) {
      showError(
        I18N.t('连上了设备，但没有找到可订阅的通知特征。请确认设备是 WT9011DCL-BT50（服务 FFE5 / 通知 FFE4），并把诊断面板内容发给我们。')
      );
      await disconnectGatt();
      return;
    }

    S.notifyChar = found.notify;
    S.writeChar = found.write;
    S.notifyUuid = found.notify.uuid;
    S.writeUuid = found.write ? found.write.uuid : '';
    S.notifyChar.addEventListener('characteristicvaluechanged', onNotify);

    try {
      await S.notifyChar.startNotifications();
    } catch (err) {
      showError(I18N.t('订阅通知失败：{err}', { err: describeError(err) }));
      await disconnectGatt();
      return;
    }

    S.mode = 'ble';
    S.session = makeSession();
    S.rateAnchor = null; S.arrivalHz = null; S.lastArrival = 0;
    S.raw = new Uint8Array(0);
    S.pending = null;
    S.bytes = 0;
    S.frames = 0;
    S.samples = 0;
    S.firstHex = '';
    S.tSynth = 0;
    S.lastNotifyAt = 0;
    S.rate = Number($('outRate').value) === 10 ? 200 : 100;
    S.rateEst = S.rate;
    S.out = [];
    S.wave = [];
    S.nWindows = 0;
    S.lastDetection = null;
    S.lastInterval = 0;
    S.paused = false;
    S.running = true;

    await resetServer();
    setButtons();
    updateStatus();
    pushLoop();

    diagNote(I18N.t('按 {rate} Hz 接收，未写入设备配置。', { rate: S.rate }));
    toast(I18N.t('蓝牙已连接，等待手指落桌并完成一次手势…'));
  } catch (err) {
    S.running = false;
    S.paused = false;
    S.mode = null;
    showError(describeError(err));
    await disconnectGatt();
  } finally {
    S.connecting = false;
    setButtons();
    updateStatus();
  }
}

/* --------------- server-side BLE (BWT901BLE5.0_python_sdk) --------------- */
async function connectServerBLE() {
  if (S.connecting) return;
  if (S.running) await stopAll(true);
  S.connecting = true;
  setButtons();
  const addressInput = $('bleAddress');
  const keywordInput = $('bleKeyword');
  const address = (addressInput ? addressInput.value : '').trim().toUpperCase();
  const keyword = (keywordInput && keywordInput.value.trim()) || 'WT';
  renderDiag(
    [
      I18N.t('连接方式：服务端蓝牙（BWT901BLE5.0_python_sdk / bleak）'),
      I18N.t('目标：{target}', { target: address || I18N.t('名称关键字 “{kw}”', { kw: keyword }) }),
      I18N.t('浏览器不支持 Web Bluetooth，改由 Python 服务端解析 0x55 0x61 数据帧。'),
    ],
    I18N.t('正在请求服务端连接…')
  );
  try {
    // A previous tab may still own the server-side session; take it over so
    // the connect button always works after a page reload / crash.
    await disconnectServer();
    const res = await postJSON('/api/ble/connect', {
      address: address || null,
      name_keyword: keyword,
      device_rate: Number($('outRate').value) === 10 ? 200 : 100,
      model_id: $('raceModel').value,
      step_sec: Number($('stepInput').value) || S.step,
      threshold: Number($('confInput').value) || S.threshold,
      gravity_by: $('gravMode').value || 'auto',
    });
    if (res.sdk_available === false) {
      throw new Error(I18N.t('服务端缺少蓝牙依赖：{err}（pip install bleak）', { err: res.sdk_error || I18N.t('bleak 未安装') }));
    }
    if (!res.ok) throw new Error(res.error || I18N.t('服务端蓝牙连接失败'));

    S.mode = 'srv';
    S.session = res.session || makeSession();
    S.running = true;
    S.paused = false;
    S.device = null;
    S.notifyChar = null;
    S.writeChar = null;
    S.notifyUuid = '';
    S.writeUuid = '';
    S.rate = Number($('outRate').value) === 10 ? 200 : 100;
    S.rateEst = S.rate;
    S.out = [];
    S.wave = [];
    S.frames = 0;
    S.samples = 0;
    S.firstHex = '';
    S.tSynth = 0;
    S.server = {
      connected: false,
      state: res.state || 'scanning',
      name: '',
      address,
      message: '',
      cursor: 0,
      waveT: 0,
      errorShown: '',
      mtu: res.mtu || null,
      paused: false,
    };
    clearError();
    setButtons();
    updateStatus();
    toast(I18N.t('已启动服务端蓝牙，正在扫描/连接设备…'));
    serverPollLoop(S.session);
  } catch (err) {
    S.running = false;
    S.mode = null;
    S.server = null;
    showError(I18N.t('服务端蓝牙连接失败：{msg}', { msg: err.message }));
  } finally {
    S.connecting = false;
    setButtons();
    updateStatus();
  }
}

async function serverPollLoop(generation) {
  while (S.running && S.mode === 'srv' && S.session === generation) {
    try {
      const modelEpoch = S.modelEpoch;
      const query = new URLSearchParams({
        session: generation,
        cursor: String((S.server && S.server.cursor) || 0),
        since_t: String((S.server && S.server.waveT) || 0),
      });
      const res = await fetch(`/api/ble/poll?${query.toString()}`);
      const data = await res.json();
      if (!res.ok || data.ok === false) throw new Error(data.error || I18N.t('服务端轮询失败'));
      if (S.session !== generation || !S.running || S.mode !== 'srv') return;
      if (modelEpoch !== S.modelEpoch) continue;
      const fatal = applyServerPoll(data);
      if (fatal) return;
    } catch (err) {
      showError(I18N.t('服务端蓝牙轮询失败：{msg}', { msg: err.message }));
      await sleep(600);
    }
    await sleep(S.paused ? 500 : 220);
  }
}

function applyServerPoll(data) {
  if (!S.server) return false;
  if (data.session && S.session && data.session !== S.session) {
    showError(I18N.t('服务端蓝牙会话已被其他页面接管。'));
    S.running = false;
    S.mode = null;
    S.server = null;
    setButtons();
    updateStatus();
    return true;
  }
  const srv = S.server;
  const wasConnected = srv.connected;
  srv.connected = Boolean(data.connected);
  srv.state = data.state || srv.state;
  if (data.name) srv.name = data.name;
  if (data.address) srv.address = data.address;
  if (data.mtu != null) srv.mtu = data.mtu;
  if (typeof data.paused === 'boolean') srv.paused = data.paused;
  if (data.message) srv.message = data.message;
  if (typeof data.frames === 'number') S.frames = data.frames;
  if (typeof data.samples === 'number') S.samples = data.samples;
  if (typeof data.next_cursor === 'number') srv.cursor = data.next_cursor;
  if (typeof data.wave_t === 'number') srv.waveT = data.wave_t;

  const engine = data.engine;
  if (engine) {
    if (engine.measured_rate != null) S.rateEst = Number(engine.measured_rate);
    else if (data.device_rate) S.rateEst = Number(data.device_rate);
    updateServerStats(engine);
    if (typeof engine.windows === 'number') S.nWindows = engine.windows;
  }
  // The engine status carries the two mode switches, so the browser gate can
  // follow gate_enabled/window_enabled changes made from the config panel.
  syncMotionGate(engine);

  for (const sample of data.wave || []) {
    recorder.sample(sample);
    S.wave.push({ t: sample.t, a: sample.a, g: sample.g, ang: sample.ang || null });
    feedMotionGate(sample.t, sample.a, sample.g);
  }
  if (S.wave.length) {
    const end = S.wave[S.wave.length - 1].t;
    while (S.wave.length && S.wave[0].t < end - 2400) S.wave.shift();
  }

  if(srv.connected&&!S.paused)recorder.reply('正常');
  for (const det of srv.connected&&!S.paused ? (data.detections || []) : []) {
    receiveDetection(det);
  }

  if (srv.connected && !wasConnected) {
    clearError();
    toast(I18N.t('服务端蓝牙已连接，等待手指落桌并完成一次手势…'));
    diagNote(I18N.t('已连接 {name}（服务端 SDK 解析 0x55 0x61）。', { name: srv.name || srv.address || I18N.t('WT 设备') }));
  }
  if (!srv.connected && wasConnected) {
    recorder.stop('连接已断开');
    race.reset(); S.lastEvent=null; $('raceDiag').textContent=I18N.t('等待识别结果');
    diagNote(I18N.t('服务端蓝牙链路已断开，SDK 正在自动重连…'));
  }

  updateStatus();
  setButtons();

  if (srv.state === 'error') {
    const message = srv.message || I18N.t('服务端蓝牙连接失败');
    if (srv.errorShown !== message) {
      srv.errorShown = message;
      showError(I18N.t('服务端蓝牙：{msg}', { msg: message }));
    }
    stopAll(false).catch(() => {});
    return true;
  }
  return false;
}

async function disconnectServer() {
  try {
    await postJSON('/api/ble/disconnect', {});
  } catch (err) {
    /* server may already be gone */
  }
}

async function discover(server) {
  const rows = [];
  let services = [];
  try {
    services = await server.getPrimaryServices();
  } catch (err) {
    rows.push(I18N.t('枚举服务失败：{err}（将改用已知 UUID 逐个尝试）', { err: err.name || err }));
  }

  const notifyCandidates = [];
  const writeCandidates = [];
  for (const svc of services) {
    let chars = [];
    try {
      chars = await svc.getCharacteristics();
    } catch (err) {
      rows.push(I18N.t('{uuid}：枚举特征失败（{err}）', { uuid: shortUuid(svc.uuid), err: err.name || err }));
      continue;
    }
    for (const ch of chars) {
      const p = ch.properties || {};
      const props = [
        p.notify ? 'notify' : '',
        p.indicate ? 'indicate' : '',
        p.read ? 'read' : '',
        p.write ? 'write' : '',
        p.writeWithoutResponse ? 'writeNoResp' : '',
      ]
        .filter(Boolean)
        .join(',');
      rows.push(`${shortUuid(svc.uuid)} / ${shortUuid(ch.uuid)}  ${props || '—'}`);
      if (p.notify || p.indicate) {
        notifyCandidates.push({ ch, svc, score: scoreNotify(svc.uuid, ch.uuid, p) });
      }
      if (p.write || p.writeWithoutResponse) {
        writeCandidates.push({ ch, svc, score: scoreWrite(svc.uuid, ch.uuid, p) });
      }
    }
  }

  notifyCandidates.sort((a, b) => b.score - a.score);
  writeCandidates.sort((a, b) => b.score - a.score);
  let notify = notifyCandidates.length && notifyCandidates[0].score > 0
    ? notifyCandidates[0].ch
    : null;
  let write = writeCandidates.length && writeCandidates[0].score > 0
    ? writeCandidates[0].ch
    : null;

  if (!notify || !write) {
    for (const spec of KNOWN_CHARS) {
      if (notify && write) break;
      let svc = services.find((s) => String(s.uuid).toLowerCase() === spec.service);
      if (!svc) {
        try {
          svc = await server.getPrimaryService(spec.service);
        } catch (err) {
          continue;
        }
      }
      if (!notify && spec.notify) {
        try {
          const ch = await svc.getCharacteristic(spec.notify);
          if (ch.properties.notify || ch.properties.indicate) {
            notify = ch;
            rows.push(I18N.t('{svc}：按已知 UUID 取到通知特征 {chr}', { svc: shortUuid(spec.service), chr: shortUuid(spec.notify) }));
          }
        } catch (err) {
          /* try the next known layout */
        }
      }
      if (!write && spec.write) {
        try {
          write = await svc.getCharacteristic(spec.write);
          rows.push(I18N.t('{svc}：按已知 UUID 取到写入特征 {chr}', { svc: shortUuid(spec.service), chr: shortUuid(spec.write) }));
        } catch (err) {
          /* device may be receive-only */
        }
      }
    }
  }

  return { notify, write, rows, services };
}

function isDataService(serviceUuid) {
  const su = String(serviceUuid).toLowerCase();
  return [
    '0000ffe5',
    '0000ffe0',
    '0000fff0',
    '0000ff00',
    '0000fee0',
    '6e400001',
    '49535343',
  ].some((prefix) => su.startsWith(prefix));
}

function scoreNotify(serviceUuid, charUuid, props) {
  const su = String(serviceUuid).toLowerCase();
  const cu = String(charUuid).toLowerCase();
  // Battery / device-information services also expose notify characteristics;
  // never let those be mistaken for the 0x55 IMU stream.
  if (!isDataService(su) && !cu.startsWith('0000ffe4') && !cu.startsWith('0000ffe1') && !cu.startsWith('6e400003')) {
    return -1000;
  }
  let score = 0;
  if (su.startsWith('0000ffe5')) score += 20;
  if (cu.startsWith('0000ffe4')) score += 12;
  if (cu.startsWith('0000ffe1')) score += 4;
  if (props.notify) score += 3;
  if (props.indicate) score += 1;
  return score;
}

function scoreWrite(serviceUuid, charUuid, props) {
  const su = String(serviceUuid).toLowerCase();
  const cu = String(charUuid).toLowerCase();
  if (!isDataService(su) && !cu.startsWith('0000ffe9') && !cu.startsWith('0000ffe1') && !cu.startsWith('6e400002')) {
    return -1000;
  }
  let score = 0;
  if (su.startsWith('0000ffe5')) score += 20;
  if (cu.startsWith('0000ffe9')) score += 12;
  if (cu.startsWith('0000ffe1')) score += 4;
  if (props.write) score += 3;
  if (props.writeWithoutResponse) score += 2;
  return score;
}

function onDisconnected() {
  if (S.disconnecting) return;
  toast(I18N.t('设备已断开，请重新连接。'));
  stopAll(false);
}

async function disconnectGatt() {
  S.disconnecting = true;
  try {
    if (S.notifyChar) {
      try {
        await S.notifyChar.stopNotifications();
      } catch (err) {
        /* already disconnected */
      }
    }
    if (S.device && S.device.gatt && S.device.gatt.connected) {
      S.device.gatt.disconnect();
    }
  } finally {
    S.disconnecting = false;
    S.notifyChar = null;
    S.writeChar = null;
  }
}

/* ------------------------------ frames ------------------------------ */
function le16(frame, offset) {
  const value = frame[offset] | (frame[offset + 1] << 8);
  return value >= 32768 ? value - 65536 : value;
}

function sumOk(frame) {
  let sum = 0;
  for (let i = 0; i < frame.length - 1; i += 1) sum = (sum + frame[i]) & 0xff;
  return sum === frame[frame.length - 1];
}

function onNotify(event) {
  if (!S.running) return;
  const arrival = performance.now();
  if (S.lastArrival && arrival - S.lastArrival > 500) {
    S.tSynth += arrival - S.lastArrival;
    S.raw = new Uint8Array(0);
    S.pending = null;
    S.rateAnchor = null;
  }
  S.lastArrival = arrival;
  const view = event.target.value;
  const chunk = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
  S.bytes += chunk.length;
  if (!S.firstHex) {
    S.firstHex = Array.from(chunk.slice(0, 48))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join(' ');
    diagNote(I18N.t('首包字节：{hex}', { hex: S.firstHex }));
  }
  const merged = new Uint8Array(S.raw.length + chunk.length);
  merged.set(S.raw, 0);
  merged.set(chunk, S.raw.length);
  S.raw = merged;
  const emitted = parseBuffer();
  if (emitted > 0) {
    const now = performance.now();
    // Estimate over a second instead of treating each BLE burst as a clock.
    if (!S.rateAnchor || now - S.lastNotifyAt > 500) {
      S.rateAnchor = {t: now, n: S.samples};
    } else if (now - S.rateAnchor.t >= 1000) {
      const hz = 1000 * (S.samples - S.rateAnchor.n) / (now - S.rateAnchor.t);
      if (hz >= 75 && hz <= 235) S.rateEst = hz >= 150 ? 200 : 100;
      S.arrivalHz = hz;
      S.rateAnchor = {t: now, n: S.samples};
    }
    S.lastNotifyAt = now;
  }
  updateStatus();
}

function parseBuffer() {
  const buffer = S.raw;
  let index = 0;
  let emitted = 0;
  while (index < buffer.length) {
    if (buffer[index] !== 0x55) {
      index += 1;
      continue;
    }
    if (index + 1 >= buffer.length) break;
    const type = buffer[index + 1];
    const length = FRAME_LEN[type];
    if (!length) {
      index += 1;
      continue;
    }
    if (index + length > buffer.length) break;
    const frame = buffer.subarray(index, index + length);
    if (type !== 0x61 && !sumOk(frame)) {
      index += 1;
      continue;
    }
    emitted += handleFrame(frame);
    S.frames += 1;
    index += length;
  }
  S.raw = buffer.slice(index);
  if (S.raw.length > 8192) S.raw = S.raw.slice(-1024);
  return emitted;
}

function handleFrame(frame) {
  const type = frame[1];
  const accScale = Number($('accRange').value) / 32768;
  const gyroScale = Number($('gyroRange').value) / 32768;
  const angleScale = 180 / 32768;

  if (type === 0x61) {
    emitSample(
      [le16(frame, 2) * accScale, le16(frame, 4) * accScale, le16(frame, 6) * accScale],
      [le16(frame, 8) * gyroScale, le16(frame, 10) * gyroScale, le16(frame, 12) * gyroScale],
      [le16(frame, 14) * angleScale, le16(frame, 16) * angleScale, le16(frame, 18) * angleScale]
    );
    return 1;
  }

  const now = performance.now();
  if (!S.pending) S.pending = { a: null, g: null, ang: null, aAt: 0, gAt: 0, angAt: 0 };
  if (type === 0x51) {
    clearTimeout(S.pendingTimer);
    S.pendingTimer = null;
    if (S.pending.a) flushPending(true);
    S.pending.a = [le16(frame, 2) * accScale, le16(frame, 4) * accScale, le16(frame, 6) * accScale];
    S.pending.aAt = now;
    if (S.pending.g) {
      S.pendingTimer = setTimeout(() => flushPending(true), 18);
    }
  } else if (type === 0x52) {
    clearTimeout(S.pendingTimer);
    S.pending.g = [le16(frame, 2) * gyroScale, le16(frame, 4) * gyroScale, le16(frame, 6) * gyroScale];
    S.pending.gAt = now;
    S.pendingTimer = setTimeout(() => flushPending(true), 18);
  } else if (type === 0x53) {
    S.pending.ang = [le16(frame, 2) * angleScale, le16(frame, 4) * angleScale, le16(frame, 6) * angleScale];
    S.pending.angAt = now;
    return flushPending(false);
  }
  return 0;
}

function flushPending(force) {
  clearTimeout(S.pendingTimer);
  S.pendingTimer = null;
  const pending = S.pending;
  if (!pending) return 0;
  if (!pending.a || !pending.g) {
    // Incomplete triplet: a late 0x51/0x52 may still complete it, so only a
    // forced flush (timeout / next sample) is allowed to discard it.
    if (force) S.pending = null;
    return 0;
  }
  if (Math.abs(pending.aAt - pending.gAt) > 120) {
    if (force) S.pending = null;
    return 0;
  }
  const angle =
    pending.ang && Math.abs(pending.angAt - pending.aAt) < 120 ? pending.ang : null;
  S.pending = null;
  emitSample(pending.a, pending.g, angle);
  return 1;
}

function emitSample(acc, gyro, angle) {
  if (!S.running || S.paused) return;
  S.tSynth += 1000 / S.rateEst;
  const sample = { t: S.tSynth, a: acc, g: gyro, ang: angle };
  recorder.sample(sample);
  S.out.push(sample);
  S.wave.push(sample);
  feedMotionGate(sample.t, acc, gyro);
  S.samples += 1;
  const cut = sample.t - 2200;
  while (S.wave.length && S.wave[0].t < cut) S.wave.shift();
  if (S.out.length > 600) S.out.splice(0, S.out.length - 600);
}

/* ------------------------------ push loop ------------------------------ */
async function pushLoop() { const generation=S.session;
  while (S.running && S.session===generation) {
    if (S.paused || !S.out.length) {
      await sleep(60);
      continue;
    }
    const batch = S.out.splice(0, 80);
    const payload = {
      model_id: $("raceModel").value,
      samples: batch.map((s) => [...s.a, ...s.g, ...(s.ang || [null, null, null])]),
      times: batch.map((s) => s.t),
      device_rate: S.rateEst,
      session: S.session,
    };
    const started = performance.now();
    try {
      const res = await postJSON('/api/live/push', payload);
      S.lastInterval = performance.now() - started;
      if (!res.ok) throw new Error(res.error || I18N.t('服务端返回错误'));
      if (!S.running || S.session!==generation) return;
      if(res.stale){
        recorder.reply('会话已失效');
        showError(I18N.t('另一页面已接管识别服务。请关闭重复页面，断开并重新连接。'));
        S.lostSession=true;
        try {await stopAll(true);} finally {S.lostSession=false;}
        return;
      }
      if (!S.paused) render(res);
    } catch (err) {
      if (!S.running || S.session!==generation) return;
      recorder.reply('推送出错');
      showError(I18N.t('实时推送失败：{msg}', { msg: err.message }));
      await sleep(400);
    }
    if (S.out.length > 900) S.out.splice(0, S.out.length - 900);
    await sleep(18);
  }
}

async function postJSON(path, body) {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const text = await response.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch (err) {
    throw new Error(I18N.t('服务端返回了非 JSON 响应（HTTP {status}）', { status: response.status }));
  }
  if (!response.ok && data.error) throw new Error(data.error);
  return data;
}

async function resetServer() { race.reset(); S.lastEvent=null; $('raceDiag').textContent=I18N.t('等待识别结果');
  const res = await postJSON('/api/live/reset', {
    step_sec: Number($('stepInput').value) || S.step,
    threshold: Number($('confInput').value) || S.threshold,
    session: S.session,
  });
  if (!res.ok) throw new Error(res.error || I18N.t('重置实时缓冲失败'));
  S.nWindows = 0;
  S.lastDetection = null;
  $('winStat').textContent = '0';
  $('winBadge').textContent = I18N.t('等待手指落桌');
  $('resultHint').textContent = I18N.t(res.gate_message || '等待手指落桌；完整手势结束后才会分类。');
}

async function pollStatus() {
  if (!S.running || S.mode === 'srv') return;
  try {
    const res = await fetch('/api/live/status');
    const data = await res.json();
    if (data.ok && S.running && S.mode!=='srv' && !S.lostSession) updateServerStats(data);
  } catch (err) {
    /* push loop will surface errors */
  }
}

/* ------------------------------ rendering ------------------------------ */
function render(res) {
  if (!res || !res.ok) return;
  recorder.reply('正常');
  clearError();
  syncMotionGate(res);
  for(const d of res.detections||[])receiveDetection(d);
  updateServerStats(res);
}

function updateServerStats(res) {
  const sliding = res.gate_enabled === false;
  if ($('winLabel')) {
    $('winLabel').textContent = I18N.t(sliding ? '已识别窗口' : '已完成手势');
  }
  const completed = Number(
    sliding ? (res.windows ?? 0) : (res.gesture_count ?? res.windows ?? S.nWindows));
  if (Number.isFinite(completed)) {
    S.nWindows = completed;
    $('winStat').textContent = String(completed);
  }
  const rate = S.mode === 'ble' ? S.arrivalHz : (res.measured_rate ?? S.rateEst);
  $('fsStat').textContent = rate == null ? '—' : `${Number(rate).toFixed(1)} Hz`;
  $('rateInfo').textContent =
    rate == null
      ? I18N.t('本地估计 {hz} Hz', { hz: S.rateEst.toFixed(1) })
      : I18N.t('{hz} Hz（本地 {local}）', { hz: Number(rate).toFixed(1), local: S.rateEst.toFixed(1) });
  $('rateInfo').style.color = rate != null && Math.abs(Number(rate) - S.rate) > 0.15 * S.rate ? 'var(--warn)' : '';
  $('stepStat').textContent = `${Number(res.config?.window_sec ?? 2).toFixed(2)} s`;
  $('bufInfo').textContent =
    res.buffered_seconds != null ? `${Number(res.buffered_seconds).toFixed(2)} s` : '—';
  $('nextInfo').textContent =
    res.next_window_in_ms != null ? `${Math.round(Number(res.next_window_in_ms))} ms` : '—';

  const gateLabels = {
    wait_release: '动作超时，请静止后重试',
    waiting_contact: '等待手指落桌',
    confirming_start: '确认接触中',
    active: '动作进行中',
    settling: '抬指已确认 · 等待分类',
    gate_only: '门控开启 · 固定窗口',
    disabled: '门控已关闭',
  };
  if (res.gate_state) {
    const gateLabel = I18N.t(gateLabels[res.gate_state] || res.gate_state);
    $('gateInfo').textContent = gateLabel;
    $('pendingGestureInfo').textContent = String(res.pending_gestures ?? 0);
    $('gateRejectedInfo').textContent = String(res.rejected_impacts ?? 0);
    $('liftRejectedInfo').textContent = String(res.rejected_lifts ?? 0);
    $('invalidGestureInfo').textContent = String(res.gate_rejected ?? 0);
    $('resultHint').textContent = I18N.t(res.gate_message || gateLabel);
    $('winBadge').textContent = gateLabel;
    $('winBadge').className =
      res.gate_state === 'active' || res.gate_state === 'settling'
        ? 'pill pill-live'
        : 'pill';
  } else if (res.windows > 0) {
    $('winBadge').textContent = I18N.t('已完成 {n} 个手势', { n: res.windows });
    $('winBadge').className = 'pill pill-live';
  }
  if (res.last) {
    $('latStat').textContent = `${Number(res.last.latency_ms).toFixed(1)} ms`;
  }
}

function receiveDetection(det){
  const key=det.seq??det.gesture_index;
  if(key!=null && S.lastEvent!=null && key<=S.lastEvent)return;
  if(key!=null)S.lastEvent=key;
  const ev=recorder.detection(det);
  let outcome='动画异常';
  try {outcome=race.detect(det);}
  catch(err){showError(I18N.t('赛车渲染失败：{msg}', { msg: err.message }));}
  recorder.feedback(ev,outcome);
  const diag=$('raceDiag');
  diag.classList.toggle('warn',outcome!=='动画已启动');
  diag.textContent=I18N.t('{name} · {conf}%　阈值 {thr}%　{outcome}', {
    name: I18N.t(gestureNames[det.predicted_MovementId]||'未知'),
    conf: (100*det.confidence).toFixed(1),
    thr: (100*(det.threshold??S.threshold)).toFixed(0),
    outcome: I18N.t(outcome),
  });
  showDetection(det);
  addLogRow(det);
}
function showDetection(det) {
  S.lastDetection = det;
  const cls = $('curClass');
  const meta = $('curMeta');
  cls.classList.remove('idle', 'warn');
  if (det.is_gesture) {
    cls.textContent = I18N.t(gestureNames[det.predicted_MovementId]);
    cls.classList.remove('idle');
  } else {
    cls.textContent = I18N.t('无明显手势');
    cls.classList.add('idle');
  }
  const coverage = Number(det.samples_in_window || 0);
  const gestureStart = Number(det.gesture_start_s ?? det.window_start_s);
  const gestureEnd = Number(det.gesture_end_s ?? det.window_end_s);
  const gestureDuration = Number(det.gesture_duration_s ?? det.active_duration_s ?? 0);
  meta.textContent = I18N.t('置信度 {conf}% · MovementId {id} · 完整手势 {gs}–{ge} s · 分类窗口 {ws}–{we} s · 覆盖 {cov} 个样本 · 推理 {lat} ms', {
    conf: (100*det.confidence).toFixed(1),
    id: det.predicted_MovementId,
    gs: gestureStart.toFixed(2),
    ge: gestureEnd.toFixed(2),
    ws: det.window_start_s.toFixed(2),
    we: det.window_end_s.toFixed(2),
    cov: coverage,
    lat: Number(det.latency_ms).toFixed(1),
  });
  $('resultHint').textContent =
    det.window_mode === 'slide_vote'
      ? I18N.t('滑窗投票：{n} 个 2 s 窗口，加权票占比 {share}%，动作时长 {dur} s。', { n: det.slide_count, share: (Number(det.slide_vote_share || 0) * 100).toFixed(0), dur: gestureDuration.toFixed(2) })
      : det.sliding_window
        ? I18N.t('滑窗识别：{gs}–{ge} s，动作时长 {dur} s。', { gs: gestureStart.toFixed(2), ge: gestureEnd.toFixed(2), dur: gestureDuration.toFixed(2) })
        : I18N.t('第 {n} 次完整手势已通过落桌和抬指检测，动作时长 {dur} s。', { n: det.gesture_index || S.nWindows, dur: gestureDuration.toFixed(2) });
  $('latStat').textContent = `${Number(det.latency_ms).toFixed(1)} ms`;
  $('winBadge').textContent = det.sliding_window
    ? I18N.t('已识别窗口 {n}', { n: S.nWindows })
    : I18N.t('已完成手势 {n}', { n: S.nWindows });
  $('winBadge').className = 'pill pill-live';

  $('top3').innerHTML = (det.top3 || [])
    .map(
      (item, index) => `
      <div class="prob-row">
        <span>${I18N.t(gestureNames[item.movement_id] || `MovementId ${item.movement_id}`)}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${Math.max(1, item.probability * 100).toFixed(1)}%"></div></div>
        <span class="prob-val">${(item.probability * 100).toFixed(1)}%</span>
      </div>`
    )
    .join('');

  const grav = I18N.t(det.gravity_by === 'angle' ? '姿态角（Roll/Pitch/Yaw）' : '低通估计（无角度帧）');
  $('gravInfo').textContent = grav;
  $('activeInfo').textContent = I18N.t('{dur} s（{pct}%）', { dur: Number(det.active_duration_s).toFixed(2), pct: (Number(det.active_ratio) * 100).toFixed(0) });
  $('accInfo').textContent = `${Number(det.acc_mag_peak).toFixed(2)} g`;
  $('gyroInfo').textContent = `${Number(det.gyro_mag_peak).toFixed(0)} °/s`;
}

function addLogRow(det) {
  const box = $('logList');
  if (box.firstElementChild && box.firstElementChild.className === 'log-empty') box.innerHTML = '';
  const row = document.createElement('div');
  row.className = 'live-log-row';
  const clock = new Date().toLocaleTimeString(I18N.lang || 'zh-CN', { hour12: false });
  const low = det.is_gesture ? '' : 'low';
  const className = I18N.t(gestureNames[det.predicted_MovementId] || `MovementId ${det.predicted_MovementId}`);
  row.innerHTML = `
    <span class="tm">${clock}</span>
    <span class="cl ${low}">${det.is_gesture ? className : I18N.t('动作不明确（top1 {name}）', { name: className })}</span>
    <span class="cf">${(det.confidence * 100).toFixed(1)}% · ${Number(det.gesture_duration_s || 0).toFixed(2)}s</span>
    <span class="gr">${det.window_mode === 'slide_vote' ? I18N.t('滑窗投票 ×{n}', { n: det.slide_count }) : (det.sliding_window ? I18N.t('固定滑窗') : I18N.t('落桌 + 抬指通过'))}</span>`;
  box.prepend(row);
  while (box.children.length > 80) box.removeChild(box.lastChild);
}

function updateStatus() {
  $('frameInfo').textContent = `${S.frames} / ${S.samples}`;
  if (S.mode === 'sim') {
    $('devName').textContent = I18N.t('模拟数据（无设备）');
    $('charInfo').textContent = '—';
    $('bleDot').className = 'dot on';
    $('bleText').textContent = I18N.t('模拟数据中');
    $('bleBadge').textContent = I18N.t('模拟模式');
    $('bleBadge').className = 'pill pill-live';
    return;
  }
  if (S.mode === 'srv') {
    const srv = S.server || {};
    const scanning = srv.state === 'scanning' || srv.state === 'starting';
    const connecting = srv.state === 'connecting';
    const on = S.running && srv.connected;
    $('devName').textContent = srv.name || srv.address || I18N.t('服务端蓝牙');
    $('charInfo').textContent = srv.mtu ? `SDK · FFE4 / FFE9 · MTU ${srv.mtu}` : 'SDK · FFE4 / FFE9';
    $('bleDot').className = on ? 'dot on' : 'dot';
    $('bleText').textContent = on
      ? S.paused
        ? I18N.t('已暂停')
        : I18N.t('服务端蓝牙已连接')
      : scanning
        ? I18N.t('正在扫描设备…')
        : connecting
          ? I18N.t('正在连接设备…')
          : I18N.t('服务端蓝牙未连接');
    $('bleBadge').textContent = on
      ? S.paused
        ? I18N.t('已暂停')
        : I18N.t('服务端蓝牙')
      : scanning || connecting
        ? I18N.t('连接中')
        : I18N.t('未连接');
    $('bleBadge').className = on
      ? S.paused
        ? 'pill pill-live warn'
        : 'pill pill-live'
      : 'pill pill-live off';
    return;
  }
  $('devName').textContent = S.device ? S.device.name || I18N.t('WT 设备') : '—';
  $('charInfo').textContent =
    S.notifyUuid || S.writeUuid
      ? `${shortUuid(S.notifyUuid) || '—'} / ${shortUuid(S.writeUuid) || '—'}`
      : '—';
  if (S.running) {
    $('bleDot').className = 'dot on';
    $('bleText').textContent = S.paused ? I18N.t('已暂停') : I18N.t('蓝牙已连接');
    $('bleBadge').textContent = S.paused ? I18N.t('已暂停') : I18N.t('已连接');
    $('bleBadge').className = S.paused ? 'pill pill-live warn' : 'pill pill-live';
  } else {
    $('bleDot').className = 'dot';
    $('bleText').textContent = I18N.t('蓝牙未连接');
    $('bleBadge').textContent = I18N.t('未连接');
    $('bleBadge').className = 'pill pill-live off';
  }
}

function setButtons() {
  const webReadWrite = S.mode === 'ble' && !!S.writeChar;
  const serverReadWrite = S.mode === 'srv' && !!S.server && !!S.server.connected;
  $('connectBtn').disabled = S.running || S.connecting;
  $('simBtn').disabled = S.running || S.connecting;
  $('rateBtn').disabled = !(webReadWrite || serverReadWrite);
  $('saveBtn').disabled = !(webReadWrite || serverReadWrite);
  $('pauseBtn').disabled = !S.running;
  $('stopBtn').disabled = !S.running;
  $('pauseBtn').textContent = I18N.t(S.paused ? '继续' : '暂停');
}

/* ------------------------------ waveform ------------------------------ */
function gravityBody(angle) {
  // Keep the simulator's gravity projection identical to the server-side
  // rpy_to_rotation() used by live_features.py and gesture_detector.py.
  const r = angle[0] * DEG2RAD;
  const p = angle[1] * DEG2RAD;
  const cr = Math.cos(r);
  const sr = Math.sin(r);
  const cp = Math.cos(p);
  const sp = Math.sin(p);
  return [-sp, cp * sr, cp * cr];
}

function linearAcc(sample) {
  if (!sample.ang) return sample.a;
  const gb = gravityBody(sample.ang);
  return [sample.a[0] - gb[0], sample.a[1] - gb[1], sample.a[2] - gb[2]];
}

function draw(){drawTelemetry(false);drawTelemetry(true);}
function drawTelemetry(gyroChart) {
  const canvas = $(gyroChart?"gyroWave":"wave");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  ctx.strokeStyle = '#172338';
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k += 1) {
    const y = 12 + ((height - 24) * k) / 4;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  const data = S.wave;
  if (data.length < 3) {
    ctx.fillStyle = '#6b7ba3';
    ctx.font = '13px "Microsoft YaHei", sans-serif';
    ctx.fillText(I18N.t('等待数据…'), 14, height / 2);
    $('waveMeta').textContent = I18N.t('等待数据…');
    return;
  }

  const end = data[data.length - 1].t;
  const start = end - 2000;
  const visible = data.filter((s) => s.t >= start);
  const lin = visible.map(linearAcc);
  let accPeak = 0.4;
  let gyroPeak = 40;
  for (const v of lin) accPeak = Math.max(accPeak, ...v.map(Math.abs));
  for (const s of visible) gyroPeak = Math.max(gyroPeak, ...s.g.map(Math.abs));
  const accScale = Math.min(8, Math.ceil(accPeak * 1.15 * 2) / 2);
  const gyroScale = Math.min(1200, Math.ceil(gyroPeak * 1.15 / 50) * 50);

  const yOf = (value, scale) =>
    height / 2 - Math.max(-1.2, Math.min(1.2, value / scale)) * (height / 2 - 14);

  const series = [
    { values: lin.map((v) => v[0]), scale: accScale, color: '#5eead4', dash: [] },
    { values: lin.map((v) => v[1]), scale: accScale, color: '#38bdf8', dash: [] },
    { values: lin.map((v) => v[2]), scale: accScale, color: '#fbbf24', dash: [] },
    { values: visible.map((s) => s.g[0]), scale: gyroScale, color: '#5eead4', dash: [4, 3] },
    { values: visible.map((s) => s.g[1]), scale: gyroScale, color: '#38bdf8', dash: [4, 3] },
    { values: visible.map((s) => s.g[2]), scale: gyroScale, color: '#fbbf24', dash: [4, 3] },
  ];

  for (const s of (gyroChart?series.slice(3):series.slice(0,3))) {
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash(s.dash);
    s.values.forEach((value, index) => {
      const x = ((visible[index].t - start) / 2000) * width;
      const y = yOf(value, s.scale);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
  ctx.setLineDash([]);

  const grav = I18N.t(S.lastDetection
    ? S.lastDetection.gravity_by === 'angle'
      ? '姿态角'
      : '低通'
    : S.mode === 'sim'
      ? '仿真姿态角'
      : '等待手指落桌');
  $('waveMeta').textContent = I18N.t('线性加速度 ±{acc} g（实线）· 角速度 ±{gyro} °/s（虚线）· 去重力：{grav} · 本地估计 {hz} Hz', {
    acc: accScale.toFixed(1),
    gyro: gyroScale.toFixed(0),
    grav,
    hz: S.rateEst.toFixed(1),
  });
}

/* ------------------------------ commands ------------------------------ */
async function writeCommand(bytes, label) {
  if (!S.writeChar) throw new Error(I18N.t('设备的写入特征不可用'));
  const data = new Uint8Array(bytes);
  const props = S.writeChar.properties || {};
  if (props.writeWithoutResponse && S.writeChar.writeValueWithoutResponse) {
    await S.writeChar.writeValueWithoutResponse(data);
  } else if (S.writeChar.writeValueWithResponse) {
    await S.writeChar.writeValueWithResponse(data);
  } else if (S.writeChar.writeValue) {
    await S.writeChar.writeValue(data);
  } else {
    throw new Error(I18N.t('该特征不支持写入'));
  }
  diagNote(I18N.t('已发送 {label}：{hex}', { label, hex: hexBytes(data) }));
}

async function sendOutputRate(showToast) {
  const code = Number($('outRate').value) === 10 ? 0x0a : 0x09;
  const rate = code === 0x0a ? 200 : 100;
  if (S.mode === 'srv') {
    const res = await postJSON('/api/ble/command', { action: 'rate', value: rate });
    if (!res.ok) throw new Error(res.error || I18N.t('服务端指令失败'));
    S.rate = rate;
    S.rateEst = rate;
    diagNote(I18N.t('服务端已下发输出速率 {rate} Hz 指令。', { rate }));
    if (showToast) toast(I18N.t('服务端已发送 {rate} Hz 指令；建议再点“保存设置”。', { rate }));
    return;
  }
  // Official WitMotion BLE command: FF AA 03 <rate code> 00.
  await writeCommand([0xff, 0xaa, 0x03, code, 0x00], I18N.t('输出速率 {rate} Hz', { rate }));
  S.rate = rate;
  S.rateEst = rate;
  if (showToast) toast(I18N.t('已发送 {rate} Hz 指令；建议再点“保存设置”。', { rate }));
}

async function saveSettings() {
  if (S.mode === 'srv') {
    const res = await postJSON('/api/ble/command', { action: 'save' });
    if (!res.ok) throw new Error(res.error || I18N.t('服务端保存指令失败'));
    diagNote(I18N.t('服务端已下发保存设置指令。'));
    toast(I18N.t('已发送保存指令，必要时给传感器断电重启。'));
    return;
  }
  // Official WitMotion save command: FF AA 00 00 00.
  await writeCommand([0xff, 0xaa, 0x00, 0x00, 0x00], I18N.t('保存设置'));
  toast(I18N.t('已发送保存指令，必要时给传感器断电重启。'));
}

function hexBytes(bytes) {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, '0').toUpperCase())
    .join(' ');
}

/* ------------------------------ simulation ------------------------------ */
async function startSimulation() {
  try {
    if (S.running) await stopAll(true);
    clearError();
    S.mode = 'sim';
    S.session = makeSession();
    S.running = true;
    S.paused = false;
    S.device = null;
    S.notifyChar = null;
    S.writeChar = null;
    S.tSynth = 0;
    S.rate = 200;
    S.rateEst = 200;
    S.samples = 0;
    S.frames = 0;
    S.out = [];
    S.wave = [];
    S.nWindows = 0;
    S.lastDetection = null;
    S.simTime = 0;
    S.simPrevAng = [0, 0, 0];
    await resetServer();
    setButtons();
    updateStatus();
    renderDiag(
      [I18N.t('模拟模式：每 3 秒模拟一次落桌冲击、持续动作和抬指。'), I18N.t('只有完整通过起止门控后才会送入 ResNet 分类。')],
      I18N.t('无需硬件即可验证手指起止门控')
    );
    S.simTimer = setInterval(simTick, 20);
    pushLoop();
    toast(I18N.t('模拟数据已启动，等待模拟手势完成落桌和抬指…'));
  } catch (err) {
    showError(I18N.t('启动模拟失败：{msg}', { msg: err.message }));
    S.running = false;
    S.mode = null;
    setButtons();
  }
}

function simTick() {
  if (!S.running || S.mode !== 'sim' || S.paused) return;
  const dt = 0.005;
  for (let k = 0; k < 4; k += 1) {
    const t = S.simTime;
    S.simTime += dt;
    const phase = t % 3.0;
    const drawing = phase >= 0.5 && phase < 1.4;
    const u = drawing ? (phase - 0.5) / 0.9 : 0;
    const env = drawing ? 0.35 + 0.65 * Math.sin(Math.PI * u) ** 2 : 0;
    const ang = [
      18 * env * Math.sin(2 * Math.PI * 1.3 * (t - 0.5)),
      12 * env * Math.cos(2 * Math.PI * 1.0 * (t - 0.5)),
      24 * env * Math.sin(2 * Math.PI * 0.7 * (t - 0.5)),
    ];
    const gb = gravityBody(ang);
    const noise = () => (Math.random() - 0.5) * 0.012;
    const acc = [
      0.7 * env * Math.sin(2 * Math.PI * 1.6 * (t - 0.5)) + gb[0] + noise(),
      0.5 * env * Math.cos(2 * Math.PI * 1.1 * (t - 0.5)) + gb[1] + noise(),
      0.35 * env * Math.sin(2 * Math.PI * 0.9 * (t - 0.5)) + gb[2] + noise(),
    ];
    // One sharp vertical pulse represents the finger landing on the table.
    if (phase >= 0.5 && phase < 0.505) acc[2] += 3.0;
    // A smaller, slower lift pulse is intentionally below the impact threshold.
    if (phase >= 1.45 && phase < 1.50) acc[2] += 0.25;
    const prev = S.simPrevAng;
    const gyro = [
      (ang[0] - prev[0]) / dt,
      (ang[1] - prev[1]) / dt,
      (ang[2] - prev[2]) / dt,
    ];
    S.simPrevAng = ang;
    S.frames += 1;
    emitSample(acc, gyro, ang);
  }
  updateStatus();
}

/* ------------------------------ lifecycle ------------------------------ */
function togglePause() {
  if (!S.running) return;
  recorder.stop('录制暂停');
  S.paused = !S.paused;
  if (S.mode === 'srv') {
    postJSON('/api/ble/pause', { paused: S.paused }).catch((err) =>
      showError(I18N.t('暂停失败：{msg}', { msg: err.message }))
    );
    diagNote(I18N.t(S.paused ? '已暂停：暂不处理手势门控。' : '已继续：恢复手势门控与分类。'));
    if (!S.paused) {
      S.wave = [];
      resetServer()
        .then(() => diagNote(I18N.t('已继续：缓冲已重置，等待新的 2 秒窗口。')))
        .catch((err) => showError(err.message));
    }
    setButtons();
    updateStatus();
    return;
  }
  if (S.paused) {
    S.out = [];
    diagNote(I18N.t('已暂停：继续接收 BLE 数据但不处理手势门控。'));
  } else {
    S.wave = [];
    S.session = makeSession();
    resetServer()
      .then(() => { pushLoop(); diagNote(I18N.t('已继续，等待新手势。')); })
      .catch((err) => showError(err.message));
  }
  setButtons();
  updateStatus();
}

async function stopAll(disconnect) { recorder.stop('连接已结束'); race.reset(); S.lastEvent=null; $('raceDiag').textContent=I18N.t('等待识别结果');
  const serverMode = S.mode === 'srv';
  S.running = false;
  S.paused = false;
  if (S.simTimer) {
    clearInterval(S.simTimer);
    S.simTimer = null;
  }
  clearTimeout(S.pendingTimer);
  S.pendingTimer = null;
  S.pending = null;
  S.out = [];
  S.wave = [];
  S.frames = 0;
  S.samples = 0;
  S.bytes = 0;
  S.firstHex = '';
  if (serverMode) {
    await disconnectServer();
  } else if (disconnect) {
    await disconnectGatt();
  }
  if (S.mode) {
    try {
      if(!S.lostSession)await postJSON('/api/live/reset', { session: S.session });
    } catch (err) {
      /* server may be gone */
    }
  }
  S.mode = null;
  S.device = null;
  S.notifyUuid = '';
  S.writeUuid = '';
  S.server = null;
  setButtons();
  updateStatus();
  $('winBadge').textContent = I18N.t('等待手指落桌');
  $('winBadge').className = 'pill';
  $('resultHint').textContent = I18N.t('连接设备后，等待手指落桌；完成动作并抬指后识别。');
  $('curClass').textContent = '—';
  $('curClass').className = 'live-class idle';
  $('curMeta').textContent = I18N.t('等待数据…');
  $('top3').innerHTML = '<div class="muted small">' + I18N.t('暂无结果') + '</div>';
  $('latStat').textContent = '—';
  $('winStat').textContent = '0';
  $('fsStat').textContent = '—';
  $('frameInfo').textContent = '0 / 0';
  $('bufInfo').textContent = '—';
  $('nextInfo').textContent = '—';
  $('rateInfo').textContent = '—';
  $('gravInfo').textContent = '—';
  $('activeInfo').textContent = '—';
  $('accInfo').textContent = '—';
  $('gyroInfo').textContent = '—';
  $('waveMeta').textContent = I18N.t('等待数据…');
}

/* ------------------------------ misc ------------------------------ */
function showError(message) {
  const box = $('errorBox');
  box.textContent = message;
  box.classList.remove('hidden');
  toast(message);
}

function clearError() {
  const box = $('errorBox');
  box.textContent = '';
  box.classList.add('hidden');
}

function renderDiag(rows, note) {
  const box = $('diag');
  box.textContent = '';
  if (note) {
    const noteEl = document.createElement('div');
    noteEl.className = 'diag-note';
    noteEl.textContent = note;
    box.appendChild(noteEl);
  }
  for (const row of rows || []) {
    const line = document.createElement('div');
    line.textContent = row;
    box.appendChild(line);
  }
}

function diagNote(message) {
  const box = $('diag');
  const line = document.createElement('div');
  line.className = 'diag-note';
  line.textContent = message;
  box.appendChild(line);
  box.scrollTop = box.scrollHeight;
}

function shortUuid(uuid) {
  if (!uuid) return '';
  const text = String(uuid).toLowerCase();
  const match = text.match(/^0000([0-9a-f]{4})-/);
  return match ? match[1].toUpperCase() : text.slice(0, 8).toUpperCase();
}

function makeSession() {
  return `live-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function describeError(err) {
  const name = (err && err.name) || 'Error';
  const message = (err && err.message) || String(err);
  const hints = {
    NotFoundError: '没有选中设备，或设备没有在广播。确认 IMU 已上电，且没有被手机 App / 上位机占用。',
    SecurityError: '浏览器要求安全上下文：请用 http://127.0.0.1 或 http://localhost 打开本页。',
    NetworkError:
      'GATT 连接失败：设备被其他程序占用、距离过远，或刚断开。关闭手机 App / 维特上位机，给 IMU 断电重启后再试。',
    NotSupportedError: '系统或蓝牙适配器不支持 BLE，或页面不在安全上下文。',
    NotAllowedError: '浏览器拒绝了请求（弹窗被关闭或蓝牙权限被禁用）。',
    InvalidStateError: '该设备已在连接中，请先断开再重试。',
    AbortError: '连接被取消。',
  };
  const hint = hints[name] ? '\n' + I18N.t('提示：{hint}', { hint: I18N.t(hints[name]) }) : '';
  return `${name}: ${message}${hint}`;
}

let toastTimer = null;
function toast(message) {
  const element = $('toast');
  element.textContent = message;
  element.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove('show'), 2600);
}

init();


const gestureNames=['','向上滑','向下滑','顺时针画圈','逆时针画圈','双击','单击','向左滑','向右滑','连续左右滑','无动作'];
fetch('/api/models').then(r=>r.json()).then(data=>{for(const [id,name] of Object.entries(data.models)){if(!['kpy','lqc_tcnlstm'].includes(id))$('raceModel').add(new Option(name,id));}}).catch(e=>showError(I18N.t('模型列表读取失败')));

/*
 * Switch the classifier while keeping the BLE link alive.
 * Server-side sessions update the bridge model id in place; Web Bluetooth and
 * simulation keep their own link/timer and only reset the server buffer.
 */
async function switchRaceModel() {
  recorder.stop('模型已切换');
  S.modelEpoch = (S.modelEpoch || 0) + 1;
  const modelId = $('raceModel').value;
  if (!S.running) {
    $('resultHint').textContent = I18N.t('已切换模型，请连接设备或启动模拟数据');
    return;
  }
  try {
    if (S.mode === 'srv') {
      const res = await postJSON('/api/ble/model', {
        model_id: modelId,
        step_sec: Number($('stepInput').value) || S.step,
        threshold: Number($('confInput').value) || S.threshold,
        gravity_by: $('gravMode').value || 'auto',
      });
      if (!res.ok) throw new Error(res.error || I18N.t('切换模型失败'));
    } else {
      // Web Bluetooth and simulation: the push loop already reads the select
      // on every batch, so clearing the server buffer is enough.
      S.session = makeSession();
      S.out = [];
      await resetServer();
      pushLoop();
    }
    S.modelEpoch++;
    S.out = [];
    S.wave = [];
    S.nWindows = 0;
    S.lastDetection = null;
    race.reset(); S.lastEvent=null; $('raceDiag').textContent=I18N.t('等待识别结果');
    $('winStat').textContent = '0';
    $('winBadge').textContent = I18N.t('等待手指落桌');
    $('winBadge').className = 'pill';
    $('curClass').textContent = '—';
    $('curClass').className = 'live-class idle';
    $('curMeta').textContent = I18N.t('已切换模型，等待下一次完整手势…');
    $('top3').innerHTML = '<div class="muted small">' + I18N.t('暂无结果') + '</div>';
    $('resultHint').textContent = I18N.t('已切换模型；蓝牙保持连接，等待下一次完整手势。');
    toast(I18N.t('已切换模型（蓝牙保持连接）：{id}', { id: modelId }));
  } catch (err) {
    showError(I18N.t('切换模型失败：{msg}', { msg: err.message }));
  }
}
/* Re-render dynamic labels when the language changes. */
function refreshI18n() {
  loadHealth();
  loadModelInfo();
  if (S.activeRes) applyActivePayload(S.activeRes);
  if (S.gateRes) applyGatePayload(S.gateRes);
  if (S.motionRes) applyMotionPayload(S.motionRes);
  if (S.lastDetection) showDetection(S.lastDetection);
  updateStatus();
  setButtons();
  const rateBtn = $('rateBtn');
  if (rateBtn) rateBtn.textContent = I18N.t('设为 {rate} Hz', { rate: S.rate });
  if ($('serverBleBox') && !$('serverBleBox').hidden) showServerBleBox(true);
}
I18N.onChange(refreshI18n);
$('raceModel').onchange = switchRaceModel;
recorder.bind(() => S);
