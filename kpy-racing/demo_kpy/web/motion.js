/* Client-side motion gate (action-start gate) for the live race page.
 *
 * Why it exists
 *   The server gate can be configured in three ways:
 *     1. gate_enabled = true,  window_enabled = true  -> one classification per
 *        complete landing -> action -> lift cycle, using the gesture window;
 *     2. gate_enabled = true,  window_enabled = false -> one classification per
 *        confirmed lift, computed as a motion-weighted majority vote over
 *        several 2 s windows sliding by step_sec;
 *     3. gate_enabled = false (window cropping off as well) -> pure sliding
 *        recognition every step_sec. Windows that cover the finger landing or
 *        the finger lifting phase are classified too and fire commands in real
 *        time, which looks like false triggers at the start / end of a gesture.
 *
 *   This module handles case 3 on the browser side: it watches the raw IMU
 *   stream, derives the real action start from sustained motion, and rejects
 *   detections whose classification window ends before that start plus a lead
 *   time. It applies to every gesture class; no per-model rule is involved.
 *
 *   Enabled state is decided by live.js: only when both `gate_enabled` and
 *   `window_enabled` are false does it call motionGate.setEnabled(true).
 *
 * Configurable thresholds (ms, changeable at runtime via configure()):
 *   quietMs      350   still time that closes one action
 *   maxMoveMs   5000   hard timeout for one action
 *   startHighMs   20   sustained motion needed to accept an edge as a start
 *   minLeadMs    100   minimum distance between start edge and window end
 *
 * Usage:
 *   motionGate.sample({ t, a: [ax, ay, az], g: [gx, gy, gz] });  // per sample
 *   motionGate.take(detection);                                  // per detection
 *   motionGate.setEnabled(true);                                 // mode switch
 *   motionGate.configure({ quietMs: 400, minLeadMs: 120 });      // live tuning
 */
const motionGate = (() => {
  const DEFAULTS = Object.freeze({
    // Four user-tunable thresholds that drive the start/end state machine.
    quietMs: 350,
    maxMoveMs: 5000,
    startHighMs: 20,
    minLeadMs: 100,
    // Internal smoothing / hysteresis values, kept in the same object so that
    // configure() can tune them without touching code.
    sampleWindowMs: 80,
    minSamples: 3,
    maxGapMs: 300,
    moveAccelG: 0.85,
    moveGyroDps: 15,
    stillAccelG: 0.45,
    stillGyroDps: 9,
  });

  const cfg = { ...DEFAULTS };
  const state = {
    enabled: false,
    phase: 'idle', // 'idle' | 'ready' | 'active' | 'release'
    recent: [], // rolling sample buffer used for the motion estimate
    start: null, // start timestamp of the current action (ms)
    quiet: null, // timestamp where the current action first looks still (ms)
    high: null, // timestamp where sustained motion began (ms)
    last: null, // last sample timestamp (ms)
    used: false, // one action may trigger exactly one command
    timeout: null, // wall-clock guard so a lost stream still recovers
    accepted: 0,
    rejected: 0,
    reason: '',
  };

  /**
   * Write a short status line into #motionState when the page provides one.
   * Missing elements are tolerated so the module stays usable headless.
   *
   * @param {string} text Status text shown next to the race header.
   * @returns {void}
   * @example setStatus('等待动作');
   */
  let lastStatusRaw = '动作门控未启用';
  function setStatus(text) {
    lastStatusRaw = text;
    const el = document.getElementById('motionState');
    if (el) el.textContent = window.I18N ? I18N.t(text) : text;
  }

  /**
   * Reset the state machine to its idle "waiting for an action" state.
   *
   * @param {string} [message] Status text used while the gate is enabled.
   * @returns {void}
   * @example motionGate.reset('等待动作');
   */
  function reset(message) {
    clearTimeout(state.timeout);
    state.timeout = null;
    state.recent = [];
    state.phase = state.enabled ? 'ready' : 'idle';
    state.start = null;
    state.quiet = null;
    state.high = null;
    state.last = null;
    state.used = false;
    if (state.enabled) setStatus(message || '等待动作');
  }

  /**
   * Estimate the motion intensity of the buffered samples.
   * Acceleration is the RMS deviation from the mean (gravity independent) in
   * m/s^2; gyro is the RMS vector magnitude in deg/s, matching the reference
   * thresholds of 0.85 / 15 and 0.45 / 9.
   *
   * @param {Array<{t:number,a:number[],g:number[]}>} rows Sample buffer.
   * @returns {{accel:number, gyro:number}} Motion intensities.
   * @example const { accel, gyro } = intensity(recent);
   */
  function intensity(rows) {
    const mean = [0, 1, 2].map(
      (k) => rows.reduce((sum, r) => sum + r.a[k], 0) / rows.length
    );
    const accelVar =
      rows.reduce(
        (sum, r) => sum + r.a.reduce((v, x, k) => v + (x - mean[k]) ** 2, 0),
        0
      ) / rows.length;
    const gyroVar =
      rows.reduce(
        (sum, r) => sum + r.g.reduce((v, x) => v + x * x, 0),
        0
      ) / rows.length;
    return { accel: 9.80665 * Math.sqrt(accelVar), gyro: Math.sqrt(gyroVar) };
  }

  /**
   * Feed one raw IMU sample into the start-time detector.
   * Consecutive motion lasting at least `startHighMs` becomes the action start;
   * sustained stillness for `quietMs` closes the action; `maxMoveMs` forces a
   * reset so a dropped stream cannot latch the gate.
   *
   * @param {{t:number, a:number[], g:number[]}} row Sample in ms / g / deg/s.
   * @returns {void}
   * @example motionGate.sample({ t: 1234.5, a: [0, 0, 1], g: [0, 0, 0] });
   */
  function sample(row) {
    if (!state.enabled || !row || !Number.isFinite(row.t)) return;
    const a = Array.isArray(row.a) ? row.a : null;
    const g = Array.isArray(row.g) ? row.g : null;
    if (!a || !g || a.length < 3 || g.length < 3) return;

    const t = Number(row.t);
    // Out-of-order or stalled streams restart the transient state.
    if (state.last !== null && (t <= state.last || t - state.last > cfg.maxGapMs)) {
      reset('数据中断 · 重新等待动作');
    }
    state.last = t;
    state.recent.push({ t, a, g });
    while (state.recent.length && state.recent[0].t < t - cfg.sampleWindowMs) {
      state.recent.shift();
    }
    if (state.recent.length < cfg.minSamples) return;

    const motion = intensity(state.recent);
    const moving = motion.accel > cfg.moveAccelG || motion.gyro > cfg.moveGyroDps;
    const still = motion.accel < cfg.stillAccelG && motion.gyro < cfg.stillGyroDps;

    if (state.phase === 'release') {
      // After a timeout the sensor must drop below the motion threshold first,
      // otherwise one long movement would keep re-triggering the gate.
      if (!moving) reset();
      return;
    }

    if (state.phase === 'active') {
      if (!still) state.quiet = null;
      else if (state.quiet === null) state.quiet = t;
      if (state.quiet !== null && t - state.quiet >= cfg.quietMs) {
        clearTimeout(state.timeout);
        state.timeout = null;
        state.phase = 'ready';
        state.high = null;
        setStatus('已静止 · 可开始下一次动作');
      } else if (state.start !== null && t - state.start >= cfg.maxMoveMs) {
        expire();
      }
      return;
    }

    if (moving) {
      if (state.high === null) state.high = t;
      if (t - state.high >= cfg.startHighMs) {
        state.start = state.high;
        state.quiet = null;
        state.used = false;
        state.phase = 'active';
        setStatus('运动中 · 等待静止');
        clearTimeout(state.timeout);
        state.timeout = setTimeout(expire, cfg.maxMoveMs);
      }
    } else {
      state.high = null;
    }
  }

  /**
   * Hard timeout for one action: forget the start edge and wait for the motion
   * to fall back below the start threshold before accepting a new one.
   *
   * @returns {void}
   * @example expire();
   */
  function expire() {
    clearTimeout(state.timeout);
    state.timeout = null;
    state.start = null;
    state.high = state.last;
    state.phase = 'release';
    setStatus('已超时复位 · 等待重新起手');
  }

  /**
   * Read a window boundary in milliseconds, accepting either *_ms or *_s.
   *
   * @param {object} det Detection dictionary from the server.
   * @param {string} key Either "window_start" or "window_end".
   * @returns {number|null} Boundary in ms, or null when absent.
   * @example windowMs(det, 'window_end');
   */
  function windowMs(det, key) {
    const msRaw = det[`${key}_ms`];
    if (msRaw != null) {
      const value = Number(msRaw);
      return Number.isFinite(value) ? value : null;
    }
    const secRaw = det[`${key}_s`];
    if (secRaw == null) return null;
    const value = Number(secRaw) * 1000;
    return Number.isFinite(value) ? value : null;
  }

  /**
   * Record a rejection and show the reason in the status line.
   *
   * @param {string} reason Short Chinese explanation for the UI.
   * @returns {false} Always false, so callers can `return reject(...)`.
   * @example return reject('已拦截起手阶段检测');
   */
  function reject(reason) {
    state.rejected += 1;
    state.reason = reason;
    setStatus(reason);
    return false;
  }

  /**
   * Decide whether a detection may trigger a command.
   * Rules (all actions, no per-class exception):
   *   - the gate must have seen a start edge and not used it yet;
   *   - window_end_ms must be at least minLeadMs after that start;
   *   - after a finished action, the window must start after stillness began.
   *
   * @param {object} det Detection dictionary from the server.
   * @returns {boolean} True when the detection may fire; always true when the
   *   gate is disabled so callers can use it unconditionally.
   * @example if (!motionGate.take(det)) return;
   */
  function take(det) {
    if (!state.enabled || !det) return true;
    if (!det.is_gesture) return false;
    if (Number(det.predicted_MovementId) === 10) return false;

    if (state.used || state.start === null) {
      return reject('等待完整动作 · 已忽略检测');
    }
    const endMs = windowMs(det, 'window_end');
    if (endMs !== null && endMs < state.start + cfg.minLeadMs) {
      return reject('已拦截起手阶段检测');
    }
    const beginMs = windowMs(det, 'window_start');
    if (state.phase === 'ready' && state.quiet !== null && beginMs !== null && beginMs > state.quiet) {
      return reject('已拦截起手前窗口');
    }
    state.used = true;
    state.accepted += 1;
    state.reason = '';
    setStatus('检测已通过 · 本次动作已触发');
    return true;
  }

  /**
   * Enable or disable the gate. live.js enables it only when the server gate
   * and window cropping are both switched off.
   *
   * @param {boolean} on Desired state; enabling resets the counters.
   * @returns {void}
   * @example motionGate.setEnabled(res.gate_enabled === false && res.window_enabled === false);
   */
  function setEnabled(on) {
    on = Boolean(on);
    if (on === state.enabled) return;
    state.enabled = on;
    state.accepted = 0;
    state.rejected = 0;
    state.reason = '';
    reset(on ? '动作门控启用 · 等待动作' : '动作门控未启用');
    if (!on) setStatus('动作门控未启用');
  }

  /**
   * Update one or more thresholds at runtime; unknown keys are ignored and
   * non-positive/non-finite values are dropped.
   *
   * @param {object} patch Partial config, e.g. `{ quietMs: 400 }`.
   * @returns {object} Effective config after merging.
   * @example motionGate.configure({ maxMoveMs: 6000 });
   */
  function configure(patch) {
    if (patch && typeof patch === 'object') {
      for (const [key, raw] of Object.entries(patch)) {
        if (!(key in DEFAULTS)) continue;
        const value = Number(raw);
        if (Number.isFinite(value) && value > 0) cfg[key] = value;
      }
    }
    return { ...cfg };
  }

  const api = {
    sample,
    reset,
    take,
    setEnabled,
    configure,
    isEnabled: () => state.enabled,
    getConfig: () => ({ ...cfg }),
    getStats: () => ({
      accepted: state.accepted,
      rejected: state.rejected,
      phase: state.phase,
      start: state.start,
      reason: state.reason,
    }),
  };

  // Exposed on window as well so other scripts and the console can reach it
  // without relying on global lexical bindings.
  if (typeof window !== 'undefined') window.motionGate = api;
  if (window.I18N) I18N.onChange(() => setStatus(lastStatusRaw));
  setStatus('动作门控未启用');
  return api;
})();
