"""本地推理服务：给网页提供 9 类手势的实时识别与指令执行接口。

启动：
    python -m imu_gesture.serve --run runs/<时间戳> --port 8000
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# 单线程推理：网页每秒会 POST 很多次，torch 默认的 OMP 线程池会让每个请求线程
# 再去抢 CPU 线程，跑久了会报 `OMP: Error #137: Cannot create thread`（页面文件太小）。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from . import actions  # noqa: E402
from .config import Config, load_config  # noqa: E402
from .data import parse_csv_text  # noqa: E402
from .engine import RecognitionEngine  # noqa: E402
from .synthetic import synth_trial  # noqa: E402

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


class State:
    def __init__(self, run_dir: Path, config_path: Path, web_dir: Path, device: str = "cpu"):
        self.cfg: Config = load_config(config_path)
        self.engine = RecognitionEngine(run_dir, config_path, device=device)
        self.run_dir = run_dir
        self.web_dir = web_dir
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()
        self.worker: threading.Thread | None = None
        self._stop = threading.Event()
        self.dry_run = True

        # 蓝牙实时流（网页把设备数据 POST 到这里）
        self.engine_lock = threading.Lock()
        self.live_resampler = None
        self.live_t0: float | None = None
        self.live_n = 0
        self.live_angle_mode = False   # 上一批是否用设备角度减的重力

    # ------------------------------------------------------------------ #
    def broadcast(self, msg: dict) -> None:
        dead = []
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self.clients.remove(q)

    def stop_replay(self) -> None:
        self._stop.set()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=1.0)
        self.worker = None

    def start_replay(self, samples: np.ndarray, fs: float, execute: bool, speed: float) -> int:
        self.stop_replay()
        self.engine.reset()
        stop = threading.Event()
        self._stop = stop
        samples = np.asarray(samples, dtype=np.float32)
        total = len(samples)

        def _run() -> None:
            chunk = max(1, int(round(fs / 50.0)))
            t0 = time.perf_counter()
            idx = 0
            self.broadcast({"kind": "start", "n": total, "fs": fs})
            while idx < total and not stop.is_set():
                target = idx / max(fs * speed, 1e-6)
                delay = target - (time.perf_counter() - t0)
                if delay > 0:
                    time.sleep(delay)
                batch = samples[idx : idx + chunk]
                idx += len(batch)
                dets = self.engine.push(batch)
                probs = self.engine.last_probs
                self.broadcast(
                    {
                        "kind": "samples",
                        "t": idx / fs,
                        "acc": batch[:, :3].tolist(),
                        "gyro": batch[:, 3:].tolist(),
                        "probs": probs.tolist() if probs is not None else None,
                    }
                )
                for d in dets:
                    msg = {"kind": "detect", **d.to_dict()}
                    if execute:
                        g = self.engine.cfg.gestures[d.gesture_id]
                        try:
                            msg["action"] = actions.run_action(g.action, dry_run=False)
                        except Exception as exc:  # pragma: no cover
                            msg["action"] = f"执行失败: {exc}"
                    self.broadcast(msg)
            self.broadcast({"kind": "end"})

        self.worker = threading.Thread(target=_run, daemon=True)
        self.worker.start()
        return total


def _remove_gravity_by_angle(samples: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """用设备上报的欧拉角（roll, pitch，单位度）把重力从加速度里减掉。

    WIT 的欧拉角约定下，机体坐标系里的重力方向是
        g_body = [-sin(pitch), sin(roll)cos(pitch), cos(roll)cos(pitch)] * |g|
    这与采集端 clean_imu.py 用姿态角减重力的思路一致，残差远小于互补滤波
    （在 data_1(3).csv 上验证：方向点积中位 0.9998，去重力后 |a| 中位 0.045 m/s²）。
    """
    out = np.array(samples, dtype=np.float64, copy=True)
    roll = np.deg2rad(angles_deg[:, 0])
    pitch = np.deg2rad(angles_deg[:, 1])
    g = np.stack([-np.sin(pitch), np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch)], axis=1)
    g *= 9.80665
    out[:, :3] -= g
    return out


class _StreamingResampler:
    """把任意采样率的分块流线性插值到目标采样率（用于蓝牙实时数据）。

    每个喂进来的分块带自己的时间戳数组；内部保留最近 1 个样本作为插值锚点，
    避免分块边界处出现跳变。
    """

    def __init__(self, target_fs: float):
        self.step = 1.0 / float(target_fs)
        self.t_next: float | None = None
        self.ts: list[float] = []
        self.xs: list[np.ndarray] = []

    def feed(self, times: np.ndarray, samples: np.ndarray) -> np.ndarray:
        for t, row in zip(times.tolist(), samples):
            self.ts.append(float(t))
            self.xs.append(np.asarray(row, dtype=np.float32))
        if not self.ts:
            return np.empty((0, samples.shape[1]), dtype=np.float32)
        if self.t_next is None:
            self.t_next = self.ts[0]

        out: list[np.ndarray] = []
        while len(self.ts) >= 2 and self.t_next <= self.ts[-1]:
            t = self.t_next
            i = int(np.searchsorted(self.ts, t, side="right")) - 1
            i = max(0, min(i, len(self.ts) - 2))
            t0, t1 = self.ts[i], self.ts[i + 1]
            a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            a = min(max(a, 0.0), 1.0)
            out.append(self.xs[i] * (1.0 - a) + self.xs[i + 1] * a)
            self.t_next += self.step

        # 丢掉落后的样本，只留一个锚点
        drop = 0
        while drop + 1 < len(self.ts) and self.ts[drop + 1] < self.t_next:
            drop += 1
        if drop:
            del self.ts[:drop]
            del self.xs[:drop]
        return np.asarray(out, dtype=np.float32) if out else np.empty((0, samples.shape[1]), dtype=np.float32)


class Handler(BaseHTTPRequestHandler):
    state: State
    server_version = "IMUGesture/0.1"

    def log_message(self, fmt: str, *args) -> None:  # 安静一点
        pass

    # ---------------------------- helpers ----------------------------- #
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self._cors()
        self.end_headers()

        q: queue.Queue = queue.Queue(maxsize=256)
        with self.state.lock:
            self.state.clients.append(q)
        try:
            while True:
                try:
                    msg = q.get(timeout=15.0)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                payload = "data: " + json.dumps(msg, ensure_ascii=False) + "\n\n"
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with self.state.lock:
                if q in self.state.clients:
                    self.state.clients.remove(q)

    # ----------------------------- 蓝牙实时流 ------------------------- #
    def _live(self, raw: bytes) -> None:
        """网页把一批设备样本 POST 过来：{samples:[[6 float]], times:[ms], fs}。

        返回最新的识别结果，网页按自己画得过来多快就多快调用（刷新节奏由网页决定）。
        """
        state = self.state
        t_proc = time.perf_counter()
        payload = json.loads(raw or b"{}")
        samples = np.asarray(payload.get("samples") or [], dtype=np.float64).reshape(-1, 6)
        if len(samples) == 0:
            return self._json({"ok": True, "detections": [], "n": state.live_n})

        target_fs = float(state.engine.fs)
        fs = float(payload.get("fs") or target_fs)
        times = payload.get("times")

        # 设备自带角度（0x61 帧里就有）：用它把重力精确减掉，比互补滤波稳得多。
        # 训练数据的线性加速度本来就是采集工具用姿态角算出来的，实时这边必须走同一条路。
        angles = payload.get("angles")
        grav_removed = False
        angles_for_engine = None
        if angles:
            ang = np.asarray(angles, dtype=np.float64).reshape(-1, 3)
            if len(ang) == len(samples) and np.isfinite(ang).all() and np.abs(ang).max() > 0.01:
                samples = _remove_gravity_by_angle(samples, ang)
                grav_removed = True
                angles_for_engine = ang

        with state.engine_lock:
            # 页面上的“灵敏度”滑杆：>1 更灵敏（触发阈值更低）
            if payload.get("sens") is not None:
                state.engine.set_sensitivity(payload.get("sens"))
            # 设备实际采样率和模型不一致时，先流式重采样到模型的采样率
            if times and abs(fs - target_fs) / target_fs > 0.02:
                if state.live_resampler is None:
                    state.live_resampler = _StreamingResampler(target_fs)
                ts = np.asarray(times, dtype=np.float64) / 1000.0
                samples = state.live_resampler.feed(ts, samples)
                if len(samples) == 0:
                    return self._json({"ok": True, "detections": [], "n": state.live_n, "buffered": True})
                if angles_for_engine is not None and len(angles_for_engine) != len(samples):
                    angles_for_engine = None
            elif state.live_resampler is not None:
                state.live_resampler = None

            else:
                # 这一批没有角度（设备不输出角度 / 帧类型不同）：退回自己做去重力
                if state.live_angle_mode:
                    state.engine.enable_gravity_filter()
            state.live_angle_mode = grav_removed

            dets = state.engine.push(
                samples.astype(np.float32),
                gravity_removed=grav_removed,
                angles_deg=angles_for_engine,
            )
            state.live_n += int(len(samples))
            probs = None if state.engine.last_probs is None else state.engine.last_probs.tolist()
            top = state.engine.topk(3) if state.engine.last_probs is not None else []
            n_in = state.engine.cfg and len(state.engine._buf)
            filled = len(state.engine._buf) >= state.engine.window
            # 诊断：缓冲区里（已去重力的）加速度模长均值，正常静止时应该接近 0
            try:
                buf = np.stack(state.engine._buf)
                acc_norm = float(np.linalg.norm(buf[:, :3], axis=1).mean())
                gyro_rms = float(np.sqrt(np.mean(buf[:, 3:] ** 2)))
            except Exception:
                acc_norm, gyro_rms = 0.0, 0.0
            gravity_on = bool(state.engine.gravity)

        latency = (time.perf_counter() - t_proc) * 1000.0
        labels = [g.label for g in state.engine.cfg.gestures]
        return self._json(
            {
                "ok": True,
                "detections": [d.to_dict() for d in dets],
                "probs": probs,
                "labels": labels,
                "top3": top,
                "n": state.live_n,
                "window": filled,
                "latency_ms": round(latency, 2),
                "fs": state.engine.fs,
                "acc_norm": round(acc_norm, 3),
                "gyro_rms": round(gyro_rms, 3),
                "gravity_on": gravity_on,
                "gravity_by": "angle" if grav_removed else ("filter" if gravity_on else "none"),
            }
        )

    def _static(self, path: str) -> None:
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (self.state.web_dir / rel).resolve()
        if not str(target).startswith(str(self.state.web_dir.resolve())) or not target.is_file():
            self.send_error(404, "Not Found")
            return
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # ----------------------------- GET -------------------------------- #
    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        state = self.state

        if path == "/api/stream":
            return self._sse()

        if path == "/live":
            return self._static("live.html")

        if path == "/api/gestures":
            return self._json(
                {
                    "gestures": [
                        {"id": g.id, "name": g.name, "label": g.label, "desc": g.desc,
                         "action": g.action, "is_idle": g.is_idle}
                        for g in state.engine.cfg.gestures
                    ],
                    "inference": vars(state.engine.cfg.inference),
                    "sample_rate": state.engine.cfg.sample_rate,
                    "window_size": state.engine.cfg.window_size,
                }
            )

        if path == "/api/model_info":
            metrics = {}
            mfile = state.run_dir / "metrics.json"
            if mfile.exists():
                try:
                    metrics = json.loads(mfile.read_text(encoding="utf-8"))
                    metrics.pop("history", None)
                except Exception:
                    metrics = {}
            return self._json(
                {
                    "run": state.run_dir.name,
                    "arch": "fusion" if state.engine._fusion else "imunet",
                    "in_ch": 6,
                    "n_global": len(state.engine.global_columns),
                    "metrics": metrics,
                    "has_confusion": (state.run_dir / "confusion_matrix.png").exists(),
                }
            )

        if path == "/api/confusion.png":
            f = state.run_dir / "confusion_matrix.png"
            if not f.exists():
                self.send_error(404, "Not Found")
                return
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        return self._static(path)

    # ----------------------------- POST ------------------------------- #
    def do_POST(self) -> None:
        path = urlparse(self.path).path
        state = self.state
        raw = self._read_body()

        try:
            if path == "/api/live":
                return self._live(raw)

            if path == "/api/live/reset":
                with state.engine_lock:
                    state.engine.reset()
                    state.live_resampler = None
                    state.live_t0 = None
                    state.live_n = 0
                    state.live_angle_mode = False
                return self._json({"ok": True})

            if path == "/api/replay":
                payload = json.loads(raw or b"{}")
                samples = np.asarray(payload["samples"], dtype=np.float32).reshape(-1, 6)
                fs = float(payload.get("fs", state.engine.fs))
                n = state.start_replay(samples, fs, bool(payload.get("execute", False)),
                                       float(payload.get("speed", 1.0)))
                return self._json({"ok": True, "n": n})

            if path == "/api/replay_csv":
                text = raw.decode("utf-8-sig", errors="replace")
                trial = parse_csv_text(text, state.cfg, gravity=False)
                execute = parse_qs(urlparse(self.path).query).get("execute", ["0"])[0] in ("1", "true")
                n = state.start_replay(trial.samples, trial.fs, execute, 1.0)
                return self._json({"ok": True, "n": n, "fs": trial.fs,
                                   "label": trial.label})

            if path == "/api/demo":
                payload = json.loads(raw or b"{}")
                name = payload.get("gesture", "swipe_up")
                g = state.cfg.by_name(name)
                if g is None:
                    return self._json({"ok": False, "error": f"未知手势 {name}"}, 400)
                rng = np.random.default_rng()
                samples, _ = synth_trial(g.name, int(state.cfg.sample_rate), rng)
                n = state.start_replay(samples.astype(np.float32), float(state.cfg.sample_rate),
                                       bool(payload.get("execute", False)),
                                       float(payload.get("speed", 1.0)))
                return self._json({"ok": True, "n": n, "gesture": g.label})

            if path == "/api/predict":
                payload = json.loads(raw or b"{}")
                samples = np.asarray(payload["samples"], dtype=np.float32).reshape(-1, 6)
                window = samples[-state.engine.window:]
                if len(window) < state.engine.window:
                    return self._json({"ok": False, "error": "样本不足一个窗口"}, 400)
                probs = state.engine.classify(window)
                order = np.argsort(probs)[::-1]
                return self._json(
                    {
                        "ok": True,
                        "label": state.engine.cfg.gestures[int(order[0])].label,
                        "probs": probs.tolist(),
                        "top": [
                            {"label": state.engine.cfg.gestures[int(i)].label, "prob": float(probs[i])}
                            for i in order[:3]
                        ],
                    }
                )

            if path == "/api/act":
                payload = json.loads(raw or b"{}")
                gid = int(payload["gesture_id"])
                g = state.engine.cfg.gestures[gid]
                desc = actions.run_action(g.action, dry_run=bool(payload.get("dry_run", state.dry_run)))
                return self._json({"ok": True, "desc": desc})

            if path == "/api/stop":
                state.stop_replay()
                return self._json({"ok": True})

            if path == "/api/execute_policy":
                payload = json.loads(raw or b"{}")
                state.dry_run = bool(payload.get("dry_run", True))
                return self._json({"ok": True, "dry_run": state.dry_run})

            return self._json({"ok": False, "error": "unknown endpoint"}, 404)
        except KeyError as exc:
            return self._json({"ok": False, "error": f"缺少字段 {exc}"}, 400)
        except Exception as exc:  # pragma: no cover
            return self._json({"ok": False, "error": str(exc)}, 500)


def _is_streaming_run(run_dir: Path) -> bool:
    """六通道滑窗模型才能做实时流式识别；九通道整组模型只能离线预测。"""
    try:
        ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    except Exception:
        return False
    return ckpt.get("in_ch", 6) == 6


def find_latest_run(root: Path) -> Path | None:
    candidates = [p.parent for p in root.glob("*/model.pt")]
    if not candidates:
        return None
    for run in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        if _is_streaming_run(run):
            return run
        print(f"[serve] 跳过 {run.name}：九通道整组模型，只能离线用 predict_groups 预测")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="启动手势识别服务 + 网页演示")
    ap.add_argument("--run", default=None, help="训练输出目录（含 model.pt），默认取 runs 下最新")
    ap.add_argument("--config", default="config/gestures.json")
    ap.add_argument("--web", default="web")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    run = Path(args.run) if args.run else find_latest_run(root / "runs")
    if run is None or not (run / "model.pt").exists():
        raise SystemExit("没找到可用于实时识别的六通道模型，请先运行 "
                         "python -m imu_gesture.train，或用 --run 指定 runs/<时间戳>")

    try:
        state = State(run, (root / args.config) if not Path(args.config).is_absolute() else Path(args.config),
                      (root / args.web) if not Path(args.web).is_absolute() else Path(args.web),
                      device=args.device)
    except ValueError as exc:
        raise SystemExit(f"{exc}\n该目录是九通道整组模型，实时识别请用 --run 指定六通道模型目录；"
                         f"整组离线预测用 python -m imu_gesture.predict_groups") from exc
    Handler.state = state

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    url = f"http://{args.host}:{args.port}"
    print(f"[serve] 模型 {run.name}  页面 {url}")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] 已停止")


if __name__ == "__main__":
    main()
