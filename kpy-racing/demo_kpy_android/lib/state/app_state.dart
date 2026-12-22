import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:universal_ble/universal_ble.dart' show AvailabilityState;

import '../actions/action_dispatcher.dart';
import '../actions/bindings_store.dart';
import '../actions/phone_action.dart';
import '../backend/backend_events.dart';
import '../backend/python_backend.dart';
import '../ble/ble_service.dart';
import '../config/app_config.dart';
import '../model/onnx_classifier.dart';
import '../models/detection.dart';
import '../models/gate_state.dart';
import '../pipeline/gesture_pipeline.dart';

enum BackendStatus { unknown, starting, ready, unavailable }

enum ModelStatus { unknown, loading, ready, missing, error }

/// App 的狀態與流程協調：藍牙 → Python 後端 → ONNX → 投票 → 手機操作。
///
/// `AppState.mock()` 不碰任何平台通道，只用假資料讓 UI 可以單獨測試；
/// 「模擬手勢」產生的結果不會觸發手機操作。
class AppState extends ChangeNotifier {
  AppState({PythonBackend? backend, PhoneActionDispatcher? actions})
    : _backend = backend ?? PythonBackend(),
      _actions = actions ?? PhoneActionDispatcher(),
      _ble = ImuBleService(),
      mock = false;

  AppState.mock()
    : _backend = PythonBackend(),
      _actions = PhoneActionDispatcher(),
      _ble = null,
      mock = true;

  static const int _triggerCooldownMs = 300;
  static const int _maxLogLines = 50;

  static const _mockDevices = [
    BleDeviceInfo(deviceId: 'C4:7C:8D:12:3A:5F', name: 'WT9011DCL-BT50', rssi: -52),
    BleDeviceInfo(deviceId: 'DD:D0:2D:67:CD:14', name: 'WT901BLE67', rssi: -67),
    BleDeviceInfo(deviceId: 'C4:7C:8D:40:9B:11', name: 'WT9011DCL-BT50', rssi: -81),
  ];

  static const _presets = [
    (movementId: 6, confidence: 0.93, slides: 12),
    (movementId: 9, confidence: 0.81, slides: 6),
    (movementId: 2, confidence: 0.57, slides: 9),
    (movementId: 4, confidence: 0.41, slides: 8),
  ];

  final PythonBackend _backend;
  final PhoneActionDispatcher _actions;
  final ImuBleService? _ble;
  final bool mock;

  BindingsStore? _bindingsStore;
  OnnxClassifier? _classifier;
  GesturePipeline? _pipeline;
  Timer? _scanTimer;
  final List<StreamSubscription<Object?>> _subscriptions = [];
  final List<BleNotification> _queue = [];
  final Map<int, int> _lastTriggerMs = {};
  final Stopwatch _clock = Stopwatch()..start();
  bool _pumping = false;
  bool _disposed = false;
  double _simClockS = 0;

  // ---- 狀態 ----
  AppConfig config = AppConfig.empty;

  BackendStatus backendStatus = BackendStatus.unknown;
  String backendMessage = '';
  Map<String, dynamic> backendInfo = const {};

  ModelStatus modelStatus = ModelStatus.unknown;
  String modelMessage = '';

  bool adapterOn = false;
  bool scanning = false;
  int rateHz = 200;
  List<BleDeviceInfo> devices = const [];
  BleDeviceInfo? connected;
  String? bleMessage;

  GateState gate = GateState.waitingContact;
  String gateMessage = '';
  int received = 0;
  double measuredRate = 0;
  int gestureCount = 0;
  int gateRejected = 0;
  Detection? last;
  List<String> log = [];

  double threshold = 0.55;
  Map<int, PhoneAction> bindings = {};
  bool accessibilityEnabled = false;

  bool get pipelineReady => _pipeline != null;

  void _notify() {
    if (!_disposed) {
      notifyListeners();
    }
  }

  void _log(String line) {
    log = [line, ...log.take(_maxLogLines - 1)];
  }

  @override
  void dispose() {
    _disposed = true;
    _scanTimer?.cancel();
    for (final subscription in _subscriptions) {
      unawaited(subscription.cancel());
    }
    unawaited(_ble?.dispose());
    unawaited(_classifier?.dispose());
    super.dispose();
  }

  Future<void> init() async {
    config = await AppConfig.load();
    _notify();
    if (mock) {
      adapterOn = true;
      _notify();
      return;
    }
    await Future.wait([
      _initBindings(),
      _initBackend(),
      _initModel(),
      _initBle(),
    ]);
  }

  Future<void> _initBindings() async {
    try {
      final store = await BindingsStore.open();
      _bindingsStore = store;
      bindings = store.load();
    } catch (e) {
      _log('讀取綁定失敗：$e');
    }
    _notify();
  }

  Future<void> _initBackend() async {
    backendStatus = BackendStatus.starting;
    _notify();
    try {
      backendInfo = await _backend.info();
      await _backend.init(
        config.toBackendJson(rateHz: rateHz, threshold: threshold),
      );
      backendStatus = BackendStatus.ready;
      backendMessage = '';
    } on BackendUnavailable catch (e) {
      backendStatus = BackendStatus.unavailable;
      backendMessage = e.message;
    } catch (e) {
      backendStatus = BackendStatus.unavailable;
      backendMessage = '$e';
    }
    _rebuildPipeline();
    _notify();
  }

  Future<void> _initModel() async {
    modelStatus = ModelStatus.loading;
    _notify();
    try {
      _classifier = await OnnxClassifier.load();
      modelStatus = ModelStatus.ready;
      modelMessage = '';
    } on ModelNotAvailable catch (e) {
      modelStatus = ModelStatus.missing;
      modelMessage = e.message;
    } catch (e) {
      modelStatus = ModelStatus.error;
      modelMessage = '$e';
    }
    _rebuildPipeline();
    _notify();
  }

  Future<void> _initBle() async {
    final ble = _ble!;
    _subscriptions.add(
      ble.availability.listen((state) {
        adapterOn = state == AvailabilityState.poweredOn;
        _notify();
      }),
    );
    _subscriptions.add(
      ble.devices.listen((list) {
        devices = list;
        _notify();
      }),
    );
    _subscriptions.add(ble.notifications.listen(_onNotification));
    _subscriptions.add(ble.disconnections.listen(_onDisconnected));
    try {
      adapterOn =
          await ble.availabilityState() == AvailabilityState.poweredOn;
    } catch (_) {
      adapterOn = false;
    }
    await refreshAccessibility();
  }

  void _rebuildPipeline() {
    final classifier = _classifier;
    _pipeline = backendStatus == BackendStatus.ready && classifier != null
        ? GesturePipeline(_backend, classifier, threshold: threshold)
        : null;
  }

  // ---------------------------------------------------------------- 藍牙

  Future<void> scan() async {
    if (mock) {
      scanning = true;
      _notify();
      Future<void>.delayed(const Duration(milliseconds: 600), () {
        devices = _mockDevices;
        scanning = false;
        _notify();
      });
      return;
    }
    bleMessage = null;
    try {
      await _ble!.requestPermissions();
      adapterOn =
          await _ble.availabilityState() == AvailabilityState.poweredOn;
      if (!adapterOn) {
        bleMessage = '藍牙未開啟，請先開啟藍牙';
        _notify();
        return;
      }
      devices = const [];
      scanning = true;
      _notify();
      await _ble.startScan();
      _scanTimer?.cancel();
      _scanTimer = Timer(const Duration(seconds: 15), stopScan);
    } catch (e) {
      scanning = false;
      bleMessage = '掃描失敗：$e';
      _notify();
    }
  }

  Future<void> stopScan() async {
    _scanTimer?.cancel();
    if (!mock) {
      try {
        await _ble!.stopScan();
      } catch (_) {
        // 尚未開始掃描時會丟錯，忽略即可。
      }
    }
    scanning = false;
    _notify();
  }

  Future<void> connect(BleDeviceInfo device) async {
    await stopScan();
    try {
      if (!mock) {
        await _ble!.connect(device.deviceId, rateHz: rateHz);
      }
      connected = device;
      bleMessage = null;
      _resetLive();
      _log('已連接 ${device.name}（${device.deviceId}）');
      if (backendStatus == BackendStatus.ready) {
        await _backend.reset();
      }
    } catch (e) {
      bleMessage = '連接失敗：$e';
      _log(bleMessage!);
    }
    _notify();
  }

  Future<void> disconnect() async {
    try {
      if (!mock) {
        await _ble!.disconnect();
      }
    } catch (_) {
      // 連線可能已經斷了。
    }
    if (connected != null) {
      _log('已中斷連接 ${connected!.name}');
    }
    connected = null;
    _resetLive();
    _notify();
  }

  Future<void> setRate(int hz) async {
    rateHz = hz;
    if (connected != null && !mock) {
      try {
        await _ble!.setRate(hz);
      } catch (e) {
        _log('設定取樣率失敗：$e');
      }
    }
    _notify();
  }

  void _onDisconnected(String deviceId) {
    if (connected?.deviceId != deviceId) {
      return;
    }
    _log('感測器已斷線');
    connected = null;
    _resetLive();
    _notify();
  }

  void _resetLive() {
    gate = GateState.waitingContact;
    gateMessage = '';
    received = 0;
    measuredRate = 0;
    gestureCount = 0;
    gateRejected = 0;
    last = null;
  }

  // ------------------------------------------------------- 樣本 → 後端

  void _onNotification(BleNotification notification) {
    if (backendStatus != BackendStatus.ready) {
      return;
    }
    _queue.add(notification);
    unawaited(_pump());
  }

  /// 把佇列中的通知合成一批送給後端；一次只送一批，送完再處理事件。
  Future<void> _pump() async {
    if (_pumping) {
      return;
    }
    _pumping = true;
    try {
      while (_queue.isNotEmpty && !_disposed) {
        final batch = List<BleNotification>.of(_queue);
        _queue.clear();
        final total = batch.fold<int>(0, (sum, item) => sum + item.bytes.length);
        final data = Uint8List(total);
        final sizes = <int>[];
        final arrivals = <double>[];
        var offset = 0;
        for (final item in batch) {
          data.setRange(offset, offset + item.bytes.length, item.bytes);
          offset += item.bytes.length;
          sizes.add(item.bytes.length);
          arrivals.add(item.arrivalMs);
        }
        final events = await _backend.push(
          data: data,
          sizes: sizes,
          arrivalsMs: arrivals,
          rateHz: rateHz,
        );
        for (final event in events) {
          await _handleEvent(event);
        }
      }
    } on BackendUnavailable catch (e) {
      backendStatus = BackendStatus.unavailable;
      backendMessage = e.message;
      _rebuildPipeline();
      _log('後端失效：${e.message}');
    } catch (e) {
      _log('推送樣本失敗：$e');
    } finally {
      _pumping = false;
      _notify();
    }
  }

  Future<void> _handleEvent(BackendEvent event) async {
    switch (event) {
      case StatusEvent():
        received = event.received;
        measuredRate = event.measuredRate ?? 0;
        gate = gateStateFromName(event.gateState);
        gateMessage = event.gateMessage;
        gateRejected = event.gateRejected;
      case WindowEvent():
        final pipeline = _pipeline;
        if (pipeline != null) {
          try {
            await pipeline.onWindow(event);
          } catch (e) {
            _log('視窗分類失敗：$e');
          }
        }
      case GestureFinalEvent():
        await _onFinal(event);
      case GestureRejectedEvent():
        _pipeline?.onRejected(event.gestureId);
        gateRejected += 1;
        _log('手勢未通過門控：${event.reason}');
      case UnknownEvent():
        break;
    }
    _notify();
  }

  Future<void> _onFinal(GestureFinalEvent event) async {
    final pipeline = _pipeline;
    if (pipeline == null) {
      _log('手勢已通過門控，但模型或後端尚未就緒，無法分類');
      return;
    }
    try {
      final detection = await pipeline.onFinal(event, gestureCount + 1);
      if (detection == null) {
        gateRejected += 1;
        _log('手勢無法分類（沒有可用的滑窗）');
        return;
      }
      gestureCount += 1;
      last = detection;
      _logDetection(detection);
      await _trigger(detection);
    } catch (e) {
      _log('手勢分類失敗：$e');
    }
  }

  void _logDetection(Detection detection) {
    final confidence = (detection.confidence * 100).toStringAsFixed(1);
    _log(
      '手勢 #${detection.index}　MovementId ${detection.movementId}　'
      '信心 $confidence%　${detection.isGesture ? "有效" : "低於門檻"}',
    );
  }

  // ---------------------------------------------------------------- 操作

  Future<void> _trigger(Detection detection) async {
    if (!detection.isGesture) {
      return;
    }
    final action = bindings[detection.movementId];
    if (action == null) {
      return;
    }
    final now = _clock.elapsedMilliseconds;
    final previous = _lastTriggerMs[detection.movementId];
    if (previous != null && now - previous < _triggerCooldownMs) {
      return;
    }
    _lastTriggerMs[detection.movementId] = now;
    try {
      await _actions.perform(action);
      unawaited(HapticFeedback.lightImpact());
      _log('手勢 #${detection.index} → ${action.label}');
    } on PlatformException catch (e) {
      _log('觸發 ${action.label} 失敗：${e.message ?? e.code}');
      if (e.code == 'ACCESSIBILITY') {
        accessibilityEnabled = false;
      }
    }
  }

  Future<void> setBinding(int movementId, PhoneAction? action) async {
    final updated = Map<int, PhoneAction>.of(bindings);
    if (action == null) {
      updated.remove(movementId);
    } else {
      updated[movementId] = action;
    }
    bindings = updated;
    _notify();
    try {
      await _bindingsStore?.save(updated);
    } catch (e) {
      _log('儲存綁定失敗：$e');
    }
  }

  void setThreshold(double value) {
    threshold = value;
    _pipeline?.threshold = value;
    _notify();
  }

  Future<void> refreshAccessibility() async {
    try {
      accessibilityEnabled = await _actions.accessibilityEnabled();
    } catch (_) {
      accessibilityEnabled = false;
    }
    _notify();
  }

  Future<void> openAccessibilitySettings() async {
    try {
      await _actions.openAccessibilitySettings();
    } catch (e) {
      _log('無法開啟無障礙設定：$e');
      _notify();
    }
  }

  // ---------------------------------------------------------------- 模擬

  /// 產生一筆假的手勢結果，只更新畫面，不觸發任何手機操作。
  void simulateGesture() {
    final preset = _presets[gestureCount % _presets.length];
    final startS = _simClockS + 0.3;
    final endS = startS + 0.6 + (preset.slides % 5) * 0.15;
    _simClockS = endS + 1.2;

    final votes = <int, double>{};
    final counts = <int, int>{};
    final slides = <SlideWindow>[];
    for (var i = 0; i < preset.slides; i++) {
      final windowStart = endS - 2.0 + i * 0.1;
      final dissent = i == preset.slides - 2 && preset.slides > 3;
      final id = dissent ? (preset.movementId % 10) + 1 : preset.movementId;
      final weight = 0.15 + 0.35 * ((i * 7) % 10) / 10;
      votes[id] = (votes[id] ?? 0) + weight;
      counts[id] = (counts[id] ?? 0) + 1;
      slides.add(
        SlideWindow(
          startS: windowStart,
          endS: windowStart + 2.0,
          movementId: id,
          confidence: dissent ? 0.48 : 0.80 + 0.19 * ((i * 3) % 10) / 10,
          weight: weight,
        ),
      );
    }

    gestureCount += 1;
    received += preset.slides * 400;
    measuredRate = rateHz == 200 ? 198.6 : 99.4;
    last = Detection(
      index: gestureCount,
      movementId: preset.movementId,
      confidence: preset.confidence,
      threshold: threshold,
      gestureStartS: startS,
      gestureEndS: endS,
      votes: votes,
      voteCounts: counts,
      voteShare: votes[preset.movementId]! / votes.values.reduce((a, b) => a + b),
      slides: slides,
    );
    _logDetection(last!);
    _log('（模擬，未觸發操作）');
    _notify();
  }
}
