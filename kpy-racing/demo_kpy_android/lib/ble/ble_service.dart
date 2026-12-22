import 'dart:async';
import 'dart:typed_data';

import 'package:universal_ble/universal_ble.dart';

/// 一個藍牙通知：原始位元組與到達時間（單調時鐘，毫秒）。
class BleNotification {
  const BleNotification(this.bytes, this.arrivalMs);

  final Uint8List bytes;
  final double arrivalMs;
}

class BleDeviceInfo {
  const BleDeviceInfo({
    required this.deviceId,
    required this.name,
    required this.rssi,
  });

  final String deviceId;
  final String name;
  final int rssi;
}

/// WT9011DCL-BT50 的藍牙連接。
///
/// Dart 端只負責掃描、連接、訂閱通知與下發取樣率指令；
/// 幀解析與時間軸合成在 Python 後端（對應 `device_model.py` 與 `ble_bridge.py`）。
class ImuBleService {
  static const serviceUuid = '0000ffe5-0000-1000-8000-00805f9a34fb';
  static const notifyUuid = '0000ffe4-0000-1000-8000-00805f9a34fb';
  static const writeUuid = '0000ffe9-0000-1000-8000-00805f9a34fb';

  ImuBleService() {
    _scanSubscription = UniversalBle.scanStream.listen(
      (device) => _devices[device.deviceId] = device,
    );
  }

  final Stopwatch _clock = Stopwatch()..start();
  final Map<String, BleDevice> _devices = {};
  final _notifications = StreamController<BleNotification>.broadcast();
  final _disconnections = StreamController<String>.broadcast();

  StreamSubscription<BleDevice>? _scanSubscription;
  StreamSubscription<Uint8List>? _valueSubscription;
  StreamSubscription<bool>? _connectionSubscription;
  BleDevice? _connected;
  BleCharacteristic? _notify;
  BleCharacteristic? _write;

  /// 感測器送來的通知。
  Stream<BleNotification> get notifications => _notifications.stream;

  /// 感測器非預期斷線時送出裝置 ID。
  Stream<String> get disconnections => _disconnections.stream;

  /// 藍牙開關狀態。
  Stream<AvailabilityState> get availability => UniversalBle.availabilityStream;

  /// 掃描到的 WT 系列裝置（名稱以 WT 開頭），依訊號強度排序。
  Stream<List<BleDeviceInfo>> get devices =>
      UniversalBle.scanStream.map((_) => _deviceList());

  String? get connectedDeviceId => _connected?.deviceId;

  double _nowMs() => _clock.elapsedMicroseconds / 1000.0;

  Future<AvailabilityState> availabilityState() =>
      UniversalBle.getBluetoothAvailabilityState();

  Future<void> requestPermissions() => UniversalBle.requestPermissions();

  Future<void> startScan() => UniversalBle.startScan(
    scanFilter: ScanFilter(withNamePrefix: const ['WT']),
    skipDuplicates: true,
  );

  Future<void> stopScan() => UniversalBle.stopScan();

  List<BleDeviceInfo> _deviceList() {
    final list = [
      for (final device in _devices.values)
        if (device.name != null && device.name!.startsWith('WT'))
          BleDeviceInfo(
            deviceId: device.deviceId,
            name: device.name!,
            rssi: device.rssi ?? 0,
          ),
    ];
    list.sort((a, b) => b.rssi.compareTo(a.rssi));
    return list;
  }

  /// 連接裝置、訂閱 `ffe4` 通知，並把輸出率設為 [rateHz]。
  Future<void> connect(String deviceId, {required int rateHz}) async {
    await disconnect();
    final device = _devices[deviceId];
    if (device == null) {
      throw StateError('尚未掃描到這個裝置，請重新掃描');
    }
    await device.connect(timeout: const Duration(seconds: 15));
    _connected = device;
    try {
      await device.requestMtu(247);
    } catch (_) {
      // 沒有協商到也無妨，20 字節的幀在預設 MTU 下就能傳。
    }
    final services = await device.discoverServices();
    final service = services.firstWhere(
      (item) => BleUuidParser.compareStrings(item.uuid, serviceUuid),
      orElse: () => throw StateError('裝置沒有提供服務 $serviceUuid'),
    );
    _notify = _characteristic(service, notifyUuid);
    _write = _characteristic(service, writeUuid);

    _valueSubscription = _notify!.onValueReceived.listen((value) {
      if (value.isNotEmpty) {
        _notifications.add(BleNotification(value, _nowMs()));
      }
    });
    await _notify!.notifications.subscribe();
    _connectionSubscription = device.connectionStream.listen((connected) {
      if (!connected && _connected?.deviceId == device.deviceId) {
        _disconnections.add(device.deviceId);
      }
    });
    await setRate(rateHz);
  }

  static BleCharacteristic _characteristic(BleService service, String uuid) =>
      service.characteristics.firstWhere(
        (item) => BleUuidParser.compareStrings(item.uuid, uuid),
        orElse: () => throw StateError('服務 ${service.uuid} 沒有特徵 $uuid'),
      );

  /// 下發取樣率指令（`ble_bridge.py::_async_command`）：200 Hz = `FF AA 03 0A 00`。
  Future<void> setRate(int rateHz) async {
    final write = _write;
    if (write == null) {
      return;
    }
    await write.write([
      0xFF,
      0xAA,
      0x03,
      rateHz >= 150 ? 0x0A : 0x09,
      0x00,
    ]);
  }

  Future<void> disconnect() async {
    final device = _connected;
    if (device == null) {
      return;
    }
    _connected = null;
    await _valueSubscription?.cancel();
    _valueSubscription = null;
    await _connectionSubscription?.cancel();
    _connectionSubscription = null;
    try {
      await _notify?.unsubscribe();
    } catch (_) {
      // 連線可能已經斷了。
    }
    try {
      await device.disconnect();
    } catch (_) {
      // 同上。
    }
    _notify = null;
    _write = null;
  }

  Future<void> dispose() async {
    await disconnect();
    await _scanSubscription?.cancel();
    await _notifications.close();
    await _disconnections.close();
  }
}
