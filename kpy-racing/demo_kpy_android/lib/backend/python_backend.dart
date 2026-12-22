import 'dart:convert';

import 'package:flutter/services.dart';

import 'backend_events.dart';

/// 後端未安裝或尚未就緒時丟出。
class BackendUnavailable implements Exception {
  const BackendUnavailable(this.message);

  final String message;

  @override
  String toString() => message;
}

/// Dart ↔ Kotlin `PythonBridge` ↔ Python `bridge.py`。
///
/// 送出的資料一律包成 JSON 字串，blob 用 base64 編碼；
/// 回傳的 blob 則是 little-endian float32 的原始位元組。
class PythonBackend {
  PythonBackend({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel('demo_kpy/python');

  final MethodChannel _channel;

  Future<Map<String, dynamic>> info() async =>
      _decodeMap(await _invokeText('info'));

  Future<Map<String, dynamic>> init(Map<String, dynamic> config) async =>
      _decodeMap(await _invokeText('init', {'config': jsonEncode(config)}));

  Future<List<BackendEvent>> push({
    required Uint8List data,
    required List<int> sizes,
    required List<double> arrivalsMs,
    required int rateHz,
  }) async {
    final payload = jsonEncode({
      'data_b64': base64Encode(data),
      'sizes': sizes,
      'arrivals_ms': arrivalsMs,
      'rate_hz': rateHz,
    });
    final decoded = _decodeMap(await _invokeText('push', {'payload': payload}));
    final events = decoded['events'];
    if (events is! List) {
      return const [];
    }
    return [
      for (final item in events)
        if (item is Map) BackendEvent.fromJson(Map<String, dynamic>.from(item)),
    ];
  }

  Future<Uint8List> takeBlob(int blobId) async {
    final bytes = await _channel.invokeMethod<Uint8List>('takeBlob', {
      'blobId': blobId,
    });
    if (bytes == null) {
      throw const BackendUnavailable('後端沒有回傳 blob');
    }
    return bytes;
  }

  Future<Map<String, dynamic>> reset() async =>
      _decodeMap(await _invokeText('reset'));

  Future<String> _invokeText(String method, [Map<String, dynamic>? args]) async {
    try {
      final text = await _channel.invokeMethod<String>(method, args);
      if (text == null) {
        throw const BackendUnavailable('後端沒有回傳內容');
      }
      return text;
    } on PlatformException catch (e) {
      throw BackendUnavailable(e.message ?? e.code);
    } on MissingPluginException {
      throw const BackendUnavailable('此平台沒有 Python 後端');
    }
  }

  Map<String, dynamic> _decodeMap(String text) {
    final decoded = jsonDecode(text);
    if (decoded is! Map) {
      throw const BackendUnavailable('後端回傳的 JSON 不是物件');
    }
    return Map<String, dynamic>.from(decoded);
  }
}
