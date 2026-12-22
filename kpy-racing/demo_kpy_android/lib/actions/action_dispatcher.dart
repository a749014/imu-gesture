import 'package:flutter/services.dart';

import 'phone_action.dart';

/// Dart ↔ Kotlin 的手機操作（媒體控制、系統導覽）。
class PhoneActionDispatcher {
  PhoneActionDispatcher({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel('demo_kpy/actions');

  final MethodChannel _channel;

  /// 執行操作；失敗時丟出 [PlatformException]（`code` 為 `MEDIA` 或 `ACCESSIBILITY`）。
  Future<void> perform(PhoneAction action) async {
    await _channel.invokeMethod<bool>('perform', {'action': action.id});
  }

  Future<bool> accessibilityEnabled() async =>
      await _channel.invokeMethod<bool>('accessibilityEnabled') ?? false;

  Future<void> openAccessibilitySettings() =>
      _channel.invokeMethod<bool>('openAccessibilitySettings');
}
