import 'dart:convert';

import 'package:flutter/services.dart' show rootBundle;

/// 從 `assets/config/` 讀到的門控與活動段設定（複製自 `demo_kpy/config`）。
class AppConfig {
  const AppConfig({
    required this.gate,
    required this.active,
    required this.gateEnabled,
    required this.windowEnabled,
  });

  static const empty = AppConfig(
    gate: {},
    active: {},
    gateEnabled: true,
    windowEnabled: false,
  );

  final Map<String, dynamic> gate;
  final Map<String, dynamic> active;
  final bool gateEnabled;
  final bool windowEnabled;

  static Future<AppConfig> load() async {
    try {
      final gateJson = jsonDecode(
        await rootBundle.loadString('assets/config/gate_thresholds.json'),
      ) as Map<String, dynamic>;
      final activeJson = jsonDecode(
        await rootBundle.loadString('assets/config/active_thresholds.json'),
      ) as Map<String, dynamic>;
      return AppConfig(
        gate: Map<String, dynamic>.from(gateJson['gate'] as Map),
        active: Map<String, dynamic>.from(activeJson['active'] as Map),
        gateEnabled: gateJson['enabled'] as bool? ?? true,
        windowEnabled: gateJson['window_enabled'] as bool? ?? false,
      );
    } catch (_) {
      return empty;
    }
  }

  /// 傳給 Python 後端 `bridge.init` 的設定。
  Map<String, dynamic> toBackendJson({
    required int rateHz,
    required double threshold,
  }) => {
    'fs': 200.0,
    'window_sec': 2.0,
    'step_sec': 0.1,
    'threshold': threshold,
    'rate_hz': rateHz,
    'gate_enabled': gateEnabled,
    'window_enabled': windowEnabled,
    'gate': gate,
    'active': active,
  };
}
