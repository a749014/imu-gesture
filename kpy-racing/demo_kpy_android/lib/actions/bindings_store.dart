import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

import 'phone_action.dart';

/// 手勢（MovementId 1–10）→ 手機操作的綁定，存在裝置本機。
class BindingsStore {
  BindingsStore(this._prefs);

  static const _key = 'gesture_bindings_v1';

  final SharedPreferences _prefs;

  static Future<BindingsStore> open() async =>
      BindingsStore(await SharedPreferences.getInstance());

  Map<int, PhoneAction> load() {
    final text = _prefs.getString(_key);
    if (text == null) {
      return {};
    }
    try {
      final decoded = jsonDecode(text) as Map<String, dynamic>;
      return {
        for (final entry in decoded.entries)
          if (int.tryParse(entry.key) != null &&
              PhoneAction.fromId(entry.value as String?) != null)
            int.parse(entry.key): PhoneAction.fromId(entry.value as String?)!,
      };
    } catch (_) {
      return {};
    }
  }

  Future<void> save(Map<int, PhoneAction> bindings) => _prefs.setString(
    _key,
    jsonEncode({
      for (final entry in bindings.entries) '${entry.key}': entry.value.id,
    }),
  );
}
