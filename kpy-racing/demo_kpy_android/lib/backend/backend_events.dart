/// Python 後端（`bridge.py`）送回的事件。
///
/// JSON 格式定義在 `docs/python_backend_contract.md`。
sealed class BackendEvent {
  const BackendEvent();

  factory BackendEvent.fromJson(Map<String, dynamic> json) =>
      switch (json['type']) {
        'status' => StatusEvent.fromJson(json),
        'window' => WindowEvent.fromJson(json),
        'gesture_final' => GestureFinalEvent.fromJson(json),
        'gesture_rejected' => GestureRejectedEvent.fromJson(json),
        _ => UnknownEvent(json),
      };
}

/// 串流與門控狀態。
class StatusEvent extends BackendEvent {
  const StatusEvent({
    required this.received,
    required this.buffered,
    required this.measuredRate,
    required this.gateState,
    required this.gateMessage,
    required this.gestureCount,
    required this.gateRejected,
  });

  factory StatusEvent.fromJson(Map<String, dynamic> json) => StatusEvent(
    received: _int(json['received']),
    buffered: _int(json['buffered']),
    measuredRate: _doubleOrNull(json['measured_rate']),
    gateState: json['gate_state'] as String? ?? 'waiting_contact',
    gateMessage: json['gate_message'] as String? ?? '',
    gestureCount: _int(json['gesture_count']),
    gateRejected: _int(json['gate_rejected']),
  );

  final int received;
  final int buffered;
  final double? measuredRate;
  final String gateState;
  final String gateMessage;
  final int gestureCount;
  final int gateRejected;
}

/// 某個 2 s 滑窗的特徵已算好；用 [blobId] 向後端取 float32 blob。
class WindowEvent extends BackendEvent {
  const WindowEvent({
    required this.gestureId,
    required this.startMs,
    required this.samples,
    required this.blobId,
    required this.activeRatio,
    required this.outsideMotionRatio,
    required this.outsideMotionStrength,
    required this.gravityBy,
  });

  factory WindowEvent.fromJson(Map<String, dynamic> json) => WindowEvent(
    gestureId: _int(json['gesture_id']),
    startMs: _double(json['start_ms']),
    samples: _int(json['samples']),
    blobId: _int(json['blob_id']),
    activeRatio: _doubleOrNull(json['active_ratio']) ?? 0,
    outsideMotionRatio: _doubleOrNull(json['outside_motion_ratio']),
    outsideMotionStrength: _doubleOrNull(json['outside_motion_strength']),
    gravityBy: json['gravity_by'] as String? ?? '',
  );

  final int gestureId;
  final double startMs;
  final int samples;
  final int blobId;
  final double activeRatio;
  final double? outsideMotionRatio;
  final double? outsideMotionStrength;
  final String gravityBy;
}

/// 手勢已確認結束，可以對 [windows] 投票。
class GestureFinalEvent extends BackendEvent {
  const GestureFinalEvent({
    required this.gestureId,
    required this.startS,
    required this.endS,
    required this.durationS,
    required this.startScore,
    required this.endScore,
    required this.endReason,
    required this.windows,
  });

  factory GestureFinalEvent.fromJson(Map<String, dynamic> json) =>
      GestureFinalEvent(
        gestureId: _int(json['gesture_id']),
        startS: _double(json['start_s']),
        endS: _double(json['end_s']),
        durationS: _double(json['duration_s']),
        startScore: _doubleOrNull(json['start_score']),
        endScore: _doubleOrNull(json['end_score']),
        endReason: json['end_reason'] as String?,
        windows: [
          for (final item in (json['windows'] as List<dynamic>? ?? const []))
            WindowRef.fromJson(item as Map<String, dynamic>),
        ],
      );

  final int gestureId;
  final double startS;
  final double endS;
  final double durationS;
  final double? startScore;
  final double? endScore;
  final String? endReason;
  final List<WindowRef> windows;
}

class WindowRef {
  const WindowRef({
    required this.startMs,
    required this.weight,
    required this.blobId,
  });

  factory WindowRef.fromJson(Map<String, dynamic> json) => WindowRef(
    startMs: _double(json['start_ms']),
    weight: _double(json['weight']),
    blobId: _int(json['blob_id']),
  );

  final double startMs;
  final double weight;
  final int blobId;
}

/// 門控通過但無法分類的手勢（例如視窗資料不足）。
class GestureRejectedEvent extends BackendEvent {
  const GestureRejectedEvent({required this.gestureId, required this.reason});

  factory GestureRejectedEvent.fromJson(Map<String, dynamic> json) =>
      GestureRejectedEvent(
        gestureId: _int(json['gesture_id']),
        reason: json['reason'] as String? ?? '',
      );

  final int gestureId;
  final String reason;
}

/// 舊版後端送來的事件；忽略即可。
class UnknownEvent extends BackendEvent {
  const UnknownEvent(this.json);

  final Map<String, dynamic> json;
}

int _int(Object? value) => value is num ? value.toInt() : 0;

double _double(Object? value) => value is num ? value.toDouble() : 0;

double? _doubleOrNull(Object? value) => value is num ? value.toDouble() : null;
