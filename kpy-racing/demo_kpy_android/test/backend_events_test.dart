import 'package:flutter_test/flutter_test.dart';

import 'package:demo_kpy_android/backend/backend_events.dart';
import 'package:demo_kpy_android/model/feature_normalizer.dart';

void main() {
  test('status 事件', () {
    final event = BackendEvent.fromJson({
      'type': 'status',
      'received': 1200,
      'buffered': 1000,
      'measured_rate': 198.6,
      'gate_state': 'active',
      'gate_message': '手勢進行中',
      'gesture_count': 3,
      'gate_rejected': 1,
    });

    expect(event, isA<StatusEvent>());
    final status = event as StatusEvent;
    expect(status.received, 1200);
    expect(status.measuredRate, closeTo(198.6, 1e-9));
    expect(status.gateState, 'active');
    expect(status.gateRejected, 1);
  });

  test('window 與 gesture_final 事件', () {
    final window = BackendEvent.fromJson({
      'type': 'window',
      'gesture_id': 7,
      'start_ms': 1500.5,
      'samples': 400,
      'blob_id': 42,
      'active_ratio': 0.62,
      'outside_motion_ratio': 0.11,
      'outside_motion_strength': 0.12,
      'gravity_by': 'angle',
    }) as WindowEvent;

    expect(window.gestureId, 7);
    expect(window.startMs, closeTo(1500.5, 1e-9));
    expect(window.blobId, 42);
    expect(window.activeRatio, closeTo(0.62, 1e-9));
    expect(window.outsideMotionRatio, closeTo(0.11, 1e-9));

    final finalEvent = BackendEvent.fromJson({
      'type': 'gesture_final',
      'gesture_id': 7,
      'start_s': 1.5,
      'end_s': 2.4,
      'duration_s': 0.9,
      'start_score': 0.81,
      'end_score': 0.77,
      'end_reason': 'quiet',
      'windows': [
        {'start_ms': 400.0, 'weight': 0.48, 'blob_id': 41},
        {'start_ms': 1500.5, 'weight': 0.3, 'blob_id': 42},
      ],
    }) as GestureFinalEvent;

    expect(finalEvent.gestureId, 7);
    expect(finalEvent.durationS, closeTo(0.9, 1e-9));
    expect(finalEvent.endReason, 'quiet');
    expect(finalEvent.windows, hasLength(2));
    expect(finalEvent.windows.last.blobId, 42);
    expect(finalEvent.windows.last.weight, closeTo(0.3, 1e-9));
  });

  test('未知事件不會造成例外', () {
    final event = BackendEvent.fromJson({'type': 'something_new'});
    expect(event, isA<UnknownEvent>());
  });

  test('blob 格式：22×400 + 382 個 float32', () {
    expect(FeatureNormalizer.blobFloatCount, 9182);
    expect(FeatureNormalizer.blobFloatCount * 4, 36728);
  });
}
