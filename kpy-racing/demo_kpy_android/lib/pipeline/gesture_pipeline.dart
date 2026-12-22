import 'dart:math' as math;

import '../backend/backend_events.dart';
import '../backend/python_backend.dart';
import '../model/onnx_classifier.dart';
import '../models/detection.dart';
import 'vote.dart';

/// 把後端事件串成「視窗 → 模型 → 投票 → 一次手勢結果」。
///
/// 每個 `window` 事件一送來就立刻取 blob 並分類，結果暫存在手勢底下；
/// `gesture_final` 到時再依後端給的權重投票，對應 `server.py` 的
/// `_advance_slide_vote` + `_vote_slides`。
class GesturePipeline {
  GesturePipeline(this._backend, this._classifier, {required this.threshold});

  static const int _maxPendingWindows = 256;

  final PythonBackend _backend;
  final OnnxClassifier _classifier;

  double threshold;

  /// gestureId → (blobId → 機率)。
  final Map<int, Map<int, List<double>>> _pending = {};

  List<int> get classes => _classifier.classes;

  Future<void> onWindow(WindowEvent event) async {
    final probs = await _classify(event.blobId);
    (_pending[event.gestureId] ??= {})[event.blobId] = probs;
    while (_pending.length > 1 &&
        _pending.values.fold<int>(0, (sum, item) => sum + item.length) >
            _maxPendingWindows) {
      _pending.remove(_pending.keys.first);
    }
  }

  void onRejected(int gestureId) => _pending.remove(gestureId);

  /// 對一個已確認結束的手勢投票；沒有可用的滑窗時回傳 null。
  Future<Detection?> onFinal(GestureFinalEvent event, int index) async {
    final cached = _pending.remove(event.gestureId) ?? const {};
    final predictions = <WindowPrediction>[];
    final weights = <double>[];
    final slides = <SlideWindow>[];
    final started = Stopwatch()..start();

    for (final window in event.windows) {
      final probs = cached[window.blobId] ?? await _classify(window.blobId);
      if (probs.length != classes.length) {
        continue;
      }
      predictions.add(WindowPrediction(startMs: window.startMs, probs: probs));
      weights.add(window.weight);
      var top = 0;
      for (var i = 1; i < probs.length; i++) {
        if (probs[i] > probs[top]) {
          top = i;
        }
      }
      slides.add(
        SlideWindow(
          startS: window.startMs / 1000.0,
          endS: window.startMs / 1000.0 + 2.0,
          movementId: classes[top],
          confidence: probs[top],
          weight: window.weight,
        ),
      );
    }
    if (predictions.isEmpty) {
      return null;
    }

    final result = weightedVote(
      windows: predictions,
      weights: weights,
      classes: classes,
      threshold: threshold,
    );
    return Detection(
      index: index,
      movementId: result.movementId,
      confidence: result.confidence,
      threshold: threshold,
      gestureStartS: event.startS,
      gestureEndS: event.endS,
      votes: result.votes,
      voteCounts: result.voteCounts,
      voteShare: result.voteShare,
      slides: slides,
      startScore: event.startScore,
      endScore: event.endScore,
      endReason: event.endReason,
      latencyMs: started.elapsedMicroseconds / 1000.0,
    );
  }

  Future<List<double>> _classify(int blobId) async =>
      _classifier.predictProbsFromBlob(await _backend.takeBlob(blobId));
}

/// 供 UI 顯示用：把機率向量轉成（類別, 機率）。
List<MapEntry<int, double>> ranked(Map<int, double> probabilities) {
  final entries = probabilities.entries.toList()
    ..sort((a, b) => b.value.compareTo(a.value));
  return entries.take(math.min(3, entries.length)).toList();
}
