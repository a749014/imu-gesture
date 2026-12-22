import 'dart:math' as math;

/// 一個滑窗的預測；[probs] 的順序與 `classes` 相同。
class WindowPrediction {
  const WindowPrediction({required this.startMs, required this.probs});

  final double startMs;
  final List<double> probs;
}

class VoteResult {
  const VoteResult({
    required this.movementId,
    required this.confidence,
    required this.isGesture,
    required this.top3,
    required this.votes,
    required this.voteCounts,
    required this.voteShare,
  });

  final int movementId;
  final double confidence;
  final bool isGesture;
  final List<MapEntry<int, double>> top3;
  final Map<int, double> votes;
  final Map<int, int> voteCounts;
  final double voteShare;
}

/// 運動加權多數票，對應 `server.py::_vote_slides` 的算術部分。
///
/// 每個滑窗對自己的 top-1 類別投一票，權重由 Python 後端給定
/// （`active_ratio × outside_vote_factor`）。平票時比加權機率和；
/// 信心為勝出類別的加權平均機率。
///
/// 與 server 的差異：server 在權重總和趨近 0 時會退回只用
/// `outside_vote_factor`；這裡改為等權。Python 後端應在送出權重前
/// 先套用該退回規則。
VoteResult weightedVote({
  required List<WindowPrediction> windows,
  required List<double> weights,
  required List<int> classes,
  required double threshold,
}) {
  final n = classes.length;
  if (n == 0 || windows.isEmpty) {
    throw ArgumentError('weightedVote 需要至少一個類別與一個滑窗');
  }

  final votes = List<double>.filled(n, 0);
  final counts = List<int>.filled(n, 0);
  final probSum = List<double>.filled(n, 0);
  var usedWeight = 0.0;

  final pairCount = math.min(windows.length, weights.length);
  for (var i = 0; i < pairCount; i++) {
    final probs = windows[i].probs;
    if (probs.length != n) {
      continue;
    }
    final weight = weights[i];
    usedWeight += weight;
    final top = _argMax(probs);
    votes[top] += weight;
    counts[top] += 1;
    for (var c = 0; c < n; c++) {
      probSum[c] += weight * probs[c];
    }
  }

  if (usedWeight <= 1e-9) {
    // 沒有可用的權重：每個滑窗等權投一票。
    // 票數重新統計（server 在這個分支會重複計數一次，屬於邊緣情況的瑕疵，這裡不沿用）。
    usedWeight = 0;
    counts.fillRange(0, n, 0);
    for (final window in windows) {
      if (window.probs.length != n) {
        continue;
      }
      usedWeight += 1;
      final top = _argMax(window.probs);
      votes[top] += 1;
      counts[top] += 1;
    }
  }

  // 票數多的排前面；平票比加權機率和；再平則維持類別順序（與 server 的穩定排序一致）。
  int compare(int a, int b) {
    final byVotes = votes[b].compareTo(votes[a]);
    if (byVotes != 0) {
      return byVotes;
    }
    final byProbSum = probSum[b].compareTo(probSum[a]);
    if (byProbSum != 0) {
      return byProbSum;
    }
    return a.compareTo(b);
  }

  final order = List<int>.generate(n, (i) => i)..sort(compare);
  final best = order.first;

  final hasProbSum = probSum.any((value) => value != 0);
  final List<MapEntry<int, double>> top3;
  final double confidence;
  if (hasProbSum && usedWeight > 0) {
    top3 = [
      for (final i in order.take(3)) MapEntry(classes[i], probSum[i] / usedWeight),
    ];
    confidence = probSum[best] / usedWeight;
  } else {
    // 沒有機率可用：取單窗信心最高的那一窗。
    var base = windows.first;
    var baseConfidence = -1.0;
    for (final window in windows) {
      if (window.probs.length != n) {
        continue;
      }
      final value = window.probs.reduce(math.max);
      if (value > baseConfidence) {
        base = window;
        baseConfidence = value;
      }
    }
    final ranked = List<int>.generate(n, (i) => i)
      ..sort((a, b) => base.probs[b].compareTo(base.probs[a]));
    top3 = [
      for (final i in ranked.take(3)) MapEntry(classes[i], base.probs[i]),
    ];
    confidence = baseConfidence < 0 ? 0 : baseConfidence;
  }

  final voteMap = <int, double>{};
  final countMap = <int, int>{};
  for (var i = 0; i < n; i++) {
    if (counts[i] > 0) {
      voteMap[classes[i]] = votes[i];
      countMap[classes[i]] = counts[i];
    }
  }

  return VoteResult(
    movementId: classes[best],
    confidence: confidence,
    isGesture: confidence >= threshold,
    top3: top3,
    votes: voteMap,
    voteCounts: countMap,
    voteShare: usedWeight > 0 ? votes[best] / usedWeight : 0,
  );
}

int _argMax(List<double> values) {
  var best = 0;
  for (var i = 1; i < values.length; i++) {
    if (values[i] > values[best]) {
      best = i;
    }
  }
  return best;
}
