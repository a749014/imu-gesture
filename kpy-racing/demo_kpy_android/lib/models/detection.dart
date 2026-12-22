/// 一個 2 s 滑窗的投票紀錄。
class SlideWindow {
  const SlideWindow({
    required this.startS,
    required this.endS,
    required this.movementId,
    required this.confidence,
    required this.weight,
  });

  final double startS;
  final double endS;
  final int movementId;
  final double confidence;
  final double weight;
}

/// 一次完整手勢的結果（起止門控通過 → 滑窗投票）。
class Detection {
  const Detection({
    required this.index,
    required this.movementId,
    required this.confidence,
    required this.threshold,
    required this.gestureStartS,
    required this.gestureEndS,
    required this.votes,
    required this.voteCounts,
    required this.voteShare,
    required this.slides,
    this.startScore,
    this.endScore,
    this.endReason,
    this.latencyMs = 0,
  });

  final int index;
  final int movementId;
  final double confidence;
  final double threshold;
  final double gestureStartS;
  final double gestureEndS;

  /// 各類別的加權票數（MovementId → 權重和）。
  final Map<int, double> votes;

  /// 各類別的滑窗票數（MovementId → 窗數）。
  final Map<int, int> voteCounts;

  /// 勝出類別佔總權重的比例。
  final double voteShare;

  final List<SlideWindow> slides;
  final double? startScore;
  final double? endScore;
  final String? endReason;
  final double latencyMs;

  bool get isGesture => confidence >= threshold;

  double get durationS => gestureEndS - gestureStartS;

  /// 前三名（MovementId → 機率），依票數與加權機率和排序。
  List<MapEntry<int, double>> get top3 {
    final total = votes.values.fold<double>(0, (sum, value) => sum + value);
    if (total <= 0) {
      return const [];
    }
    final entries = votes.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    return entries
        .take(3)
        .map((entry) => MapEntry(entry.key, entry.value / total))
        .toList();
  }
}
