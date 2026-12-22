import 'package:flutter_test/flutter_test.dart';

import 'package:demo_kpy_android/pipeline/vote.dart';

void main() {
  const classes = [1, 2, 3];

  WindowPrediction window(double startMs, List<double> probs) =>
      WindowPrediction(startMs: startMs, probs: probs);

  test('加權多數票：票數多者勝出，信心為加權平均機率', () {
    final result = weightedVote(
      windows: [
        window(0, [0.1, 0.8, 0.1]),
        window(100, [0.2, 0.7, 0.1]),
        window(200, [0.6, 0.3, 0.1]),
      ],
      weights: [1.0, 1.0, 0.2],
      classes: classes,
      threshold: 0.55,
    );

    expect(result.movementId, 2);
    expect(result.voteCounts, {1: 1, 2: 2});
    expect(result.votes[2], closeTo(2.0, 1e-9));
    expect(result.voteShare, closeTo(2.0 / 2.2, 1e-9));
    expect(result.confidence, closeTo((0.8 + 0.7 + 0.2 * 0.3) / 2.2, 1e-9));
    expect(result.isGesture, isTrue);
    expect(result.top3.map((entry) => entry.key).toList(), [2, 1, 3]);
  });

  test('平票時比加權機率和', () {
    final result = weightedVote(
      windows: [
        window(0, [0.6, 0.4, 0.0]),
        window(100, [0.3, 0.7, 0.0]),
      ],
      weights: [1.0, 1.0],
      classes: classes,
      threshold: 0.5,
    );

    expect(result.voteCounts, {1: 1, 2: 1});
    expect(result.movementId, 2);
    expect(result.confidence, closeTo(1.1 / 2.0, 1e-9));
  });

  test('票數與機率和都平手時，維持類別順序', () {
    final result = weightedVote(
      windows: [
        window(0, [0.5, 0.5, 0.0]),
        window(100, [0.5, 0.5, 0.0]),
      ],
      weights: [1.0, 1.0],
      classes: classes,
      threshold: 0.5,
    );

    expect(result.movementId, 1);
  });

  test('權重總和為零時每窗等權', () {
    final result = weightedVote(
      windows: [
        window(0, [0.7, 0.2, 0.1]),
        window(100, [0.6, 0.3, 0.1]),
        window(200, [0.1, 0.8, 0.1]),
      ],
      weights: [0.0, 0.0, 0.0],
      classes: classes,
      threshold: 0.55,
    );

    expect(result.movementId, 1);
    expect(result.voteCounts, {1: 2, 2: 1});
    expect(result.voteShare, closeTo(2 / 3, 1e-9));
  });

  test('信心低於門檻時不算手勢', () {
    final result = weightedVote(
      windows: [
        window(0, [0.4, 0.35, 0.25]),
        window(100, [0.45, 0.35, 0.2]),
      ],
      weights: [1.0, 1.0],
      classes: classes,
      threshold: 0.55,
    );

    expect(result.movementId, 1);
    expect(result.confidence, closeTo(0.425, 1e-9));
    expect(result.isGesture, isFalse);
  });
}
