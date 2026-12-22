import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';

import 'package:demo_kpy_android/model/feature_normalizer.dart';

void main() {
  const normalizer = FeatureNormalizer(
    seqMean: [0.0, 1.0],
    seqStd: [2.0, 0.5],
    globalMean: [10.0],
    globalStd: [5.0],
  );

  test('標準化並夾在 ±10', () {
    final sequence = normalizer.normalizeSequence(
      Float32List.fromList([4.0, 1.25]),
    );
    expect(sequence[0], closeTo(2.0, 1e-6));
    expect(sequence[1], closeTo(0.5, 1e-6));

    final globals = normalizer.normalizeGlobals(Float32List.fromList([1000.0]));
    expect(globals[0], closeTo(10.0, 1e-6));
  });

  test('長度不符時丟出 ArgumentError', () {
    expect(
      () => normalizer.normalizeSequence(Float32List(3)),
      throwsArgumentError,
    );
  });
}
