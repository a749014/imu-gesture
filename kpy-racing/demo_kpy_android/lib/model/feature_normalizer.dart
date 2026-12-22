import 'dart:typed_data';

/// 用 checkpoint 內的統計量把特徵標準化，對應 `model/imu_model.py::normalize_inputs`。
class FeatureNormalizer {
  const FeatureNormalizer({
    required this.seqMean,
    required this.seqStd,
    required this.globalMean,
    required this.globalStd,
  });

  factory FeatureNormalizer.fromMeta(Map<String, dynamic> meta) =>
      FeatureNormalizer(
        seqMean: _doubles(meta['seq_mean']),
        seqStd: _doubles(meta['seq_std']),
        globalMean: _doubles(meta['global_mean']),
        globalStd: _doubles(meta['global_std']),
      );

  static const int sequenceChannels = 22;
  static const int sequenceSteps = 400;
  static const int globalFeatures = 382;

  /// 後端 blob 的 float32 數量：22×400 序列 + 382 全局特徵。
  static const int blobFloatCount =
      sequenceChannels * sequenceSteps + globalFeatures;

  final List<double> seqMean;
  final List<double> seqStd;
  final List<double> globalMean;
  final List<double> globalStd;

  /// 序列 `[22, 400]`，channel-major 展平。
  Float32List normalizeSequence(Float32List raw) =>
      _normalize(raw, seqMean, seqStd, 'sequence');

  /// 全局特徵 `[382]`。
  Float32List normalizeGlobals(Float32List raw) =>
      _normalize(raw, globalMean, globalStd, 'global');

  static Float32List _normalize(
    Float32List raw,
    List<double> mean,
    List<double> std,
    String name,
  ) {
    if (raw.length != mean.length || raw.length != std.length) {
      throw ArgumentError(
        '$name 長度不符：輸入 ${raw.length}，統計量 ${mean.length}',
      );
    }
    final out = Float32List(raw.length);
    for (var i = 0; i < raw.length; i++) {
      out[i] = ((raw[i] - mean[i]) / std[i]).clamp(-10.0, 10.0);
    }
    return out;
  }

  static List<double> _doubles(Object? value) => [
    for (final item in (value as List<dynamic>? ?? const []))
      (item as num).toDouble(),
  ];
}
