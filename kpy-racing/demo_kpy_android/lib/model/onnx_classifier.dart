import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'feature_normalizer.dart';

/// 模型或 `kpy_meta.json` 尚未提供時丟出。
class ModelNotAvailable implements Exception {
  const ModelNotAvailable(this.message);

  final String message;

  @override
  String toString() => message;
}

/// ResNet1D 的 ONNX 推論。
///
/// 預期的檔案（由匯出腳本產生）：
/// - `assets/model/kpy_resnet1d.onnx`：輸入 `sequence [1,22,400]`、
///   `global_features [1,382]`，輸出 `logits [1,10]`
/// - `assets/model/kpy_meta.json`：`classes`、`seq_mean`、`seq_std`、
///   `global_mean`、`global_std`
class OnnxClassifier {
  OnnxClassifier._(
    this._session,
    this.normalizer,
    this.classes,
    this._sequenceInput,
    this._globalInput,
  );

  final OrtSession _session;
  final FeatureNormalizer normalizer;
  final List<int> classes;
  final String _sequenceInput;
  final String _globalInput;

  static Future<OnnxClassifier> load({
    String modelAsset = 'assets/model/kpy_resnet1d.onnx',
    String metaAsset = 'assets/model/kpy_meta.json',
  }) async {
    final Map<String, dynamic> meta;
    try {
      meta = jsonDecode(await rootBundle.loadString(metaAsset))
          as Map<String, dynamic>;
    } catch (e) {
      throw ModelNotAvailable('尚未提供 kpy_meta.json（$e）');
    }
    final classes = [
      for (final item in (meta['classes'] as List<dynamic>? ?? const []))
        (item as num).toInt(),
    ];
    if (classes.isEmpty) {
      throw const ModelNotAvailable('kpy_meta.json 缺少 classes');
    }

    final OrtSession session;
    try {
      session = await OnnxRuntime().createSessionFromAsset(
        modelAsset,
        options: OrtSessionOptions(),
      );
    } catch (e) {
      throw ModelNotAvailable('無法載入 ONNX 模型（$e）');
    }
    final inputs = session.inputNames;
    if (inputs.length < 2) {
      await session.close();
      throw ModelNotAvailable('模型輸入數量不符：${inputs.length}');
    }
    final sequenceInput = _pickName(inputs, const ['sequence'], const ['seq']);
    final globalInput = _pickName(
      inputs.where((name) => name != sequenceInput).toList(),
      const ['global_features', 'globals'],
      const ['global'],
    );

    return OnnxClassifier._(
      session,
      FeatureNormalizer.fromMeta(meta),
      classes,
      sequenceInput,
      globalInput,
    );
  }

  static String _pickName(
    List<String> names,
    List<String> preferred,
    List<String> contains,
  ) {
    for (final candidate in preferred) {
      if (names.contains(candidate)) {
        return candidate;
      }
    }
    for (final keyword in contains) {
      for (final name in names) {
        if (name.toLowerCase().contains(keyword)) {
          return name;
        }
      }
    }
    return names.first;
  }

  /// 輸入原始特徵 blob（22×400 + 382 個 little-endian float32），回傳各類別機率。
  Future<List<double>> predictProbsFromBlob(Uint8List blob) {
    if (blob.lengthInBytes != FeatureNormalizer.blobFloatCount * 4) {
      throw ArgumentError(
        'blob 大小不符：${blob.lengthInBytes} bytes，'
        '預期 ${FeatureNormalizer.blobFloatCount * 4}',
      );
    }
    final floats = Float32List.view(
      blob.buffer,
      blob.offsetInBytes,
      FeatureNormalizer.blobFloatCount,
    );
    final seqLength =
        FeatureNormalizer.sequenceChannels * FeatureNormalizer.sequenceSteps;
    return predictProbs(
      normalizer.normalizeSequence(
        Float32List.sublistView(floats, 0, seqLength),
      ),
      normalizer.normalizeGlobals(Float32List.sublistView(floats, seqLength)),
    );
  }

  /// 輸入已標準化的序列與全局特徵，回傳 softmax 後的各類別機率。
  Future<List<double>> predictProbs(
    Float32List sequence,
    Float32List globals,
  ) async {
    final sequenceValue = await OrtValue.fromList(sequence, const [
      1,
      FeatureNormalizer.sequenceChannels,
      FeatureNormalizer.sequenceSteps,
    ]);
    final globalValue = await OrtValue.fromList(globals, const [
      1,
      FeatureNormalizer.globalFeatures,
    ]);
    try {
      final outputs = await _session.run({
        _sequenceInput: sequenceValue,
        _globalInput: globalValue,
      });
      try {
        final output = outputs[_session.outputNames.first] ?? outputs.values.first;
        final logits = [
          for (final value in await output.asFlattenedList())
            (value as num).toDouble(),
        ];
        return _softmax(logits);
      } finally {
        for (final value in outputs.values) {
          await value.dispose();
        }
      }
    } finally {
      await sequenceValue.dispose();
      await globalValue.dispose();
    }
  }

  Future<void> dispose() => _session.close();

  static List<double> _softmax(List<double> logits) {
    if (logits.isEmpty) {
      throw StateError('模型輸出為空');
    }
    final maxLogit = logits.reduce(math.max);
    final exps = [for (final value in logits) math.exp(value - maxLogit)];
    final total = exps.fold<double>(0, (sum, value) => sum + value);
    return [for (final value in exps) value / total];
  }
}
