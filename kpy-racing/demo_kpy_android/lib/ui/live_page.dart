import 'package:material_ui/material_ui.dart';

import '../models/detection.dart';
import '../models/gate_state.dart';
import '../state/app_state.dart';
import 'widgets.dart';

class LivePage extends StatelessWidget {
  const LivePage({super.key, required this.state});

  final AppState state;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: state,
      builder: (context, _) {
        final theme = Theme.of(context);
        final last = state.last;
        return ListView(
          padding: const EdgeInsets.only(bottom: 24),
          children: [
            if (!state.mock && !state.pipelineReady)
              SectionCard(
                title: '尚未就緒',
                child: Text(
                  '後端或模型尚未就緒，現在無法進行手勢分類。'
                  '連接頁的「系統狀態」會說明原因。',
                  style: theme.textTheme.bodyMedium,
                ),
              ),
            SectionCard(
              title: '起止門控',
              trailing: StatusChip(
                ok: state.gate == GateState.active,
                text: gateLabel(state.gate),
              ),
              child: Text(
                state.gateMessage.isEmpty
                    ? gateMessage(state.gate)
                    : state.gateMessage,
              ),
            ),
            SectionCard(
              title: '串流',
              child: Row(
                children: [
                  Expanded(
                    child: StatTile(label: '已收樣本', value: '${state.received}'),
                  ),
                  Expanded(
                    child: StatTile(
                      label: '實測頻率',
                      value: state.measuredRate == 0
                          ? '—'
                          : state.measuredRate.toStringAsFixed(1),
                      unit: 'Hz',
                    ),
                  ),
                  Expanded(
                    child: StatTile(
                      label: '已完成手勢',
                      value: '${state.gestureCount}',
                    ),
                  ),
                ],
              ),
            ),
            SectionCard(
              title: '最近一次結果',
              trailing: FilledButton.tonalIcon(
                onPressed: state.simulateGesture,
                icon: const Icon(Icons.play_arrow),
                label: const Text('模擬手勢'),
              ),
              child: last == null
                  ? const Text('尚無結果。連接感測器後完成一次手勢，或點「模擬手勢」測試畫面。')
                  : _DetectionView(detection: last),
            ),
            SectionCard(
              title: '動作日誌',
              child: state.log.isEmpty
                  ? const Text('（空）')
                  : Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        for (final line in state.log.take(12))
                          Padding(
                            padding: const EdgeInsets.symmetric(vertical: 3),
                            child: Text(
                              line,
                              style: theme.textTheme.bodySmall,
                            ),
                          ),
                      ],
                    ),
            ),
          ],
        );
      },
    );
  }
}

class _DetectionView extends StatelessWidget {
  const _DetectionView({required this.detection});

  final Detection detection;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final confidence = (detection.confidence * 100).toStringAsFixed(1);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Expanded(
              child: Text(
                '手勢 ${detection.movementId}',
                style: theme.textTheme.headlineMedium,
              ),
            ),
            StatusChip(
              ok: detection.isGesture,
              text: detection.isGesture ? '有效' : '低於門檻',
            ),
          ],
        ),
        const SizedBox(height: 4),
        Text(
          '信心 $confidence%　門檻 ${(detection.threshold * 100).round()}%　'
          '${detection.slides.length} 個滑窗',
          style: theme.textTheme.bodyMedium,
        ),
        Text(
          '手勢 ${detection.gestureStartS.toStringAsFixed(2)}–'
          '${detection.gestureEndS.toStringAsFixed(2)} s'
          '（${detection.durationS.toStringAsFixed(2)} s）',
          style: theme.textTheme.bodySmall,
        ),
        const SizedBox(height: 12),
        for (final entry in detection.top3)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 3),
            child: Row(
              children: [
                SizedBox(width: 64, child: Text('手勢 ${entry.key}')),
                Expanded(child: LinearProgressIndicator(value: entry.value)),
                SizedBox(
                  width: 56,
                  child: Text(
                    '${(entry.value * 100).toStringAsFixed(1)}%',
                    textAlign: TextAlign.end,
                  ),
                ),
              ],
            ),
          ),
        const SizedBox(height: 12),
        Text('滑窗投票', style: theme.textTheme.titleSmall),
        const SizedBox(height: 4),
        for (final slide in detection.slides)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 2),
            child: Text(
              '${slide.startS.toStringAsFixed(2)}–${slide.endS.toStringAsFixed(2)} s'
              '　id ${slide.movementId}　信心 ${slide.confidence.toStringAsFixed(2)}'
              '　權重 ${slide.weight.toStringAsFixed(2)}',
              style: theme.textTheme.bodySmall,
            ),
          ),
      ],
    );
  }
}
