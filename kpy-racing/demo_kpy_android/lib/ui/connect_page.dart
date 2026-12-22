import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import 'widgets.dart';

class ConnectPage extends StatelessWidget {
  const ConnectPage({super.key, required this.state});

  final AppState state;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: state,
      builder: (context, _) {
        final theme = Theme.of(context);
        final connected = state.connected;
        return ListView(
          padding: const EdgeInsets.only(bottom: 24),
          children: [
            SectionCard(
              title: '系統狀態',
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  _StatusRow(
                    ok: state.backendStatus == BackendStatus.ready,
                    label: 'Python 後端',
                    value: switch (state.backendStatus) {
                      BackendStatus.ready => '就緒',
                      BackendStatus.starting => '啟動中…',
                      BackendStatus.unavailable => '未就緒：${state.backendMessage}',
                      BackendStatus.unknown => '檢查中…',
                    },
                  ),
                  const SizedBox(height: 6),
                  _StatusRow(
                    ok: state.modelStatus == ModelStatus.ready,
                    label: 'ONNX 模型',
                    value: switch (state.modelStatus) {
                      ModelStatus.ready => '已載入',
                      ModelStatus.loading => '載入中…',
                      ModelStatus.missing => '尚未提供（等待模型轉換）',
                      ModelStatus.error => '錯誤：${state.modelMessage}',
                      ModelStatus.unknown => '檢查中…',
                    },
                  ),
                ],
              ),
            ),
            SectionCard(
              title: '藍牙',
              trailing: StatusChip(
                ok: state.adapterOn,
                text: state.adapterOn ? '已開啟' : '未開啟',
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    connected == null
                        ? '尚未連接感測器'
                        : '已連接 ${connected.name}\n${connected.deviceId}',
                    style: theme.textTheme.bodyMedium,
                  ),
                  if (state.bleMessage != null) ...[
                    const SizedBox(height: 8),
                    Text(
                      state.bleMessage!,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.error,
                      ),
                    ),
                  ],
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      Expanded(
                        child: FilledButton.icon(
                          onPressed: state.scanning ? state.stopScan : state.scan,
                          icon: Icon(
                            state.scanning
                                ? Icons.stop
                                : Icons.bluetooth_searching,
                          ),
                          label: Text(state.scanning ? '停止掃描' : '掃描裝置'),
                        ),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: connected == null ? null : state.disconnect,
                          icon: const Icon(Icons.link_off),
                          label: const Text('中斷連接'),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            SectionCard(
              title: '取樣率',
              child: SegmentedButton<int>(
                segments: const [
                  ButtonSegment(value: 100, label: Text('100 Hz')),
                  ButtonSegment(value: 200, label: Text('200 Hz')),
                ],
                selected: {state.rateHz},
                onSelectionChanged: (selection) =>
                    state.setRate(selection.first),
              ),
            ),
            SectionCard(
              title: '裝置清單',
              child: state.devices.isEmpty
                  ? Text(
                      state.scanning
                          ? '掃描中…'
                          : '尚未掃描。點「掃描裝置」列出附近的 WT 系列感測器。',
                    )
                  : Column(
                      children: [
                        for (final device in state.devices)
                          ListTile(
                            contentPadding: EdgeInsets.zero,
                            leading: const Icon(Icons.sensors),
                            title: Text(device.name),
                            subtitle: Text(
                              '${device.deviceId}　${device.rssi} dBm',
                            ),
                            trailing: FilledButton.tonal(
                              onPressed: connected?.deviceId == device.deviceId
                                  ? null
                                  : () => state.connect(device),
                              child: Text(
                                connected?.deviceId == device.deviceId
                                    ? '已連接'
                                    : '連接',
                              ),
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

class _StatusRow extends StatelessWidget {
  const _StatusRow({
    required this.ok,
    required this.label,
    required this.value,
  });

  final bool ok;
  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final color = ok
        ? const Color(0xFF4ADE80)
        : theme.colorScheme.onSurfaceVariant;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Icon(
          ok ? Icons.check_circle_outline : Icons.error_outline,
          size: 18,
          color: color,
        ),
        const SizedBox(width: 8),
        SizedBox(
          width: 92,
          child: Text(label, style: theme.textTheme.bodyMedium),
        ),
        Expanded(child: Text(value, style: theme.textTheme.bodySmall)),
      ],
    );
  }
}
