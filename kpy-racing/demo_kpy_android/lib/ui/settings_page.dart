import 'package:material_ui/material_ui.dart';

import '../actions/phone_action.dart';
import '../state/app_state.dart';
import 'widgets.dart';

class SettingsPage extends StatelessWidget {
  const SettingsPage({super.key, required this.state});

  final AppState state;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: state,
      builder: (context, _) {
        final theme = Theme.of(context);
        return ListView(
          padding: const EdgeInsets.only(bottom: 24),
          children: [
            SectionCard(
              title: '手勢綁定',
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    '手勢通過門檻後才會觸發；同一個手勢 0.3 秒內只觸發一次。',
                    style: theme.textTheme.bodySmall,
                  ),
                  const SizedBox(height: 8),
                  for (var id = 1; id <= 10; id++)
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 4),
                      child: Row(
                        children: [
                          SizedBox(width: 72, child: Text('手勢 $id')),
                          Expanded(
                            child: DropdownButtonFormField<PhoneAction?>(
                              initialValue: state.bindings[id],
                              isExpanded: true,
                              decoration: const InputDecoration(
                                isDense: true,
                                contentPadding: EdgeInsets.symmetric(
                                  horizontal: 12,
                                  vertical: 10,
                                ),
                              ),
                              items: [
                                const DropdownMenuItem<PhoneAction?>(
                                  value: null,
                                  child: Text('未綁定'),
                                ),
                                for (final action in PhoneAction.values)
                                  DropdownMenuItem<PhoneAction?>(
                                    value: action,
                                    child: Text(action.label),
                                  ),
                              ],
                              onChanged: (action) => state.setBinding(id, action),
                            ),
                          ),
                        ],
                      ),
                    ),
                ],
              ),
            ),
            SectionCard(
              title: '無障礙服務',
              trailing: StatusChip(
                ok: state.accessibilityEnabled,
                text: state.accessibilityEnabled ? '已開啟' : '未開啟',
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    '返回、主畫面、最近應用需要無障礙服務才能執行。'
                    '媒體控制不需要。',
                    style: theme.textTheme.bodySmall,
                  ),
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: state.openAccessibilitySettings,
                          icon: const Icon(Icons.settings_accessibility),
                          label: const Text('開啟系統設定'),
                        ),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: state.refreshAccessibility,
                          icon: const Icon(Icons.refresh),
                          label: const Text('重新檢查'),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            SectionCard(
              title: '信心門檻',
              trailing: Text('${(state.threshold * 100).round()}%'),
              child: Slider(
                value: state.threshold,
                min: 0.3,
                max: 0.9,
                divisions: 60,
                onChanged: state.setThreshold,
              ),
            ),
            SectionCard(
              title: '起止門控參數',
              child: _KeyValueList(data: state.config.gate),
            ),
            SectionCard(
              title: '活動段參數',
              child: _KeyValueList(data: state.config.active),
            ),
          ],
        );
      },
    );
  }
}

class _KeyValueList extends StatelessWidget {
  const _KeyValueList({required this.data});

  final Map<String, dynamic> data;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    if (data.isEmpty) {
      return const Text('未載入');
    }
    return Column(
      children: [
        for (final entry in data.entries)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 3),
            child: Row(
              children: [
                Expanded(child: Text(entry.key)),
                Text('${entry.value}', style: theme.textTheme.bodySmall),
              ],
            ),
          ),
      ],
    );
  }
}
