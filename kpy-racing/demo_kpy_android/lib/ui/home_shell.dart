import 'package:material_ui/material_ui.dart';

import '../state/app_state.dart';
import 'connect_page.dart';
import 'live_page.dart';
import 'settings_page.dart';

class HomeShell extends StatefulWidget {
  const HomeShell({super.key, required this.state});

  final AppState state;

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _index = 0;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('KPY 手勢遙控'),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: Center(
              child: Chip(
                label: Text(widget.state.mock ? 'UI 測試版' : '手勢綁定'),
              ),
            ),
          ),
        ],
      ),
      body: IndexedStack(
        index: _index,
        children: [
          ConnectPage(state: widget.state),
          LivePage(state: widget.state),
          SettingsPage(state: widget.state),
        ],
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (index) {
          setState(() => _index = index);
          // 使用者可能剛從系統設定開啟無障礙服務。
          if (index == 2) {
            widget.state.refreshAccessibility();
          }
        },
        destinations: const [
          NavigationDestination(icon: Icon(Icons.bluetooth), label: '連接'),
          NavigationDestination(icon: Icon(Icons.timeline), label: '即時'),
          NavigationDestination(icon: Icon(Icons.tune), label: '設定'),
        ],
      ),
    );
  }
}
