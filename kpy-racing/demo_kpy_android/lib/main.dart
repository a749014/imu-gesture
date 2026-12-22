import 'package:material_ui/material_ui.dart';

import 'state/app_state.dart';
import 'ui/home_shell.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const KpyApp());
}

class KpyApp extends StatefulWidget {
  const KpyApp({super.key, this.mock = false});

  /// true 時不碰藍牙、後端與手機操作，只用假資料跑 UI（測試用）。
  final bool mock;

  @override
  State<KpyApp> createState() => _KpyAppState();
}

class _KpyAppState extends State<KpyApp> {
  late final AppState _state = (widget.mock ? AppState.mock() : AppState())
    ..init();

  @override
  void dispose() {
    _state.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'KPY 手勢遙控',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF00E5FF),
          brightness: Brightness.dark,
        ),
        scaffoldBackgroundColor: const Color(0xFF0B0F14),
      ),
      home: HomeShell(state: _state),
    );
  }
}
