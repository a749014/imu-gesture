import 'dart:ui' show Size;

import 'package:flutter_test/flutter_test.dart';

import 'package:demo_kpy_android/main.dart';

/// 測試視窗改成又高又窄，讓 ListView 裡的每張卡片都會被建立，
/// 這樣才能直接用文字尋找畫面下方的內容。
Future<void> pumpApp(WidgetTester tester) async {
  tester.view.physicalSize = const Size(600, 3600);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
  await tester.pumpWidget(const KpyApp(mock: true));
  await tester.pumpAndSettle();
}

void main() {
  testWidgets('三個頁面可以切換，綁定預設為未綁定', (WidgetTester tester) async {
    await pumpApp(tester);

    expect(find.text('KPY 手勢遙控'), findsOneWidget);
    expect(find.text('系統狀態'), findsOneWidget);
    expect(find.text('尚未連接感測器'), findsOneWidget);

    await tester.tap(find.text('即時'));
    await tester.pumpAndSettle();
    expect(find.text('起止門控'), findsOneWidget);
    expect(find.text('等待落桌'), findsOneWidget);

    await tester.tap(find.text('設定'));
    await tester.pumpAndSettle();
    expect(find.text('手勢綁定'), findsOneWidget);
    expect(find.text('未綁定'), findsNWidgets(10));
    expect(find.text('無障礙服務'), findsOneWidget);
    expect(find.text('起止門控參數'), findsOneWidget);
  });

  testWidgets('掃描、連接、模擬手勢都會更新畫面', (WidgetTester tester) async {
    await pumpApp(tester);

    await tester.tap(find.text('掃描裝置'));
    await tester.pump(const Duration(seconds: 1));
    await tester.pumpAndSettle();
    expect(find.text('WT9011DCL-BT50'), findsNWidgets(2));

    await tester.tap(find.text('連接').first);
    await tester.pumpAndSettle();
    expect(find.textContaining('已連接 WT9011DCL-BT50'), findsOneWidget);

    await tester.tap(find.text('即時'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('模擬手勢'));
    await tester.pumpAndSettle();
    expect(find.text('手勢 6'), findsWidgets);
    expect(find.text('有效'), findsOneWidget);
    expect(find.textContaining('手勢 #1'), findsOneWidget);
    expect(find.text('（模擬，未觸發操作）'), findsOneWidget);
  });
}
