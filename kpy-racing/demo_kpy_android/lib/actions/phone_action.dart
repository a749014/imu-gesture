/// 手勢可以綁定的手機操作。
///
/// `id` 與 Kotlin 端 `MediaBridge` / `GestureAccessibilityService` 的動作名稱一致。
enum PhoneAction {
  playPause('play_pause', '播放 / 暫停', false),
  next('next', '下一首', false),
  previous('previous', '上一首', false),
  volumeUp('volume_up', '音量加', false),
  volumeDown('volume_down', '音量減', false),
  back('back', '返回', true),
  home('home', '主畫面', true),
  recents('recents', '最近應用', true);

  const PhoneAction(this.id, this.label, this.isNavigation);

  final String id;
  final String label;

  /// 需要無障礙服務的操作。
  final bool isNavigation;

  static PhoneAction? fromId(String? id) {
    for (final action in values) {
      if (action.id == id) {
        return action;
      }
    }
    return null;
  }
}
