/// 起止門控的狀態，與 `server.py::_refresh_gate_status` 的五種狀態對應。
enum GateState { waitingContact, confirmingStart, active, settling, waitRelease }

GateState gateStateFromName(String name) => switch (name) {
  'confirming_start' => GateState.confirmingStart,
  'active' => GateState.active,
  'settling' => GateState.settling,
  'wait_release' => GateState.waitRelease,
  _ => GateState.waitingContact,
};

String gateLabel(GateState state) => switch (state) {
  GateState.waitingContact => '等待落桌',
  GateState.confirmingStart => '確認起始',
  GateState.active => '手勢進行中',
  GateState.settling => '等待彙總',
  GateState.waitRelease => '動作超時',
};

String gateMessage(GateState state) => switch (state) {
  GateState.waitingContact => '等待手指落桌；不規則晃動不會直接觸發動作分類。',
  GateState.confirmingStart => '偵測到接觸候選，正在確認落桌和持續動作……',
  GateState.active => '手勢進行中；保持接觸完成動作，抬起手指結束。',
  GateState.settling => '已偵測到抬指，正在等待滑窗資料並彙總加權投票……',
  GateState.waitRelease => '動作超時，已取消。請靜止片刻再試。',
};
