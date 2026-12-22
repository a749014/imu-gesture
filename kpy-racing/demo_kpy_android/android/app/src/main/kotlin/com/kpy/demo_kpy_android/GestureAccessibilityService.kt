package com.kpy.demo_kpy_android

import android.accessibilityservice.AccessibilityService
import android.view.accessibility.AccessibilityEvent

/**
 * 系統導覽：返回、主畫面、最近應用。
 *
 * 這類全域動作只有無障礙服務能執行，使用者需到
 * 「設定 → 無障礙 → 已下載的應用程式」開啟本服務。
 * 服務與 App 在同一個行程，MainActivity 透過 [instance] 呼叫。
 */
class GestureAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: GestureAccessibilityService? = null
            private set
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onDestroy() {
        if (instance === this) {
            instance = null
        }
        super.onDestroy()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) = Unit

    override fun onInterrupt() = Unit

    /** 執行一個導覽動作；成功回傳 true。 */
    fun perform(action: String): Boolean = when (action) {
        "back" -> performGlobalAction(GLOBAL_ACTION_BACK)
        "home" -> performGlobalAction(GLOBAL_ACTION_HOME)
        "recents" -> performGlobalAction(GLOBAL_ACTION_RECENTS)
        else -> false
    }
}
