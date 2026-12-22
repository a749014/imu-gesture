package com.kpy.demo_kpy_android

import android.content.Context
import android.media.AudioManager
import android.view.KeyEvent

/**
 * 媒體控制：播放/暫停、上一首、下一首、音量加、音量減。
 * 不需要特殊權限；媒體鍵會送到目前的使用中媒體工作階段。
 */
class MediaBridge(context: Context) {

    private val audioManager =
        context.getSystemService(Context.AUDIO_SERVICE) as AudioManager

    /** 成功時回傳 null，失敗時回傳錯誤訊息。 */
    fun perform(action: String): String? = when (action) {
        "play_pause" -> mediaKey(KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE)
        "next" -> mediaKey(KeyEvent.KEYCODE_MEDIA_NEXT)
        "previous" -> mediaKey(KeyEvent.KEYCODE_MEDIA_PREVIOUS)
        "volume_up" -> adjustVolume(AudioManager.ADJUST_RAISE)
        "volume_down" -> adjustVolume(AudioManager.ADJUST_LOWER)
        else -> "未知的媒體操作：$action"
    }

    private fun mediaKey(keyCode: Int): String? = try {
        audioManager.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, keyCode))
        audioManager.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_UP, keyCode))
        null
    } catch (e: Exception) {
        "媒體鍵發送失敗：${e.message}"
    }

    private fun adjustVolume(direction: Int): String? = try {
        audioManager.adjustStreamVolume(
            AudioManager.STREAM_MUSIC,
            direction,
            AudioManager.FLAG_SHOW_UI,
        )
        null
    } catch (e: Exception) {
        "音量調整失敗：${e.message}"
    }
}
