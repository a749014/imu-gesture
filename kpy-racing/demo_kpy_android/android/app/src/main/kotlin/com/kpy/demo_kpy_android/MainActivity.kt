package com.kpy.demo_kpy_android

import android.accessibilityservice.AccessibilityServiceInfo
import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.view.accessibility.AccessibilityManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {

    private lateinit var pythonBridge: PythonBridge
    private lateinit var mediaBridge: MediaBridge

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        val context = applicationContext
        pythonBridge = PythonBridge(context)
        mediaBridge = MediaBridge(context)

        val messenger = flutterEngine.dartExecutor.binaryMessenger

        // Dart ↔ Python 後端（見 PythonBridge.kt 的介面說明）。
        MethodChannel(messenger, CHANNEL_PYTHON).setMethodCallHandler { call, result ->
            when (call.method) {
                "info" -> handlePythonText(result, "info", null)
                "init" -> handlePythonText(result, "init", call.argument<String>("config") ?: "{}")
                "push" -> handlePythonText(result, "push", call.argument<String>("payload") ?: "{}")
                "reset" -> handlePythonText(result, "reset", null)
                "takeBlob" -> {
                    val blobId = call.argument<Int>("blobId")
                    if (blobId == null) {
                        result.error("BAD_ARGS", "缺少 blobId", null)
                    } else {
                        pythonBridge.callBlob(
                            "take_blob",
                            blobId,
                            { bytes -> result.success(bytes) },
                            { message -> result.error("PYTHON", message, null) },
                        )
                    }
                }
                else -> result.notImplemented()
            }
        }

        // Dart ↔ 手機操作（媒體控制、系統導覽）。
        MethodChannel(messenger, CHANNEL_ACTIONS).setMethodCallHandler { call, result ->
            when (call.method) {
                "perform" -> performAction(call, result)
                "accessibilityEnabled" -> result.success(isAccessibilityServiceEnabled())
                "openAccessibilitySettings" -> {
                    startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
                    result.success(true)
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun handlePythonText(result: MethodChannel.Result, name: String, arg: String?) {
        pythonBridge.callText(
            name,
            arg,
            { text -> result.success(text) },
            { message -> result.error("PYTHON", message, null) },
        )
    }

    private fun performAction(call: MethodCall, result: MethodChannel.Result) {
        val action = call.argument<String>("action")
        if (action == null) {
            result.error("BAD_ARGS", "缺少 action", null)
            return
        }
        when (action) {
            "play_pause", "next", "previous", "volume_up", "volume_down" -> {
                val error = mediaBridge.perform(action)
                if (error == null) {
                    result.success(true)
                } else {
                    result.error("MEDIA", error, null)
                }
            }
            "back", "home", "recents" -> {
                val service = GestureAccessibilityService.instance
                when {
                    service == null ->
                        result.error("ACCESSIBILITY", "尚未開啟無障礙服務", null)
                    service.perform(action) ->
                        result.success(true)
                    else ->
                        result.error("ACCESSIBILITY", "無障礙服務無法執行：$action", null)
                }
            }
            else -> result.error("UNKNOWN_ACTION", "未知的操作：$action", null)
        }
    }

    private fun isAccessibilityServiceEnabled(): Boolean {
        val manager = getSystemService(Context.ACCESSIBILITY_SERVICE) as AccessibilityManager
        val enabled = manager.getEnabledAccessibilityServiceList(
            AccessibilityServiceInfo.FEEDBACK_ALL_MASK
        )
        val expected = GestureAccessibilityService::class.java.name
        return enabled.any { info ->
            val service = info.resolveInfo?.serviceInfo
            service != null && service.packageName == packageName && service.name == expected
        }
    }

    private companion object {
        const val CHANNEL_PYTHON = "demo_kpy/python"
        const val CHANNEL_ACTIONS = "demo_kpy/actions"
    }
}
