package com.kpy.demo_kpy_android

import android.content.Context
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import com.chaquo.python.PyException
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform

/**
 * 在專屬執行緒上啟動 Chaquopy，並把 Dart 端的呼叫轉給 Python 模組 `bridge`。
 *
 * Python 後端（`android/app/src/main/python/bridge.py`）必須提供：
 *
 *   info()                      -> str    JSON，後端與套件版本
 *   init(config_json: str)      -> str    JSON
 *   push(payload_json: str)     -> str    JSON，事件清單
 *   take_blob(blob_id: int)     -> bytes  little-endian float32
 *   reset()                     -> str    JSON
 *
 * 所有 Python 呼叫都排進同一條 HandlerThread 佇列，因此天然序列化；
 * 結果一律回到主執行緒再交給 MethodChannel。
 */
class PythonBridge(appContext: Context) {

    enum class State { Starting, Ready, Unavailable }

    private val thread = HandlerThread("kpy-python").apply { start() }
    private val pythonHandler = Handler(thread.looper)
    private val mainHandler = Handler(Looper.getMainLooper())

    // 只在 Python 執行緒上讀寫。
    private var module: PyObject? = null

    @Volatile
    var state: State = State.Starting
        private set

    @Volatile
    var unavailableReason: String? = null
        private set

    init {
        pythonHandler.post { startOnPythonThread(appContext) }
    }

    private fun startOnPythonThread(context: Context) {
        try {
            if (!Python.isStarted()) {
                Python.start(AndroidPlatform(context))
            }
            val found = Python.getInstance().getModule("bridge")
            if (found == null) {
                state = State.Unavailable
                unavailableReason = "Python 後端尚未安裝（找不到模組 bridge）"
            } else {
                module = found
                state = State.Ready
                unavailableReason = null
            }
        } catch (e: Throwable) {
            state = State.Unavailable
            unavailableReason = "Python 啟動失敗：${e.javaClass.simpleName}: ${e.message}"
        }
    }

    /** 呼叫回傳字串的 bridge 函式（info / init / push / reset）。 */
    fun callText(
        name: String,
        arg: String?,
        onResult: (String) -> Unit,
        onError: (String) -> Unit,
    ) {
        runOnPython(onResult, onError) { mod ->
            call(mod, name, arg).use { it.toString() }
        }
    }

    /** 呼叫回傳 bytes 的 bridge 函式（take_blob）。 */
    fun callBlob(
        name: String,
        arg: Int,
        onResult: (ByteArray) -> Unit,
        onError: (String) -> Unit,
    ) {
        runOnPython(onResult, onError) { mod ->
            call(mod, name, arg).use { it.toJava(ByteArray::class.java) }
        }
    }

    private fun call(mod: PyObject, name: String, arg: Any?): PyObject =
        if (arg == null) mod.callAttr(name) else mod.callAttr(name, arg)

    private fun <T> runOnPython(
        onResult: (T) -> Unit,
        onError: (String) -> Unit,
        block: (PyObject) -> T,
    ) {
        pythonHandler.post {
            try {
                val mod = module
                    ?: throw IllegalStateException(
                        unavailableReason ?: "Python 尚未就緒"
                    )
                val value = block(mod)
                mainHandler.post { onResult(value) }
            } catch (e: PyException) {
                val message = "PYTHON_ERROR: ${e.message}"
                mainHandler.post { onError(message) }
            } catch (e: Throwable) {
                val message = "${e.javaClass.simpleName}: ${e.message}"
                mainHandler.post { onError(message) }
            }
        }
    }
}
