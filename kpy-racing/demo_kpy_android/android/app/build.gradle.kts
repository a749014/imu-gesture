plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
    // Chaquopy 必須在 Android 與 Flutter 插件之後套用。
    id("com.chaquo.python")
}

android {
    namespace = "com.kpy.demo_kpy_android"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // TODO: Specify your own unique Application ID (https://developer.android.com/studio/build/application-id.html).
        applicationId = "com.kpy.demo_kpy_android"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        // Chaquopy 17.2 要求 minSdk ≥ 24。
        minSdk = 24
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName

        ndk {
            // Python 直譯器是原生元件：實機用 arm64，x86_64 模擬器也要能跑。
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {
        release {
            // TODO: Add your own signing config for the release build.
            // Signing with the debug keys for now, so `flutter run --release` works.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

chaquopy {
    defaultConfig {
        // App 內的 Python 版本；建置機上的 Python 次版號必須相同（見 buildPython）。
        version = "3.11"
        // 可用環境變數 CHAQUOPY_BUILD_PYTHON 覆寫；預設為 ~/chaquopy-build-env（Python 3.11 的 venv）。
        buildPython(
            System.getenv("CHAQUOPY_BUILD_PYTHON")
                ?: "${System.getProperty("user.home")}/chaquopy-build-env/bin/python"
        )
        pip {
            // Chaquopy 套件庫中 Android 版 numpy 1.26.2 是 Python 3.11 的最後一版。
            // scipy 沒有 Python 3.11 的 Android wheel，PyWavelets 也沒有；
            // 兩者由 Python 後端的相容層（numpy 實作）提供。
            install("numpy==1.26.2")
        }
    }
}

flutter {
    source = "../.."
}
