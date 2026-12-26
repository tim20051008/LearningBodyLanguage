plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.example.learningbodylanguage"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.example.learningbodylanguage"
        minSdk = 29
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    buildFeatures {
        compose = true
    }
    androidResources {
        noCompress += listOf("task", "tflite")
    }
}

dependencies {
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    testImplementation(libs.junit)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
    debugImplementation(libs.androidx.compose.ui.tooling)
    // 1. CameraX（用來開前鏡頭、顯示預覽畫面與即時抓幀）
    val cameraxVersion = "1.4.0"
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")
    // 2. MediaPipe Tasks Vision（用來偵測上半身骨架 Pose 與手部關鍵點 Hand）
    implementation("com.google.mediapipe:tasks-vision:0.10.20")
    // 3. TensorFlow Lite / LiteRT（如果你之後要把自己訓練的 .tflite 模型放進來推論）
    //implementation("org.tensorflow:tensorflow-lite:2.16.1")
    //implementation("org.tensorflow:tensorflow-lite-support:0.4.4")
    // 4. Accompanist Permissions（在 Jetpack Compose 中處理相機權限最方便）
    implementation("com.google.accompanist:accompanist-permissions:0.36.0")
    implementation("androidx.camera:camera-video:1.4.0") // 如果你原本 cameraX 是別的版本，請改成一樣的數字
}