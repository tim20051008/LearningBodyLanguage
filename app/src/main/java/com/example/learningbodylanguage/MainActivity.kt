package com.example.learningbodylanguage // 保留你原本的 package 名稱

import android.Manifest
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.view.ViewGroup
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.google.accompanist.permissions.ExperimentalPermissionsApi
import com.google.accompanist.permissions.isGranted
import com.google.accompanist.permissions.rememberPermissionState
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import kotlinx.coroutines.delay
import java.util.concurrent.Executors
import kotlin.math.abs

// 簡化骨架連線：手臂 + 肩膀 + 軀幹
val POSE_CONNECTIONS = listOf(
    11 to 12,
    11 to 13, 13 to 15,
    12 to 14, 14 to 16,
    11 to 23, 12 to 24, 23 to 24
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    CameraPermissionScreen()
                }
            }
        }
    }
}

@OptIn(ExperimentalPermissionsApi::class)
@Composable
fun CameraPermissionScreen() {
    val cameraPermissionState = rememberPermissionState(Manifest.permission.CAMERA)

    if (cameraPermissionState.status.isGranted) {
        SixSevenGameScreen()
    } else {
        Column(
            modifier = Modifier.fillMaxSize(),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text(text = "需要相機權限來玩 67 速度大挑戰！")
            Spacer(modifier = Modifier.height(16.dp))
            Button(onClick = { cameraPermissionState.launchPermissionRequest() }) {
                Text("授權相機權限")
            }
        }
    }
}

@Composable
fun SixSevenGameScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    // 遊戲狀態（★ 已改為 30 秒）
    var isPlaying by remember { mutableStateOf(false) }
    var isFinished by remember { mutableStateOf(false) }
    var timeLeft by remember { mutableIntStateOf(30) }
    var score by remember { mutableIntStateOf(0) }

    // 追蹤上一次哪隻手比較高：0=尚未開始, 1=左手高, -1=右手高
    var lastState by remember { mutableIntStateOf(0) }

    var poseLandmarks by remember { mutableStateOf<List<NormalizedLandmark>>(emptyList()) }
    var imageWidth by remember { mutableIntStateOf(1) }
    var imageHeight by remember { mutableIntStateOf(1) }

    // 倒數計時器（30 秒）
    LaunchedEffect(isPlaying) {
        if (isPlaying) {
            while (timeLeft > 0) {
                delay(1000L)
                timeLeft--
            }
            isPlaying = false
            isFinished = true
        }
    }

    // 初始化 PoseLandmarker（若實機不支援 GPU 閃退，可把 .setDelegate(Delegate.GPU) 刪掉）
    val poseLandmarker = remember {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath("pose_landmarker_lite.task")
            .setDelegate(Delegate.GPU)
            .build()

        val options = PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setMinPoseDetectionConfidence(0.4f)
            .setMinPosePresenceConfidence(0.4f)
            .setMinTrackingConfidence(0.4f)
            .setResultListener { result, _ ->
                if (result.landmarks().isNotEmpty()) {
                    val landmarks = result.landmarks()[0]
                    poseLandmarks = landmarks

                    // 遊戲進行中才計數
                    if (isPlaying) {
                        val leftWristY = landmarks[15].y()
                        val rightWristY = landmarks[16].y()

                        // 雙手高度差閾值（數字越大代表要揮得越高才算一次）
                        val threshold = 0.06f
                        val diff = leftWristY - rightWristY

                        if (abs(diff) > threshold) {
                            val currentState = if (diff < 0) 1 else -1
                            if (lastState != 0 && currentState != lastState) {
                                score++
                            }
                            lastState = currentState
                        }
                    }
                } else {
                    poseLandmarks = emptyList()
                }
            }
            .setErrorListener { error ->
                Log.e("MediaPipe", "偵測錯誤: ${error.message}")
            }
            .build()

        PoseLandmarker.createFromOptions(context, options)
    }

    DisposableEffect(Unit) {
        onDispose {
            poseLandmarker.close()
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        // 1. 相機預覽層
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }

                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()

                    val preview = Preview.Builder().build().also {
                        it.setSurfaceProvider(previewView.surfaceProvider)
                    }

                    val imageAnalyzer = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()

                    val backgroundExecutor = Executors.newSingleThreadExecutor()
                    imageAnalyzer.setAnalyzer(backgroundExecutor) { imageProxy ->
                        val rawBitmap = imageProxy.toBitmap()
                        val rotationDegrees = imageProxy.imageInfo.rotationDegrees.toFloat()

                        val matrix = Matrix().apply {
                            postRotate(rotationDegrees)
                        }
                        val rotatedBitmap = Bitmap.createBitmap(
                            rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
                        )

                        imageWidth = rotatedBitmap.width
                        imageHeight = rotatedBitmap.height

                        val mpImage = BitmapImageBuilder(rotatedBitmap).build()
                        poseLandmarker.detectAsync(mpImage, System.currentTimeMillis())
                        imageProxy.close()
                    }

                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            CameraSelector.DEFAULT_FRONT_CAMERA,
                            preview,
                            imageAnalyzer
                        )
                    } catch (exc: Exception) {
                        Log.e("CameraX", "綁定相機失敗", exc)
                    }
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        // 2. 骨架繪製層（放大左手藍點與右手紅點）
        Canvas(modifier = Modifier.fillMaxSize()) {
            if (poseLandmarks.isNotEmpty() && imageWidth > 0 && imageHeight > 0) {
                val scale = maxOf(size.width / imageWidth, size.height / imageHeight)
                val scaledWidth = imageWidth * scale
                val scaledHeight = imageHeight * scale
                val offsetX = (size.width - scaledWidth) / 2f
                val offsetY = (size.height - scaledHeight) / 2f

                fun toOffset(index: Int): Offset {
                    val lm = poseLandmarks[index]
                    return Offset(
                        x = (1f - lm.x()) * scaledWidth + offsetX,
                        y = lm.y() * scaledHeight + offsetY
                    )
                }

                // 畫綠色手臂與軀幹
                for ((start, end) in POSE_CONNECTIONS) {
                    if (start < poseLandmarks.size && end < poseLandmarks.size) {
                        drawLine(
                            color = Color(0xFF00E676),
                            start = toOffset(start),
                            end = toOffset(end),
                            strokeWidth = 10f,
                            cap = StrokeCap.Round
                        )
                    }
                }

                // 畫左手腕（大藍點）與右手腕（大紅點）
                if (poseLandmarks.size > 16) {
                    drawCircle(color = Color(0xFF2979FF), radius = 26f, center = toOffset(15))
                    drawCircle(color = Color(0xFFFF1744), radius = 26f, center = toOffset(16))
                }
            }
        }

        // 3. 上方計分板（剩餘時間 + 目前 67 次數）
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
                .padding(top = 48.dp, start = 20.dp, end = 20.dp),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Surface(
                color = Color.Black.copy(alpha = 0.7f),
                shape = MaterialTheme.shapes.large
            ) {
                Column(
                    modifier = Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text("剩餘時間", color = Color.LightGray, fontSize = 14.sp)
                    Text(
                        text = "${timeLeft}s",
                        color = if (timeLeft <= 10) Color(0xFFFF5252) else Color.White,
                        fontSize = 32.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }

            Surface(
                color = Color.Black.copy(alpha = 0.7f),
                shape = MaterialTheme.shapes.large
            ) {
                Column(
                    modifier = Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text("67 次數", color = Color.LightGray, fontSize = 14.sp)
                    Text(
                        text = "$score",
                        color = Color(0xFFFFD600),
                        fontSize = 32.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }

        // 4. 下方控制按鈕 / 結算卡片
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 48.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            if (isFinished) {
                Surface(
                    color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.95f),
                    shape = MaterialTheme.shapes.extraLarge,
                    modifier = Modifier.padding(bottom = 16.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 32.dp, vertical = 20.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Text("時間到！", fontSize = 22.sp, fontWeight = FontWeight.Bold)
                        Spacer(modifier = Modifier.height(8.dp))
                        Text(
                            text = "你 30 秒做了 $score 次 67！",
                            fontSize = 20.sp,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }

            Button(
                onClick = {
                    score = 0
                    timeLeft = 30
                    lastState = 0
                    isFinished = false
                    isPlaying = !isPlaying
                },
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (isPlaying) Color(0xFFFF5252) else Color(0xFF00C853)
                ),
                contentPadding = PaddingValues(horizontal = 36.dp, vertical = 16.dp)
            ) {
                Text(
                    text = when {
                        isPlaying -> "停止挑戰"
                        isFinished -> "再玩一次！"
                        else -> "開始 67 挑戰 (30秒)"
                    },
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Bold
                )
            }
        }
    }
}