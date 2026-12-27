package com.example.learningbodylanguage // 保留你原本的 package 名稱

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.media.MediaMetadataRetriever
import android.media.MediaPlayer
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.Size
import android.view.ViewGroup
import android.widget.MediaController
import android.widget.Toast
import android.widget.VideoView
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.MirrorMode
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.*
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sqrt

// 上半身骨架連線（移除臉部，保留雙肩、手臂、軀幹）
val POSE_CONNECTIONS = listOf(
    11 to 12,
    11 to 13, 13 to 15,
    12 to 14, 14 to 16,
    11 to 23, 12 to 24, 23 to 24
)

// 雙手 21 個關節的完整手指連線
val HAND_CONNECTIONS = listOf(
    0 to 1, 1 to 2, 2 to 3, 3 to 4,         // 大拇指
    0 to 5, 5 to 6, 6 to 7, 7 to 8,         // 食指
    0 to 9, 9 to 10, 10 to 11, 11 to 12,    // 中指
    0 to 13, 13 to 14, 14 to 15, 15 to 16,  // 無名指
    0 to 17, 17 to 18, 18 to 19, 19 to 20,  // 小指
    5 to 9, 9 to 13, 13 to 17               // 掌骨橫向連線
)

// 混合架構：同時支援靜態（單格圖片）與動態（多格影片序列，含手臂 + 手指關節）
data class ActionTemplate(
    val actionName: String,
    val isDynamic: Boolean,
    val armVector: FloatArray,                  // 靜態用：手臂向量
    val handVector: FloatArray?,                // 靜態用：手指 21 關節向量
    val sequence: List<FloatArray>? = null,     // 動態用：連續多格的手臂向量序列
    val handSequence: List<FloatArray?>? = null // 動態用：連續多格的手指 21 關節向量序列
)

// 只計算「手肘、手腕、手掌」相對肩中點的動態向量
fun extractDynamicArmVector(landmarks: List<NormalizedLandmark>): FloatArray? {
    if (landmarks.size < 23) return null
    val leftShoulder = landmarks[11]
    val rightShoulder = landmarks[12]

    val centerX = (leftShoulder.x() + rightShoulder.x()) / 2f
    val centerY = (leftShoulder.y() + rightShoulder.y()) / 2f

    val shoulderWidth = hypot(
        (leftShoulder.x() - rightShoulder.x()).toDouble(),
        (leftShoulder.y() - rightShoulder.y()).toDouble()
    ).toFloat()

    if (shoulderWidth < 0.01f) return null

    val armIndices = listOf(13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
    val vector = FloatArray(armIndices.size * 2)
    armIndices.forEachIndexed { i, lmIndex ->
        vector[i * 2] = (landmarks[lmIndex].x() - centerX) / shoulderWidth
        vector[i * 2 + 1] = (landmarks[lmIndex].y() - centerY) / shoulderWidth
    }
    return vector
}

// 提取單手 21 個關節的正規化向量（相對手腕點 0，除以手掌長度點 0~9）
fun extractHandVector(handLandmarks: List<NormalizedLandmark>): FloatArray? {
    if (handLandmarks.size < 21) return null
    val wrist = handLandmarks[0]
    val middleMcp = handLandmarks[9]

    val palmSize = hypot(
        (middleMcp.x() - wrist.x()).toDouble(),
        (middleMcp.y() - wrist.y()).toDouble()
    ).toFloat()

    if (palmSize < 0.01f) return null

    val vector = FloatArray(21 * 2)
    for (i in 0 until 21) {
        vector[i * 2] = (handLandmarks[i].x() - wrist.x()) / palmSize
        vector[i * 2 + 1] = (handLandmarks[i].y() - wrist.y()) / palmSize
    }
    return vector
}

fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
    var dot = 0f
    var normA = 0f
    var normB = 0f
    for (i in a.indices) {
        dot += a[i] * b[i]
        normA += a[i] * a[i]
        normB += b[i] * b[i]
    }
    val denom = sqrt(normA) * sqrt(normB)
    return if (denom == 0f) 0f else (dot / denom).coerceIn(0f, 1f)
}

// 靜態比對：75% 手指 + 25% 手臂（並加入手臂位置防呆，避免沒舉手誤判）
fun calculateStaticScore(
    armVec: FloatArray,
    handVec: FloatArray?,
    template: ActionTemplate
): Float {
    val armScore = cosineSimilarity(armVec, template.armVector)
    if (armScore < 0.72f) return 0f

    return if (template.handVector != null && handVec != null) {
        val handScore = cosineSimilarity(handVec, template.handVector)
        0.25f * armScore + 0.75f * handScore
    } else if (template.handVector != null && handVec == null) {
        0f
    } else {
        armScore
    }
}

// 動態比對：簡易 DTW（動態時間規整），同時結合手臂軌跡 (60%) 與手指形狀 (40%)
fun calculateDtwSimilarity(
    seqA: List<FloatArray>,
    seqB: List<FloatArray>,
    handSeqA: List<FloatArray?>? = null,
    handSeqB: List<FloatArray?>? = null
): Float {
    val n = seqA.size
    val m = seqB.size
    if (n == 0 || m == 0) return 0f

    val dtw = Array(n + 1) { FloatArray(m + 1) { Float.POSITIVE_INFINITY } }
    dtw[0][0] = 0f

    for (i in 1..n) {
        for (j in 1..m) {
            val armCost = 1f - cosineSimilarity(seqA[i - 1], seqB[j - 1])
            val hA = handSeqA?.getOrNull(i - 1)
            val hB = handSeqB?.getOrNull(j - 1)
            val cost = if (hA != null && hB != null) {
                val handCost = 1f - cosineSimilarity(hA, hB)
                0.6f * armCost + 0.4f * handCost
            } else {
                armCost
            }
            val prevMin = min(dtw[i - 1][j], min(dtw[i][j - 1], dtw[i - 1][j - 1]))
            dtw[i][j] = cost + prevMin
        }
    }
    val avgCost = dtw[n][m] / (n + m)
    return (1f - avgCost * 1.5f).coerceIn(0f, 1f)
}

// 省電觸發開關：檢查最近幾格的手腕是否有明顯移動
fun isHandMoving(recentArmFrames: List<FloatArray>): Boolean {
    if (recentArmFrames.size < 4) return false
    val latest = recentArmFrames.last()
    val earlier = recentArmFrames[recentArmFrames.size - 4]
    // 手腕索引在 armVector 中為 4,5 (左手腕15) 和 6,7 (右手腕16)
    val leftMove = hypot((latest[4] - earlier[4]).toDouble(), (latest[5] - earlier[5]).toDouble())
    val rightMove = hypot((latest[6] - earlier[6]).toDouble(), (latest[7] - earlier[7]).toDouble())
    return maxOf(leftMove, rightMove) > 0.12
}

// 涵蓋全部 8 種 EXIF 方向標籤（旋轉＋翻轉）
fun loadCorrectedBitmap(filePath: String): Bitmap? {
    val bitmap = BitmapFactory.decodeFile(filePath) ?: return null
    return try {
        val exif = ExifInterface(filePath)
        val orientation = exif.getAttributeInt(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL
        )
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> {
                matrix.setRotate(180f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.setRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.setRotate(-90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(270f)
            else -> return bitmap
        }
        Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    } catch (e: Exception) {
        Log.e("ImageLoad", "讀取 EXIF 失敗", e)
        bitmap
    }
}

// 取得某個動作資料夾的代表縮圖（圖片直接讀，影片取第 0.5 秒畫面）
fun loadThumbnailForAction(actionDir: File): Bitmap? {
    val firstFile = actionDir.listFiles()?.firstOrNull { it.isFile } ?: return null
    return if (firstFile.extension.equals("mp4", ignoreCase = true)) {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(firstFile.absolutePath)
            retriever.getFrameAtTime(500_000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
        } catch (e: Exception) {
            null
        } finally {
            retriever.release()
        }
    } else {
        loadCorrectedBitmap(firstFile.absolutePath)
    }
}

// 共用：從 actions 資料夾讀取所有範本（圖片=靜態，影片=12格動態序列含手臂+手指）
suspend fun loadAllActionTemplates(context: android.content.Context): List<ActionTemplate> =
    withContext(Dispatchers.IO) {
        val resultList = mutableListOf<ActionTemplate>()
        val actionsRoot = File(context.filesDir, "actions")
        if (!actionsRoot.exists() || !actionsRoot.isDirectory) return@withContext resultList

        val poseLandmarker = PoseLandmarker.createFromOptions(
            context,
            PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .build()
        )
        val handLandmarker = HandLandmarker.createFromOptions(
            context,
            HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .setNumHands(1)
                .setMinHandDetectionConfidence(0.35f)
                .setMinHandPresenceConfidence(0.35f)
                .build()
        )

        try {
            actionsRoot.listFiles()?.filter { it.isDirectory }?.forEach { actionDir ->
                val actionName = actionDir.name
                actionDir.listFiles()?.filter { it.isFile }?.forEach { file ->
                    if (file.extension.equals("mp4", ignoreCase = true)) {
                        // 影片：均勻擷取 12 格，同時記錄手臂與手指 21 點關節序列
                        val retriever = MediaMetadataRetriever()
                        try {
                            retriever.setDataSource(file.absolutePath)
                            val durationMs = retriever.extractMetadata(
                                MediaMetadataRetriever.METADATA_KEY_DURATION
                            )?.toLongOrNull() ?: 1000L

                            val sampleCount = 12
                            val seq = mutableListOf<FloatArray>()
                            val handSeq = mutableListOf<FloatArray?>()

                            for (i in 0 until sampleCount) {
                                val ratio = 0.08f + (0.84f * i / (sampleCount - 1))
                                val timeUs = (durationMs * ratio * 1000L).toLong()
                                val frame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
                                if (frame != null) {
                                    val mpImg = BitmapImageBuilder(frame).build()
                                    val pRes = poseLandmarker.detect(mpImg)
                                    val hRes = handLandmarker.detect(mpImg)
                                    if (pRes.landmarks().isNotEmpty()) {
                                        extractDynamicArmVector(pRes.landmarks()[0])?.let { armVec ->
                                            seq.add(armVec)
                                            val handVec = if (hRes.landmarks().isNotEmpty()) {
                                                extractHandVector(hRes.landmarks()[0])
                                            } else null
                                            handSeq.add(handVec)
                                        }
                                    }
                                    frame.recycle()
                                }
                            }
                            if (seq.size >= 4) {
                                resultList.add(
                                    ActionTemplate(
                                        actionName = actionName,
                                        isDynamic = true,
                                        armVector = seq[seq.size / 2],
                                        handVector = handSeq.filterNotNull().firstOrNull(),
                                        sequence = seq,
                                        handSequence = handSeq
                                    )
                                )
                            }
                        } catch (e: Exception) {
                            Log.e("LoadTemplates", "讀取影片序列失敗", e)
                        } finally {
                            retriever.release()
                        }
                    } else {
                        // 圖片：提取靜態手臂 + 手指 21 點特徵
                        val bitmap = loadCorrectedBitmap(file.absolutePath)
                        if (bitmap != null) {
                            val mpImg = BitmapImageBuilder(bitmap).build()
                            val pRes = poseLandmarker.detect(mpImg)
                            val hRes = handLandmarker.detect(mpImg)
                            if (pRes.landmarks().isNotEmpty()) {
                                val armVec = extractDynamicArmVector(pRes.landmarks()[0])
                                val handVec = if (hRes.landmarks().isNotEmpty()) {
                                    extractHandVector(hRes.landmarks()[0])
                                } else null
                                if (armVec != null) {
                                    resultList.add(
                                        ActionTemplate(
                                            actionName = actionName,
                                            isDynamic = false,
                                            armVector = armVec,
                                            handVector = handVec,
                                            sequence = null,
                                            handSequence = null
                                        )
                                    )
                                }
                            }
                            bitmap.recycle()
                        }
                    }
                }
            }
        } finally {
            poseLandmarker.close()
            handLandmarker.close()
        }
        resultList
    }

enum class AppScreen {
    HOME,
    DICTIONARY,
    PRACTICE,
    TRANSLATE,
    RECORD,
    RECORD_IMAGE_OPTIONS,
    RECORD_VIDEO_OPTIONS,
    CAPTURE_PHOTO,
    IMPORT_PHOTO,
    CAPTURE_VIDEO,
    IMPORT_VIDEO,
    ACTION_LIBRARY,
    ACTION_DETAIL,
    MEDIA_PREVIEW
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    MainAppNavigation()
                }
            }
        }
    }
}

@Composable
fun MainAppNavigation() {
    val context = LocalContext.current
    var currentScreen by remember { mutableStateOf(AppScreen.HOME) }
    var pendingPermissionScreen by remember { mutableStateOf<AppScreen?>(null) }

    var showNameDialog by remember { mutableStateOf(false) }
    var targetScreenAfterName by remember { mutableStateOf<AppScreen?>(null) }
    var actionNameInput by remember { mutableStateOf("") }
    var currentActionName by remember { mutableStateOf("") }

    var selectedActionFolder by remember { mutableStateOf<String?>(null) }
    var selectedMediaFile by remember { mutableStateOf<File?>(null) }

    fun copyUriToActionFolder(uri: Uri, actionName: String, isVideo: Boolean, index: Int): File? {
        return try {
            val actionDir = File(context.filesDir, "actions/$actionName").apply {
                if (!exists()) mkdirs()
            }
            val prefix = if (isVideo) "import_video" else "import_photo"
            val ext = if (isVideo) "mp4" else "jpg"
            val destFile = File(actionDir, "${prefix}_${System.currentTimeMillis()}_$index.$ext")

            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(destFile).use { output ->
                    input.copyTo(output)
                }
            }
            destFile
        } catch (e: Exception) {
            Log.e("ImportMedia", "匯入檔案失敗", e)
            null
        }
    }

    val pickPhotoLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia()
    ) { uris: List<Uri> ->
        if (uris.isNotEmpty()) {
            var successCount = 0
            uris.forEachIndexed { index, uri ->
                val savedFile = copyUriToActionFolder(uri, currentActionName, isVideo = false, index = index)
                if (savedFile != null) successCount++
            }
            Toast.makeText(context, "已成功匯入 $successCount 張「$currentActionName」圖片！", Toast.LENGTH_LONG).show()
            currentScreen = AppScreen.RECORD
        } else {
            Toast.makeText(context, "未選取任何圖片", Toast.LENGTH_SHORT).show()
        }
    }

    val pickVideoLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia()
    ) { uris: List<Uri> ->
        if (uris.isNotEmpty()) {
            var successCount = 0
            uris.forEachIndexed { index, uri ->
                val savedFile = copyUriToActionFolder(uri, currentActionName, isVideo = true, index = index)
                if (savedFile != null) successCount++
            }
            Toast.makeText(context, "已成功匯入 $successCount 部「$currentActionName」影片！", Toast.LENGTH_LONG).show()
            currentScreen = AppScreen.RECORD
        } else {
            Toast.makeText(context, "未選取任何影片", Toast.LENGTH_SHORT).show()
        }
    }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            pendingPermissionScreen?.let { target ->
                if (target == AppScreen.TRANSLATE || target == AppScreen.PRACTICE) {
                    currentScreen = target
                } else {
                    targetScreenAfterName = target
                    actionNameInput = ""
                    showNameDialog = true
                }
            }
        } else {
            Toast.makeText(context, "需要相機權限才能使用此功能喔！", Toast.LENGTH_SHORT).show()
        }
        pendingPermissionScreen = null
    }

    val galleryPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            pendingPermissionScreen?.let { target ->
                targetScreenAfterName = target
                actionNameInput = ""
                showNameDialog = true
            }
        } else {
            Toast.makeText(context, "需要相簿存取權限才能匯入檔案喔！", Toast.LENGTH_SHORT).show()
        }
        pendingPermissionScreen = null
    }

    fun requestCameraAndNavigate(targetScreen: AppScreen) {
        val permission = Manifest.permission.CAMERA
        if (ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED) {
            if (targetScreen == AppScreen.TRANSLATE || targetScreen == AppScreen.PRACTICE) {
                currentScreen = targetScreen
            } else {
                targetScreenAfterName = targetScreen
                actionNameInput = ""
                showNameDialog = true
            }
        } else {
            pendingPermissionScreen = targetScreen
            cameraPermissionLauncher.launch(permission)
        }
    }

    fun requestGalleryAndName(targetScreen: AppScreen, isVideo: Boolean) {
        val permission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (isVideo) Manifest.permission.READ_MEDIA_VIDEO else Manifest.permission.READ_MEDIA_IMAGES
        } else {
            Manifest.permission.READ_EXTERNAL_STORAGE
        }

        if (ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED) {
            targetScreenAfterName = targetScreen
            actionNameInput = ""
            showNameDialog = true
        } else {
            pendingPermissionScreen = targetScreen
            galleryPermissionLauncher.launch(permission)
        }
    }

    fun goBack() {
        currentScreen = when (currentScreen) {
            AppScreen.DICTIONARY,
            AppScreen.PRACTICE,
            AppScreen.TRANSLATE,
            AppScreen.RECORD -> AppScreen.HOME

            AppScreen.RECORD_IMAGE_OPTIONS,
            AppScreen.RECORD_VIDEO_OPTIONS,
            AppScreen.ACTION_LIBRARY -> AppScreen.RECORD

            AppScreen.ACTION_DETAIL -> AppScreen.ACTION_LIBRARY
            AppScreen.MEDIA_PREVIEW -> AppScreen.ACTION_DETAIL

            AppScreen.CAPTURE_PHOTO,
            AppScreen.IMPORT_PHOTO -> AppScreen.RECORD_IMAGE_OPTIONS

            AppScreen.CAPTURE_VIDEO,
            AppScreen.IMPORT_VIDEO -> AppScreen.RECORD_VIDEO_OPTIONS

            AppScreen.HOME -> AppScreen.HOME
        }
    }

    BackHandler(enabled = currentScreen != AppScreen.HOME) {
        goBack()
    }

    if (showNameDialog) {
        AlertDialog(
            onDismissRequest = { showNameDialog = false },
            title = { Text("輸入動作名稱", fontWeight = FontWeight.Bold) },
            text = {
                Column {
                    Text(
                        text = "輸入相同的名稱，照片與影片會自動存進同一個動作資料集裡。\n• 拍照＝靜態手指動作\n• 錄影＝動態揮動動作（含手指關節）",
                        fontSize = 14.sp,
                        color = Color.Gray
                    )
                    Spacer(modifier = Modifier.height(12.dp))
                    OutlinedTextField(
                        value = actionNameInput,
                        onValueChange = { actionNameInput = it },
                        label = { Text("例如：不要、謝謝、愛你") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val trimmed = actionNameInput.trim()
                        if (trimmed.isNotEmpty()) {
                            currentActionName = trimmed
                            showNameDialog = false
                            when (targetScreenAfterName) {
                                AppScreen.IMPORT_PHOTO -> {
                                    pickPhotoLauncher.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                    )
                                }
                                AppScreen.IMPORT_VIDEO -> {
                                    pickVideoLauncher.launch(
                                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.VideoOnly)
                                    )
                                }
                                else -> {
                                    targetScreenAfterName?.let { currentScreen = it }
                                }
                            }
                        } else {
                            Toast.makeText(context, "請先輸入動作名稱喔！", Toast.LENGTH_SHORT).show()
                        }
                    }
                ) {
                    Text("確定")
                }
            },
            dismissButton = {
                TextButton(onClick = { showNameDialog = false }) {
                    Text("取消")
                }
            }
        )
    }

    when (currentScreen) {
        AppScreen.HOME -> {
            HomeScreen(
                onNavigate = { target ->
                    if (target == AppScreen.TRANSLATE || target == AppScreen.PRACTICE) {
                        requestCameraAndNavigate(target)
                    } else {
                        currentScreen = target
                    }
                }
            )
        }
        AppScreen.DICTIONARY -> DictionaryScreen(onBack = { goBack() })
        AppScreen.PRACTICE -> PracticeScreen(onBack = { goBack() })
        AppScreen.TRANSLATE -> GestureTranslateScreen(onBack = { goBack() })
        AppScreen.RECORD -> {
            RecordMainScreen(
                onVideoClick = { currentScreen = AppScreen.RECORD_VIDEO_OPTIONS },
                onImageClick = { currentScreen = AppScreen.RECORD_IMAGE_OPTIONS },
                onLibraryClick = { currentScreen = AppScreen.ACTION_LIBRARY },
                onBack = { goBack() }
            )
        }
        AppScreen.RECORD_IMAGE_OPTIONS -> {
            TwoOptionsScreen(
                screenTitle = "新增圖片動作（靜態）",
                topTitle = "照相",
                topSubtitle = "直接開啟相機倒數 3 秒拍照",
                topColor = Color(0xFF009688),
                onTopClick = { requestCameraAndNavigate(AppScreen.CAPTURE_PHOTO) },
                bottomTitle = "從相簿匯入",
                bottomSubtitle = "選擇手機裡現有的圖片（支援多選）",
                bottomColor = Color(0xFF3F51B5),
                onBottomClick = { requestGalleryAndName(AppScreen.IMPORT_PHOTO, isVideo = false) },
                onBack = { goBack() }
            )
        }
        AppScreen.RECORD_VIDEO_OPTIONS -> {
            TwoOptionsScreen(
                screenTitle = "新增影片動作（動態）",
                topTitle = "錄影",
                topSubtitle = "直接錄製 3 秒短影片示範",
                topColor = Color(0xFFE91E63),
                onTopClick = { requestCameraAndNavigate(AppScreen.CAPTURE_VIDEO) },
                bottomTitle = "從相簿匯入",
                bottomSubtitle = "選擇手機裡現有的影片（支援多選）",
                bottomColor = Color(0xFF3F51B5),
                onBottomClick = { requestGalleryAndName(AppScreen.IMPORT_VIDEO, isVideo = true) },
                onBack = { goBack() }
            )
        }
        AppScreen.ACTION_LIBRARY -> {
            ActionLibraryScreen(
                onActionClick = { actionName ->
                    selectedActionFolder = actionName
                    currentScreen = AppScreen.ACTION_DETAIL
                },
                onBack = { goBack() }
            )
        }
        AppScreen.ACTION_DETAIL -> {
            val actionName = selectedActionFolder ?: ""
            ActionDetailScreen(
                actionName = actionName,
                onFileClick = { file ->
                    selectedMediaFile = file
                    currentScreen = AppScreen.MEDIA_PREVIEW
                },
                onFolderEmptyDeleted = {
                    currentScreen = AppScreen.ACTION_LIBRARY
                },
                onBack = { goBack() }
            )
        }
        AppScreen.MEDIA_PREVIEW -> {
            val file = selectedMediaFile
            if (file != null && file.exists()) {
                MediaPreviewScreen(
                    file = file,
                    onBack = { currentScreen = AppScreen.ACTION_DETAIL }
                )
            } else {
                currentScreen = AppScreen.ACTION_DETAIL
            }
        }
        AppScreen.CAPTURE_PHOTO -> {
            PhotoCaptureScreen(
                actionName = currentActionName,
                onCancel = { currentScreen = AppScreen.RECORD },
                onFinished = { savedFile ->
                    Toast.makeText(context, "已儲存「$currentActionName」照片：${savedFile.name}", Toast.LENGTH_LONG).show()
                    currentScreen = AppScreen.RECORD
                }
            )
        }
        AppScreen.CAPTURE_VIDEO -> {
            VideoRecordScreen(
                actionName = currentActionName,
                onCancel = { currentScreen = AppScreen.RECORD },
                onFinished = { savedFile ->
                    Toast.makeText(context, "已儲存「$currentActionName」影片：${savedFile.name}", Toast.LENGTH_LONG).show()
                    currentScreen = AppScreen.RECORD
                }
            )
        }
        AppScreen.IMPORT_PHOTO,
        AppScreen.IMPORT_VIDEO -> {
            currentScreen = AppScreen.RECORD
        }
    }
}

// =========================================================================
// 動作字典（影片改用 TextureView 置中裁切放大填滿格子 + 無限迴圈）
// =========================================================================
@Composable
fun DictionaryScreen(onBack: () -> Unit) {
    val context = LocalContext.current

    // 儲存 (動作名稱, 該動作資料夾內的所有照片與影片檔案清單)
    var actionGroups by remember { mutableStateOf<List<Pair<String, List<File>>>>(emptyList()) }
    var currentActionIndex by remember { mutableIntStateOf(0) }
    var currentMediaFile by remember { mutableStateOf<File?>(null) }
    var currentBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var isVideoReady by remember { mutableStateOf(false) }
    var isLoading by remember { mutableStateOf(true) }

    val tts = remember {
        var engine: TextToSpeech? = null
        engine = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                engine?.language = Locale.TRADITIONAL_CHINESE
            }
        }
        engine
    }

    DisposableEffect(Unit) {
        onDispose {
            tts?.stop()
            tts?.shutdown()
            currentBitmap?.recycle()
        }
    }

    // 1. 讀取所有動作資料夾及其內的所有檔案
    LaunchedEffect(Unit) {
        val loaded = withContext(Dispatchers.IO) {
            val actionsRoot = File(context.filesDir, "actions")
            val list = mutableListOf<Pair<String, List<File>>>()
            if (actionsRoot.exists() && actionsRoot.isDirectory) {
                actionsRoot.listFiles()
                    ?.filter { it.isDirectory }
                    ?.sortedBy { it.name }
                    ?.forEach { dir ->
                        val files = dir.listFiles()?.filter { it.isFile } ?: emptyList()
                        if (files.isNotEmpty()) {
                            list.add(dir.name to files)
                        }
                    }
            }
            list
        }
        actionGroups = loaded
        isLoading = false
        if (loaded.isNotEmpty()) {
            currentMediaFile = loaded[0].second.random()
            tts?.speak(loaded[0].first, TextToSpeech.QUEUE_FLUSH, null, null)
        }
    }

    // 2. 當 currentMediaFile 改變時，立刻清除舊畫面狀態，再載入新圖/影片
    LaunchedEffect(currentMediaFile) {
        val file = currentMediaFile
        isVideoReady = false
        currentBitmap?.recycle()
        currentBitmap = null

        if (file != null && !file.extension.equals("mp4", ignoreCase = true)) {
            val bmp = withContext(Dispatchers.IO) {
                loadCorrectedBitmap(file.absolutePath)
            }
            currentBitmap = bmp
        }
    }

    // 切換同一個動作裡的「另一張」隨機照片/影片
    fun switchRandomSameAction() {
        if (actionGroups.isEmpty()) return
        val (name, files) = actionGroups[currentActionIndex]
        val nextFile = if (files.size > 1) {
            files.filter { it.absolutePath != currentMediaFile?.absolutePath }.random()
        } else {
            files.first()
        }
        isVideoReady = false
        currentMediaFile = nextFile
        tts?.speak(name, TextToSpeech.QUEUE_FLUSH, null, null)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 24.dp, vertical = 40.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        when {
            isLoading -> {
                Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.Center) {
                    CircularProgressIndicator()
                }
            }
            actionGroups.isEmpty() -> {
                Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.Center) {
                    Text(
                        text = "目前還沒有動作喔！\n請先到「錄製動作」新增。",
                        color = Color.Gray,
                        fontSize = 18.sp
                    )
                }
            }
            else -> {
                val (actionName, files) = actionGroups[currentActionIndex]
                val file = currentMediaFile
                val isVideo = file?.extension?.equals("mp4", ignoreCase = true) == true

                // 上方：大字標題（點擊也能發音）
                Text(
                    text = actionName,
                    fontSize = 48.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color(0xFF0D47A1),
                    modifier = Modifier
                        .clickable { tts?.speak(actionName, TextToSpeech.QUEUE_FLUSH, null, null) }
                        .padding(bottom = 12.dp)
                )

                // 中間：大型展示框（點擊切換同義的不同照片/影片 + 唸出名稱）
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                        .clickable { switchRandomSameAction() },
                    shape = RoundedCornerShape(24.dp),
                    colors = CardDefaults.cardColors(containerColor = Color(0xFFE3F2FD)),
                    elevation = CardDefaults.cardElevation(defaultElevation = 6.dp)
                ) {
                    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        if (isVideo && file != null) {
                            key(file.absolutePath) {
                                AndroidView(
                                    modifier = Modifier.fillMaxSize(),
                                    factory = { ctx ->
                                        android.view.TextureView(ctx).apply {
                                            var mediaPlayer: MediaPlayer? = null

                                            // 計算置中裁切放大矩陣 (CenterCrop)
                                            fun updateTextureSize(viewW: Int, viewH: Int, videoW: Int, videoH: Int) {
                                                if (viewW == 0 || viewH == 0 || videoW == 0 || videoH == 0) return
                                                val scaleX = viewW.toFloat() / videoW.toFloat()
                                                val scaleY = viewH.toFloat() / videoH.toFloat()
                                                val maxScale = maxOf(scaleX, scaleY)

                                                val matrix = Matrix().apply {
                                                    setScale(
                                                        (videoW * maxScale) / viewW.toFloat(),
                                                        (videoH * maxScale) / viewH.toFloat(),
                                                        viewW / 2f,
                                                        viewH / 2f
                                                    )
                                                }
                                                setTransform(matrix)
                                            }

                                            surfaceTextureListener = object : android.view.TextureView.SurfaceTextureListener {
                                                override fun onSurfaceTextureAvailable(
                                                    surface: android.graphics.SurfaceTexture,
                                                    width: Int,
                                                    height: Int
                                                ) {
                                                    mediaPlayer = MediaPlayer().apply {
                                                        setDataSource(ctx, Uri.fromFile(file))
                                                        setSurface(android.view.Surface(surface))
                                                        isLooping = true
                                                        setVolume(0f, 0f)
                                                        setOnVideoSizeChangedListener { _, vw, vh ->
                                                            updateTextureSize(width, height, vw, vh)
                                                        }
                                                        setOnPreparedListener { mp ->
                                                            updateTextureSize(width, height, mp.videoWidth, mp.videoHeight)
                                                            mp.setOnInfoListener { _, what, _ ->
                                                                if (what == MediaPlayer.MEDIA_INFO_VIDEO_RENDERING_START) {
                                                                    isVideoReady = true
                                                                    true
                                                                } else {
                                                                    false
                                                                }
                                                            }
                                                            mp.start()
                                                        }
                                                        prepareAsync()
                                                    }
                                                }

                                                override fun onSurfaceTextureSizeChanged(
                                                    surface: android.graphics.SurfaceTexture,
                                                    width: Int,
                                                    height: Int
                                                ) {
                                                    mediaPlayer?.let {
                                                        updateTextureSize(width, height, it.videoWidth, it.videoHeight)
                                                    }
                                                }

                                                override fun onSurfaceTextureDestroyed(surface: android.graphics.SurfaceTexture): Boolean {
                                                    mediaPlayer?.release()
                                                    mediaPlayer = null
                                                    return true
                                                }

                                                override fun onSurfaceTextureUpdated(surface: android.graphics.SurfaceTexture) {}
                                            }

                                            setOnClickListener { switchRandomSameAction() }
                                        }
                                    }
                                )
                            }
                            if (!isVideoReady) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxSize()
                                        .background(Color(0xFFE3F2FD)),
                                    contentAlignment = Alignment.Center
                                ) {
                                    CircularProgressIndicator(color = Color(0xFF1976D2))
                                }
                            }
                        } else if (currentBitmap != null) {
                            Image(
                                bitmap = currentBitmap!!.asImageBitmap(),
                                contentDescription = actionName,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier.fillMaxSize()
                            )
                        } else {
                            CircularProgressIndicator(color = Color(0xFF1976D2))
                        }

                        // 右上角：顯示動作進度與範本數量提示
                        Surface(
                            color = Color.Black.copy(alpha = 0.65f),
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .padding(12.dp)
                        ) {
                            val fileHint = if (files.size > 1) "點擊換下一張" else "點擊發音"
                            Text(
                                text = "${currentActionIndex + 1}/${actionGroups.size} • 共 ${files.size} 個 ($fileHint) 🔊",
                                color = Color.White,
                                fontSize = 13.sp,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                            )
                        }
                    }
                }

                Spacer(modifier = Modifier.height(24.dp))

                // 下方：上一個 / 下一個 大按鈕（無限迴圈切換不同動作）
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(16.dp)
                ) {
                    Button(
                        onClick = {
                            if (actionGroups.size > 1) {
                                isVideoReady = false
                                currentBitmap?.recycle()
                                currentBitmap = null
                                currentActionIndex = (currentActionIndex - 1 + actionGroups.size) % actionGroups.size
                                val (prevName, prevFiles) = actionGroups[currentActionIndex]
                                currentMediaFile = prevFiles.random()
                                tts?.speak(prevName, TextToSpeech.QUEUE_FLUSH, null, null)
                            }
                        },
                        enabled = actionGroups.size > 1,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2196F3)),
                        shape = RoundedCornerShape(16.dp),
                        modifier = Modifier
                            .weight(1f)
                            .height(64.dp)
                    ) {
                        Text("上一個", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = Color.White)
                    }

                    Button(
                        onClick = {
                            if (actionGroups.size > 1) {
                                isVideoReady = false
                                currentBitmap?.recycle()
                                currentBitmap = null
                                currentActionIndex = (currentActionIndex + 1) % actionGroups.size
                                val (nextName, nextFiles) = actionGroups[currentActionIndex]
                                currentMediaFile = nextFiles.random()
                                tts?.speak(nextName, TextToSpeech.QUEUE_FLUSH, null, null)
                            }
                        },
                        enabled = actionGroups.size > 1,
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2196F3)),
                        shape = RoundedCornerShape(16.dp),
                        modifier = Modifier
                            .weight(1f)
                            .height(64.dp)
                    ) {
                        Text("下一個", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = Color.White)
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(16.dp))
        OutlinedButton(
            onClick = onBack,
            modifier = Modifier
                .fillMaxWidth()
                .height(52.dp),
            shape = RoundedCornerShape(16.dp)
        ) {
            Text("返回首頁", fontSize = 18.sp)
        }
    }
}

// =========================================================================
// 練習模式（自動分流：靜態手指比對 + 動態揮動 DTW 含手指關節比對）
// =========================================================================
@Composable
fun PracticeScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var isLoadingTemplates by remember { mutableStateOf(true) }
    var templates by remember { mutableStateOf<List<ActionTemplate>>(emptyList()) }
    var actionNames by remember { mutableStateOf<List<String>>(emptyList()) }
    var currentTargetAction by remember { mutableStateOf("") }

    var matchScore by remember { mutableFloatStateOf(0f) }
    var isPassed by remember { mutableStateOf(false) }
    var poseLandmarks by remember { mutableStateOf<List<NormalizedLandmark>>(emptyList()) }
    var handLandmarksList by remember { mutableStateOf<List<List<NormalizedLandmark>>>(emptyList()) }
    var imageWidth by remember { mutableIntStateOf(1) }
    var imageHeight by remember { mutableIntStateOf(1) }

    var holdStartTime by remember { mutableLongStateOf(0L) }
    var isDestroyed by remember { mutableStateOf(false) }
    val passThreshold = 0.88f

    val analyzerExecutor = remember { Executors.newSingleThreadExecutor() }
    val recentArmFrames = remember { ArrayDeque<FloatArray>() }
    val recentHandFrames = remember { ArrayDeque<FloatArray?>() }

    val tts = remember {
        var engine: TextToSpeech? = null
        engine = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                engine?.language = Locale.TRADITIONAL_CHINESE
            }
        }
        engine
    }

    val poseLandmarker = remember {
        PoseLandmarker.createFromOptions(
            context,
            PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .build()
        )
    }

    val handLandmarker = remember {
        HandLandmarker.createFromOptions(
            context,
            HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .setNumHands(2)
                .setMinHandDetectionConfidence(0.35f)
                .setMinHandPresenceConfidence(0.35f)
                .build()
        )
    }

    fun pickNextQuestion(names: List<String>) {
        if (names.isEmpty()) return
        val next = if (names.size == 1) names[0] else names.filter { it != currentTargetAction }.random()
        currentTargetAction = next
        isPassed = false
        matchScore = 0f
        holdStartTime = 0L
        recentArmFrames.clear()
        recentHandFrames.clear()
        tts?.speak("請比出：$next", TextToSpeech.QUEUE_FLUSH, null, null)
    }

    DisposableEffect(Unit) {
        onDispose {
            isDestroyed = true
            analyzerExecutor.shutdown()
            tts?.stop()
            tts?.shutdown()
            poseLandmarker.close()
            handLandmarker.close()
        }
    }

    LaunchedEffect(Unit) {
        val loaded = loadAllActionTemplates(context)
        templates = loaded
        val uniqueNames = loaded.map { it.actionName }.distinct()
        actionNames = uniqueNames
        isLoadingTemplates = false
        if (uniqueNames.isNotEmpty()) {
            pickNextQuestion(uniqueNames)
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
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
                        .setTargetResolution(Size(480, 640))
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()

                    var lastAnalyzeTime = 0L
                    var lastMoveTime = 0L
                    imageAnalyzer.setAnalyzer(analyzerExecutor) { imageProxy ->
                        if (isDestroyed) {
                            imageProxy.close()
                            return@setAnalyzer
                        }
                        val now = System.currentTimeMillis()
                        if (now - lastAnalyzeTime < 150L) {
                            imageProxy.close()
                            return@setAnalyzer
                        }
                        lastAnalyzeTime = now

                        var rawBitmap: Bitmap? = null
                        var mirroredBitmap: Bitmap? = null
                        try {
                            rawBitmap = imageProxy.toBitmap()
                            val rotationDegrees = imageProxy.imageInfo.rotationDegrees.toFloat()
                            val matrix = Matrix().apply {
                                postRotate(rotationDegrees)
                                postScale(-1f, 1f)
                            }
                            mirroredBitmap = Bitmap.createBitmap(
                                rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
                            )

                            val mpImage = BitmapImageBuilder(mirroredBitmap).build()
                            val pRes = poseLandmarker.detect(mpImage)
                            val hRes = handLandmarker.detect(mpImage)

                            val currentPose = if (pRes.landmarks().isNotEmpty()) pRes.landmarks()[0] else emptyList()
                            val currentHands = hRes.landmarks()
                            val armVec = if (currentPose.isNotEmpty()) extractDynamicArmVector(currentPose) else null
                            val primaryHandVec = if (currentHands.isNotEmpty()) extractHandVector(currentHands[0]) else null

                            var bestTargetScore = 0f
                            val targetTemplates = templates.filter { it.actionName == currentTargetAction }

                            if (armVec != null) {
                                recentArmFrames.addLast(armVec)
                                recentHandFrames.addLast(primaryHandVec)
                                if (recentArmFrames.size > 12) recentArmFrames.removeFirst()
                                if (recentHandFrames.size > 12) recentHandFrames.removeFirst()

                                val isCurrentlyMoving = isHandMoving(recentArmFrames.toList())
                                if (isCurrentlyMoving) lastMoveTime = now
                                val moving = (now - lastMoveTime) < 800L

                                // 1. 靜態範本比對
                                if (currentHands.isNotEmpty()) {
                                    for (hand in currentHands) {
                                        val handVec = extractHandVector(hand) ?: continue
                                        for (t in targetTemplates.filter { !it.isDynamic }) {
                                            val score = calculateStaticScore(armVec, handVec, t)
                                            if (score > bestTargetScore) bestTargetScore = score
                                        }
                                    }
                                }

                                // 2. 動態範本比對（手臂軌跡 + 手指關節）
                                if (moving && recentArmFrames.size >= 6) {
                                    val liveSeq = recentArmFrames.toList()
                                    val liveHandSeq = recentHandFrames.toList()
                                    for (t in targetTemplates.filter { it.isDynamic && it.sequence != null }) {
                                        val score = calculateDtwSimilarity(liveSeq, t.sequence!!, liveHandSeq, t.handSequence)
                                        if (score > bestTargetScore) bestTargetScore = score
                                    }
                                }
                            }

                            val w = mirroredBitmap.width
                            val h = mirroredBitmap.height
                            ContextCompat.getMainExecutor(context).execute {
                                if (!isDestroyed) {
                                    imageWidth = w
                                    imageHeight = h
                                    poseLandmarks = currentPose
                                    handLandmarksList = currentHands
                                    matchScore = bestTargetScore

                                    if (!isPassed && currentTargetAction.isNotEmpty()) {
                                        if (bestTargetScore >= passThreshold) {
                                            val tNow = System.currentTimeMillis()
                                            if (holdStartTime == 0L) {
                                                holdStartTime = tNow
                                            } else if (tNow - holdStartTime >= 600L) {
                                                isPassed = true
                                                tts?.speak("答對了！你好棒！", TextToSpeech.QUEUE_FLUSH, null, null)
                                            }
                                        } else {
                                            holdStartTime = 0L
                                        }
                                    }
                                }
                            }
                        } catch (e: Exception) {
                            Log.e("Practice", "影格處理錯誤", e)
                        } finally {
                            mirroredBitmap?.recycle()
                            if (rawBitmap != null && rawBitmap != mirroredBitmap) {
                                rawBitmap.recycle()
                            }
                            imageProxy.close()
                        }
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
                        Log.e("Practice", "綁定相機失敗", exc)
                    }
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        Canvas(modifier = Modifier.fillMaxSize()) {
            if (imageWidth > 0 && imageHeight > 0) {
                val scale = maxOf(size.width / imageWidth, size.height / imageHeight)
                val scaledWidth = imageWidth * scale
                val scaledHeight = imageHeight * scale
                val offsetX = (size.width - scaledWidth) / 2f
                val offsetY = (size.height - scaledHeight) / 2f
                fun toOffset(lm: NormalizedLandmark) = Offset(
                    x = lm.x() * scaledWidth + offsetX,
                    y = lm.y() * scaledHeight + offsetY
                )

                val poseColor = if (isPassed) Color(0xFF00E676) else Color(0xFFFFD600)
                if (poseLandmarks.isNotEmpty()) {
                    for ((s, e) in POSE_CONNECTIONS) {
                        if (s < poseLandmarks.size && e < poseLandmarks.size) {
                            drawLine(poseColor, toOffset(poseLandmarks[s]), toOffset(poseLandmarks[e]), 10f, StrokeCap.Round)
                        }
                    }
                }
                for (hand in handLandmarksList) {
                    if (hand.size >= 21) {
                        for ((s, e) in HAND_CONNECTIONS) {
                            drawLine(Color(0xFF00E5FF), toOffset(hand[s]), toOffset(hand[e]), 7f, StrokeCap.Round)
                        }
                        for (pt in hand) {
                            drawCircle(Color.White, 7f, toOffset(pt))
                        }
                    }
                }
            }
        }

        Surface(
            color = Color.Black.copy(alpha = 0.78f),
            shape = RoundedCornerShape(20.dp),
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
                .padding(top = 48.dp, start = 20.dp, end = 20.dp)
        ) {
            Column(
                modifier = Modifier.padding(20.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                when {
                    isLoadingTemplates -> {
                        CircularProgressIndicator(color = Color.White, modifier = Modifier.size(28.dp))
                        Spacer(modifier = Modifier.height(8.dp))
                        Text("正在載入題庫...", color = Color.White, fontSize = 16.sp)
                    }
                    actionNames.isEmpty() -> {
                        Text("動作庫目前是空的", color = Color(0xFFFFAB40), fontSize = 20.sp, fontWeight = FontWeight.Bold)
                        Text("請先到「錄製動作」新增照片或影片！", color = Color.LightGray, fontSize = 14.sp)
                    }
                    else -> {
                        Text(
                            text = if (isPassed) "✅ 答對了：$currentTargetAction" else "請比出：$currentTargetAction",
                            color = if (isPassed) Color(0xFF00E676) else Color.White,
                            fontSize = 30.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        Text(
                            text = "符合度：${(matchScore * 100).toInt()}%（達 88% 過關）",
                            color = Color.LightGray,
                            fontSize = 15.sp
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        LinearProgressIndicator(
                            progress = { matchScore },
                            modifier = Modifier.fillMaxWidth().height(10.dp),
                            color = if (matchScore >= passThreshold) Color(0xFF00E676) else Color(0xFFFF9800),
                            trackColor = Color.DarkGray
                        )
                    }
                }
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
                .padding(bottom = 48.dp, start = 24.dp, end = 24.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Button(
                onClick = onBack,
                colors = ButtonDefaults.buttonColors(containerColor = Color.DarkGray.copy(alpha = 0.85f)),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.weight(1f).height(56.dp)
            ) {
                Text("返回首頁", fontSize = 18.sp, color = Color.White, fontWeight = FontWeight.Bold)
            }
            if (actionNames.isNotEmpty()) {
                Button(
                    onClick = { pickNextQuestion(actionNames) },
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF4CAF50)),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier.weight(1f).height(56.dp)
                ) {
                    Text("下一題", fontSize = 18.sp, color = Color.White, fontWeight = FontWeight.Bold)
                }
            }
        }
    }
}

// =========================================================================
// 手勢翻譯核心頁面（同一個鏡頭自動分流：靜態手指 + 動態揮動 DTW 含手指關節）
// =========================================================================
@Composable
fun GestureTranslateScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var isLoadingTemplates by remember { mutableStateOf(true) }
    var templates by remember { mutableStateOf<List<ActionTemplate>>(emptyList()) }

    var bestMatchName by remember { mutableStateOf("請舉起手比出動作") }
    var bestMatchScore by remember { mutableFloatStateOf(0f) }
    var detectedModeLabel by remember { mutableStateOf("") }

    var poseLandmarks by remember { mutableStateOf<List<NormalizedLandmark>>(emptyList()) }
    var handLandmarksList by remember { mutableStateOf<List<List<NormalizedLandmark>>>(emptyList()) }
    var imageWidth by remember { mutableIntStateOf(1) }
    var imageHeight by remember { mutableIntStateOf(1) }

    var lastSpokenAction by remember { mutableStateOf("") }
    var lastSpokenTime by remember { mutableLongStateOf(0L) }
    var matchHoldStartTime by remember { mutableLongStateOf(0L) }
    var holdingActionName by remember { mutableStateOf("") }
    var isQualified by remember { mutableStateOf(false) }
    var isDestroyed by remember { mutableStateOf(false) }

    val passThreshold = 0.88f
    val analyzerExecutor = remember { Executors.newSingleThreadExecutor() }
    val recentArmFrames = remember { ArrayDeque<FloatArray>() }
    val recentHandFrames = remember { ArrayDeque<FloatArray?>() }

    val tts = remember {
        var engine: TextToSpeech? = null
        engine = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                engine?.language = Locale.TRADITIONAL_CHINESE
            }
        }
        engine
    }

    val poseLandmarker = remember {
        PoseLandmarker.createFromOptions(
            context,
            PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .setMinPoseDetectionConfidence(0.4f)
                .setMinPosePresenceConfidence(0.4f)
                .build()
        )
    }

    val handLandmarker = remember {
        HandLandmarker.createFromOptions(
            context,
            HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .setNumHands(2)
                .setMinHandDetectionConfidence(0.35f)
                .setMinHandPresenceConfidence(0.35f)
                .build()
        )
    }

    DisposableEffect(Unit) {
        onDispose {
            isDestroyed = true
            analyzerExecutor.shutdown()
            tts?.stop()
            tts?.shutdown()
            poseLandmarker.close()
            handLandmarker.close()
        }
    }

    LaunchedEffect(Unit) {
        templates = loadAllActionTemplates(context)
        isLoadingTemplates = false
    }

    Box(modifier = Modifier.fillMaxSize()) {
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
                        .setTargetResolution(Size(480, 640))
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()

                    var lastAnalyzeTime = 0L
                    var lastMoveTime = 0L
                    imageAnalyzer.setAnalyzer(analyzerExecutor) { imageProxy ->
                        if (isDestroyed) {
                            imageProxy.close()
                            return@setAnalyzer
                        }
                        val now = System.currentTimeMillis()
                        if (now - lastAnalyzeTime < 150L) {
                            imageProxy.close()
                            return@setAnalyzer
                        }
                        lastAnalyzeTime = now

                        var rawBitmap: Bitmap? = null
                        var mirroredBitmap: Bitmap? = null
                        try {
                            rawBitmap = imageProxy.toBitmap()
                            val rotationDegrees = imageProxy.imageInfo.rotationDegrees.toFloat()
                            val matrix = Matrix().apply {
                                postRotate(rotationDegrees)
                                postScale(-1f, 1f)
                            }
                            mirroredBitmap = Bitmap.createBitmap(
                                rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
                            )

                            val mpImage = BitmapImageBuilder(mirroredBitmap).build()
                            val pRes = poseLandmarker.detect(mpImage)
                            val hRes = handLandmarker.detect(mpImage)

                            val currentPose = if (pRes.landmarks().isNotEmpty()) pRes.landmarks()[0] else emptyList()
                            val currentHands = hRes.landmarks()
                            val armVec = if (currentPose.isNotEmpty()) extractDynamicArmVector(currentPose) else null
                            val primaryHandVec = if (currentHands.isNotEmpty()) extractHandVector(currentHands[0]) else null

                            var topName = "請舉起手比出動作"
                            var topScore = 0f
                            var modeText = ""

                            if (armVec != null && templates.isNotEmpty()) {
                                recentArmFrames.addLast(armVec)
                                recentHandFrames.addLast(primaryHandVec)
                                if (recentArmFrames.size > 12) recentArmFrames.removeFirst()
                                if (recentHandFrames.size > 12) recentHandFrames.removeFirst()

                                val isCurrentlyMoving = isHandMoving(recentArmFrames.toList())
                                if (isCurrentlyMoving) lastMoveTime = now
                                val moving = (now - lastMoveTime) < 800L

                                // 1. 靜態比對（圖片範本，75% 手指 + 25% 手臂，含手臂位置防呆）
                                if (currentHands.isNotEmpty()) {
                                    for (hand in currentHands) {
                                        val handVec = extractHandVector(hand) ?: continue
                                        for (t in templates.filter { !it.isDynamic }) {
                                            val score = calculateStaticScore(armVec, handVec, t)
                                            if (score > topScore) {
                                                topScore = score
                                                topName = t.actionName
                                                modeText = "靜態手勢"
                                            }
                                        }
                                    }
                                }

                                // 2. 動態比對（影片範本，手臂軌跡 + 手指關節，僅在移動中或剛動完 0.8 秒內觸發）
                                if (moving && recentArmFrames.size >= 6) {
                                    val liveSeq = recentArmFrames.toList()
                                    val liveHandSeq = recentHandFrames.toList()
                                    for (t in templates.filter { it.isDynamic && it.sequence != null }) {
                                        val score = calculateDtwSimilarity(liveSeq, t.sequence!!, liveHandSeq, t.handSequence)
                                        if (score > topScore) {
                                            topScore = score
                                            topName = t.actionName
                                            modeText = "動態軌跡"
                                        }
                                    }
                                }
                            }

                            val w = mirroredBitmap.width
                            val h = mirroredBitmap.height
                            ContextCompat.getMainExecutor(context).execute {
                                if (!isDestroyed) {
                                    imageWidth = w
                                    imageHeight = h
                                    poseLandmarks = currentPose
                                    handLandmarksList = currentHands
                                    bestMatchName = topName
                                    bestMatchScore = topScore
                                    detectedModeLabel = modeText

                                    val tNow = System.currentTimeMillis()
                                    if (topScore >= passThreshold && topName != "請舉起手比出動作") {
                                        if (holdingActionName != topName) {
                                            holdingActionName = topName
                                            matchHoldStartTime = tNow
                                            isQualified = false
                                        } else if (tNow - matchHoldStartTime >= 600L) {
                                            isQualified = true
                                            if (topName != lastSpokenAction || tNow - lastSpokenTime > 2500L) {
                                                lastSpokenAction = topName
                                                lastSpokenTime = tNow
                                                tts?.speak(topName, TextToSpeech.QUEUE_FLUSH, null, null)
                                            }
                                        }
                                    } else {
                                        holdingActionName = ""
                                        isQualified = false
                                    }
                                }
                            }
                        } catch (e: Exception) {
                            Log.e("Translate", "影格處理錯誤（已攔截）", e)
                        } finally {
                            mirroredBitmap?.recycle()
                            if (rawBitmap != null && rawBitmap != mirroredBitmap) {
                                rawBitmap.recycle()
                            }
                            imageProxy.close()
                        }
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
                        Log.e("Translate", "綁定相機失敗", exc)
                    }
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        Canvas(modifier = Modifier.fillMaxSize()) {
            if (imageWidth > 0 && imageHeight > 0) {
                val scale = maxOf(size.width / imageWidth, size.height / imageHeight)
                val scaledWidth = imageWidth * scale
                val scaledHeight = imageHeight * scale
                val offsetX = (size.width - scaledWidth) / 2f
                val offsetY = (size.height - scaledHeight) / 2f

                fun toOffset(lm: NormalizedLandmark) = Offset(
                    x = lm.x() * scaledWidth + offsetX,
                    y = lm.y() * scaledHeight + offsetY
                )

                val poseColor = if (isQualified) Color(0xFF00E676) else Color(0xFFFFD600)
                if (poseLandmarks.isNotEmpty()) {
                    for ((start, end) in POSE_CONNECTIONS) {
                        if (start < poseLandmarks.size && end < poseLandmarks.size) {
                            drawLine(
                                color = poseColor,
                                start = toOffset(poseLandmarks[start]),
                                end = toOffset(poseLandmarks[end]),
                                strokeWidth = 10f,
                                cap = StrokeCap.Round
                            )
                        }
                    }
                }

                for (hand in handLandmarksList) {
                    if (hand.size >= 21) {
                        for ((start, end) in HAND_CONNECTIONS) {
                            drawLine(
                                color = Color(0xFF00E5FF),
                                start = toOffset(hand[start]),
                                end = toOffset(hand[end]),
                                strokeWidth = 7f,
                                cap = StrokeCap.Round
                            )
                        }
                        for (pt in hand) {
                            drawCircle(
                                color = Color.White,
                                radius = 7f,
                                center = toOffset(pt)
                            )
                        }
                    }
                }
            }
        }

        Surface(
            color = Color.Black.copy(alpha = 0.78f),
            shape = RoundedCornerShape(20.dp),
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
                .padding(top = 48.dp, start = 20.dp, end = 20.dp)
        ) {
            Column(
                modifier = Modifier.padding(20.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                when {
                    isLoadingTemplates -> {
                        CircularProgressIndicator(color = Color.White, modifier = Modifier.size(28.dp))
                        Spacer(modifier = Modifier.height(8.dp))
                        Text("正在讀取動作庫骨架...", color = Color.White, fontSize = 16.sp)
                    }
                    templates.isEmpty() -> {
                        Text("動作庫目前沒有可用的骨架範本", color = Color(0xFFFFAB40), fontSize = 18.sp, fontWeight = FontWeight.Bold)
                        Text("請先到「錄製動作」拍照片或錄影片喔！", color = Color.LightGray, fontSize = 14.sp)
                    }
                    else -> {
                        Text(
                            text = if (isQualified) "✅ 合格：$bestMatchName" else bestMatchName,
                            color = if (isQualified) Color(0xFF00E676) else Color.White,
                            fontSize = 32.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Spacer(modifier = Modifier.height(6.dp))
                        val percent = (bestMatchScore * 100).toInt()
                        val badge = if (detectedModeLabel.isNotEmpty()) "［$detectedModeLabel］" else ""
                        Text(
                            text = "相似度：$percent% $badge（達 88% 播報）",
                            color = Color.LightGray,
                            fontSize = 15.sp
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        LinearProgressIndicator(
                            progress = { bestMatchScore },
                            modifier = Modifier.fillMaxWidth().height(10.dp),
                            color = if (bestMatchScore >= passThreshold) Color(0xFF00E676) else Color(0xFFFF9800),
                            trackColor = Color.DarkGray
                        )
                    }
                }
            }
        }

        Button(
            onClick = onBack,
            colors = ButtonDefaults.buttonColors(containerColor = Color.DarkGray.copy(alpha = 0.85f)),
            shape = RoundedCornerShape(16.dp),
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 48.dp)
                .fillMaxWidth(0.55f)
                .height(56.dp)
        ) {
            Text("返回首頁", fontSize = 18.sp, color = Color.White, fontWeight = FontWeight.Bold)
        }
    }
}

// =========================================================================
// 檢視動作庫的照片／影片（已優化影片抓取精準度與手指偵測靈敏度）
// =========================================================================
@Composable
fun MediaPreviewScreen(file: File, onBack: () -> Unit) {
    BackHandler { onBack() }

    val context = LocalContext.current
    val isVideo = file.extension.equals("mp4", ignoreCase = true)

    var previewPose by remember { mutableStateOf<List<NormalizedLandmark>>(emptyList()) }
    var previewHands by remember { mutableStateOf<List<List<NormalizedLandmark>>>(emptyList()) }
    var mediaW by remember { mutableIntStateOf(1) }
    var mediaH by remember { mutableIntStateOf(1) }
    var photoBitmap by remember { mutableStateOf<Bitmap?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            photoBitmap?.recycle()
        }
    }

    LaunchedEffect(file.absolutePath) {
        if (!isVideo) {
            withContext(Dispatchers.IO) {
                val bmp = loadCorrectedBitmap(file.absolutePath) ?: return@withContext
                photoBitmap = bmp
                mediaW = bmp.width
                mediaH = bmp.height

                val poseDetector = PoseLandmarker.createFromOptions(
                    context,
                    PoseLandmarker.PoseLandmarkerOptions.builder()
                        .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").build())
                        .setRunningMode(RunningMode.IMAGE)
                        .build()
                )
                val handDetector = HandLandmarker.createFromOptions(
                    context,
                    HandLandmarker.HandLandmarkerOptions.builder()
                        .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build())
                        .setRunningMode(RunningMode.IMAGE)
                        .setNumHands(2)
                        .setMinHandDetectionConfidence(0.35f)
                        .setMinHandPresenceConfidence(0.35f)
                        .build()
                )

                try {
                    val mpImg = BitmapImageBuilder(bmp).build()
                    val pRes = poseDetector.detect(mpImg)
                    if (pRes.landmarks().isNotEmpty()) previewPose = pRes.landmarks()[0]
                    val hRes = handDetector.detect(mpImg)
                    previewHands = hRes.landmarks()
                } finally {
                    poseDetector.close()
                    handDetector.close()
                }
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        if (isVideo) {
            var videoViewRef by remember { mutableStateOf<VideoView?>(null) }

            AndroidView(
                modifier = Modifier.fillMaxSize().align(Alignment.Center),
                factory = { ctx ->
                    VideoView(ctx).apply {
                        layoutParams = ViewGroup.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.MATCH_PARENT
                        )
                        val mediaController = MediaController(ctx)
                        mediaController.setAnchorView(this)
                        setMediaController(mediaController)
                        setVideoURI(Uri.fromFile(file))
                        setOnPreparedListener { mp ->
                            mediaW = mp.videoWidth
                            mediaH = mp.videoHeight
                            mp.isLooping = true
                            start()
                        }
                        videoViewRef = this
                    }
                }
            )

            LaunchedEffect(file.absolutePath) {
                withContext(Dispatchers.IO) {
                    val retriever = MediaMetadataRetriever()
                    val poseDetector = PoseLandmarker.createFromOptions(
                        context,
                        PoseLandmarker.PoseLandmarkerOptions.builder()
                            .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").build())
                            .setRunningMode(RunningMode.IMAGE)
                            .build()
                    )
                    val handDetector = HandLandmarker.createFromOptions(
                        context,
                        HandLandmarker.HandLandmarkerOptions.builder()
                            .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build())
                            .setRunningMode(RunningMode.IMAGE)
                            .setNumHands(2)
                            .setMinHandDetectionConfidence(0.35f)
                            .setMinHandPresenceConfidence(0.35f)
                            .build()
                    )
                    try {
                        retriever.setDataSource(file.absolutePath)
                        while (true) {
                            val vv = videoViewRef
                            if (vv != null && vv.isPlaying) {
                                val posUs = vv.currentPosition * 1000L
                                val frame = retriever.getFrameAtTime(posUs, MediaMetadataRetriever.OPTION_CLOSEST)
                                if (frame != null) {
                                    mediaW = frame.width
                                    mediaH = frame.height
                                    val mpImg = BitmapImageBuilder(frame).build()
                                    val pRes = poseDetector.detect(mpImg)
                                    previewPose = if (pRes.landmarks().isNotEmpty()) pRes.landmarks()[0] else emptyList()
                                    val hRes = handDetector.detect(mpImg)
                                    previewHands = hRes.landmarks()
                                    frame.recycle()
                                }
                            }
                            delay(150L)
                        }
                    } finally {
                        retriever.release()
                        poseDetector.close()
                        handDetector.close()
                    }
                }
            }
        } else {
            photoBitmap?.let { bmp ->
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = file.name,
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize().align(Alignment.Center)
                )
            }
        }

        Canvas(modifier = Modifier.fillMaxSize()) {
            if (mediaW > 0 && mediaH > 0) {
                val scale = minOf(size.width / mediaW, size.height / mediaH)
                val scaledW = mediaW * scale
                val scaledH = mediaH * scale
                val offsetX = (size.width - scaledW) / 2f
                val offsetY = (size.height - scaledH) / 2f

                fun toOffset(lm: NormalizedLandmark) = Offset(
                    x = lm.x() * scaledW + offsetX,
                    y = lm.y() * scaledH + offsetY
                )

                for ((s, e) in POSE_CONNECTIONS) {
                    if (s < previewPose.size && e < previewPose.size) {
                        drawLine(Color(0xFFFFD600), toOffset(previewPose[s]), toOffset(previewPose[e]), 8f, StrokeCap.Round)
                    }
                }
                for (hand in previewHands) {
                    if (hand.size >= 21) {
                        for ((s, e) in HAND_CONNECTIONS) {
                            drawLine(Color(0xFF00E5FF), toOffset(hand[s]), toOffset(hand[e]), 6f, StrokeCap.Round)
                        }
                        for (pt in hand) {
                            drawCircle(Color.White, 6f, toOffset(pt))
                        }
                    }
                }
            }
        }

        Surface(
            color = Color.Black.copy(alpha = 0.6f),
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.align(Alignment.TopCenter).padding(top = 48.dp, start = 20.dp, end = 20.dp)
        ) {
            Text(
                text = file.name,
                color = Color.White,
                fontSize = 15.sp,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)
            )
        }

        Button(
            onClick = onBack,
            colors = ButtonDefaults.buttonColors(containerColor = Color.DarkGray.copy(alpha = 0.85f)),
            shape = RoundedCornerShape(16.dp),
            modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 48.dp).fillMaxWidth(0.6f).height(56.dp)
        ) {
            Text("返回清單", fontSize = 18.sp, color = Color.White, fontWeight = FontWeight.Bold)
        }
    }
}

@Composable
fun PhotoCaptureScreen(
    actionName: String,
    onCancel: () -> Unit,
    onFinished: (File) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var phase by remember { mutableStateOf("IDLE") }
    var countdownValue by remember { mutableIntStateOf(3) }
    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }

    LaunchedEffect(phase) {
        if (phase == "COUNTDOWN") {
            countdownValue = 3
            while (countdownValue > 0) {
                delay(1000L)
                countdownValue--
            }
            phase = "CAPTURING"
        }
    }

    LaunchedEffect(phase) {
        if (phase == "CAPTURING") {
            val actionDir = File(context.filesDir, "actions/$actionName").apply {
                if (!exists()) mkdirs()
            }
            val photoFile = File(actionDir, "photo_${System.currentTimeMillis()}.jpg")

            val metadata = ImageCapture.Metadata().apply {
                isReversedHorizontal = true
            }
            val outputOptions = ImageCapture.OutputFileOptions.Builder(photoFile)
                .setMetadata(metadata)
                .build()

            val ic = imageCapture
            if (ic != null) {
                ic.takePicture(
                    outputOptions,
                    ContextCompat.getMainExecutor(context),
                    object : ImageCapture.OnImageSavedCallback {
                        override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                            onFinished(photoFile)
                        }
                        override fun onError(exception: ImageCaptureException) {
                            Log.e("PhotoCapture", "拍照失敗", exception)
                            Toast.makeText(context, "拍照發生錯誤，請再試一次", Toast.LENGTH_SHORT).show()
                            phase = "IDLE"
                        }
                    }
                )
            } else {
                Toast.makeText(context, "相機尚未就緒，請稍後再試", Toast.LENGTH_SHORT).show()
                phase = "IDLE"
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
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
                    val ic = ImageCapture.Builder()
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                        .build()
                    imageCapture = ic
                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            CameraSelector.DEFAULT_FRONT_CAMERA,
                            preview,
                            ic
                        )
                    } catch (exc: Exception) {
                        Log.e("PhotoCapture", "綁定相機失敗", exc)
                    }
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        Row(
            modifier = Modifier.fillMaxWidth().align(Alignment.TopCenter).padding(top = 48.dp, start = 20.dp, end = 20.dp),
            horizontalArrangement = Arrangement.Start,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Surface(color = Color.Black.copy(alpha = 0.65f), shape = RoundedCornerShape(16.dp)) {
                Text(
                    text = "動作：$actionName（靜態）",
                    color = Color.White,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp)
                )
            }
        }

        if (phase == "COUNTDOWN") {
            Box(
                modifier = Modifier.size(160.dp).align(Alignment.Center).background(Color.Black.copy(alpha = 0.6f), CircleShape),
                contentAlignment = Alignment.Center
            ) {
                Text(text = "$countdownValue", color = Color.White, fontSize = 84.sp, fontWeight = FontWeight.Bold)
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth().align(Alignment.BottomCenter).padding(horizontal = 24.dp, vertical = 48.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Button(
                onClick = onCancel,
                colors = ButtonDefaults.buttonColors(containerColor = Color.DarkGray.copy(alpha = 0.9f)),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.weight(1f).height(64.dp)
            ) {
                Text("取消", fontSize = 22.sp, fontWeight = FontWeight.Bold, color = Color.White)
            }
            Button(
                onClick = { if (phase == "IDLE") phase = "COUNTDOWN" },
                enabled = phase == "IDLE",
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF009688)),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.weight(1f).height(64.dp)
            ) {
                Text(text = if (phase == "IDLE") "開始" else "拍攝中...", fontSize = 22.sp, fontWeight = FontWeight.Bold, color = Color.White)
            }
        }
    }
}

@Composable
fun RecordMainScreen(
    onVideoClick: () -> Unit,
    onImageClick: () -> Unit,
    onLibraryClick: () -> Unit,
    onBack: () -> Unit
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 24.dp, vertical = 48.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(text = "錄製動作", fontSize = 28.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(bottom = 28.dp))
        MenuCardButton("影片", "動態手勢（含手指關節）", Color(0xFF9C27B0), Modifier.fillMaxWidth().weight(1f), onVideoClick)
        Spacer(modifier = Modifier.height(16.dp))
        MenuCardButton("圖片", "靜態動作（例如比讚、愛你）", Color(0xFF673AB7), Modifier.fillMaxWidth().weight(1f), onImageClick)
        Spacer(modifier = Modifier.height(16.dp))
        MenuCardButton("動作庫", "查看已錄製的影片與照片", Color(0xFF009688), Modifier.fillMaxWidth().weight(1f), onLibraryClick)
        Spacer(modifier = Modifier.height(20.dp))
        OutlinedButton(onClick = onBack, modifier = Modifier.fillMaxWidth().height(56.dp), shape = RoundedCornerShape(16.dp)) {
            Text("返回上一頁", fontSize = 18.sp)
        }
    }
}

@Composable
fun ActionLibraryScreen(
    onActionClick: (String) -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    var folders by remember { mutableStateOf<List<Pair<String, Int>>>(emptyList()) }

    LaunchedEffect(Unit) {
        val actionsRoot = File(context.filesDir, "actions")
        if (actionsRoot.exists() && actionsRoot.isDirectory) {
            val validFolders = mutableListOf<Pair<String, Int>>()
            actionsRoot.listFiles()?.filter { it.isDirectory }?.forEach { dir ->
                val count = dir.listFiles()?.count { it.isFile } ?: 0
                if (count == 0) dir.delete() else validFolders.add(dir.name to count)
            }
            folders = validFolders.sortedBy { it.first }
        }
    }

    Column(modifier = Modifier.fillMaxSize().padding(horizontal = 24.dp, vertical = 48.dp)) {
        Text(text = "動作庫", fontSize = 28.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(bottom = 16.dp))
        if (folders.isEmpty()) {
            Box(modifier = Modifier.fillMaxWidth().weight(1f), contentAlignment = Alignment.Center) {
                Text("目前還沒有錄製任何動作喔！\n先回上一頁拍張照或錄段影片吧。", color = Color.Gray, fontSize = 16.sp)
            }
        } else {
            LazyColumn(modifier = Modifier.fillMaxWidth().weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                items(folders) { (name, fileCount) ->
                    Card(
                        modifier = Modifier.fillMaxWidth().clickable { onActionClick(name) },
                        shape = RoundedCornerShape(16.dp),
                        colors = CardDefaults.cardColors(containerColor = Color(0xFFE0F2F1))
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 20.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(text = name, fontSize = 22.sp, fontWeight = FontWeight.Bold, color = Color(0xFF004D40))
                            Text(text = "$fileCount 個檔案 >", fontSize = 16.sp, color = Color(0xFF00796B))
                        }
                    }
                }
            }
        }
        Spacer(modifier = Modifier.height(16.dp))
        OutlinedButton(onClick = onBack, modifier = Modifier.fillMaxWidth().height(56.dp), shape = RoundedCornerShape(16.dp)) {
            Text("返回上一頁", fontSize = 18.sp)
        }
    }
}

@Composable
fun ActionDetailScreen(
    actionName: String,
    onFileClick: (File) -> Unit,
    onFolderEmptyDeleted: () -> Unit,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    var files by remember { mutableStateOf<List<File>>(emptyList()) }

    fun loadFiles() {
        val dir = File(context.filesDir, "actions/$actionName")
        val currentFiles = if (dir.exists() && dir.isDirectory) {
            dir.listFiles()?.filter { it.isFile }?.sortedByDescending { it.lastModified() } ?: emptyList()
        } else {
            emptyList()
        }
        if (currentFiles.isEmpty()) {
            if (dir.exists()) {
                dir.delete()
                Toast.makeText(context, "「$actionName」已無檔案，已自動刪除資料夾", Toast.LENGTH_SHORT).show()
            }
            onFolderEmptyDeleted()
        } else {
            files = currentFiles
        }
    }

    LaunchedEffect(actionName) { loadFiles() }
    val dateFormatter = remember { SimpleDateFormat("yyyy/MM/dd HH:mm:ss", Locale.getDefault()) }

    Column(modifier = Modifier.fillMaxSize().padding(horizontal = 24.dp, vertical = 48.dp)) {
        Text(text = "動作：$actionName", fontSize = 28.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(bottom = 8.dp))
        Text(text = "共有 ${files.size} 個影像檔案（點擊項目即可查看骨架）", fontSize = 15.sp, color = Color.Gray, modifier = Modifier.padding(bottom = 16.dp))

        LazyColumn(modifier = Modifier.fillMaxWidth().weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            items(files, key = { it.absolutePath }) { file ->
                val isVideo = file.extension.equals("mp4", ignoreCase = true)
                Card(
                    modifier = Modifier.fillMaxWidth().clickable { onFileClick(file) },
                    shape = RoundedCornerShape(14.dp),
                    colors = CardDefaults.cardColors(containerColor = Color(0xFFF5F5F5))
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 14.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = if (isVideo) "▶️ 影片（動態軌跡＋手指範本）" else "🖼️ 圖片（靜態手指範本）",
                                fontSize = 16.sp,
                                fontWeight = FontWeight.Bold,
                                color = if (isVideo) Color(0xFFE91E63) else Color(0xFF3F51B5)
                            )
                            Text(text = file.name, fontSize = 14.sp, color = Color.DarkGray)
                            Text(text = dateFormatter.format(Date(file.lastModified())), fontSize = 12.sp, color = Color.Gray)
                        }
                        TextButton(onClick = {
                            file.delete()
                            Toast.makeText(context, "已刪除 ${file.name}", Toast.LENGTH_SHORT).show()
                            loadFiles()
                        }) {
                            Text("刪除", color = Color(0xFFD50000))
                        }
                    }
                }
            }
        }
        Spacer(modifier = Modifier.height(16.dp))
        OutlinedButton(onClick = onBack, modifier = Modifier.fillMaxWidth().height(56.dp), shape = RoundedCornerShape(16.dp)) {
            Text("返回動作庫", fontSize = 18.sp)
        }
    }
}

@Composable
fun VideoRecordScreen(
    actionName: String,
    onCancel: () -> Unit,
    onFinished: (File) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var recordPhase by remember { mutableStateOf("IDLE") }
    var countdownValue by remember { mutableIntStateOf(3) }
    var recordSecondsLeft by remember { mutableIntStateOf(3) }

    var videoCapture by remember { mutableStateOf<VideoCapture<Recorder>?>(null) }
    var activeRecording by remember { mutableStateOf<Recording?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            activeRecording?.stop()
            activeRecording = null
        }
    }

    LaunchedEffect(recordPhase) {
        if (recordPhase == "COUNTDOWN") {
            countdownValue = 3
            while (countdownValue > 0) {
                delay(1000L)
                countdownValue--
            }
            recordPhase = "RECORDING"
        }
    }

    LaunchedEffect(recordPhase) {
        if (recordPhase == "RECORDING") {
            val actionDir = File(context.filesDir, "actions/$actionName").apply {
                if (!exists()) mkdirs()
            }
            val videoFile = File(actionDir, "video_${System.currentTimeMillis()}.mp4")
            val outputOptions = FileOutputOptions.Builder(videoFile).build()

            val vc = videoCapture
            if (vc != null) {
                recordSecondsLeft = 3
                val recording = vc.output
                    .prepareRecording(context, outputOptions)
                    .start(ContextCompat.getMainExecutor(context)) { event ->
                        if (event is VideoRecordEvent.Finalize) {
                            if (!event.hasError()) {
                                onFinished(videoFile)
                            } else {
                                Log.e("VideoRecord", "錄影失敗: ${event.error}")
                                Toast.makeText(context, "錄影發生錯誤，請再試一次", Toast.LENGTH_SHORT).show()
                                recordPhase = "IDLE"
                            }
                        }
                    }
                activeRecording = recording

                while (recordSecondsLeft > 0) {
                    delay(1000L)
                    recordSecondsLeft--
                }
                recording.stop()
                activeRecording = null
            } else {
                Toast.makeText(context, "相機尚未就緒，請稍後再試", Toast.LENGTH_SHORT).show()
                recordPhase = "IDLE"
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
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
                    val recorder = Recorder.Builder().setQualitySelector(QualitySelector.from(Quality.HD)).build()
                    val vc = VideoCapture.Builder(recorder).setMirrorMode(MirrorMode.MIRROR_MODE_ON_FRONT_ONLY).build()
                    videoCapture = vc
                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_FRONT_CAMERA, preview, vc)
                    } catch (exc: Exception) {
                        Log.e("VideoRecord", "綁定相機失敗", exc)
                    }
                }, ContextCompat.getMainExecutor(ctx))

                previewView
            }
        )

        Row(
            modifier = Modifier.fillMaxWidth().align(Alignment.TopCenter).padding(top = 48.dp, start = 20.dp, end = 20.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Surface(color = Color.Black.copy(alpha = 0.65f), shape = RoundedCornerShape(16.dp)) {
                Text(text = "動作：$actionName（動態）", color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp))
            }
            if (recordPhase == "RECORDING") {
                Surface(color = Color(0xFFD50000).copy(alpha = 0.9f), shape = RoundedCornerShape(16.dp)) {
                    Row(modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Box(modifier = Modifier.size(12.dp).background(Color.White, CircleShape))
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(text = "錄製中 ${recordSecondsLeft}s", color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }

        if (recordPhase == "COUNTDOWN") {
            Box(modifier = Modifier.size(160.dp).align(Alignment.Center).background(Color.Black.copy(alpha = 0.6f), CircleShape), contentAlignment = Alignment.Center) {
                Text(text = "$countdownValue", color = Color.White, fontSize = 84.sp, fontWeight = FontWeight.Bold)
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth().align(Alignment.BottomCenter).padding(horizontal = 24.dp, vertical = 48.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Button(
                onClick = {
                    activeRecording?.stop()
                    activeRecording = null
                    onCancel()
                },
                colors = ButtonDefaults.buttonColors(containerColor = Color.DarkGray.copy(alpha = 0.9f)),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.weight(1f).height(64.dp)
            ) {
                Text("取消", fontSize = 22.sp, fontWeight = FontWeight.Bold, color = Color.White)
            }
            Button(
                onClick = { if (recordPhase == "IDLE") recordPhase = "COUNTDOWN" },
                enabled = recordPhase == "IDLE",
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFE91E63)),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.weight(1f).height(64.dp)
            ) {
                Text(text = if (recordPhase == "IDLE") "開始" else "進行中...", fontSize = 22.sp, fontWeight = FontWeight.Bold, color = Color.White)
            }
        }
    }
}

@Composable
fun HomeScreen(onNavigate: (AppScreen) -> Unit) {
    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 24.dp, vertical = 48.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(text = "溝通手勢教學系統", fontSize = 30.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(bottom = 32.dp))
        MenuCardButton("動作字典", "瀏覽圖卡與語音說明", Color(0xFF2196F3), Modifier.fillMaxWidth().weight(1f)) { onNavigate(AppScreen.DICTIONARY) }
        Spacer(modifier = Modifier.height(16.dp))
        MenuCardButton("練習", "逐步學習動作與意思", Color(0xFF4CAF50), Modifier.fillMaxWidth().weight(1f)) { onNavigate(AppScreen.PRACTICE) }
        Spacer(modifier = Modifier.height(16.dp))
        MenuCardButton("手勢翻譯", "比出動作即時語音播報", Color(0xFFFF9800), Modifier.fillMaxWidth().weight(1f)) { onNavigate(AppScreen.TRANSLATE) }
        Spacer(modifier = Modifier.height(16.dp))
        MenuCardButton("錄製動作", "新增照片或影片範本", Color(0xFF9C27B0), Modifier.fillMaxWidth().weight(1f)) { onNavigate(AppScreen.RECORD) }
    }
}

@Composable
fun TwoOptionsScreen(
    screenTitle: String,
    topTitle: String,
    topSubtitle: String,
    topColor: Color,
    onTopClick: () -> Unit,
    bottomTitle: String,
    bottomSubtitle: String,
    bottomColor: Color,
    onBottomClick: () -> Unit,
    onBack: () -> Unit
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 24.dp, vertical = 48.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(text = screenTitle, fontSize = 28.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(bottom = 32.dp))
        MenuCardButton(topTitle, topSubtitle, topColor, Modifier.fillMaxWidth().weight(1f), onTopClick)
        Spacer(modifier = Modifier.height(24.dp))
        MenuCardButton(bottomTitle, bottomSubtitle, bottomColor, Modifier.fillMaxWidth().weight(1f), onBottomClick)
        Spacer(modifier = Modifier.height(24.dp))
        OutlinedButton(onClick = onBack, modifier = Modifier.fillMaxWidth().height(56.dp), shape = RoundedCornerShape(16.dp)) {
            Text("返回上一頁", fontSize = 18.sp)
        }
    }
}

@Composable
fun MenuCardButton(
    title: String,
    subtitle: String,
    containerColor: Color,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Button(
        onClick = onClick,
        modifier = modifier,
        shape = RoundedCornerShape(20.dp),
        colors = ButtonDefaults.buttonColors(containerColor = containerColor),
        elevation = ButtonDefaults.buttonElevation(defaultElevation = 4.dp)
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
            Text(text = title, fontSize = 32.sp, fontWeight = FontWeight.Bold, color = Color.White)
            Spacer(modifier = Modifier.height(6.dp))
            Text(text = subtitle, fontSize = 16.sp, color = Color.White.copy(alpha = 0.9f))
        }
    }
}