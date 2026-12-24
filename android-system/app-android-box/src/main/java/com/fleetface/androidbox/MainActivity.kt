package com.fleetface.androidbox

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Rect
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.util.Size
import android.view.View
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.fleetface.androidbox.ai.CsrtFaceTracker
import com.fleetface.androidbox.ai.LivenessChecker
import com.fleetface.androidbox.ai.MobileFaceNetEmbedder
import com.fleetface.androidbox.data.LocalBoxDb
import com.fleetface.androidbox.ui.FaceOverlayView
import com.fleetface.cloud.AiSettings
import com.fleetface.cloud.AlertNotification
import com.fleetface.cloud.CloudApiClient
import com.fleetface.cloud.CloudPrefs
import com.fleetface.cloud.DeviceTelemetry
import com.fleetface.cloud.DriverProfile
import com.fleetface.cloud.ShiftRecord
import com.fleetface.cloud.bitmapToBase64DataUrl
import com.fleetface.cloud.formatDurationHms
import com.fleetface.cloud.nowIsoString
import com.google.android.gms.tasks.Tasks
import com.google.android.material.button.MaterialButton
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var faceOverlay: FaceOverlayView
    private lateinit var tvDeviceHeader: TextView
    private lateinit var tvModeFps: TextView
    private lateinit var tvDriverInfo: TextView
    private lateinit var tvShiftInfo: TextView
    private lateinit var tvShiftTimerBig: TextView
    private lateinit var tvMetricFps: TextView
    private lateinit var tvMetricSim: TextView
    private lateinit var tvMetricLive: TextView
    private lateinit var chipTracker: TextView
    private lateinit var chipCloud: TextView
    private lateinit var chipDrivers: TextView
    private lateinit var tvAlertBanner: TextView

    private lateinit var localDb: LocalBoxDb
    private lateinit var cloudClient: CloudApiClient
    private lateinit var embedder: MobileFaceNetEmbedder
    private lateinit var faceDetector: FaceDetector
    private val csrtTracker = CsrtFaceTracker()
    private val livenessChecker = LivenessChecker()

    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var tts: TextToSpeech? = null

    // Runtime AI & Shift State
    @Volatile private var useFrontCamera = true
    @Volatile private var aiSettings = AiSettings()
    @Volatile private var knownDrivers: List<DriverProfile> = emptyList()
    @Volatile private var cloudOnline = false

    private var isTracking = false
    private var frameCnt = 0
    private var missCnt = 0
    private var currentMode = "IDLE"
    private var currentDriverCode: String? = null
    private var currentDriverName = "Chưa xác định"
    private var lastSimilarity = 0f
    private var lastLiveness = 0f

    private var activeShiftId: String? = null
    private var activeShiftStartIso = ""
    private var activeShiftStartMs = 0L
    private var shiftDurationSec = 0

    // PA 4: Multi-frame Voting & Cooldown
    private val voteBuffer = ArrayDeque<String>()
    private val lastNotifyMs = mutableMapOf<String, Long>()

    // Live Enrollment (5 angles)
    @Volatile private var enrollActive = false
    @Volatile private var enrollName = ""
    private val enrollTargetK = 5
    private val enrollEmbeddings = mutableListOf<FloatArray>()
    private var enrollAvatar: Bitmap? = null
    private var enrollLastCaptureMs = 0L

    // FPS tracking
    private var fpsCount = 0
    private var fpsStartMs = System.currentTimeMillis()
    @Volatile private var currentFps = 0f
    private var lastFrameBitmap: Bitmap? = null

    private val requestCamPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera()
        else Toast.makeText(this, "Cần cấp quyền Camera để nhận diện tài xế!", Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        faceOverlay = findViewById(R.id.faceOverlay)
        tvDeviceHeader = findViewById(R.id.tvDeviceHeader)
        tvModeFps = findViewById(R.id.tvModeFps)
        tvDriverInfo = findViewById(R.id.tvDriverInfo)
        tvShiftInfo = findViewById(R.id.tvShiftInfo)
        tvShiftTimerBig = findViewById(R.id.tvShiftTimerBig)
        tvMetricFps = findViewById(R.id.tvMetricFps)
        tvMetricSim = findViewById(R.id.tvMetricSim)
        tvMetricLive = findViewById(R.id.tvMetricLive)
        chipTracker = findViewById(R.id.chipTracker)
        chipCloud = findViewById(R.id.chipCloud)
        chipDrivers = findViewById(R.id.chipDrivers)
        tvAlertBanner = findViewById(R.id.tvAlertBanner)

        localDb = LocalBoxDb(this)
        knownDrivers = localDb.getAllDrivers()
        cloudClient = CloudApiClient(
            baseUrlProvider = { CloudPrefs.getCloudUrl(this) },
            authTokenProvider = { CloudPrefs.getAuthToken(this) }
        )

        // Init bundled offline ML Kit Face Detector with landmarks + eye-open classification (Liveness PA 3)
        val detectorOpts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setMinFaceSize(0.18f)
            .build()
        faceDetector = FaceDetection.getClient(detectorOpts)

        // Init MobileFaceNet INT8 ONNX Runtime + NNAPI
        embedder = MobileFaceNetEmbedder(this)

        // Init Vietnamese Voice TTS
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts?.language = Locale("vi", "VN")
            }
        }

        setupButtons()
        updateDeviceHeader()
        startCloudSyncLoops()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestCamPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun setupButtons() {
        findViewById<View>(R.id.btnEnroll).setOnClickListener { showEnrollDialog() }
        findViewById<View>(R.id.btnCheckout).setOnClickListener { checkoutShift() }
        findViewById<View>(R.id.btnSwitchCam).setOnClickListener {
            useFrontCamera = !useFrontCamera
            csrtTracker.reset()
            isTracking = false
            startCamera()
        }
        findViewById<View>(R.id.btnSyncNow).setOnClickListener {
            uiScope.launch { syncFromAndToCloud(showToast = true) }
        }
        findViewById<View>(R.id.btnSettings).setOnClickListener { showSettingsDialog() }
    }

    private fun updateDeviceHeader() {
        val id = CloudPrefs.getDeviceId(this)
        val plate = CloudPrefs.getVehiclePlate(this)
        tvDeviceHeader.text = "$plate • $id"
    }

    private fun speakVi(text: String) {
        try {
            tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "alert_${System.currentTimeMillis()}")
        } catch (_: Exception) {
        }
    }

    private fun showBanner(msg: String, bgHex: String) {
        runOnUiThread {
            tvAlertBanner.text = msg
            tvAlertBanner.backgroundTintList = android.content.res.ColorStateList.valueOf(Color.parseColor(bgHex))
            tvAlertBanner.visibility = View.VISIBLE
            tvAlertBanner.removeCallbacks(hideBannerRunnable)
            tvAlertBanner.postDelayed(hideBannerRunnable, 4500L)
        }
    }

    private val hideBannerRunnable = Runnable { tvAlertBanner.visibility = View.GONE }

    // ==================== CAMERAX PIPELINE (PA 1: 640x360) ====================
    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(640, 360))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { it.setAnalyzer(cameraExecutor, ::analyzeFrame) }

            val selector = if (useFrontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, selector, preview, analysis)
            } catch (_: Exception) {
                // Fallback to any available camera (USB UVC Android Box!)
                try {
                    cameraProvider.unbindAll()
                    cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                    useFrontCamera = false
                } catch (e2: Exception) {
                    showBanner("Không tìm thấy Camera USB/Cabin: ${e2.localizedMessage}", "#DC2626")
                }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeFrame(imageProxy: ImageProxy) {
        try {
            val rawBmp = imageProxy.toBitmap()
            val rot = imageProxy.imageInfo.rotationDegrees
            val oriented = if (rot != 0) {
                val m = Matrix().apply { postRotate(rot.toFloat()) }
                val r = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, m, true)
                if (r !== rawBmp) rawBmp.recycle()
                r
            } else rawBmp

            // PA 1: Downscale to 640x360 for fast CSRT & detection
            val frame = if (oriented.width != 640 || oriented.height != 360) {
                val sc = Bitmap.createScaledBitmap(oriented, 640, 360, true)
                if (sc !== oriented) oriented.recycle()
                sc
            } else oriented

            lastFrameBitmap = frame
            processFramePipeline(frame)

            fpsCount++
            val now = System.currentTimeMillis()
            if (now - fpsStartMs >= 600L) {
                currentFps = fpsCount * 1000f / (now - fpsStartMs)
                fpsCount = 0
                fpsStartMs = now
            }
        } catch (_: Exception) {
        } finally {
            imageProxy.close()
        }
    }

    private fun processFramePipeline(frame: Bitmap) {
        val now = System.currentTimeMillis()
        if (activeShiftId != null) {
            shiftDurationSec = ((now - activeShiftStartMs) / 1000L).toInt()
        }

        // ---------- MODE A: LIVE 5-ANGLE ENROLLMENT ----------
        if (enrollActive) {
            handleEnrollmentFrame(frame, now)
            return
        }

        // ---------- MODE B: FAST PATH (CSRT TRACKING) ----------
        if (isTracking && csrtTracker.isInitialized() && frameCnt < aiSettings.reverifyN) {
            currentMode = "CSRT_TRACKING"
            val (ok, box) = csrtTracker.update(frame)
            frameCnt++
            if (ok && box != null) {
                missCnt = 0
                if (activeShiftId != null && shiftDurationSec > aiSettings.maxShiftSec) {
                    if (canNotify("OVERTIME")) {
                        val snap = bitmapToBase64DataUrl(frame)
                        pushAlert(
                            "OVERTIME", "danger",
                            "Cảnh báo QUÁ GIỜ LÁI: $currentDriverName",
                            "Lái xe liên tục ${formatDurationHms(shiftDurationSec)} vượt ngưỡng ${formatDurationHms(aiSettings.maxShiftSec)}.",
                            currentDriverName, lastSimilarity, lastLiveness, snap
                        )
                        speakVi("Cảnh báo. Bạn đã lái xe quá thời gian quy định. Vui lòng nghỉ ngơi.")
                        showBanner("CẢNH BÁO QUÁ GIỜ LÁI — ĐÃ GỬI APP CHỦ XE", "#DC2626")
                    }
                }
                faceOverlay.updateOverlay(
                    frame.width, frame.height, box,
                    "$currentDriverName (CSRT)",
                    "Sim: ${"%.2f".format(lastSimilarity)} | Ca: ${formatDurationHms(shiftDurationSec)}",
                    Color.parseColor("#22C55E"), useFrontCamera
                )
                refreshHudText()
                return
            } else {
                isTracking = false
                missCnt++
            }
        }

        // ---------- MODE C: AI PATH (ML KIT -> LIVENESS -> MOBILEFACENET INT8 -> VOTING) ----------
        currentMode = "MOBILEFACENET_REID"
        val faces = try {
            Tasks.await(faceDetector.process(InputImage.fromBitmap(frame, 0)))
        } catch (_: Exception) {
            emptyList()
        }

        if (faces.isEmpty()) {
            currentMode = "NO_FACE"
            missCnt++
            livenessChecker.reset()
            faceOverlay.updateOverlay(frame.width, frame.height, null, "", "", Color.GRAY, useFrontCamera)
            if (activeShiftId != null && missCnt >= 90 && canNotify("DRIVER_MISSING")) {
                val snap = bitmapToBase64DataUrl(frame)
                pushAlert(
                    "DRIVER_MISSING", "warning",
                    "Cảnh báo RỜI VỊ TRÍ LÁI",
                    "Không thấy khuôn mặt tài xế $currentDriverName trong thời gian dài.",
                    currentDriverName, 0f, 0f, snap
                )
                showBanner("CẢNH BÁO: TÀI XẾ RỜI VỊ TRÍ LÁI", "#D97706")
            }
            refreshHudText()
            return
        }

        val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }!!
        val bbox = face.boundingBox
        missCnt = 0

        // PA 3: Liveness Detection (EAR Eye-Open + Texture + Glare)
        val (isLive, liveScore) = livenessChecker.evaluate(
            frame, bbox, face.leftEyeOpenProbability, face.rightEyeOpenProbability, aiSettings.livenessThreshold
        )
        lastLiveness = liveScore

        if (aiSettings.livenessEnabled && !isLive) {
            val (confirmed, vcnt) = pushVote("SPOOFING")
            faceOverlay.updateOverlay(
                frame.width, frame.height, bbox,
                "GIẢ MẠO (Live ${"%.2f".format(liveScore)})",
                "Voting $vcnt/${aiSettings.votingK}",
                Color.parseColor("#B91C1C"), useFrontCamera
            )
            if (confirmed && canNotify("SPOOFING")) {
                val snap = bitmapToBase64DataUrl(frame)
                pushAlert(
                    "SPOOFING", "danger",
                    "Cảnh báo GIẢ MẠO KHUÔN MẶT!",
                    "Phát hiện ảnh in hoặc màn hình điện thoại (Liveness=${"%.2f".format(liveScore)}).",
                    "SPOOFING", 0f, liveScore, snap
                )
                speakVi("Cảnh báo. Phát hiện giả mạo khuôn mặt.")
                showBanner("PHÁT HIỆN GIẢ MẠO — ĐÃ CHỤP ẢNH GỬI APP CHỦ XE!", "#B91C1C")
            }
            refreshHudText()
            return
        }

        // MobileFaceNet INT8 Embedding + Cosine Similarity
        val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
        val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
        val aligned = embedder.alignAndCropFace(frame, bbox, leftEye?.x, leftEye?.y, rightEye?.x, rightEye?.y)
        val emb = embedder.extractEmbedding(aligned)
        aligned.recycle()

        val (matched, sim) = embedder.match(emb, knownDrivers, aiSettings.cosineThreshold)
        lastSimilarity = sim

        if (matched == null) {
            val (confirmed, vcnt) = pushVote("UNKNOWN")
            faceOverlay.updateOverlay(
                frame.width, frame.height, bbox,
                "UNKNOWN (Sim ${"%.2f".format(sim)})",
                "Voting $vcnt/${aiSettings.votingK} | Live ${"%.2f".format(liveScore)}",
                Color.parseColor("#DC2626"), useFrontCamera
            )
            if (confirmed && canNotify("UNKNOWN")) {
                val snap = bitmapToBase64DataUrl(frame)
                pushAlert(
                    "UNKNOWN", "danger",
                    "Cảnh báo TÀI XẾ TRÁI PHÉP (UNKNOWN)",
                    "Người lạ ngồi vị trí lái (Cosine Sim=${"%.2f".format(sim)} < ${aiSettings.cosineThreshold}).",
                    "UNKNOWN", sim, liveScore, snap
                )
                speakVi("Cảnh báo. Tài xế chưa được đăng ký trong hệ thống.")
                showBanner("TÀI XẾ TRÁI PHÉP (UNKNOWN) — ĐÃ GỬI APP CHỦ XE!", "#DC2626")
            }
            refreshHudText()
            return
        }

        // Known driver matched
        val voteKey = "DRIVER:${matched.driverCode}"
        val (confirmed, vcnt) = pushVote(voteKey)

        // Same active driver during periodic re-verify -> re-lock CSRT immediately
        if (activeShiftId != null && currentDriverCode == matched.driverCode) {
            csrtTracker.init(frame, bbox)
            isTracking = true
            frameCnt = 0
            faceOverlay.updateOverlay(
                frame.width, frame.height, bbox,
                "${matched.fullName} (Verified)",
                "Sim: ${"%.2f".format(sim)} | Ca: ${formatDurationHms(shiftDurationSec)}",
                Color.parseColor("#22C55E"), useFrontCamera
            )
            refreshHudText()
            return
        }

        if (confirmed) {
            val snap = bitmapToBase64DataUrl(frame)
            if (activeShiftId == null) {
                openNewShift(matched, sim, liveScore, snap, isSwitch = false)
            } else if (currentDriverCode != matched.driverCode) {
                closeCurrentShiftOnCloud(silent = true)
                openNewShift(matched, sim, liveScore, snap, isSwitch = true)
            }
            csrtTracker.init(frame, bbox)
            isTracking = true
            frameCnt = 0
            faceOverlay.updateOverlay(
                frame.width, frame.height, bbox,
                "${matched.fullName} (CSRT)",
                "Sim: ${"%.2f".format(sim)} | Live: ${"%.2f".format(liveScore)}",
                Color.parseColor("#22C55E"), useFrontCamera
            )
        } else {
            faceOverlay.updateOverlay(
                frame.width, frame.height, bbox,
                "Đang xác thực: ${matched.fullName}",
                "Voting $vcnt/${aiSettings.votingK} | Sim ${"%.2f".format(sim)}",
                Color.parseColor("#0EA5E9"), useFrontCamera
            )
        }
        refreshHudText()
    }

    private fun handleEnrollmentFrame(frame: Bitmap, now: Long) {
        currentMode = "ENROLLING"
        val faces = try {
            Tasks.await(faceDetector.process(InputImage.fromBitmap(frame, 0)))
        } catch (_: Exception) {
            emptyList()
        }
        if (faces.size == 1) {
            val f = faces[0]
            val bbox = f.boundingBox
            if (now - enrollLastCaptureMs >= 450L) {
                val le = f.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val re = f.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val aligned = embedder.alignAndCropFace(frame, bbox, le?.x, le?.y, re?.x, re?.y)
                val emb = embedder.extractEmbedding(aligned)
                aligned.recycle()
                enrollEmbeddings.add(emb)
                enrollLastCaptureMs = now
                if (enrollAvatar == null) {
                    enrollAvatar = frame.copy(Bitmap.Config.ARGB_8888, false)
                }
                if (enrollEmbeddings.size >= enrollTargetK) {
                    val mean = MobileFaceNetEmbedder.meanEmbedding(enrollEmbeddings)
                    val code = "TX-${SimpleDateFormat("HHmmss", Locale.US).format(Date())}"
                    val avtB64 = enrollAvatar?.let { bitmapToBase64DataUrl(it, 240, 70) } ?: ""
                    val profile = DriverProfile(
                        driverCode = code,
                        fullName = enrollName,
                        embedding = mean,
                        sampleCount = enrollEmbeddings.size,
                        avatarB64 = avtB64,
                        vehicleAssigned = CloudPrefs.getVehiclePlate(this)
                    )
                    localDb.saveDriver(profile)
                    knownDrivers = localDb.getAllDrivers()
                    enqueueOrPushCloud("drivers/${profile.driverCode}", profile.toJson().toString())

                    val savedName = enrollName
                    enrollActive = false
                    enrollEmbeddings.clear()
                    enrollAvatar = null
                    speakVi("Đăng ký thành công tài xế $savedName")
                    showBanner("ĐĂNG KÝ THÀNH CÔNG: $savedName → ĐÃ LƯU SQLITE & ĐỒNG BỘ CLOUD!", "#16A34A")
                }
            }
            faceOverlay.updateOverlay(
                frame.width, frame.height, bbox,
                "ĐĂNG KÝ ${enrollEmbeddings.size}/$enrollTargetK",
                "Xoay nhẹ mặt cho $enrollName",
                Color.parseColor("#EAB308"), useFrontCamera
            )
        } else {
            faceOverlay.updateOverlay(frame.width, frame.height, null, "", "", Color.YELLOW, useFrontCamera)
        }
        refreshHudText()
    }

    private fun openNewShift(
        driver: DriverProfile,
        sim: Float,
        liveScore: Float,
        snapB64: String,
        isSwitch: Boolean
    ) {
        val oldName = currentDriverName
        val nowMs = System.currentTimeMillis()
        val shiftId = "SH-$nowMs"
        activeShiftId = shiftId
        activeShiftStartMs = nowMs
        activeShiftStartIso = nowIsoString()
        shiftDurationSec = 0
        currentDriverCode = driver.driverCode
        currentDriverName = driver.fullName

        val shift = ShiftRecord(
            id = shiftId,
            deviceId = CloudPrefs.getDeviceId(this),
            vehiclePlate = CloudPrefs.getVehiclePlate(this),
            driverCode = driver.driverCode,
            driverName = driver.fullName,
            startTime = activeShiftStartIso,
            status = "ACTIVE",
            snapshotB64 = snapB64
        )
        enqueueOrPushCloud("shifts/$shiftId", shift.toJson().toString())

        if (isSwitch) {
            pushAlert(
                "DRIVER_SWITCH", "warning",
                "Phát hiện ĐỔI TÀI XẾ: $oldName → ${driver.fullName}",
                "Xe ${CloudPrefs.getVehiclePlate(this)} đổi sang ${driver.fullName} (Sim=${"%.2f".format(sim)}).",
                driver.fullName, sim, liveScore, snapB64
            )
            speakVi("Phát hiện đổi tài xế. Xin chào ${driver.fullName}")
            showBanner("ĐỔI TÀI XẾ: $oldName → ${driver.fullName} — ĐÃ BÁO APP CHỦ XE", "#D97706")
        } else {
            pushAlert(
                "CHECK_IN", "success",
                "Mở ca lái mới: ${driver.fullName}",
                "Xe ${CloudPrefs.getVehiclePlate(this)} xác thực thành công (Sim=${"%.2f".format(sim)}, Live=${"%.2f".format(liveScore)}).",
                driver.fullName, sim, liveScore, snapB64
            )
            speakVi("Xin chào tài xế ${driver.fullName}. Chúc bạn lái xe an toàn.")
            showBanner("MỞ CA THÀNH CÔNG: ${driver.fullName} — ĐÃ GỬI APP CHỦ XE", "#16A34A")
        }
    }

    private fun checkoutShift() {
        if (activeShiftId == null) {
            Toast.makeText(this, "Hiện chưa có ca lái đang hoạt động.", Toast.LENGTH_SHORT).show()
            return
        }
        closeCurrentShiftOnCloud(silent = false)
        csrtTracker.reset()
        isTracking = false
        voteBuffer.clear()
    }

    private fun closeCurrentShiftOnCloud(silent: Boolean) {
        val sid = activeShiftId ?: return
        val dur = ((System.currentTimeMillis() - activeShiftStartMs) / 1000L).toInt()
        val dName = currentDriverName
        val dCode = currentDriverCode ?: ""
        val snap = lastFrameBitmap?.let { bitmapToBase64DataUrl(it) } ?: ""

        val closed = ShiftRecord(
            id = sid,
            deviceId = CloudPrefs.getDeviceId(this),
            vehiclePlate = CloudPrefs.getVehiclePlate(this),
            driverCode = dCode,
            driverName = dName,
            startTime = activeShiftStartIso,
            endTime = nowIsoString(),
            durationSec = dur,
            status = "CLOSED",
            snapshotB64 = snap
        )
        enqueueOrPushCloud("shifts/$sid", closed.toJson().toString())

        if (!silent) {
            pushAlert(
                "CHECK_OUT", "info",
                "Kết thúc ca lái: $dName",
                "Xe ${CloudPrefs.getVehiclePlate(this)} đã tắt máy. Tổng thời gian lái: ${formatDurationHms(dur)}.",
                dName, lastSimilarity, lastLiveness, snap
            )
            speakVi("Đã kết thúc ca lái của tài xế $dName")
            showBanner("ĐÃ ĐÓNG CA LÁI: $dName (${formatDurationHms(dur)})", "#2563EB")
        }

        activeShiftId = null
        currentDriverCode = null
        currentDriverName = "Chưa xác định"
        shiftDurationSec = 0
    }

    private fun pushVote(label: String): Pair<Boolean, Int> {
        val k = aiSettings.votingK
        while (voteBuffer.size >= k) voteBuffer.removeFirst()
        voteBuffer.addLast(label)
        val cnt = voteBuffer.count { it == label }
        return Pair(voteBuffer.size == k && cnt == k, cnt)
    }

    private fun canNotify(key: String): Boolean {
        val now = System.currentTimeMillis()
        val prev = lastNotifyMs[key] ?: 0L
        if (now - prev >= aiSettings.cooldownSec * 1000L) {
            lastNotifyMs[key] = now
            return true
        }
        return false
    }

    private fun pushAlert(
        eventType: String,
        severity: String,
        title: String,
        message: String,
        driverName: String,
        sim: Float,
        liveScore: Float,
        snapB64: String
    ) {
        val ts = System.currentTimeMillis()
        val id = "NT-$ts"
        val alert = AlertNotification(
            id = id,
            deviceId = CloudPrefs.getDeviceId(this),
            vehiclePlate = CloudPrefs.getVehiclePlate(this),
            eventType = eventType,
            severity = severity,
            title = title,
            message = message,
            driverName = driverName,
            similarity = sim,
            livenessScore = liveScore,
            snapshotB64 = snapB64,
            createdAt = nowIsoString(),
            timestampMs = ts
        )
        enqueueOrPushCloud("notifications/$id", alert.toJson().toString())
    }

    private fun enqueueOrPushCloud(path: String, jsonBody: String) {
        uiScope.launch {
            val ok = cloudClient.putRaw(path, jsonBody)
            cloudOnline = ok
            if (!ok) {
                withContext(Dispatchers.IO) { localDb.enqueueSync(path, jsonBody) }
            }
        }
    }

    // ==================== BACKGROUND CLOUD SYNC ====================
    private fun startCloudSyncLoops() {
        // Heartbeat every 5s + flush offline queue
        uiScope.launch {
            while (isActive) {
                val tel = DeviceTelemetry(
                    deviceId = CloudPrefs.getDeviceId(this@MainActivity),
                    vehiclePlate = CloudPrefs.getVehiclePlate(this@MainActivity),
                    status = "ONLINE",
                    currentDriver = currentDriverName,
                    mode = currentMode,
                    fps = currentFps,
                    similarity = lastSimilarity,
                    livenessScore = lastLiveness,
                    shiftActive = activeShiftId != null,
                    shiftDurationSec = shiftDurationSec,
                    lastSeen = nowIsoString()
                )
                val ok = cloudClient.pushDeviceTelemetry(tel)
                cloudOnline = ok
                if (ok) flushOfflineQueue()
                delay(5000L)
            }
        }

        // Pull drivers & remote AI settings from Cloud every 3s
        uiScope.launch {
            while (isActive) {
                syncFromAndToCloud(showToast = false)
                delay(3000L)
            }
        }
    }

    private suspend fun flushOfflineQueue() {
        val pending = withContext(Dispatchers.IO) { localDb.getPendingSync(15) }
        for ((id, path, body) in pending) {
            if (cloudClient.putRaw(path, body)) {
                withContext(Dispatchers.IO) { localDb.deleteSyncItem(id) }
            } else {
                break
            }
        }
    }

    private suspend fun syncFromAndToCloud(showToast: Boolean) {
        flushOfflineQueue()
        val remoteDrivers = cloudClient.fetchDrivers()
        if (remoteDrivers.isNotEmpty()) {
            withContext(Dispatchers.IO) { localDb.replaceAllDrivers(remoteDrivers) }
            knownDrivers = remoteDrivers
            cloudOnline = true
        }
        cloudClient.fetchSettings()?.let {
            aiSettings = it
            cloudOnline = true
        }
        if (showToast) {
            Toast.makeText(
                this,
                if (cloudOnline) "Đồng bộ Cloud thành công (${knownDrivers.size} tài xế)" else "Offline — dùng SQLite cục bộ (${knownDrivers.size} tài xế)",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private fun refreshHudText() {
        val modeLabel = when (currentMode) {
            "CSRT_TRACKING" -> "CSRT Tracker ($frameCnt/${aiSettings.reverifyN})"
            "MOBILEFACENET_REID" -> "MobileFaceNet INT8"
            "ENROLLING" -> "Đăng ký ${enrollEmbeddings.size}/$enrollTargetK"
            else -> "Chờ khuôn mặt"
        }
        val shiftText = if (activeShiftId != null) formatDurationHms(shiftDurationSec) else "00:00:00"
        val cloudStr = if (cloudOnline) "Cloud: Online" else "Offline (${localDb.pendingSyncCount()})"
        runOnUiThread {
            tvModeFps.text = "● ${embedder.accelerationLabel} • $modeLabel"
            chipTracker.text = if (currentMode == "CSRT_TRACKING") "CSRT $frameCnt/${aiSettings.reverifyN}" else "AI Quét mặt"
            chipCloud.text = cloudStr
            chipDrivers.text = "DB: ${knownDrivers.size} tài xế"
            tvDriverInfo.text = currentDriverName
            tvShiftInfo.text = if (activeShiftId != null) "Đang giám sát ca lái • Voting k=${aiSettings.votingK}" else "Ca lái: Idle • Sẵn sàng quét"
            tvShiftTimerBig.text = shiftText
            tvMetricFps.text = "${"%.1f".format(currentFps)} FPS"
            tvMetricSim.text = "${"%.2f".format(lastSimilarity)}"
            tvMetricLive.text = "${"%.2f".format(lastLiveness)}"
        }
    }

    // ==================== DIALOGS ====================
    private fun showEnrollDialog() {
        val input = EditText(this).apply {
            hint = "Nhập họ tên tài xế (vd: Nguyễn Văn A)"
            setPadding(36, 24, 36, 24)
        }
        AlertDialog.Builder(this)
            .setTitle("Đăng ký khuôn mặt tài xế (5 góc)")
            .setMessage("Hệ thống sẽ chụp 5 góc mặt bằng MobileFaceNet INT8, tính Mean Embedding L2 và đồng bộ lên Cloud.")
            .setView(input)
            .setPositiveButton("Bắt đầu chụp") { _, _ ->
                val name = input.text.toString().trim()
                if (name.isNotEmpty()) {
                    enrollName = name
                    enrollEmbeddings.clear()
                    enrollAvatar = null
                    enrollLastCaptureMs = 0L
                    isTracking = false
                    csrtTracker.reset()
                    enrollActive = true
                    showBanner("ĐANG CHỤP 5 GÓC MẶT CHO $name — HÃY XOAY NHẸ MẶT", "#B45309")
                }
            }
            .setNegativeButton("Hủy", null)
            .show()
    }

    private fun showSettingsDialog() {
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(44, 24, 44, 12)
        }
        val etUrl = EditText(this).apply {
            hint = "URL Cloud (Firebase RTDB Free hoặc http://IP:8080/cloud)"
            setText(CloudPrefs.getCloudUrl(this@MainActivity))
        }
        val etAuth = EditText(this).apply {
            hint = "Firebase Auth Token (để trống nếu mở Rules)"
            setText(CloudPrefs.getAuthToken(this@MainActivity))
        }
        val etDev = EditText(this).apply {
            hint = "Mã thiết bị Android Box (vd: BOX-01)"
            setText(CloudPrefs.getDeviceId(this@MainActivity))
        }
        val etPlate = EditText(this).apply {
            hint = "Biển số xe (vd: 51G-123.45)"
            setText(CloudPrefs.getVehiclePlate(this@MainActivity))
        }
        layout.addView(TextView(this).apply { text = "Cloud Base URL (Firebase Free / Relay):" })
        layout.addView(etUrl)
        layout.addView(TextView(this).apply { text = "Auth Token (tùy chọn):"; setPadding(0, 12, 0, 0) })
        layout.addView(etAuth)
        layout.addView(TextView(this).apply { text = "Mã thiết bị Android Box:"; setPadding(0, 12, 0, 0) })
        layout.addView(etDev)
        layout.addView(TextView(this).apply { text = "Biển số phương tiện:"; setPadding(0, 12, 0, 0) })
        layout.addView(etPlate)

        AlertDialog.Builder(this)
            .setTitle("Cấu hình Cloud Free & Phương tiện")
            .setView(layout)
            .setPositiveButton("Lưu & Kiểm tra") { _, _ ->
                CloudPrefs.setCloudUrl(this, etUrl.text.toString())
                CloudPrefs.setAuthToken(this, etAuth.text.toString())
                CloudPrefs.setDeviceId(this, etDev.text.toString())
                CloudPrefs.setVehiclePlate(this, etPlate.text.toString())
                updateDeviceHeader()
                uiScope.launch {
                    val (ok, msg) = cloudClient.testConnection()
                    cloudOnline = ok
                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                    if (ok) syncFromAndToCloud(false)
                }
            }
            .setNegativeButton("Đóng", null)
            .show()
    }

    override fun onDestroy() {
        super.onDestroy()
        uiScope.cancel()
        cameraExecutor.shutdown()
        embedder.close()
        faceDetector.close()
        tts?.shutdown()
    }
}
