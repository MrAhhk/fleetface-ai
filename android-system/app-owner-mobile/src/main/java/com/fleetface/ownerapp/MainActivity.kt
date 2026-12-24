package com.fleetface.ownerapp

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Outline
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Size
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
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
import androidx.core.view.WindowInsetsControllerCompat
import androidx.swiperefreshlayout.widget.SwipeRefreshLayout
import com.fleetface.cloud.AiSettings
import com.fleetface.cloud.AlertNotification
import com.fleetface.cloud.CloudApiClient
import com.fleetface.cloud.CloudPrefs
import com.fleetface.cloud.DeviceTelemetry
import com.fleetface.cloud.DriverProfile
import com.fleetface.cloud.ai.MobileFaceNetEmbedder
import com.fleetface.cloud.base64DataUrlToBitmap
import com.fleetface.cloud.bitmapToBase64DataUrl
import com.fleetface.cloud.data.LocalBoxDb
import com.fleetface.cloud.formatDurationHms
import com.fleetface.ownerapp.service.OwnerAlertService
import com.google.android.gms.tasks.Tasks
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.slider.Slider
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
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
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAB_CAR = "CAR"
        private const val TAB_ENROLL = "ENROLL"
        private const val TAB_SETTINGS = "SETTINGS"
        private const val OWNER_PREFS = "fleetface_owner_ui_prefs"
        private const val KEY_DISMISSED_ALERTS = "dismissed_alert_ids"
        private const val KEY_NIGHT_LEARN = "night_auto_learn"
        private const val ENROLL_TARGET_K = 5
        private const val ENROLL_INTERVAL_MS = 650L
        private const val ENROLL_STABLE_MS = 400L
        private const val ENROLL_STABLE_FRAMES = 3
    }

    private val enrollAnglePrompts = arrayOf(
        "[1/5] Giữ đầu thẳng, nhìn trực diện vào camera",
        "[2/5] Xoay nhẹ mặt sang TRÁI (khoảng 15-20°)",
        "[3/5] Xoay nhẹ mặt sang PHẢI (khoảng 15-20°)",
        "[4/5] Hơi ngẩng mặt lên trên một chút",
        "[5/5] Hơi cúi nhẹ mặt xuống một chút"
    )

    // Tab host views
    private lateinit var swipeRefresh: SwipeRefreshLayout
    private lateinit var pageEnroll: ScrollView
    private lateinit var pageSettings: ScrollView

    // Tab 1 — Screen 01 (Normal)
    private lateinit var layoutCarNormal: LinearLayout
    private lateinit var tvVehicleTitle: TextView
    private lateinit var tvVehiclePlate: TextView
    private lateinit var badgeSafety: LinearLayout
    private lateinit var ivSafetyShield: ImageView
    private lateinit var tvSafetyLabel: TextView
    private lateinit var avatarCircleHost: FrameLayout
    private lateinit var tvDriverInitials: TextView
    private lateinit var ivDriverAvatar: ImageView
    private lateinit var tvDriverStatusLabel: TextView
    private lateinit var tvDriverName: TextView
    private lateinit var tvMatchPercent: TextView
    private lateinit var tvRowShiftStatus: TextView
    private lateinit var tvRowBoxSync: TextView
    private lateinit var tvRowAiState: TextView
    private lateinit var tvRowIdleMode: TextView

    // Tab 1 — Screen 02 (Intruder Alert)
    private lateinit var layoutCarAlert: LinearLayout
    private lateinit var tvAlertHeaderTitle: TextView
    private lateinit var tvAlertHeaderSub: TextView
    private lateinit var tvAlertTime: TextView
    private lateinit var ivAlertSnapshot: ImageView
    private lateinit var tvAlertEventBadge: TextView
    private lateinit var tvAlertRowMatch: TextView
    private lateinit var tvAlertRowDevice: TextView
    private lateinit var tvAlertRowHash: TextView

    // Tab 2 — Screen 03 (Face Enrollment)
    private lateinit var cameraPreviewView: PreviewView
    private lateinit var ivSelectedPreview: ImageView
    private lateinit var ovalGuideView: View
    private lateinit var tvScanHint: TextView
    private lateinit var btnCaptureEnroll: TextView
    private lateinit var enrolledDriversContainer: LinearLayout

    // Tab 3 — Screen 04 (Settings)
    private lateinit var tvSettingsOnline: TextView
    private lateinit var segStandard: TextView
    private lateinit var segStrict: TextView
    private lateinit var segNight: TextView
    private lateinit var switchLiveness: MaterialSwitch
    private lateinit var switchNightLearn: MaterialSwitch
    private lateinit var tvThresholdValue: TextView
    private lateinit var sliderThreshold: Slider
    private lateinit var tvMaxShiftValue: TextView
    private lateinit var tvPairingValue: TextView
    private lateinit var btnSyncSettings: TextView

    // Bottom nav
    private lateinit var ivTabCar: ImageView
    private lateinit var tvTabCar: TextView
    private lateinit var ivTabEnroll: ImageView
    private lateinit var tvTabEnroll: TextView
    private lateinit var ivTabSettings: ImageView
    private lateinit var tvTabSettings: TextView

    // Core engines (reused verbatim from :shared-cloud)
    private lateinit var cloudClient: CloudApiClient
    private lateinit var localDb: LocalBoxDb
    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val embedderLock = Any()
    @Volatile
    private var embedder: MobileFaceNetEmbedder? = null
    private lateinit var faceDetector: FaceDetector
    private lateinit var cameraExecutor: ExecutorService
    private var cameraProvider: ProcessCameraProvider? = null
    private var cameraBound = false

    // 5-angle live enrollment state (ported from app-android-box + quality/pose gates)
    @Volatile
    private var enrollActive = false
    @Volatile
    private var enrollName = "Chủ xe"
    private val enrollEmbeddings = mutableListOf<FloatArray>()
    private var enrollLastCaptureMs = 0L
    private var poseStableStartMs = 0L
    private var poseStableFrames = 0
    private var lastOvalColorHex = "#10B981"
    private var enrollAvatarB64 = ""
    private var isGalleryProcessing = false

    // UI & Sync State
    private var activeTab = TAB_CAR
    private var latestDevices: List<DeviceTelemetry> = emptyList()
    private var latestAlerts: List<AlertNotification> = emptyList()
    private var latestDrivers: List<DriverProfile> = emptyList()
    private var remoteDriverCodes: Set<String> = emptySet()
    private val recentlyDeletedCodes = mutableSetOf<String>()
    private var activeIntruderAlert: AlertNotification? = null
    private var currentSettings: AiSettings = AiSettings()
    private var settingsLoadedFromCloud = false
    private var isCloudOnline = false
    private var updatingSettingsUi = false
    private val dismissedAlertIds = mutableSetOf<String>()

    private val requestNotifPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) {
        startBackgroundAlertService()
    }

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted && activeTab == TAB_ENROLL) {
            bindFrontCamera()
        } else if (!granted) {
            tvScanHint.text = "Cần quyền camera hoặc bấm Chọn ảnh"
        }
    }

    private val pickGalleryImage = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            handleGalleryImage(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        window.statusBarColor = Color.parseColor("#F4F5F7")
        WindowInsetsControllerCompat(window, window.decorView).isAppearanceLightStatusBars = true

        bindViews()
        setupCircularOutline(avatarCircleHost)
        styleSwitches()
        loadLocalPrefs()

        localDb = LocalBoxDb(this)
        latestDrivers = localDb.getAllDrivers()

        cloudClient = CloudApiClient(
            baseUrlProvider = { CloudPrefs.getCloudUrl(this) },
            authTokenProvider = { CloudPrefs.getAuthToken(this) }
        )

        val detectorOpts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setMinFaceSize(0.15f)
            .build()
        faceDetector = FaceDetection.getClient(detectorOpts)
        cameraExecutor = Executors.newSingleThreadExecutor()

        wireListeners()
        applySettingsToUi(currentSettings)
        selectTab(TAB_CAR)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestNotifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            startBackgroundAlertService()
        }

        // Real-time 2-way sync loop (every 2 seconds)
        uiScope.launch {
            while (isActive) {
                refreshCloudData()
                delay(2000L)
            }
        }
    }

    private fun getOrCreateEmbedder(): MobileFaceNetEmbedder {
        embedder?.let { return it }
        synchronized(embedderLock) {
            embedder?.let { return it }
            return MobileFaceNetEmbedder(applicationContext).also { embedder = it }
        }
    }

    private fun bindViews() {
        swipeRefresh = findViewById(R.id.swipeRefresh)
        pageEnroll = findViewById(R.id.pageEnroll)
        pageSettings = findViewById(R.id.pageSettings)

        layoutCarNormal = findViewById(R.id.layoutCarNormal)
        tvVehicleTitle = findViewById(R.id.tvVehicleTitle)
        tvVehiclePlate = findViewById(R.id.tvVehiclePlate)
        badgeSafety = findViewById(R.id.badgeSafety)
        ivSafetyShield = findViewById(R.id.ivSafetyShield)
        tvSafetyLabel = findViewById(R.id.tvSafetyLabel)
        avatarCircleHost = findViewById(R.id.avatarCircleHost)
        tvDriverInitials = findViewById(R.id.tvDriverInitials)
        ivDriverAvatar = findViewById(R.id.ivDriverAvatar)
        tvDriverStatusLabel = findViewById(R.id.tvDriverStatusLabel)
        tvDriverName = findViewById(R.id.tvDriverName)
        tvMatchPercent = findViewById(R.id.tvMatchPercent)
        tvRowShiftStatus = findViewById(R.id.tvRowShiftStatus)
        tvRowBoxSync = findViewById(R.id.tvRowBoxSync)
        tvRowAiState = findViewById(R.id.tvRowAiState)
        tvRowIdleMode = findViewById(R.id.tvRowIdleMode)

        layoutCarAlert = findViewById(R.id.layoutCarAlert)
        tvAlertHeaderTitle = findViewById(R.id.tvAlertHeaderTitle)
        tvAlertHeaderSub = findViewById(R.id.tvAlertHeaderSub)
        tvAlertTime = findViewById(R.id.tvAlertTime)
        ivAlertSnapshot = findViewById(R.id.ivAlertSnapshot)
        tvAlertEventBadge = findViewById(R.id.tvAlertEventBadge)
        tvAlertRowMatch = findViewById(R.id.tvAlertRowMatch)
        tvAlertRowDevice = findViewById(R.id.tvAlertRowDevice)
        tvAlertRowHash = findViewById(R.id.tvAlertRowHash)

        cameraPreviewView = findViewById(R.id.cameraPreviewView)
        ivSelectedPreview = findViewById(R.id.ivSelectedPreview)
        ovalGuideView = findViewById(R.id.ovalGuideView)
        tvScanHint = findViewById(R.id.tvScanHint)
        btnCaptureEnroll = findViewById(R.id.btnCaptureEnroll)
        enrolledDriversContainer = findViewById(R.id.enrolledDriversContainer)

        tvSettingsOnline = findViewById(R.id.tvSettingsOnline)
        segStandard = findViewById(R.id.segStandard)
        segStrict = findViewById(R.id.segStrict)
        segNight = findViewById(R.id.segNight)
        switchLiveness = findViewById(R.id.switchLiveness)
        switchNightLearn = findViewById(R.id.switchNightLearn)
        tvThresholdValue = findViewById(R.id.tvThresholdValue)
        sliderThreshold = findViewById(R.id.sliderThreshold)
        tvMaxShiftValue = findViewById(R.id.tvMaxShiftValue)
        tvPairingValue = findViewById(R.id.tvPairingValue)
        btnSyncSettings = findViewById(R.id.btnSyncSettings)

        ivTabCar = findViewById(R.id.ivTabCar)
        tvTabCar = findViewById(R.id.tvTabCar)
        ivTabEnroll = findViewById(R.id.ivTabEnroll)
        tvTabEnroll = findViewById(R.id.tvTabEnroll)
        ivTabSettings = findViewById(R.id.ivTabSettings)
        tvTabSettings = findViewById(R.id.tvTabSettings)
    }

    private fun setupCircularOutline(view: View) {
        view.outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(v: View, outline: Outline) {
                outline.setOval(0, 0, v.width, v.height)
            }
        }
        view.clipToOutline = true
    }

    private fun styleSwitches() {
        val trackStates = arrayOf(
            intArrayOf(android.R.attr.state_checked),
            intArrayOf(-android.R.attr.state_checked)
        )
        val trackColors = ColorStateList(
            trackStates,
            intArrayOf(Color.parseColor("#059669"), Color.parseColor("#D1D5DB"))
        )
        val thumbColors = ColorStateList.valueOf(Color.WHITE)
        listOf(switchLiveness, switchNightLearn).forEach { sw ->
            sw.trackTintList = trackColors
            sw.thumbTintList = thumbColors
        }
    }

    private fun loadLocalPrefs() {
        val prefs = getSharedPreferences(OWNER_PREFS, Context.MODE_PRIVATE)
        dismissedAlertIds.clear()
        dismissedAlertIds.addAll(prefs.getStringSet(KEY_DISMISSED_ALERTS, emptySet()) ?: emptySet())
        switchNightLearn.isChecked = prefs.getBoolean(KEY_NIGHT_LEARN, true)
    }

    private fun saveDismissedAlert(alertId: String) {
        if (alertId.isBlank()) return
        dismissedAlertIds.add(alertId)
        getSharedPreferences(OWNER_PREFS, Context.MODE_PRIVATE)
            .edit()
            .putStringSet(KEY_DISMISSED_ALERTS, dismissedAlertIds.toSet())
            .apply()
    }

    private fun wireListeners() {
        // Bottom tabs
        findViewById<View>(R.id.tabCar).setOnClickListener { selectTab(TAB_CAR) }
        findViewById<View>(R.id.tabEnroll).setOnClickListener { selectTab(TAB_ENROLL) }
        findViewById<View>(R.id.tabSettings).setOnClickListener { selectTab(TAB_SETTINGS) }

        // Pull to refresh on Tab 1
        swipeRefresh.setOnRefreshListener {
            uiScope.launch { refreshCloudData() }
        }

        // Screen 02 Intruder actions
        findViewById<View>(R.id.btnWatchLive).setOnClickListener {
            val url = CloudPrefs.getDashboardUrl(this)
            try {
                startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
            } catch (_: Exception) {
                Toast.makeText(this, "Chưa cấu hình URL xem trực tiếp hợp lệ", Toast.LENGTH_SHORT).show()
            }
        }

        findViewById<View>(R.id.btnConfirmOwner).setOnClickListener {
            activeIntruderAlert?.let { alert ->
                saveDismissedAlert(alert.id)
                activeIntruderAlert = null
                renderCarTab()
                Toast.makeText(this, "Đã xác nhận chủ xe và tắt cảnh báo", Toast.LENGTH_SHORT).show()
            }
        }

        findViewById<View>(R.id.btnSaveEvidence).setOnClickListener {
            val alert = activeIntruderAlert ?: return@setOnClickListener
            saveAlertEvidence(alert)
        }

        // Screen 03 Enrollment actions
        findViewById<View>(R.id.btnPickGallery).setOnClickListener {
            if (!enrollActive && !isGalleryProcessing) {
                pickGalleryImage.launch("image/*")
            }
        }

        btnCaptureEnroll.setOnClickListener {
            if (isGalleryProcessing) return@setOnClickListener
            if (enrollActive) {
                stopGuidedEnrollment(resetHint = true)
                return@setOnClickListener
            }
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                requestCameraPermission.launch(Manifest.permission.CAMERA)
                return@setOnClickListener
            }
            showStartGuidedEnrollmentDialog()
        }

        // Screen 04 Settings actions
        segStandard.setOnClickListener {
            currentSettings = currentSettings.copy(cosineThreshold = 0.40f, livenessEnabled = true)
            applySettingsToUi(currentSettings)
        }
        segStrict.setOnClickListener {
            currentSettings = currentSettings.copy(cosineThreshold = 0.50f, livenessEnabled = true)
            applySettingsToUi(currentSettings)
        }
        segNight.setOnClickListener {
            currentSettings = currentSettings.copy(cosineThreshold = 0.35f, livenessEnabled = false)
            applySettingsToUi(currentSettings)
        }

        switchLiveness.setOnCheckedChangeListener { _, isChecked ->
            if (updatingSettingsUi) return@setOnCheckedChangeListener
            currentSettings = currentSettings.copy(livenessEnabled = isChecked)
            updatePresetHighlight()
        }

        switchNightLearn.setOnCheckedChangeListener { _, isChecked ->
            getSharedPreferences(OWNER_PREFS, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_NIGHT_LEARN, isChecked)
                .apply()
        }

        sliderThreshold.addOnChangeListener { _, value, _ ->
            if (updatingSettingsUi) return@addOnChangeListener
            val rounded = (Math.round(value * 100f) / 100f).coerceIn(0.30f, 0.65f)
            currentSettings = currentSettings.copy(cosineThreshold = rounded)
            tvThresholdValue.text = String.format(Locale.US, "%.2f", rounded)
            updatePresetHighlight()
        }

        findViewById<View>(R.id.rowMaxShift).setOnClickListener { showMaxShiftDialog() }
        findViewById<View>(R.id.rowCloudConfig).setOnClickListener { showCloudConfigDialog() }

        btnSyncSettings.setOnClickListener {
            btnSyncSettings.isEnabled = false
            btnSyncSettings.text = "Đang đồng bộ xuống xe..."
            uiScope.launch {
                val ok = cloudClient.pushSettings(currentSettings)
                if (!ok) {
                    withContext(Dispatchers.IO) {
                        localDb.enqueueSync("settings", currentSettings.toJson().toString())
                    }
                }
                btnSyncSettings.isEnabled = true
                btnSyncSettings.text = "Đồng bộ cấu hình xuống xe"
                Toast.makeText(
                    this@MainActivity,
                    if (ok) "Đã đồng bộ cấu hình xuống Android Box"
                    else "Đang ngoại tuyến: đã lưu hàng đợi và sẽ tự đồng bộ khi có Cloud",
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
    }

    private fun startBackgroundAlertService() {
        val intent = Intent(this, OwnerAlertService::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(intent)
        } else {
            startService(intent)
        }
    }

    private fun selectTab(tab: String) {
        if (activeTab == TAB_ENROLL && tab != TAB_ENROLL && enrollActive) {
            stopGuidedEnrollment(resetHint = true)
        }
        activeTab = tab
        swipeRefresh.visibility = if (tab == TAB_CAR) View.VISIBLE else View.GONE
        pageEnroll.visibility = if (tab == TAB_ENROLL) View.VISIBLE else View.GONE
        pageSettings.visibility = if (tab == TAB_SETTINGS) View.VISIBLE else View.GONE

        updateTabIcon(ivTabCar, tvTabCar, tab == TAB_CAR)
        updateTabIcon(ivTabEnroll, tvTabEnroll, tab == TAB_ENROLL)
        updateTabIcon(ivTabSettings, tvTabSettings, tab == TAB_SETTINGS)

        if (tab == TAB_ENROLL) {
            ivSelectedPreview.visibility = View.GONE
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                bindFrontCamera()
            } else {
                requestCameraPermission.launch(Manifest.permission.CAMERA)
            }
            renderEnrolledDrivers()
        } else {
            unbindCamera()
        }

        if (tab == TAB_CAR) {
            renderCarTab()
        } else if (tab == TAB_SETTINGS) {
            tvPairingValue.text = CloudPrefs.getDeviceId(this)
            updateSettingsOnlineLabel()
        }
    }

    private fun updateTabIcon(icon: ImageView, label: TextView, selected: Boolean) {
        val color = Color.parseColor(if (selected) "#111827" else "#9CA3AF")
        icon.imageTintList = ColorStateList.valueOf(color)
        label.setTextColor(color)
        label.setTypeface(null, if (selected) Typeface.BOLD else Typeface.NORMAL)
    }

    private suspend fun refreshCloudData() {
        try {
            // 1. Flush any offline-queued SQLite writes first
            val pending = withContext(Dispatchers.IO) { localDb.getPendingSync(20) }
            for ((id, path, body) in pending) {
                val pushed = cloudClient.putRaw(path, body)
                if (pushed) {
                    withContext(Dispatchers.IO) { localDb.deleteSyncItem(id) }
                } else {
                    break
                }
            }

            // 2. Fetch live state from Cloud
            val devices = cloudClient.fetchDevices()
            val alerts = cloudClient.fetchNotifications()
            val remoteDrivers = cloudClient.fetchDrivers()
            if (!settingsLoadedFromCloud) {
                cloudClient.fetchSettings()?.let {
                    currentSettings = it
                    settingsLoadedFromCloud = true
                    applySettingsToUi(currentSettings)
                }
            }

            // 3. Merge remote drivers with local SQLite so vectors NEVER vanish offline
            val mergedDrivers = withContext(Dispatchers.IO) {
                val remoteFiltered = remoteDrivers.filter { !recentlyDeletedCodes.contains(it.driverCode) }
                for (rd in remoteFiltered) {
                    localDb.saveDriver(rd)
                }
                localDb.getAllDrivers()
            }

            remoteDriverCodes = remoteDrivers.map { it.driverCode }.toSet()
            latestDevices = devices
            latestAlerts = alerts
            latestDrivers = mergedDrivers
            isCloudOnline = true

            // Detect latest un-dismissed intruder/spoofing alert
            activeIntruderAlert = alerts.firstOrNull { alert ->
                (alert.eventType.equals("UNKNOWN", ignoreCase = true) ||
                    alert.eventType.equals("SPOOFING", ignoreCase = true)) &&
                    !dismissedAlertIds.contains(alert.id)
            }

            renderCarTab()
            if (activeTab == TAB_ENROLL) renderEnrolledDrivers()
            updateSettingsOnlineLabel()
        } catch (_: Exception) {
            isCloudOnline = false
            latestDrivers = withContext(Dispatchers.IO) { localDb.getAllDrivers() }
            renderCarTab()
            if (activeTab == TAB_ENROLL) renderEnrolledDrivers()
            updateSettingsOnlineLabel()
        } finally {
            swipeRefresh.isRefreshing = false
        }
    }

    // =========================================================================
    // TAB 1: SCREEN 01 (NORMAL) & SCREEN 02 (INTRUDER ALERT)
    // =========================================================================
    private fun renderCarTab() {
        val alert = activeIntruderAlert
        if (alert != null) {
            layoutCarNormal.visibility = View.GONE
            layoutCarAlert.visibility = View.VISIBLE
            renderIntruderAlertScreen(alert)
            return
        }

        layoutCarAlert.visibility = View.GONE
        layoutCarNormal.visibility = View.VISIBLE

        val preferredId = CloudPrefs.getDeviceId(this)
        val device = latestDevices.firstOrNull { it.deviceId.equals(preferredId, ignoreCase = true) }
            ?: latestDevices.firstOrNull()

        val plate = device?.vehiclePlate?.takeIf { it.isNotBlank() && it != "Chưa đặt biển số" }
            ?: CloudPrefs.getVehiclePlate(this)
        tvVehicleTitle.text = "Toyota Vios 2024"
        tvVehiclePlate.text = "Biển số $plate"

        val boxOnline = device != null && device.status.equals("ONLINE", ignoreCase = true)
        if (boxOnline) {
            tvSafetyLabel.text = "An toàn"
            tvSafetyLabel.setTextColor(Color.parseColor("#059669"))
            ivSafetyShield.imageTintList = ColorStateList.valueOf(Color.parseColor("#059669"))
            badgeSafety.setBackgroundResource(R.drawable.bg_pill_safe)
        } else {
            tvSafetyLabel.text = if (isCloudOnline) "Chế độ chờ" else "Ngoại tuyến"
            tvSafetyLabel.setTextColor(Color.parseColor("#6B7280"))
            ivSafetyShield.imageTintList = ColorStateList.valueOf(Color.parseColor("#6B7280"))
            badgeSafety.setBackgroundResource(R.drawable.bg_segment_track)
        }

        val hasApprovedDriver = boxOnline &&
            device != null &&
            device.shiftActive &&
            device.currentDriver.isNotBlank() &&
            !device.currentDriver.contains("Chưa", ignoreCase = true) &&
            !device.currentDriver.contains("Không", ignoreCase = true)

        if (hasApprovedDriver && device != null) {
            tvDriverStatusLabel.text = "Có người được duyệt"
            tvDriverStatusLabel.setTextColor(Color.parseColor("#059669"))
            tvDriverName.text = device.currentDriver
            val pct = (device.similarity * 100f).toInt().coerceIn(0, 100)
            tvMatchPercent.text = if (pct > 0) "$pct%" else "--"

            val matchedProfile = latestDrivers.firstOrNull {
                it.fullName.equals(device.currentDriver, ignoreCase = true)
            }
            val avatarBmp = matchedProfile?.let { base64DataUrlToBitmap(it.avatarB64) }
            if (avatarBmp != null) {
                ivDriverAvatar.setImageBitmap(avatarBmp)
                ivDriverAvatar.visibility = View.VISIBLE
                tvDriverInitials.visibility = View.GONE
            } else {
                ivDriverAvatar.visibility = View.GONE
                tvDriverInitials.visibility = View.VISIBLE
                tvDriverInitials.text = initialsOf(device.currentDriver)
            }
        } else {
            tvDriverStatusLabel.text = "Không có ai"
            tvDriverStatusLabel.setTextColor(Color.parseColor("#6B7280"))
            tvDriverName.text = "Chế độ chờ"
            tvMatchPercent.text = "--"
            ivDriverAvatar.visibility = View.GONE
            tvDriverInitials.visibility = View.VISIBLE
            tvDriverInitials.text = "--"
        }

        // 4 clean hairline telemetry rows (zero middle dots)
        tvRowShiftStatus.text = when {
            device != null && device.shiftActive -> "Đang lái (${formatDurationHms(device.shiftDurationSec)})"
            else -> "Chưa có ca lái"
        }
        tvRowBoxSync.text = when {
            boxOnline && device != null -> "Trực tuyến (${device.deviceId})"
            isCloudOnline -> "Ngoại tuyến (${preferredId})"
            else -> "Mất kết nối Cloud"
        }
        tvRowAiState.text = when {
            boxOnline && device != null -> "${device.mode} (${String.format(Locale.US, "%.1f", device.fps)} FPS)"
            else -> "Chờ tín hiệu từ xe"
        }
        tvRowIdleMode.text = "Không có ai (Chế độ chờ)"
    }

    private fun renderIntruderAlertScreen(alert: AlertNotification) {
        val isSpoof = alert.eventType.equals("SPOOFING", ignoreCase = true)
        val plate = alert.vehiclePlate.ifBlank { CloudPrefs.getVehiclePlate(this) }
        tvAlertHeaderTitle.text = if (isSpoof) "Báo động: Giả mạo ảnh" else "Báo động: Người lạ"
        tvAlertHeaderSub.text = "Xe $plate đang nổ máy"
        tvAlertTime.text = alert.createdAt.substringAfter(" ", alert.createdAt).ifBlank { "--:--:--" }

        val bmp = base64DataUrlToBitmap(alert.snapshotB64)
        if (bmp != null) {
            ivAlertSnapshot.setImageBitmap(bmp)
        } else {
            ivAlertSnapshot.setImageResource(R.drawable.hero_car_silver)
        }
        tvAlertEventBadge.text = if (isSpoof) "Phát hiện giả mạo" else "Người lạ trên ghế lái"

        val pct = (alert.similarity * 100f).toInt().coerceIn(0, 100)
        tvAlertRowMatch.text = "$pct% (Không khớp chủ xe)"
        tvAlertRowDevice.text = "${alert.deviceId.ifBlank { CloudPrefs.getDeviceId(this) }} ($plate)"
        tvAlertRowHash.text = shortSha256("${alert.id}|${alert.timestampMs}|${alert.deviceId}")
    }

    private fun saveAlertEvidence(alert: AlertNotification) {
        val bmp = base64DataUrlToBitmap(alert.snapshotB64)
        if (bmp == null) {
            Toast.makeText(this, "Cảnh báo này không có ảnh chụp kèm theo", Toast.LENGTH_SHORT).show()
            return
        }
        uiScope.launch {
            val saved = withContext(Dispatchers.IO) {
                try {
                    val filename = "FleetFace_Evidence_${System.currentTimeMillis()}.jpg"
                    val values = ContentValues().apply {
                        put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                        put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/FleetFace")
                            put(MediaStore.Images.Media.IS_PENDING, 1)
                        }
                    }
                    val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                        ?: return@withContext false
                    contentResolver.openOutputStream(uri)?.use { out ->
                        bmp.compress(Bitmap.CompressFormat.JPEG, 92, out)
                    }
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        values.clear()
                        values.put(MediaStore.Images.Media.IS_PENDING, 0)
                        contentResolver.update(uri, values, null, null)
                    }
                    true
                } catch (_: Exception) {
                    false
                }
            }
            Toast.makeText(
                this@MainActivity,
                if (saved) "Đã lưu ảnh bằng chứng vào Thư viện (Pictures/FleetFace)" else "Không thể lưu ảnh bằng chứng",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    // =========================================================================
    // TAB 2: SCREEN 03 (5-ANGLE GUIDED CAMERAX + ML KIT + MOBILEFACENET + SQLITE)
    // =========================================================================
    @Suppress("DEPRECATION")
    private fun bindFrontCamera() {
        if (cameraBound) return
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (activeTab != TAB_ENROLL || isFinishing || isDestroyed) return@addListener
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = cameraPreviewView.surfaceProvider
                }
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 360))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                    analyzeEnrollmentFrame(imageProxy)
                }

                val selector = if (provider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)) {
                    CameraSelector.DEFAULT_FRONT_CAMERA
                } else {
                    CameraSelector.DEFAULT_BACK_CAMERA
                }
                provider.unbindAll()
                provider.bindToLifecycle(this, selector, preview, analysis)
                cameraBound = true
                if (!enrollActive) {
                    tvScanHint.text = "Rõ nét, nhìn thẳng camera"
                }
            } catch (_: Exception) {
                tvScanHint.text = "Không mở được camera, bấm Chọn ảnh"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun unbindCamera() {
        try {
            cameraProvider?.unbindAll()
        } catch (_: Exception) {
        }
        cameraBound = false
    }

    private fun showStartGuidedEnrollmentDialog() {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(52, 24, 52, 12)
        }
        val etName = EditText(this).apply {
            hint = "Ví dụ: Nguyễn Minh Anh"
            setText(if (latestDrivers.isEmpty()) "Chủ xe" else "")
            setSelection(text.length)
        }
        box.addView(etName)

        AlertDialog.Builder(this)
            .setTitle("Định danh chủ xe (Quét 5 góc)")
            .setMessage("Nhập tên người lái, sau đó giữ khuôn mặt trong khung oval và xoay nhẹ theo 5 hướng dẫn:")
            .setView(box)
            .setPositiveButton("Bắt đầu quét 5 góc") { _, _ ->
                enrollName = etName.text.toString().trim().ifEmpty { "Chủ xe" }
                enrollEmbeddings.clear()
                enrollAvatarB64 = ""
                enrollLastCaptureMs = 0L
                poseStableStartMs = 0L
                poseStableFrames = 0
                enrollActive = true
                ivSelectedPreview.visibility = View.GONE
                setOvalBorderColor("#F59E0B")
                tvScanHint.text = enrollAnglePrompts[0]
                btnCaptureEnroll.text = "Đang quét 5 góc (0/$ENROLL_TARGET_K) - Bấm để hủy"
                if (!cameraBound) bindFrontCamera()
            }
            .setNegativeButton("Hủy", null)
            .show()
    }

    private fun stopGuidedEnrollment(resetHint: Boolean) {
        enrollActive = false
        enrollEmbeddings.clear()
        enrollAvatarB64 = ""
        poseStableStartMs = 0L
        poseStableFrames = 0
        setOvalBorderColor("#10B981")
        btnCaptureEnroll.text = "Chụp và đồng bộ xuống xe"
        if (resetHint) {
            tvScanHint.text = "Rõ nét, nhìn thẳng camera"
        }
    }

    private fun setOvalBorderColor(colorHex: String) {
        if (lastOvalColorHex == colorHex) return
        lastOvalColorHex = colorHex
        val drawable = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(Color.TRANSPARENT)
            setStroke(dp(3), Color.parseColor(colorHex))
        }
        ovalGuideView.background = drawable
    }

    private fun checkPoseForStep(stepIdx: Int, yaw: Float, pitch: Float): Pair<Boolean, String> {
        return when (stepIdx) {
            0 -> {
                val ok = kotlin.math.abs(yaw) <= 12f && kotlin.math.abs(pitch) <= 12f
                Pair(ok, enrollAnglePrompts[0])
            }
            1 -> {
                val ok = yaw >= 14f
                val msg = if (yaw <= -10f) "[2/5] Bạn đang xoay phải — hãy xoay mặt sang TRÁI" else enrollAnglePrompts[1]
                Pair(ok, msg)
            }
            2 -> {
                val ok = yaw <= -14f
                val msg = if (yaw >= 10f) "[3/5] Bạn đang xoay trái — hãy xoay mặt sang PHẢI" else enrollAnglePrompts[2]
                Pair(ok, msg)
            }
            3 -> {
                val ok = pitch >= 10f
                Pair(ok, enrollAnglePrompts[3])
            }
            else -> {
                val ok = pitch <= -10f
                Pair(ok, enrollAnglePrompts[4])
            }
        }
    }

    private fun analyzeEnrollmentFrame(imageProxy: ImageProxy) {
        if (!enrollActive) {
            imageProxy.close()
            return
        }
        var oriented: Bitmap? = null
        try {
            val rawBmp = imageProxy.toBitmap()
            val rot = imageProxy.imageInfo.rotationDegrees
            oriented = if (rot != 0) {
                val m = Matrix().apply { postRotate(rot.toFloat()) }
                val r = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, m, true)
                if (r !== rawBmp) rawBmp.recycle()
                r
            } else {
                rawBmp
            }

            val faces = try {
                Tasks.await(faceDetector.process(InputImage.fromBitmap(oriented, 0)))
            } catch (_: Exception) {
                emptyList()
            }

            if (!enrollActive) return

            // 1. Quality / Face Count / Distance / Centering Gate
            if (faces.isEmpty()) {
                poseStableFrames = 0
                poseStableStartMs = 0L
                runOnUiThread {
                    if (enrollActive) {
                        setOvalBorderColor("#9CA3AF")
                        tvScanHint.text = "Chưa thấy khuôn mặt — đưa mặt vào khung oval"
                    }
                }
                return
            }
            if (faces.size > 1) {
                poseStableFrames = 0
                poseStableStartMs = 0L
                runOnUiThread {
                    if (enrollActive) {
                        setOvalBorderColor("#F59E0B")
                        tvScanHint.text = "Phát hiện nhiều người — chỉ để 1 khuôn mặt trong khung"
                    }
                }
                return
            }

            val f = faces[0]
            val box = f.boundingBox
            val imgW = oriented.width.toFloat().coerceAtLeast(1f)
            val imgH = oriented.height.toFloat().coerceAtLeast(1f)
            val widthRatio = box.width().toFloat() / imgW
            if (widthRatio < 0.22f) {
                poseStableFrames = 0
                poseStableStartMs = 0L
                runOnUiThread {
                    if (enrollActive) {
                        setOvalBorderColor("#F59E0B")
                        tvScanHint.text = "Khuôn mặt hơi xa — đưa mặt lại gần camera hơn"
                    }
                }
                return
            }
            if (widthRatio > 0.70f) {
                poseStableFrames = 0
                poseStableStartMs = 0L
                runOnUiThread {
                    if (enrollActive) {
                        setOvalBorderColor("#F59E0B")
                        tvScanHint.text = "Khuôn mặt quá gần — đưa mặt ra xa camera hơn"
                    }
                }
                return
            }

            val dx = kotlin.math.abs(box.exactCenterX() - imgW / 2f) / imgW
            val dy = kotlin.math.abs(box.exactCenterY() - imgH / 2f) / imgH
            if (dx > 0.24f || dy > 0.24f) {
                poseStableFrames = 0
                poseStableStartMs = 0L
                runOnUiThread {
                    if (enrollActive) {
                        setOvalBorderColor("#F59E0B")
                        tvScanHint.text = "Đưa khuôn mặt vào chính giữa khung oval"
                    }
                }
                return
            }

            // 2. Real Head Pose Gate (ML Kit Euler Y = yaw, Euler X = pitch)
            val stepIdx = enrollEmbeddings.size.coerceIn(0, ENROLL_TARGET_K - 1)
            val (poseOk, poseHint) = checkPoseForStep(stepIdx, f.headEulerAngleY, f.headEulerAngleX)
            if (!poseOk) {
                poseStableFrames = 0
                poseStableStartMs = 0L
                runOnUiThread {
                    if (enrollActive) {
                        setOvalBorderColor("#F59E0B")
                        tvScanHint.text = poseHint
                    }
                }
                return
            }

            // 3. Stability Gate (hold valid pose for >= 3 frames & >= 400ms before auto-capture)
            val now = System.currentTimeMillis()
            if (poseStableFrames == 0) {
                poseStableStartMs = now
            }
            poseStableFrames++

            runOnUiThread {
                if (enrollActive) {
                    setOvalBorderColor("#10B981")
                    tvScanHint.text = "[${stepIdx + 1}/$ENROLL_TARGET_K] Đúng góc và khoảng cách — giữ yên..."
                }
            }

            val stableEnough = poseStableFrames >= ENROLL_STABLE_FRAMES &&
                (now - poseStableStartMs) >= ENROLL_STABLE_MS &&
                (now - enrollLastCaptureMs) >= ENROLL_INTERVAL_MS

            if (stableEnough) {
                val le = f.getLandmark(FaceLandmark.LEFT_EYE)?.position
                val re = f.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                val engine = getOrCreateEmbedder()
                val aligned = engine.alignAndCropFace(
                    oriented, box, le?.x, le?.y, re?.x, re?.y
                )
                val emb = engine.extractEmbedding(aligned)
                if (enrollAvatarB64.isEmpty()) {
                    enrollAvatarB64 = bitmapToBase64DataUrl(aligned, maxWidth = 160, quality = 75)
                }
                aligned.recycle()

                enrollEmbeddings.add(emb)
                enrollLastCaptureMs = now
                poseStableFrames = 0
                poseStableStartMs = 0L
                val captured = enrollEmbeddings.size

                runOnUiThread {
                    cameraPreviewView.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                }

                // Strictly require all 5/5 valid vectors before saving to SQLite + syncing Cloud
                if (captured >= ENROLL_TARGET_K) {
                    val mean = MobileFaceNetEmbedder.meanEmbedding(enrollEmbeddings)
                    val code = "TX-${SimpleDateFormat("HHmmss", Locale.US).format(Date())}"
                    val savedName = enrollName
                    val savedAvatar = enrollAvatarB64
                    val profile = DriverProfile(
                        driverCode = code,
                        fullName = savedName,
                        embedding = mean,
                        sampleCount = captured,
                        avatarB64 = savedAvatar,
                        vehicleAssigned = CloudPrefs.getVehiclePlate(this)
                    )
                    // ALWAYS persist to local SQLite first
                    localDb.saveDriver(profile)
                    enrollActive = false
                    enrollEmbeddings.clear()
                    enrollAvatarB64 = ""

                    uiScope.launch {
                        setOvalBorderColor("#10B981")
                        persistAndSyncNewDriver(profile, fromGallery = false)
                    }
                } else {
                    val nextPrompt = enrollAnglePrompts[captured.coerceIn(0, enrollAnglePrompts.lastIndex)]
                    runOnUiThread {
                        if (enrollActive) {
                            setOvalBorderColor("#F59E0B")
                            tvScanHint.text = nextPrompt
                            btnCaptureEnroll.text = "Đang quét 5 góc ($captured/$ENROLL_TARGET_K) - Bấm để hủy"
                        }
                    }
                }
            }
        } catch (_: Exception) {
        } finally {
            try {
                oriented?.recycle()
            } catch (_: Exception) {
            }
            imageProxy.close()
        }
    }

    private fun handleGalleryImage(uri: Uri) {
        isGalleryProcessing = true
        btnCaptureEnroll.isEnabled = false
        btnCaptureEnroll.text = "Đang trích xuất vector 128-D..."
        tvScanHint.text = "Đang phát hiện và căn chỉnh khuôn mặt..."

        uiScope.launch {
            try {
                val bmp = withContext(Dispatchers.IO) { decodeScaledBitmap(uri, 1280) }
                if (bmp == null) {
                    Toast.makeText(this@MainActivity, "Không thể đọc ảnh đã chọn", Toast.LENGTH_SHORT).show()
                    return@launch
                }
                ivSelectedPreview.setImageBitmap(bmp)
                ivSelectedPreview.visibility = View.VISIBLE

                val result = withContext(Dispatchers.Default) {
                    val faces = detectFacesSuspend(bmp)
                    val bestFace = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                        ?: return@withContext null
                    val leftEye = bestFace.getLandmark(FaceLandmark.LEFT_EYE)?.position
                    val rightEye = bestFace.getLandmark(FaceLandmark.RIGHT_EYE)?.position
                    val engine = getOrCreateEmbedder()
                    val aligned = engine.alignAndCropFace(
                        bmp, bestFace.boundingBox, leftEye?.x, leftEye?.y, rightEye?.x, rightEye?.y
                    )
                    val embedding = engine.extractEmbedding(aligned)
                    val avatarB64 = bitmapToBase64DataUrl(aligned, maxWidth = 160, quality = 75)
                    aligned.recycle()
                    Pair(embedding, avatarB64)
                }

                if (result == null) {
                    tvScanHint.text = "Không thấy khuôn mặt rõ nét, hãy thử lại"
                    Toast.makeText(this@MainActivity, "Không phát hiện được khuôn mặt trong ảnh", Toast.LENGTH_SHORT).show()
                    ivSelectedPreview.visibility = View.GONE
                    return@launch
                }

                val (embedding, avatarB64) = result
                tvScanHint.text = "Đã trích xuất 128-D thành công"
                promptGalleryDriverNameAndSync(embedding, avatarB64)
            } catch (e: Exception) {
                tvScanHint.text = "Lỗi trích xuất khuôn mặt"
                Toast.makeText(this@MainActivity, "Lỗi AI: ${e.localizedMessage ?: "Không xác định"}", Toast.LENGTH_LONG).show()
                ivSelectedPreview.visibility = View.GONE
            } finally {
                isGalleryProcessing = false
                btnCaptureEnroll.isEnabled = true
                btnCaptureEnroll.text = "Chụp và đồng bộ xuống xe"
            }
        }
    }

    private fun promptGalleryDriverNameAndSync(embedding: FloatArray, avatarB64: String) {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(52, 24, 52, 12)
        }
        val etName = EditText(this).apply {
            hint = "Ví dụ: Nguyễn Minh Anh"
            setText(if (latestDrivers.isEmpty()) "Chủ xe" else "")
            setSelection(text.length)
        }
        box.addView(etName)

        AlertDialog.Builder(this)
            .setTitle("Lưu người được phép lái")
            .setMessage("Đã trích xuất vector khuôn mặt 128-D từ ảnh. Nhập tên để lưu SQLite và đồng bộ xuống xe:")
            .setView(box)
            .setPositiveButton("Đồng bộ xuống xe") { _, _ ->
                val fullName = etName.text.toString().trim().ifEmpty { "Chủ xe" }
                val code = "TX-${SimpleDateFormat("HHmmss", Locale.US).format(Date())}"
                val profile = DriverProfile(
                    driverCode = code,
                    fullName = fullName,
                    embedding = embedding,
                    sampleCount = 1,
                    avatarB64 = avatarB64,
                    vehicleAssigned = CloudPrefs.getVehiclePlate(this)
                )
                uiScope.launch {
                    withContext(Dispatchers.IO) { localDb.saveDriver(profile) }
                    persistAndSyncNewDriver(profile, fromGallery = true)
                }
            }
            .setNegativeButton("Hủy") { _, _ ->
                ivSelectedPreview.visibility = View.GONE
                tvScanHint.text = "Rõ nét, nhìn thẳng camera"
            }
            .setOnCancelListener {
                ivSelectedPreview.visibility = View.GONE
            }
            .show()
    }

    private suspend fun persistAndSyncNewDriver(profile: DriverProfile, fromGallery: Boolean) {
        btnCaptureEnroll.text = "Chụp và đồng bộ xuống xe"
        if (fromGallery) ivSelectedPreview.visibility = View.GONE
        latestDrivers = withContext(Dispatchers.IO) { localDb.getAllDrivers() }
        renderEnrolledDrivers()

        tvScanHint.text = "Đã lưu 128-D vào SQLite, đang đồng bộ Cloud..."
        val pushed = cloudClient.pushDriver(profile)
        if (pushed) {
            remoteDriverCodes = remoteDriverCodes + profile.driverCode
            tvScanHint.text = "Đã lưu SQLite & đồng bộ ${profile.fullName} xuống xe"
            Toast.makeText(
                this,
                "Đã lưu 128-D (${profile.sampleCount} góc) & đồng bộ ${profile.fullName}",
                Toast.LENGTH_SHORT
            ).show()
            renderEnrolledDrivers()
        } else {
            withContext(Dispatchers.IO) {
                localDb.enqueueSync("drivers/${profile.driverCode}", profile.toJson().toString())
            }
            tvScanHint.text = "Đã lưu SQLite (${profile.sampleCount} góc), chờ Cloud đồng bộ"
            Toast.makeText(
                this,
                "Đã lưu vector 128-D vào SQLite (tự động đồng bộ khi có Cloud)",
                Toast.LENGTH_LONG
            ).show()
            renderEnrolledDrivers()
        }
    }

    private fun decodeScaledBitmap(uri: Uri, maxDim: Int): Bitmap? {
        return try {
            val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            var sample = 1
            while (opts.outWidth / sample > maxDim || opts.outHeight / sample > maxDim) {
                sample *= 2
            }
            val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sample }
            contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, decodeOpts) }
        } catch (_: Exception) {
            null
        }
    }

    private suspend fun detectFacesSuspend(bitmap: Bitmap): List<Face> =
        suspendCancellableCoroutine { cont ->
            val input = InputImage.fromBitmap(bitmap, 0)
            faceDetector.process(input)
                .addOnSuccessListener { faces ->
                    if (cont.isActive) cont.resume(faces)
                }
                .addOnFailureListener { err ->
                    if (cont.isActive) cont.resumeWithException(err)
                }
        }

    private fun renderEnrolledDrivers() {
        enrolledDriversContainer.removeAllViews()
        if (latestDrivers.isEmpty()) {
            enrolledDriversContainer.addView(TextView(this).apply {
                text = "Chưa có khuôn mặt nào được đồng bộ.\nBấm Chụp để quét 5 góc khuôn mặt và lưu vector 128-D."
                setTextColor(Color.parseColor("#6B7280"))
                textSize = 13f
                gravity = Gravity.CENTER
                setPadding(16, 48, 16, 48)
            })
            return
        }

        latestDrivers.forEachIndexed { idx, driver ->
            if (idx > 0) {
                enrolledDriversContainer.addView(View(this).apply {
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1))
                    setBackgroundColor(Color.parseColor("#F1F5F9"))
                })
            }

            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(0, dp(12), 0, dp(12))
            }

            // Circular Avatar
            val avatarFrame = FrameLayout(this).apply {
                layoutParams = LinearLayout.LayoutParams(dp(42), dp(42))
                setBackgroundResource(R.drawable.bg_avatar_circle)
            }
            setupCircularOutline(avatarFrame)

            val bmp = base64DataUrlToBitmap(driver.avatarB64)
            if (bmp != null) {
                avatarFrame.addView(ImageView(this).apply {
                    layoutParams = FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    scaleType = ImageView.ScaleType.CENTER_CROP
                    setImageBitmap(bmp)
                })
            } else {
                avatarFrame.addView(TextView(this).apply {
                    layoutParams = FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    gravity = Gravity.CENTER
                    text = initialsOf(driver.fullName)
                    setTextColor(Color.parseColor("#374151"))
                    textSize = 13.5f
                    setTypeface(null, Typeface.BOLD)
                })
            }
            row.addView(avatarFrame)

            // Name + real 128-D vector status
            val isSynced = remoteDriverCodes.contains(driver.driverCode)
            val dim = driver.embedding.size
            val infoCol = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = dp(12)
                    marginEnd = dp(8)
                }
            }
            infoCol.addView(TextView(this).apply {
                text = driver.fullName
                setTextColor(Color.parseColor("#111827"))
                textSize = 14.5f
                setTypeface(null, Typeface.BOLD)
            })
            infoCol.addView(TextView(this).apply {
                text = "${dim}-D L2 · ${driver.sampleCount} góc · ${if (isSynced) "Đã đồng bộ" else "Đã lưu SQLite"}"
                setTextColor(Color.parseColor("#6B7280"))
                textSize = 11.5f
            })
            row.addView(infoCol)

            // Status pill text
            row.addView(TextView(this).apply {
                text = if (isSynced) "Đã đồng bộ" else "SQLite"
                setTextColor(Color.parseColor(if (isSynced) "#059669" else "#D97706"))
                textSize = 12f
                setTypeface(null, Typeface.BOLD)
            })

            // Delete button
            row.addView(TextView(this).apply {
                text = "Xóa"
                setTextColor(Color.parseColor("#C41E2A"))
                textSize = 12.5f
                setTypeface(null, Typeface.BOLD)
                setPadding(dp(12), dp(6), dp(2), dp(6))
                isClickable = true
                isFocusable = true
                setOnClickListener { confirmDeleteDriver(driver) }
            })

            enrolledDriversContainer.addView(row)
        }
    }

    private fun confirmDeleteDriver(driver: DriverProfile) {
        AlertDialog.Builder(this)
            .setTitle("Xóa quyền lái xe")
            .setMessage("Xóa ${driver.fullName} (${driver.driverCode}) khỏi SQLite và Android Box?")
            .setPositiveButton("Xóa") { _, _ ->
                uiScope.launch {
                    recentlyDeletedCodes.add(driver.driverCode)
                    withContext(Dispatchers.IO) { localDb.deleteDriver(driver.driverCode) }
                    latestDrivers = withContext(Dispatchers.IO) { localDb.getAllDrivers() }
                    renderEnrolledDrivers()

                    val ok = cloudClient.deleteDriver(driver.driverCode)
                    if (ok) {
                        remoteDriverCodes = remoteDriverCodes - driver.driverCode
                    }
                    Toast.makeText(
                        this@MainActivity,
                        if (ok) "Đã xóa ${driver.fullName} khỏi máy & Cloud"
                        else "Đã xóa khỏi SQLite máy (chờ đồng bộ xóa Cloud)",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
            .setNegativeButton("Hủy", null)
            .show()
    }

    // =========================================================================
    // TAB 3: SCREEN 04 (SETTINGS & CLOUD SYNC)
    // =========================================================================
    private fun applySettingsToUi(settings: AiSettings) {
        updatingSettingsUi = true
        switchLiveness.isChecked = settings.livenessEnabled
        val clamped = settings.cosineThreshold.coerceIn(0.30f, 0.65f)
        sliderThreshold.value = (Math.round(clamped * 100f) / 100f).coerceIn(0.30f, 0.65f)
        tvThresholdValue.text = String.format(Locale.US, "%.2f", sliderThreshold.value)
        val hours = (settings.maxShiftSec / 3600).coerceAtLeast(1)
        tvMaxShiftValue.text = "$hours giờ"
        tvPairingValue.text = CloudPrefs.getDeviceId(this)
        updatePresetHighlight()
        updatingSettingsUi = false
    }

    private fun updatePresetHighlight() {
        val t = currentSettings.cosineThreshold
        val live = currentSettings.livenessEnabled
        val activePreset = when {
            live && kotlin.math.abs(t - 0.40f) < 0.015f -> "STANDARD"
            live && kotlin.math.abs(t - 0.50f) < 0.015f -> "STRICT"
            !live && kotlin.math.abs(t - 0.35f) < 0.015f -> "NIGHT"
            else -> ""
        }
        styleSegment(segStandard, activePreset == "STANDARD")
        styleSegment(segStrict, activePreset == "STRICT")
        styleSegment(segNight, activePreset == "NIGHT")
    }

    private fun styleSegment(view: TextView, active: Boolean) {
        if (active) {
            view.setBackgroundResource(R.drawable.bg_segment_active)
            view.setTextColor(Color.parseColor("#111827"))
            view.setTypeface(null, Typeface.BOLD)
        } else {
            view.background = null
            view.setTextColor(Color.parseColor("#6B7280"))
            view.setTypeface(null, Typeface.NORMAL)
        }
    }

    private fun updateSettingsOnlineLabel() {
        val boxOnline = latestDevices.any { it.status.equals("ONLINE", ignoreCase = true) }
        tvSettingsOnline.text = when {
            boxOnline -> "Trực tuyến"
            isCloudOnline -> "Cloud sẵn sàng"
            else -> "Ngoại tuyến"
        }
        tvSettingsOnline.setTextColor(
            Color.parseColor(if (boxOnline || isCloudOnline) "#059669" else "#6B7280")
        )
    }

    private fun showMaxShiftDialog() {
        val labels = arrayOf("2 giờ", "4 giờ", "6 giờ", "8 giờ")
        val valuesSec = intArrayOf(7200, 14400, 21600, 28800)
        val currentIdx = valuesSec.indexOfFirst { it == currentSettings.maxShiftSec }.coerceAtLeast(1)
        AlertDialog.Builder(this)
            .setTitle("Giới hạn lái liên tục")
            .setSingleChoiceItems(labels, currentIdx) { dialog, which ->
                currentSettings = currentSettings.copy(maxShiftSec = valuesSec[which])
                tvMaxShiftValue.text = labels[which]
                dialog.dismiss()
            }
            .setNegativeButton("Đóng", null)
            .show()
    }

    private fun showCloudConfigDialog() {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 24, 48, 12)
        }
        val etUrl = EditText(this).apply {
            hint = "http://127.0.0.1:8080/cloud"
            setText(CloudPrefs.getCloudUrl(this@MainActivity))
        }
        val etDevice = EditText(this).apply {
            hint = "BOX-01"
            setText(CloudPrefs.getDeviceId(this@MainActivity))
        }
        val etPlate = EditText(this).apply {
            hint = "51G-123.45"
            setText(CloudPrefs.getVehiclePlate(this@MainActivity))
        }
        val etAuth = EditText(this).apply {
            hint = "Auth Token (tùy chọn)"
            setText(CloudPrefs.getAuthToken(this@MainActivity))
        }

        box.addView(TextView(this).apply { text = "1. Cloud Base URL (Firebase Free / LAN Relay):" })
        box.addView(etUrl)
        box.addView(TextView(this).apply { text = "2. Mã thiết bị Android Box:"; setPadding(0, 12, 0, 0) })
        box.addView(etDevice)
        box.addView(TextView(this).apply { text = "3. Biển số xe:"; setPadding(0, 12, 0, 0) })
        box.addView(etPlate)
        box.addView(TextView(this).apply { text = "4. Auth Token (tùy chọn):"; setPadding(0, 12, 0, 0) })
        box.addView(etAuth)

        AlertDialog.Builder(this)
            .setTitle("Ghép nối Android Box & Cloud")
            .setMessage("Dùng cùng 1 Cloud URL với Android Box trên xe.")
            .setView(box)
            .setPositiveButton("Lưu & Kiểm tra") { _, _ ->
                CloudPrefs.setCloudUrl(this, etUrl.text.toString())
                CloudPrefs.setDeviceId(this, etDevice.text.toString())
                CloudPrefs.setVehiclePlate(this, etPlate.text.toString())
                CloudPrefs.setAuthToken(this, etAuth.text.toString())
                tvPairingValue.text = CloudPrefs.getDeviceId(this)
                settingsLoadedFromCloud = false
                uiScope.launch {
                    val (ok, msg) = cloudClient.testConnection()
                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                    if (ok) refreshCloudData()
                }
            }
            .setNegativeButton("Đóng", null)
            .show()
    }

    // =========================================================================
    // HELPERS
    // =========================================================================
    private fun initialsOf(name: String): String {
        val parts = name.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        return when {
            parts.isEmpty() -> "--"
            parts.size == 1 -> parts[0].take(2).uppercase(Locale.US)
            else -> "${parts.first().first()}${parts.last().first()}".uppercase(Locale.US)
        }
    }

    private fun shortSha256(input: String): String {
        return try {
            val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray())
            val hex = digest.joinToString("") { "%02x".format(it) }
            "SHA-256 ${hex.take(6)}...${hex.takeLast(4)}"
        } catch (_: Exception) {
            "SHA-256 --"
        }
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    override fun onPause() {
        super.onPause()
        if (enrollActive) stopGuidedEnrollment(resetHint = true)
        unbindCamera()
    }

    override fun onResume() {
        super.onResume()
        if (activeTab == TAB_ENROLL &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        ) {
            bindFrontCamera()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        enrollActive = false
        unbindCamera()
        try {
            cameraExecutor.shutdown()
        } catch (_: Exception) {
        }
        try {
            faceDetector.close()
        } catch (_: Exception) {
        }
        try {
            embedder?.close()
        } catch (_: Exception) {
        }
        try {
            localDb.close()
        } catch (_: Exception) {
        }
        uiScope.cancel()
    }
}
