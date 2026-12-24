package com.fleetface.cloud

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class DriverProfile(
    val driverCode: String,
    val fullName: String,
    val embedding: FloatArray,
    val sampleCount: Int = 5,
    val avatarB64: String = "",
    val vehicleAssigned: String = "",
    val createdAt: String = nowIsoString()
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("driver_code", driverCode)
        put("full_name", fullName)
        put("embedding", JSONArray().apply { embedding.forEach { put(it.toDouble()) } })
        put("sample_count", sampleCount)
        put("avatar_b64", avatarB64)
        put("vehicle_assigned", vehicleAssigned)
        put("created_at", createdAt)
    }

    companion object {
        fun fromJson(obj: JSONObject): DriverProfile? {
            val code = obj.optString("driver_code", "").trim()
            val name = obj.optString("full_name", "").trim()
            val arr = obj.optJSONArray("embedding") ?: return null
            if (code.isEmpty() || name.isEmpty() || arr.length() == 0) return null
            val emb = FloatArray(arr.length()) { idx -> arr.optDouble(idx, 0.0).toFloat() }
            // Normalize L2 safely
            var sumSq = 0f
            for (v in emb) sumSq += v * v
            val norm = kotlin.math.sqrt(sumSq)
            if (norm > 1e-6f) {
                for (i in emb.indices) emb[i] /= norm
            }
            return DriverProfile(
                driverCode = code,
                fullName = name,
                embedding = emb,
                sampleCount = obj.optInt("sample_count", 5),
                avatarB64 = obj.optString("avatar_b64", ""),
                vehicleAssigned = obj.optString("vehicle_assigned", ""),
                createdAt = obj.optString("created_at", "")
            )
        }
    }
}

data class DeviceTelemetry(
    val deviceId: String,
    val vehiclePlate: String,
    val status: String,
    val currentDriver: String,
    val mode: String,
    val fps: Float,
    val similarity: Float,
    val livenessScore: Float,
    val shiftActive: Boolean,
    val shiftDurationSec: Int,
    val lastSeen: String = nowIsoString()
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("device_id", deviceId)
        put("vehicle_plate", vehiclePlate)
        put("status", status)
        put("current_driver", currentDriver)
        put("mode", mode)
        put("fps", fps.toDouble())
        put("similarity", similarity.toDouble())
        put("liveness_score", livenessScore.toDouble())
        put("shift_active", shiftActive)
        put("shift_duration_sec", shiftDurationSec)
        put("last_seen", lastSeen)
    }

    companion object {
        fun fromJson(obj: JSONObject): DeviceTelemetry = DeviceTelemetry(
            deviceId = obj.optString("device_id", "BOX-01"),
            vehiclePlate = obj.optString("vehicle_plate", "Chưa đặt biển số"),
            status = obj.optString("status", "OFFLINE"),
            currentDriver = obj.optString("current_driver", "Chưa xác định"),
            mode = obj.optString("mode", "IDLE"),
            fps = obj.optDouble("fps", 0.0).toFloat(),
            similarity = obj.optDouble("similarity", 0.0).toFloat(),
            livenessScore = obj.optDouble("liveness_score", 0.0).toFloat(),
            shiftActive = obj.optBoolean("shift_active", false),
            shiftDurationSec = obj.optInt("shift_duration_sec", 0),
            lastSeen = obj.optString("last_seen", "--")
        )
    }
}

data class ShiftRecord(
    val id: String,
    val deviceId: String,
    val vehiclePlate: String,
    val driverCode: String,
    val driverName: String,
    val startTime: String,
    val endTime: String = "",
    val durationSec: Int = 0,
    val status: String = "ACTIVE",
    val snapshotB64: String = ""
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("device_id", deviceId)
        put("vehicle_plate", vehiclePlate)
        put("driver_code", driverCode)
        put("driver_name", driverName)
        put("start_time", startTime)
        put("end_time", endTime)
        put("duration_sec", durationSec)
        put("status", status)
        put("snapshot_b64", snapshotB64)
    }

    companion object {
        fun fromJson(obj: JSONObject): ShiftRecord = ShiftRecord(
            id = obj.optString("id", ""),
            deviceId = obj.optString("device_id", ""),
            vehiclePlate = obj.optString("vehicle_plate", ""),
            driverCode = obj.optString("driver_code", ""),
            driverName = obj.optString("driver_name", ""),
            startTime = obj.optString("start_time", ""),
            endTime = obj.optString("end_time", ""),
            durationSec = obj.optInt("duration_sec", 0),
            status = obj.optString("status", "CLOSED"),
            snapshotB64 = obj.optString("snapshot_b64", "")
        )
    }
}

data class AlertNotification(
    val id: String,
    val deviceId: String,
    val vehiclePlate: String,
    val eventType: String,
    val severity: String,
    val title: String,
    val message: String,
    val driverName: String,
    val similarity: Float = 0f,
    val livenessScore: Float = 0f,
    val snapshotB64: String = "",
    val createdAt: String = nowIsoString(),
    val timestampMs: Long = System.currentTimeMillis()
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("device_id", deviceId)
        put("vehicle_plate", vehiclePlate)
        put("event_type", eventType)
        put("severity", severity)
        put("title", title)
        put("message", message)
        put("driver_name", driverName)
        put("similarity", similarity.toDouble())
        put("liveness_score", livenessScore.toDouble())
        put("snapshot_b64", snapshotB64)
        put("created_at", createdAt)
        put("timestamp_ms", timestampMs)
    }

    companion object {
        fun fromJson(obj: JSONObject): AlertNotification = AlertNotification(
            id = obj.optString("id", ""),
            deviceId = obj.optString("device_id", ""),
            vehiclePlate = obj.optString("vehicle_plate", ""),
            eventType = obj.optString("event_type", "INFO"),
            severity = obj.optString("severity", "info"),
            title = obj.optString("title", "Thông báo hệ thống"),
            message = obj.optString("message", ""),
            driverName = obj.optString("driver_name", ""),
            similarity = obj.optDouble("similarity", 0.0).toFloat(),
            livenessScore = obj.optDouble("liveness_score", 0.0).toFloat(),
            snapshotB64 = obj.optString("snapshot_b64", ""),
            createdAt = obj.optString("created_at", ""),
            timestampMs = obj.optLong("timestamp_ms", 0L)
        )
    }
}

data class AiSettings(
    val cosineThreshold: Float = 0.40f,
    val reverifyN: Int = 45,
    val votingK: Int = 3,
    val cooldownSec: Int = 20,
    val maxShiftSec: Int = 14400,
    val livenessEnabled: Boolean = true,
    val livenessThreshold: Float = 0.45f
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("cosine_threshold", cosineThreshold.toDouble())
        put("reverify_n", reverifyN)
        put("voting_k", votingK)
        put("cooldown_sec", cooldownSec)
        put("max_shift_sec", maxShiftSec)
        put("liveness_enabled", livenessEnabled)
        put("liveness_threshold", livenessThreshold.toDouble())
    }

    companion object {
        fun fromJson(obj: JSONObject?): AiSettings {
            if (obj == null) return AiSettings()
            return AiSettings(
                cosineThreshold = obj.optDouble("cosine_threshold", 0.40).toFloat(),
                reverifyN = obj.optInt("reverify_n", 45).coerceIn(10, 180),
                votingK = obj.optInt("voting_k", 3).coerceIn(1, 7),
                cooldownSec = obj.optInt("cooldown_sec", 20).coerceIn(5, 300),
                maxShiftSec = obj.optInt("max_shift_sec", 14400).coerceIn(20, 43200),
                livenessEnabled = obj.optBoolean("liveness_enabled", true),
                livenessThreshold = obj.optDouble("liveness_threshold", 0.45).toFloat()
            )
        }
    }
}

object CloudPrefs {
    private const val PREF_NAME = "fleetface_cloud_prefs"
    private const val KEY_URL = "cloud_base_url"
    private const val KEY_DASHBOARD_URL = "web_dashboard_url"
    private const val KEY_AUTH = "cloud_auth"
    private const val KEY_DEVICE_ID = "device_id"
    private const val KEY_PLATE = "vehicle_plate"
    private const val KEY_LAST_NOTIF_TS = "last_seen_notif_ts"

    // Pre-configured to 127.0.0.1 for adb reverse over USB (VPN-safe); editable in Settings to any LAN IP or Firebase RTDB URL
    const val DEFAULT_CLOUD_URL = "http://127.0.0.1:8080/cloud"
    const val DEFAULT_DASHBOARD_URL = "http://127.0.0.1:8080"

    fun getCloudUrl(ctx: Context): String =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_URL, DEFAULT_CLOUD_URL)!!.trim().trimEnd('/')

    fun setCloudUrl(ctx: Context, url: String) {
        val clean = url.trim().trimEnd('/')
        val prefs = ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        prefs.edit().putString(KEY_URL, clean).apply()
        // Auto-sync default dashboard URL if user points to a /cloud relay
        if (clean.endsWith("/cloud")) {
            prefs.edit().putString(KEY_DASHBOARD_URL, clean.removeSuffix("/cloud")).apply()
        }
    }

    fun getDashboardUrl(ctx: Context): String =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_DASHBOARD_URL, DEFAULT_DASHBOARD_URL)!!.trim().trimEnd('/')

    fun setDashboardUrl(ctx: Context, url: String) {
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit().putString(KEY_DASHBOARD_URL, url.trim().trimEnd('/')).apply()
    }

    fun getAuthToken(ctx: Context): String =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_AUTH, "")!!.trim()

    fun setAuthToken(ctx: Context, token: String) {
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit().putString(KEY_AUTH, token.trim()).apply()
    }

    fun getDeviceId(ctx: Context): String =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_DEVICE_ID, "BOX-01")!!

    fun setDeviceId(ctx: Context, id: String) {
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit().putString(KEY_DEVICE_ID, id.trim().ifEmpty { "BOX-01" }).apply()
    }

    fun getVehiclePlate(ctx: Context): String =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getString(KEY_PLATE, "51G-123.45")!!

    fun setVehiclePlate(ctx: Context, plate: String) {
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit().putString(KEY_PLATE, plate.trim().ifEmpty { "51G-123.45" }).apply()
    }

    fun getLastNotifTs(ctx: Context): Long =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .getLong(KEY_LAST_NOTIF_TS, 0L)

    fun setLastNotifTs(ctx: Context, ts: Long) {
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
            .edit().putLong(KEY_LAST_NOTIF_TS, ts).apply()
    }
}

fun nowIsoString(): String =
    SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())

fun formatDurationHms(sec: Int): String {
    val s = sec.coerceAtLeast(0)
    val h = s / 3600
    val m = (s % 3600) / 60
    val r = s % 60
    return String.format(Locale.US, "%02d:%02d:%02d", h, m, r)
}

fun bitmapToBase64DataUrl(bitmap: Bitmap, maxWidth: Int = 320, quality: Int = 65): String {
    val scale = if (bitmap.width > maxWidth) maxWidth.toFloat() / bitmap.width else 1f
    val resized = if (scale < 1f) {
        Bitmap.createScaledBitmap(bitmap, maxWidth, (bitmap.height * scale).toInt().coerceAtLeast(1), true)
    } else bitmap
    val baos = ByteArrayOutputStream()
    resized.compress(Bitmap.CompressFormat.JPEG, quality, baos)
    val b64 = Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
    return "data:image/jpeg;base64,$b64"
}

fun base64DataUrlToBitmap(dataUrl: String): Bitmap? {
    if (dataUrl.isBlank()) return null
    return try {
        val raw = dataUrl.substringAfter("base64,", dataUrl)
        val bytes = Base64.decode(raw, Base64.DEFAULT)
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    } catch (_: Exception) {
        null
    }
}
