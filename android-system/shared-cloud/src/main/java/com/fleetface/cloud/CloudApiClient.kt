package com.fleetface.cloud

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

/**
 * Lightweight REST client compatible 100% with:
 *   1. Firebase Realtime Database (Spark Free Plan — 0đ, no Google Play Services required!)
 *   2. FleetFace Web Admin Relay Server (http://<LAN-IP>:8080/cloud)
 */
class CloudApiClient(
    private val baseUrlProvider: () -> String,
    private val authTokenProvider: () -> String = { "" }
) {
    private val jsonMedia = "application/json; charset=utf-8".toMediaType()
    private val client = OkHttpClient.Builder()
        .connectTimeout(6, TimeUnit.SECONDS)
        .readTimeout(8, TimeUnit.SECONDS)
        .writeTimeout(8, TimeUnit.SECONDS)
        .build()

    private fun buildUrl(path: String): String {
        val base = baseUrlProvider().trim().trimEnd('/')
        val clean = path.trimStart('/')
        val token = authTokenProvider().trim()
        val authQuery = if (token.isNotEmpty()) "?auth=${URLEncoder.encode(token, "UTF-8")}" else ""
        return "$base/$clean.json$authQuery"
    }

    suspend fun putRaw(path: String, jsonBody: String): Boolean = withContext(Dispatchers.IO) {
        try {
            val req = Request.Builder()
                .url(buildUrl(path))
                .put(jsonBody.toRequestBody(jsonMedia))
                .build()
            client.newCall(req).execute().use { it.isSuccessful }
        } catch (_: Exception) {
            false
        }
    }

    suspend fun getJsonObject(path: String): JSONObject? = withContext(Dispatchers.IO) {
        try {
            val req = Request.Builder().url(buildUrl(path)).get().build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return@withContext null
                val body = resp.body?.string()?.trim() ?: return@withContext null
                if (body.isEmpty() || body == "null") return@withContext null
                JSONObject(body)
            }
        } catch (_: Exception) {
            null
        }
    }

    suspend fun testConnection(): Pair<Boolean, String> = withContext(Dispatchers.IO) {
        try {
            val req = Request.Builder().url(buildUrl("settings")).get().build()
            client.newCall(req).execute().use { resp ->
                if (resp.isSuccessful) Pair(true, "Kết nối Cloud thành công (HTTP ${resp.code})")
                else Pair(false, "Lỗi Cloud HTTP ${resp.code}")
            }
        } catch (e: Exception) {
            Pair(false, "Không thể kết nối: ${e.localizedMessage ?: e.javaClass.simpleName}")
        }
    }

    suspend fun pushDeviceTelemetry(telemetry: DeviceTelemetry): Boolean =
        putRaw("devices/${telemetry.deviceId}", telemetry.toJson().toString())

    suspend fun pushDriver(driver: DriverProfile): Boolean =
        putRaw("drivers/${driver.driverCode}", driver.toJson().toString())

    suspend fun pushShift(shift: ShiftRecord): Boolean =
        putRaw("shifts/${shift.id}", shift.toJson().toString())

    suspend fun pushNotification(alert: AlertNotification): Boolean =
        putRaw("notifications/${alert.id}", alert.toJson().toString())

    suspend fun fetchDrivers(): List<DriverProfile> {
        val obj = getJsonObject("drivers") ?: return emptyList()
        val list = mutableListOf<DriverProfile>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            val item = obj.optJSONObject(k) ?: continue
            DriverProfile.fromJson(item)?.let { list.add(it) }
        }
        return list
    }

    suspend fun fetchDevices(): List<DeviceTelemetry> {
        val obj = getJsonObject("devices") ?: return emptyList()
        val list = mutableListOf<DeviceTelemetry>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val item = obj.optJSONObject(keys.next()) ?: continue
            list.add(DeviceTelemetry.fromJson(item))
        }
        return list.sortedBy { it.deviceId }
    }

    suspend fun fetchShifts(): List<ShiftRecord> {
        val obj = getJsonObject("shifts") ?: return emptyList()
        val list = mutableListOf<ShiftRecord>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val item = obj.optJSONObject(keys.next()) ?: continue
            list.add(ShiftRecord.fromJson(item))
        }
        return list.sortedByDescending { it.startTime }
    }

    suspend fun fetchNotifications(): List<AlertNotification> {
        val obj = getJsonObject("notifications") ?: return emptyList()
        val list = mutableListOf<AlertNotification>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val item = obj.optJSONObject(keys.next()) ?: continue
            list.add(AlertNotification.fromJson(item))
        }
        return list.sortedByDescending { it.timestampMs }
    }

    suspend fun fetchSettings(): AiSettings? {
        val obj = getJsonObject("settings") ?: return null
        return AiSettings.fromJson(obj)
    }

    suspend fun pushSettings(settings: AiSettings): Boolean =
        putRaw("settings", settings.toJson().toString())

    suspend fun deleteDriver(driverCode: String): Boolean = withContext(Dispatchers.IO) {
        try {
            val req = Request.Builder().url(buildUrl("drivers/$driverCode")).delete().build()
            client.newCall(req).execute().use { it.isSuccessful }
        } catch (_: Exception) {
            false
        }
    }
}
