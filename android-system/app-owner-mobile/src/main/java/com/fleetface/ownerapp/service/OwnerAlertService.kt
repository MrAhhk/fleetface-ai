package com.fleetface.ownerapp.service

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import com.fleetface.cloud.AlertNotification
import com.fleetface.cloud.CloudApiClient
import com.fleetface.cloud.CloudPrefs
import com.fleetface.cloud.base64DataUrlToBitmap
import com.fleetface.ownerapp.MainActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Persistent foreground listener polling Free Cloud (Firebase RTDB / Relay) every 3 seconds
 * and firing native Android Push Notifications with snapshot image & sound when Android Box scans a driver.
 */
class OwnerAlertService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var cloudClient: CloudApiClient

    override fun onCreate() {
        super.onCreate()
        createChannels()
        cloudClient = CloudApiClient(
            baseUrlProvider = { CloudPrefs.getCloudUrl(this) },
            authTokenProvider = { CloudPrefs.getAuthToken(this) }
        )

        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val ongoing = NotificationCompat.Builder(this, CHANNEL_SERVICE)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle("FleetFace Chủ Xe đang giám sát")
            .setContentText("Đang lắng nghe thông báo quét tài xế từ Cloud...")
            .setOngoing(true)
            .setContentIntent(openIntent)
            .build()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(1001, ongoing, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(1001, ongoing)
        }

        startPolling()
    }

    private fun startPolling() {
        scope.launch {
            while (isActive) {
                try {
                    val alerts = cloudClient.fetchNotifications()
                    if (alerts.isNotEmpty()) {
                        var lastTs = CloudPrefs.getLastNotifTs(this@OwnerAlertService)
                        val newestTs = alerts.maxOf { it.timestampMs }
                        if (lastTs == 0L) {
                            // First launch: mark existing alerts as seen so we don't flood old history
                            CloudPrefs.setLastNotifTs(this@OwnerAlertService, newestTs)
                        } else {
                            val fresh = alerts.filter { it.timestampMs > lastTs }.sortedBy { it.timestampMs }
                            for (a in fresh) {
                                showPushAlert(a)
                                lastTs = maxOf(lastTs, a.timestampMs)
                            }
                            CloudPrefs.setLastNotifTs(this@OwnerAlertService, lastTs)
                        }
                    }
                } catch (_: Exception) {
                }
                delay(3000L)
            }
        }
    }

    private fun showPushAlert(alert: AlertNotification) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val openIntent = PendingIntent.getActivity(
            this, alert.id.hashCode(), Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val builder = NotificationCompat.Builder(this, CHANNEL_ALERTS)
            .setSmallIcon(
                if (alert.severity == "danger") android.R.drawable.ic_dialog_alert
                else android.R.drawable.ic_dialog_info
            )
            .setContentTitle(alert.title)
            .setContentText(alert.message)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setAutoCancel(true)
            .setContentIntent(openIntent)
            .setVibrate(longArrayOf(0, 250, 150, 250))

        val bmp = base64DataUrlToBitmap(alert.snapshotB64)
        if (bmp != null) {
            builder.setLargeIcon(bmp)
            builder.setStyle(
                NotificationCompat.BigPictureStyle()
                    .bigPicture(bmp)
                    .setSummaryText("${alert.vehiclePlate} • ${alert.message}")
            )
        } else {
            builder.setStyle(NotificationCompat.BigTextStyle().bigText(alert.message))
        }

        nm.notify((alert.timestampMs % 100000L).toInt() + 2000, builder.build())
    }

    private fun createChannels() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            val serviceCh = NotificationChannel(
                CHANNEL_SERVICE, "Giám sát nền FleetFace", NotificationManager.IMPORTANCE_LOW
            )
            val alertCh = NotificationChannel(
                CHANNEL_ALERTS, "Cảnh báo quét tài xế", NotificationManager.IMPORTANCE_HIGH
            ).apply {
                enableVibration(true)
                description = "Thông báo tức thời khi Android Box quét khuôn mặt hoặc phát hiện bất thường"
            }
            nm.createNotificationChannel(serviceCh)
            nm.createNotificationChannel(alertCh)
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int = START_STICKY

    override fun onDestroy() {
        super.onDestroy()
        scope.cancel()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val CHANNEL_SERVICE = "fleetface_bg_service"
        private const val CHANNEL_ALERTS = "fleetface_scan_alerts"
    }
}
