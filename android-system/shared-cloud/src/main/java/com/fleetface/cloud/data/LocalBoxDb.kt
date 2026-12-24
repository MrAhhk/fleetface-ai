package com.fleetface.cloud.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.fleetface.cloud.DriverProfile
import org.json.JSONObject

/**
 * Offline-first SQLite database on Android Box:
 *  - Caches all driver 128-D L2 embeddings so recognition works 100% without Internet.
 *  - Queues cloud PUT operations (shifts, alerts, enrolled drivers) when offline and flushes on reconnect.
 */
class LocalBoxDb(context: Context) : SQLiteOpenHelper(context, "android_box_local.db", null, 1) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS drivers (
                driver_code TEXT PRIMARY KEY,
                json_data TEXT NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS sync_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cloud_path TEXT NOT NULL,
                json_body TEXT NOT NULL,
                created_ms INTEGER NOT NULL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit

    fun saveDriver(driver: DriverProfile) {
        val cv = ContentValues().apply {
            put("driver_code", driver.driverCode)
            put("json_data", driver.toJson().toString())
        }
        writableDatabase.insertWithOnConflict("drivers", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    fun deleteDriver(driverCode: String) {
        writableDatabase.delete("drivers", "driver_code = ?", arrayOf(driverCode))
    }

    fun replaceAllDrivers(drivers: List<DriverProfile>) {
        val db = writableDatabase
        db.beginTransaction()
        try {
            db.delete("drivers", null, null)
            for (d in drivers) {
                val cv = ContentValues().apply {
                    put("driver_code", d.driverCode)
                    put("json_data", d.toJson().toString())
                }
                db.insert("drivers", null, cv)
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    fun getAllDrivers(): List<DriverProfile> {
        val list = mutableListOf<DriverProfile>()
        readableDatabase.rawQuery("SELECT json_data FROM drivers", null).use { c ->
            while (c.moveToNext()) {
                try {
                    DriverProfile.fromJson(JSONObject(c.getString(0)))?.let { list.add(it) }
                } catch (_: Exception) {
                }
            }
        }
        return list
    }

    fun enqueueSync(cloudPath: String, jsonBody: String) {
        val cv = ContentValues().apply {
            put("cloud_path", cloudPath)
            put("json_body", jsonBody)
            put("created_ms", System.currentTimeMillis())
        }
        writableDatabase.insert("sync_queue", null, cv)
    }

    fun getPendingSync(limit: Int = 20): List<Triple<Long, String, String>> {
        val list = mutableListOf<Triple<Long, String, String>>()
        readableDatabase.rawQuery(
            "SELECT id, cloud_path, json_body FROM sync_queue ORDER BY id ASC LIMIT ?",
            arrayOf(limit.toString())
        ).use { c ->
            while (c.moveToNext()) {
                list.add(Triple(c.getLong(0), c.getString(1), c.getString(2)))
            }
        }
        return list
    }

    fun deleteSyncItem(id: Long) {
        writableDatabase.delete("sync_queue", "id = ?", arrayOf(id.toString()))
    }

    fun pendingSyncCount(): Int {
        readableDatabase.rawQuery("SELECT COUNT(*) FROM sync_queue", null).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }
}
