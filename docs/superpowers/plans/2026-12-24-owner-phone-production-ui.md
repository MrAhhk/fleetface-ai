# FleetFace Owner App (Production UI v2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Package and reuse existing `FleetFace AI` Kotlin AI & Cloud code (zero rewriting of core AI/Cloud/Service logic) to build the 4 approved Figma Production UI v2 screens in `app-owner-mobile`, sync bi-directionally with `app-android-box`, compile both APKs, and verify on the physical OPPO phone via ADB.

**Architecture:** Extract `MobileFaceNetEmbedder.kt` and `mobilefacenet_int8.onnx` (9.9 MB) verbatim from `app-android-box` into `:shared-cloud` so both APKs run identical 128-D L2 embedding extraction with 0% cross-device vector drift. Keep `CloudApiClient.kt`, `CloudModels.kt`, and `OwnerAlertService.kt` intact with only 3 small additive sync methods (`AiSettings.toJson()`, `pushSettings()`, `deleteDriver()`), then replace only the UI layer of `app-owner-mobile` to match Figma `EXdghnBq9D1nIv1631mhsH` (`01 Xe của tôi`, `02 Báo động Người lạ`, `03 Định danh Quét mặt`, `04 Cài đặt Android Box`).

**Tech Stack:** Kotlin 2.0.21, Android Gradle Plugin 8.7.3, Gradle 8.10.2, Android Studio JBR 17+, CameraX 1.4.0, ML Kit Face Detection 16.1.7 (offline), ONNX Runtime Android 1.19.2, Material 3 Light, OkHttp 4.12.0, ADB (`platform-tools`).

## Global Constraints

- **Workspace root:** `C:\Users\Admin\.gemini\antigravity\scratch\fleetface-ai\android-system`
- **STRICT PACKAGING RULE:** Reuse existing `MobileFaceNetEmbedder.kt`, `mobilefacenet_int8.onnx`, `CloudApiClient.kt`, `CloudModels.kt`, `OwnerAlertService.kt`, and `app-android-box` logic verbatim — **DO NOT rewrite** existing AI, Cloud, or background service engines.
- **Visual Spec Target:** Live Figma Production UI v2 (`https://www.figma.com/design/EXdghnBq9D1nIv1631mhsH`) — Light ground `#F4F5F7` / `#F6F7F9`, surface `#FFFFFF`, primary `#111827`, emerald `#059669`, crimson `#C41E2A`, zero emojis as icons (vector XML drawables only), zero middle-dot-joined meta strings, zero nested cards.
- **Build Toolchain:** `JAVA_HOME="C:\Program Files\Android\Android Studio\jbr"`, `ANDROID_HOME="C:\Users\Admin\AppData\Local\Android\Sdk"`, Gradle `8.10.2`.
- **Evidence Gates (Separate):** Source edits → Gradle APK build → ADB install on OPPO → Live on-device UI/Camera/Sync verification.

---

## File Structure Map

| File | Action | Responsibility |
| :--- | :--- | :--- |
| `android-system/local.properties` | Modify | Point `sdk.dir` to `C:\Users\Admin\AppData\Local\Android\Sdk` |
| `shared-cloud/build.gradle.kts` | Modify | Expose `onnxruntime-android:1.19.2` via `api(...)` + `noCompress += "onnx"` |
| `shared-cloud/src/main/assets/mobilefacenet_int8.onnx` | Move/Copy (verbatim) | Single shared INT8 model bundled into both APKs |
| `shared-cloud/src/main/java/com/fleetface/cloud/ai/MobileFaceNetEmbedder.kt` | Move/Package (verbatim) | Single shared 128-D L2 embedder & eye-alignment helper |
| `app-android-box/src/main/java/com/fleetface/androidbox/ai/MobileFaceNetEmbedder.kt` | Replace with 1-line `typealias` | Zero-diff compatibility shim for `app-android-box` |
| `shared-cloud/src/main/java/com/fleetface/cloud/CloudModels.kt` | Modify (+12 lines) | Add `AiSettings.toJson()` |
| `shared-cloud/src/main/java/com/fleetface/cloud/CloudApiClient.kt` | Modify (+18 lines) | Add `pushSettings(AiSettings)` and `deleteDriver(driverCode)` |
| `app-owner-mobile/build.gradle.kts` | Modify | Add CameraX 1.4.0 + ML Kit Face Detection 16.1.7 + `noCompress += "onnx"` |
| `app-owner-mobile/src/main/AndroidManifest.xml` | Modify | Add `CAMERA` permission + `Theme.Material3.Light.NoActionBar` |
| `app-owner-mobile/src/main/res/drawable/*` | Create | `hero_car_silver.png` + 6 crisp vector XML icons (`ic_tab_car`, `ic_tab_scan`, `ic_tab_sliders`, `ic_shield`, `ic_video`, `ic_chevron_right`) |
| `app-owner-mobile/src/main/res/layout/activity_main.xml` | Replace | Production v2 3-tab native layout (`Xe của tôi`, `Định danh`, `Cài đặt`) |
| `app-owner-mobile/src/main/java/com/fleetface/ownerapp/MainActivity.kt` | Replace | Wire 4 Figma screens to packaged `MobileFaceNetEmbedder` + `CloudApiClient` |
| `app-owner-mobile/src/main/java/com/fleetface/ownerapp/service/OwnerAlertService.kt` | Keep untouched | Existing 3-second foreground alert poller |

---

### Task 1: Package Existing AI Embedder & ONNX Model into `:shared-cloud` (Zero Rewrite)

**Files:**
- Modify: `android-system/local.properties`
- Modify: `android-system/shared-cloud/build.gradle.kts`
- Copy verbatim: `app-android-box/src/main/assets/mobilefacenet_int8.onnx` → `shared-cloud/src/main/assets/mobilefacenet_int8.onnx` (then delete duplicate in `app-android-box` to avoid merge conflict)
- Package verbatim: `shared-cloud/src/main/java/com/fleetface/cloud/ai/MobileFaceNetEmbedder.kt` (only package header changed to `com.fleetface.cloud.ai`)
- Modify: `app-android-box/src/main/java/com/fleetface/androidbox/ai/MobileFaceNetEmbedder.kt` (1-line `typealias`)

**Interfaces:**
- Produces: `com.fleetface.cloud.ai.MobileFaceNetEmbedder(context)` with `alignAndCropFace(...)`, `extractEmbedding(Bitmap): FloatArray`, `match(...)`, `meanEmbedding(...)` accessible from both `:app-android-box` and `:app-owner-mobile`.

- [ ] **Step 1: Fix `local.properties` for local Windows SDK path**
```properties
sdk.dir=C\:\\Users\\Admin\\AppData\\Local\\Android\\Sdk
```

- [ ] **Step 2: Update `shared-cloud/build.gradle.kts` to export ONNX Runtime**
Add inside `android { ... }`:
```kotlin
androidResources {
    noCompress += listOf("onnx")
}
```
Add inside `dependencies { ... }`:
```kotlin
api("com.microsoft.onnxruntime:onnxruntime-android:1.19.2")
```

- [ ] **Step 3: Move `mobilefacenet_int8.onnx` and package `MobileFaceNetEmbedder.kt` verbatim into `:shared-cloud`**
Move `app-android-box/src/main/assets/mobilefacenet_int8.onnx` to `shared-cloud/src/main/assets/mobilefacenet_int8.onnx`.
Copy `MobileFaceNetEmbedder.kt` verbatim to `shared-cloud/src/main/java/com/fleetface/cloud/ai/MobileFaceNetEmbedder.kt` (updating line 1 to `package com.fleetface.cloud.ai`), and replace `app-android-box/src/main/java/com/fleetface/androidbox/ai/MobileFaceNetEmbedder.kt` with:
```kotlin
package com.fleetface.androidbox.ai

typealias MobileFaceNetEmbedder = com.fleetface.cloud.ai.MobileFaceNetEmbedder
```

---

### Task 2: Add Missing Settings & Delete Sync Methods to `:shared-cloud` (Minimal Delta)

**Files:**
- Modify: `shared-cloud/src/main/java/com/fleetface/cloud/CloudModels.kt:195-218`
- Modify: `shared-cloud/src/main/java/com/fleetface/cloud/CloudApiClient.kt:130-136`

**Interfaces:**
- Produces: `AiSettings.toJson(): JSONObject`, `CloudApiClient.pushSettings(settings: AiSettings): Boolean`, `CloudApiClient.deleteDriver(driverCode: String): Boolean`.

- [ ] **Step 1: Add `toJson()` to `AiSettings` in `CloudModels.kt`**
```kotlin
fun toJson(): JSONObject = JSONObject().apply {
    put("cosine_threshold", cosineThreshold.toDouble())
    put("reverify_n", reverifyN)
    put("voting_k", votingK)
    put("cooldown_sec", cooldownSec)
    put("max_shift_sec", maxShiftSec)
    put("liveness_enabled", livenessEnabled)
    put("liveness_threshold", livenessThreshold.toDouble())
}
```

- [ ] **Step 2: Add `pushSettings()` and `deleteDriver()` to `CloudApiClient.kt`**
```kotlin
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
```

---

### Task 3: Configure `app-owner-mobile` Dependencies, Permissions & Figma Visual Assets

**Files:**
- Modify: `app-owner-mobile/build.gradle.kts`
- Modify: `app-owner-mobile/src/main/AndroidManifest.xml`
- Create: `app-owner-mobile/src/main/res/drawable/hero_car_silver.png` (downloaded from Figma studio render)
- Create: 6 crisp vector XML icons in `app-owner-mobile/src/main/res/drawable/` (`ic_tab_car.xml`, `ic_tab_scan.xml`, `ic_tab_sliders.xml`, `ic_shield.xml`, `ic_video.xml`, `ic_chevron_right.xml`)

- [ ] **Step 1: Copy exact CameraX + ML Kit dependencies from `app-android-box/build.gradle.kts` into `app-owner-mobile/build.gradle.kts`**
```kotlin
val cameraxVersion = "1.4.0"
implementation("androidx.camera:camera-core:$cameraxVersion")
implementation("androidx.camera:camera-camera2:$cameraxVersion")
implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
implementation("androidx.camera:camera-view:$cameraxVersion")
implementation("com.google.mlkit:face-detection:16.1.7")
```
And add `androidResources { noCompress += listOf("onnx") }` in `android { ... }`.

- [ ] **Step 2: Add `CAMERA` permission and Light Material 3 theme in `app-owner-mobile/src/main/AndroidManifest.xml`**
Add `<uses-permission android:name="android.permission.CAMERA" />` and set `android:theme="@style/Theme.Material3.Light.NoActionBar"`.

- [ ] **Step 3: Save studio car hero asset and 6 crisp SVG vector drawables**
Download the studio sedan render into `res/drawable/hero_car_silver.png` and write the 6 clean vector XML icons (24dp viewport, 1.9 stroke, zero emojis).

---

### Task 4: Implement 4 Production Figma Screens in `app-owner-mobile`

**Files:**
- Replace: `app-owner-mobile/src/main/res/layout/activity_main.xml`
- Replace: `app-owner-mobile/src/main/java/com/fleetface/ownerapp/MainActivity.kt`

**Interfaces:**
- Consumes: `com.fleetface.cloud.ai.MobileFaceNetEmbedder`, `CloudApiClient` (`fetchDevices`, `fetchNotifications`, `fetchDrivers`, `fetchSettings`, `pushDriver`, `deleteDriver`, `pushSettings`), `OwnerAlertService`.
- Produces: Complete 3-tab native UI matching Figma `EXdghnBq9D1nIv1631mhsH`:
  1. **Tab 1 (`Xe của tôi` — Screen 01 & 02):**
     - Normal/Approved/Idle view: `Toyota Vios` + Plate + `An toàn` pill + full-bleed `hero_car_silver` + white bottom sheet with driver status (`Có người được duyệt` / `Không có ai`), cosine `%`, and 4 clean hairline telemetry rows.
     - Intruder Alert view (when latest unread alert is `UNKNOWN` or `SPOOFING`): Automatically surfaces **Screen 02 (`Báo động: Người lạ`)** with real `snapshotB64` cabin evidence photo, match `%`, timestamp, crimson `Xem trực tiếp cabin` / `Lưu bằng chứng` / `Đúng là tôi` actions.
  2. **Tab 2 (`Định danh` — Screen 03):**
     - Live CameraX front-camera `PreviewView` inside rounded-24 viewfinder with emerald oval alignment guide + `Chọn ảnh` gallery fallback (`ActivityResultContracts.GetContent`).
     - Captures face → ML Kit offline FaceDetector → packaged `MobileFaceNetEmbedder.alignAndCropFace()` + `extractEmbedding()` → pushes `DriverProfile` via `cloudClient.pushDriver()` → refreshes enrolled driver list below (with 1-tap `Xóa` calling `cloudClient.deleteDriver()`).
  3. **Tab 3 (`Cài đặt` — Screen 04):**
     - Native 3-segment preset selector (`Tiêu chuẩn` / `Chặt chẽ` / `Ban đêm`), Material Switch (`Chống giả mạo ảnh`), Slider (`Ngưỡng nhận diện 0.30–0.65`), disclosure rows (`Giới hạn lái liên tục`, `Ghép nối Android Box / Cloud URL`), and `Đồng bộ cấu hình xuống xe` button calling `cloudClient.pushSettings()`.

- [ ] **Step 1: Write `activity_main.xml` with clean Material 3 Light layout & 3-tab bottom bar**
- [ ] **Step 2: Write `MainActivity.kt` wiring all 3 tabs to packaged `MobileFaceNetEmbedder` & `CloudApiClient`**

---

### Task 5: Compile & Verify Both APKs with Gradle 8.10.2 + Android Studio JBR

**Files:**
- Output: `releases/1_AndroidBox_DriverMonitor.apk` and `releases/2_OwnerPhone_MonitorApp.apk`

- [ ] **Step 1: Ensure Gradle 8.10.2 binary exists**
If `%USERPROFILE%\.gradle-dist\gradle-8.10.2\bin\gradle.bat` is missing, download official `gradle-8.10.2-bin.zip` into `%USERPROFILE%\.gradle-dist\`.

- [ ] **Step 2: Build both debug APKs with Android Studio JBR**
```powershell
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
Set-Location "C:\Users\Admin\.gemini\antigravity\scratch\fleetface-ai\android-system"
& "$env:USERPROFILE\.gradle-dist\gradle-8.10.2\bin\gradle.bat" :shared-cloud:compileDebugKotlin :app-android-box:assembleDebug :app-owner-mobile:assembleDebug --no-daemon
```
Expected: `BUILD SUCCESSFUL` with 0 Kotlin errors in all 3 modules.

- [ ] **Step 3: Copy newly built APKs to `releases/`**
Copy `app-android-box/build/outputs/apk/debug/app-android-box-debug.apk` → `releases/1_AndroidBox_DriverMonitor.apk` and `app-owner-mobile/build/outputs/apk/debug/app-owner-mobile-debug.apk` → `releases/2_OwnerPhone_MonitorApp.apk`.

---

### Task 6: Install & Verify on Physical OPPO Device via ADB

- [ ] **Step 1: Verify OPPO connection**
```powershell
& "C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe" devices -l
```
Expected: OPPO device serial in `device` state (not `unauthorized` or empty).

- [ ] **Step 2: Install `2_OwnerPhone_MonitorApp.apk` onto OPPO**
```powershell
& "C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe" install -r "C:\Users\Admin\.gemini\antigravity\scratch\fleetface-ai\releases\2_OwnerPhone_MonitorApp.apk"
```
Expected: `Success`.

- [ ] **Step 3: Launch app, check `logcat` for zero fatal crashes, and capture device screenshot**
```powershell
& "C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe" shell am start -n com.fleetface.ownerapp/.MainActivity
& "C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe" exec-out screencap -p > oppo_screen_1.png
```
Verify:
1. Tab 1 (`Xe của tôi`) renders cleanly with car visual & Cloud status.
2. Tab 2 (`Định danh`) opens live front camera, extracts `128-D` vector via packaged `MobileFaceNetEmbedder`, and syncs driver to Cloud.
3. Tab 3 (`Cài đặt`) pushes updated `AiSettings` to Cloud and `OwnerAlertService` runs cleanly in background.
