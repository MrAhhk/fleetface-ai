# Hướng Dẫn Triển Khai Trọn Bộ Hệ Thống (2 APK + Web Điều Hành + Cloud Miễn Phí)

Hệ thống đồ án đã được hoàn thiện đồng bộ gồm **4 thành phần liên kết qua 1 nguồn Cloud miễn phí duy nhất**:

1. **APK 1 — Cài trên Android Box trên xe:** `releases\1_AndroidBox_DriverMonitor.apk`
   - Nhận diện khuôn mặt thời gian thực bằng **MobileFaceNet INT8 (`mobilefacenet_int8.onnx`) + ONNX Runtime NNAPI** (không cần Google Play Services).
   - Phát hiện khuôn mặt + 5 điểm mốc + chớp mắt EAR (ML Kit Offline) + **Liveness Detection chống giả mạo ảnh/màn hình (PA 3)**.
   - Giảm độ phân giải `640×360` + **CSRT Correlation Tracker** bám khuôn mặt mượt (PA 1).
   - **Multi-frame Voting ($k = 3$) + Cooldown** chống spam cảnh báo (PA 4).
   - Đăng ký khuôn mặt tài xế 5 góc trực tiếp trên Android Box, giọng nói cảnh báo tiếng Việt (TTS), lưu trữ **SQLite Offline-first** và tự đồng bộ lên Cloud khi có 4G/Wi-Fi.
2. **APK 2 — Cài trên Điện thoại Chủ phương tiện:** `releases\2_OwnerPhone_MonitorApp.apk`
   - Chạy **Dịch vụ nền (Foreground Service)** tự động lắng nghe Cloud mỗi 3 giây.
   - Khi Android Box quét mở ca, đổi tài xế, phát hiện người lạ (`UNKNOWN`), giả mạo (`SPOOFING`), rời vị trí lái hoặc quá giờ lái → điện thoại chủ xe lập tức hiện **Thông báo đẩy (Push Notification) có chuông, rung và ảnh chụp khuôn mặt thực tế**!
   - Xem trực tiếp danh sách xe Online, lịch sử ca lái và toàn bộ bằng chứng ảnh.
3. **Trang Web Điều Hành Hệ Thống (Fleet Admin Dashboard):** `web-admin\`
   - Chạy ngay bằng 1 click: `web-admin\run_web_admin.bat` → mở `http://127.0.0.1:8080`.
   - Hoặc đẩy 3 file tĩnh (`index.html`, `app.js`, `styles.css`) lên **GitHub Pages / Vercel / Cloudflare Pages** hoàn toàn miễn phí để quản trị từ mọi nơi.
   - Đầy đủ chức năng: Tổng quan đội xe thời gian thực, Trung tâm cảnh báo & phóng to ảnh vi phạm, Quản lý tài xế (xóa tài xế tự đồng bộ xuống Android Box), Nhật ký ca lái + **Xuất báo cáo CSV**, và **Điều khiển tham số AI từ xa** ($\tau$, $N$, $k$, Cooldown, $T_{\max}$, Liveness).
4. **Demo Laptop Webcam (nếu cần trình diễn trực tiếp trên laptop):** `demo\run_demo.bat`

---

## Bước 1: Tạo Nguồn Cloud Miễn Phí 0đ (Firebase Realtime Database — Gói Spark Free)

> **Ưu điểm:** Miễn phí vĩnh viễn (1 GB lưu trữ, 10 GB/tháng băng thông), **không cần thẻ tín dụng**, hoạt động qua chuẩn HTTPS REST JSON nên **Android Box không có Google Play Services vẫn chạy 100%**.

1. Truy cập https://console.firebase.google.com/ bằng tài khoản Google.
2. Bấm **Create a project (Tạo dự án)** → đặt tên (vd: `fleetface-doan`) → tắt Google Analytics cho nhanh → **Create project**.
3. Ở menu bên trái, chọn **Build → Realtime Database** → bấm **Create Database**.
4. Chọn khu vực **Singapore (`asia-southeast1`)** cho tốc độ nhanh tại Việt Nam → chọn **Start in test mode** → **Enable**.
5. Chuyển sang tab **Rules**, dán nội dung file `web-admin\firebase_rules.json` vào và bấm **Publish**.
6. Quay lại tab **Data**, copy **URL Database** ở trên cùng, dạng:
   ```text
   https://fleetface-doan-default-rtdb.asia-southeast1.firebasedatabase.app
   ```

> **Cách test nhanh ngay lập tức trong mạng Wi-Fi / LAN (chưa cần tạo Firebase):**
> Chạy `web-admin\run_web_admin.bat`, màn hình sẽ in ra địa chỉ LAN (ví dụ `http://192.168.1.15:8080/cloud`). Bạn chỉ cần dán URL này vào 2 APK khi điện thoại và Android Box dùng chung Wi-Fi với máy tính!

---

## Bước 2: Cài đặt 2 File APK

### Cách 1: Copy file `.apk` cài trực tiếp
- Copy `releases\1_AndroidBox_DriverMonitor.apk` vào USB / bộ nhớ **Android Box trên xe** → bấm mở để cài đặt (cho phép cài ứng dụng từ nguồn không xác định).
- Copy `releases\2_OwnerPhone_MonitorApp.apk` vào **Điện thoại chủ phương tiện** → bấm mở để cài đặt.

### Cách 2: Cài nhanh qua cáp USB (ADB)
```powershell
adb install -r "D:\đồ án trí tuệ nhân tạo\releases\1_AndroidBox_DriverMonitor.apk"
adb install -r "D:\đồ án trí tuệ nhân tạo\releases\2_OwnerPhone_MonitorApp.apk"
```

---

## Bước 3: Kết nối cùng 1 Nguồn Cloud cho cả 3 nơi

Dán **cùng 1 Cloud URL** (Firebase RTDB Free URL ở Bước 1 hoặc URL LAN `http://<IP>:8080/cloud`) vào:
1. **Trang Web Điều Hành (`web-admin`):** Tab **☁️ Cloud & Tham số AI** → dán Cloud Base URL → **Lưu & Kết nối Cloud**.
2. **APK Android Box trên xe:** Bấm nút **Cài đặt Cloud / Xe** → dán Cloud Base URL, đặt Mã thiết bị (`BOX-01`) & Biển số xe (`51G-123.45`) → **Lưu & Kiểm tra**.
3. **APK Điện thoại Chủ xe:** Bấm nút **Cloud** ở góc trên phải → dán cùng Cloud Base URL → **Lưu & Kết nối** (cấp quyền Thông báo khi app hỏi).

---

## Bước 4: Kịch bản kiểm thử trọn luồng (End-to-End)

1. Trên **Android Box APK**, bấm **Đăng ký tài xế (5 góc)** → nhập tên (vd: *Nguyễn Văn A*) → xoay nhẹ mặt để chụp 5 góc → kiểm tra trên **Web Điều Hành (Tab Quản lý tài xế)** thấy tài xế mới kèm vector `128-D L2` và ảnh đại diện xuất hiện ngay!
2. Đưa khuôn mặt đã đăng ký vào camera Android Box → hệ thống kiểm tra **Liveness**, định danh **MobileFaceNet INT8**, mở ca lái, khóa mục tiêu bằng **CSRT Tracker** → **Điện thoại Chủ xe rung & đổ chuông hiện thông báo Mở ca kèm ảnh chụp**, đồng thời **Web Điều Hành** cập nhật xe `ONLINE` và ca lái `ACTIVE`!
3. Đưa người chưa đăng ký (hoặc ảnh trên điện thoại) trước camera Android Box → sau **Voting 3/3**, Android Box đọc cảnh báo giọng nói tiếng Việt và đẩy cảnh báo đỏ (`UNKNOWN` / `GIẢ MẠO`) kèm ảnh chụp lên **Web Điều Hành** và **App Điện thoại Chủ xe**!
4. Trên **Web Điều Hành (Tab Cloud & Tham số AI)**, thử chỉnh ngưỡng `T_max` xuống `30 giây` → bấm **Đồng bộ cấu hình xuống các Android Box** để demo nhanh cảnh báo lái xe quá giờ!
5. Bấm **Tắt máy / Đóng ca** trên Android Box → ca lái chuyển `CLOSED` trên Web Điều Hành và có thể bấm **Xuất CSV ca lái** để làm báo cáo.
