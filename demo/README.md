# Demo Thời Gian Thực: MobileFaceNet (CNN) + CSRT Tracker (Laptop Webcam)

Bản demo chạy hoàn toàn **Local (Offline)** bằng webcam laptop để mô phỏng đầy đủ luồng xử lý của đồ án:
- **PA 1:** Giảm độ phân giải khung hình xuống `640×360` cho **OpenCV CSRT Tracker** + mô hình nhận diện **MobileFaceNet/SFace (ONNX)** + phát hiện khuôn mặt **YuNet (5 Landmarks)**.
- **PA 3:** Kiểm tra thực thể sống (**Liveness Detection**) phát hiện ảnh in / màn hình điện thoại trước khi định danh.
- **PA 4:** **Multi-frame Voting ($k = 3$)** + **Cooldown** chống spam trước khi gửi thông báo đẩy kèm ảnh chụp sang khung mô phỏng **App Chủ Phương Tiện**.
- **Lưu trữ Offline-first:** Toàn bộ Embeddings tài xế (128-D chuẩn hóa L2), lịch sử ca lái và log thông báo lưu trong `data/drivers.db` (SQLite).

## Cách chạy nhanh (1-Click)
1. **Chế độ Web UI (Khuyên dùng — có mô phỏng màn hình Android Box + App Điện thoại Chủ xe):**
   - Nháy đúp `run_demo.bat` (hoặc chạy `.venv\Scripts\python.exe app.py`).
   - Trình duyệt tự mở `http://127.0.0.1:5000`.
2. **Chế độ cửa sổ OpenCV thuần (`cv2.imshow`):**
   - Nháy đúp `run_cli_demo.bat` (phím tắt: `E` đăng ký tài xế, `C` đóng ca, `L` bật/tắt Liveness, `Q` thoát).

## Kịch bản kiểm thử demo (gợi ý trình diễn trước hội đồng)
1. **Kiểm thử người lạ (`UNKNOWN`):** Trước khi đăng ký, đưa mặt vào camera → sau 3 lần quét nhất quán (`Voting 3/3`), App Chủ Phương Tiện bên phải lập tức nhận cảnh báo đỏ kèm ảnh chụp.
2. **Đăng ký tài xế (Enrollment):** Nhập họ tên (vd: *Nguyễn Văn A*) → bấm **Chụp 5 góc** → xoay nhẹ mặt trái/phải → hệ thống tính **Mean Embedding L2** và lưu SQLite.
3. **Định danh & CSRT Tracking:** Nhìn vào camera → MobileFaceNet định danh thành công, mở ca lái (**Check-in**), gửi thông báo xanh về App Chủ xe, và chuyển sang **CSRT Tracker** (quan sát chỉ số *Giảm tải CNN nhờ CSRT* tăng lên >90%!).
4. **Kiểm thử Giả mạo (PA 3 — Liveness):** Đưa ảnh khuôn mặt trên điện thoại trước webcam → hệ thống đánh dấu `GIẢ MẠO` và đẩy cảnh báo kèm ảnh sang App Chủ xe.
5. **Kiểm thử Quá giờ lái ($T_{\max}$):** Kéo thanh `Quá giờ lái demo` về `20 s` → giữ mặt trong ca quá 20 giây để xem cảnh báo quá giờ bật lên và gửi về App Chủ xe.
6. **Kiểm thử Đóng ca (Check-out):** Bấm nút **Tắt máy / Đóng ca** ở góc trên phải → đóng ca trong SQLite và gửi tổng kết ca về App Chủ xe.
