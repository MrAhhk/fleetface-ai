# GIẢI THÍCH CHI TIẾT CÁC THUẬT TOÁN TRONG DỰ ÁN FLEETFACE AI

Tài liệu này tổng hợp và giải thích dễ hiểu nhưng đầy đủ nền tảng toán học, luồng xử lý và ánh xạ trực tiếp tới mã nguồn cho **từng thuật toán** được áp dụng trong dự án **FleetFace AI — Định danh Tài xế & Giám sát Ca lái Thời gian thực**.

---

## Mục lục nhanh

1. [Tổng quan Pipeline Detect – Recognize – Track (PA 1)](#1-tổng-quan-pipeline-detect--recognize--track-pa-1)
2. [Phát hiện & Căn chỉnh khuôn mặt (YuNet & ML Kit + Affine 112×112)](#2-phát-hiện--căn-chỉnh-khuôn-mặt-face-detection--alignment)
3. [Trích xuất đặc trưng MobileFaceNet / SFace & Lượng tử hóa INT8](#3-trích-xuất-đặc-trưng-mobilefacenet--sface-và-lượng-tử-hóa-int8)
4. [Chuẩn hóa L2, Mean Embedding (5 góc) & So khớp Cosine Similarity](#4-chuẩn-hóa-l2-mean-embedding-5-góc--so-khớp-cosine-similarity)
5. [Thuật toán theo dõi khuôn mặt CSRT Tracker (640×360)](#5-thuật-toán-theo-dõi-khuôn-mặt-csrt-tracker-640x360)
6. [Chống giả mạo khuôn mặt — Liveness Detection (PA 3)](#6-chống-giả-mạo-khuôn-mặt--liveness-detection-pa-3)
7. [Lọc nhiễu Multi-frame Voting (k=3) & Dual Cooldown (PA 4)](#7-lọc-nhiễu-multi-frame-voting-k3--dual-cooldown-pa-4)
8. [Máy trạng thái ca lái (Shift State Machine), ACC/GPS & Offline-First SQLite](#8-máy-trạng-thái-ca-lái-shift-state-machine-accgps--offline-first-sqlite)
9. [Gợi ý trả lời nhanh các câu hỏi hay gặp khi bảo vệ](#9-gợi-ý-trả-lời-nhanh-khi-hội-đồng-hỏi-vấn-đáp)

---

## 1. Tổng quan Pipeline Detect – Recognize – Track (PA 1)

### Bài toán đặt ra
Nếu chạy mạng CNN nhận diện khuôn mặt trên **mọi khung hình** (30 FPS) trên thiết bị biên (Android Box hoặc CPU Laptop), CPU sẽ nhanh chóng đạt 90–100%, gây giật hình và quá nhiệt.

### Ý tưởng giải thuật
Thay vì nhận diện liên tục ở mọi khung hình, hệ thống chia vòng lặp xử lý thành **2 nhánh điều kiện**:

- **Bước tiền xử lý:** Giảm kích thước khung hình đầu vào về **`640 × 360`** (`cv2.resize(..., INTER_AREA)` trên Demo và `Bitmap.createScaledBitmap(..., 640, 360)` trên Android Box).
- **Nhánh 1 — Luồng theo dõi nhanh (Fast Tracking Path):**
  - Điều kiện chạy: `is_tracking == True` **và** `frame_cnt < N` (mặc định `N = 45` khung hình).
  - Chỉ gọi **CSRT Tracker** để cập nhật vị trí khuôn mặt (`bbox`), **bỏ qua hoàn toàn mạng CNN**.
  - Giữ nguyên định danh tài xế đang lái, cộng dồn thời lượng ca và kiểm tra ngưỡng quá giờ `T_max`.
- **Nhánh 2 — Luồng AI định danh & tái xác thực (AI Re-ID Path):**
  - Điều kiện chạy: Khi chưa khóa mục tiêu, khi CSRT báo mất dấu (`ok == False`), hoặc khi đủ chu kỳ `frame_cnt >= N`.
  - Chạy lần lượt: `Phát hiện khuôn mặt` → `Liveness (PA 3)` → `Căn chỉnh 112×112` → `MobileFaceNet INT8` → `Cosine Similarity` → `Voting k=3 (PA 4)` → `Khởi tạo lại CSRT`.

**Hiệu quả:** Trong 45 khung hình, chỉ có **1 khung** chạy CNN và **44 khung** chạy CSRT → giảm tải suy luận CNN **trên 90%** (`~97.8%` lý thuyết khi bám ổn định).

- **Vị trí mã nguồn:** `demo/core/engine.py` (`_process_frame`), `android-system/app-android-box/.../MainActivity.kt` (`processFramePipeline`).

---

## 2. Phát hiện & Căn chỉnh khuôn mặt (Face Detection & Alignment)

### 2.1. Phát hiện khuôn mặt (Face Detector)
Hệ thống dùng bộ phát hiện siêu nhẹ phù hợp với từng nền tảng, đều trả về **Bounding Box** `(x, y, w, h)` và **5 điểm mốc khuôn mặt (5 Landmarks)**: mắt trái, mắt phải, chóp mũi, khóe miệng trái, khóe miệng phải.

- **Bản Demo Web (`demo/core/engine.py`):** Dùng **YuNet** (`face_detection_yunet_2023mar.onnx`, dung lượng chỉ **0.22 MB**) qua `cv2.FaceDetectorYN.create(...)` với `score_threshold = 0.72`, `nms_threshold = 0.3`.
- **Ứng dụng Android Box (`MainActivity.kt`):** Dùng **Google ML Kit Face Detection (Bundled Offline)** không cần Google Play Services, bật cả `LANDMARK_MODE_ALL` và `CLASSIFICATION_MODE_ALL` (để lấy xác suất mở mắt cho Liveness).
- Khi có nhiều khuôn mặt trong cabin, hệ thống luôn chọn **khuôn mặt có diện tích lớn nhất** (người ngồi trực tiếp trước camera ở vị trí tài xế).

### 2.2. Căn chỉnh khuôn mặt (Face Alignment — 112×112)
Mạng nhận diện khuôn mặt rất nhạy với độ nghiêng đầu. Do đó trước khi trích xuất đặc trưng:
1. Từ tọa độ hai mắt $(x_L, y_L)$ và $(x_R, y_R)$, tính góc nghiêng đầu:
   $$\theta = \text{atan2}(y_R - y_L,\; x_R - x_L)$$
2. Xoay ngược một góc $-\theta$ (phép biến đổi Affine) để đưa trục hai mắt về nằm ngang.
3. Cắt và đưa về kích thước chuẩn **`112 × 112`** pixel (`recognizer.alignCrop` trên Python và `alignAndCropFace` trên Kotlin).

---

## 3. Trích xuất đặc trưng MobileFaceNet / SFace và Lượng tử hóa INT8

### 3.1. Kiến trúc mạng nhẹ MobileFaceNet / SFace
Thay vì dùng mạng nặng như ResNet-50 (~166 MB), dự án sử dụng kiến trúc họ **MobileFaceNet** huấn luyện với hàm mất mát góc biên **SFace** (Sigmoid-Constrained Hypersphere Loss), nổi bật ở 3 thành phần:
1. **Depthwise Separable Convolution:** Tách tích chập thường thành tích chập theo từng kênh độc lập (Depthwise $3\times 3$) và tích chập điểm (Pointwise $1\times 1$), giảm **8–9 lần** số phép tính FLOPs.
2. **Inverted Residual Bottleneck:** Mở rộng kênh → trích xuất đặc trưng không gian với hàm kích hoạt PReLU → nén kênh kèm kết nối tắt (Shortcut) giữ luồng gradient.
3. **Linear Global Depthwise Convolution (GDConv):** Thay thế Global Average Pooling (vốn đánh đồng mọi vùng ảnh) bằng lớp tích chập toàn cục có trọng số học được khác nhau cho vùng mắt, mũi, gò má so với rìa ảnh.

Đầu vào là ảnh khuôn mặt căn chỉnh `112×112×3`, đầu ra là một **Vector đặc trưng 128 chiều (128-D Embedding)**.

### 3.2. Lượng tử hóa INT8 (Post-Training Quantization)
- Trọng số mô hình được nén từ số thực 32-bit (**FP32**, `36.90 MB`) xuống số nguyên 8-bit (**INT8**, `9.44 MB`), giảm **~74.4% dung lượng** và băng thông bộ nhớ RAM.
- **Trên Demo Web (`demo/core/engine.py`):** Nạp trực tiếp `demo/models/face_recognition_sface_2021dec_int8.onnx` (`9.44 MB`).
- **Trên Android Box (`MobileFaceNetEmbedder.kt`):** Nạp `assets/mobilefacenet_int8.onnx` (`9.44 MB`, cùng mô hình INT8) chạy qua **ONNX Runtime Mobile** (4 luồng CPU + tăng tốc phần cứng **Android NNAPI**, tự động fallback về CPU INT8 nếu phần cứng cũ không hỗ trợ).

---

## 4. Chuẩn hóa L2, Mean Embedding (5 góc) & So khớp Cosine Similarity

### 4.1. Chuẩn hóa vector theo chuẩn Euclid L2
Mọi vector 128 chiều $\mathbf{e} \in \mathbb{R}^{128}$ đều được đưa về mặt cầu đơn vị (độ dài bằng 1):
$$\hat{\mathbf{e}} = \frac{\mathbf{e}}{\|\mathbf{e}\|_2} = \frac{\mathbf{e}}{\sqrt{\sum_{j=1}^{128} e_j^2}}$$

### 4.2. Đăng ký tài xế đa góc (Multi-angle Enrollment, $K = 5$)
Nếu chỉ đăng ký 1 ảnh duy nhất, khi tài xế nghiêng mặt nhẹ hoặc đổi ánh sáng trong cabin độ tương đồng sẽ giảm mạnh. Do đó hệ thống chụp liên tiếp **$K = 5$ góc mặt** (mỗi mẫu cách nhau tối thiểu `0.45s`), tính trung bình cộng rồi chuẩn hóa L2 lại để tạo vector đại diện $\mathbf{e}_{\text{ref}}$:
$$\mathbf{e}_{\text{mean}} = \frac{1}{K}\sum_{i=1}^{K} \hat{\mathbf{e}}_i \quad \Longrightarrow \quad \mathbf{e}_{\text{ref}} = \frac{\mathbf{e}_{\text{mean}}}{\|\mathbf{e}_{\text{mean}}\|_2}$$

### 4.3. So khớp Cosine Similarity
Vì cả hai vector $\hat{\mathbf{e}}_{\text{curr}}$ và $\mathbf{e}_{\text{ref}, i}$ đều có chuẩn bằng 1, độ tương đồng Cosine rút gọn thành phép **tích vô hướng** cực nhanh:
$$S(\hat{\mathbf{e}}_{\text{curr}}, \mathbf{e}_{\text{ref}, i}) = \hat{\mathbf{e}}_{\text{curr}} \cdot \mathbf{e}_{\text{ref}, i} = \sum_{j=1}^{128} \hat{e}_{\text{curr}, j} \cdot e_{\text{ref}, i, j} \in [-1, 1]$$

- Tìm giá trị lớn nhất $S_{\max} = \max_i S(\hat{\mathbf{e}}_{\text{curr}}, \mathbf{e}_{\text{ref}, i})$ trong toàn bộ danh sách tài xế lưu ở SQLite.
- Nếu $S_{\max} \ge \tau$ (ngưỡng mặc định **`τ = 0.40`**) → xác nhận tài xế tương ứng.
- Nếu $S_{\max} < \tau$ → gán nhãn **`UNKNOWN`** (người lạ / chưa đăng ký).

---

## 5. Thuật toán theo dõi khuôn mặt CSRT Tracker (640×360)

### Nguyên lý của CSRT (Channel and Spatial Reliability Tracker)
CSRT là bộ lọc tương quan phân biệt (Discriminative Correlation Filter) nổi trội hơn MOSSE/KCF nhờ 2 cơ chế:
1. **Bản đồ độ tin cậy không gian (Spatial Reliability Mask):** Gán trọng số cao cho vùng lõi khuôn mặt, giảm trọng số ở 4 góc nền xung quanh → không bị "trôi" sang nền cabin khi xe rung lắc hoặc tài xế xoay nhẹ đầu.
2. **Trọng số tin cậy theo kênh (Channel Reliability Weights):** Kết hợp nhiều kênh đặc trưng (HOG, Color Names, cường độ sáng & gradient) và tự đánh giá kênh nào phân biệt rõ nhất với nền.

### Cài đặt thực tế trên 2 nền tảng
- **Trên Demo Web (`demo/core/engine.py`):** Dùng trực tiếp **OpenCV CSRT Tracker** (`cv2.TrackerCSRT_create()`) trên khung hình `640×360`.
- **Trên Android Box (`CsrtFaceTracker.kt`):** Cài đặt thuật toán **lấy cảm hứng từ CSRT (CSRT-inspired)** bằng Kotlin thuần để chạy `< 5 ms/frame` trên CPU ARM mà không gặp lỗi tương thích NDK:
  - Tạo mặt nạ trọng số hình elip kích thước `24×24` ưu tiên tâm khuôn mặt.
  - Trích xuất 2 kênh đặc trưng: độ sáng chuẩn hóa (**Luminance**) và độ lớn biên (**Gradient ngang + dọc**).
  - Tính tương quan có trọng số (`weightedNcc`): $\text{Score} = 0.62 \cdot \text{NCC}_{\text{luma}} + 0.38 \cdot \text{NCC}_{\text{grad}}$.
  - Tìm kiếm dịch chuyển 2 giai đoạn **Coarse-to-Fine** (thô trước rồi tinh chỉnh).
  - Ngưỡng phát hiện mất dấu: nếu $\text{Score} < 0.56$ → trả về mất dấu và kích hoạt tái phát hiện ngay.
  - Cập nhật mẫu thích nghi theo hệ số học $\eta = 0.06$:
    $$T_{\text{new}} = (1 - \eta)\,T_{\text{old}} + \eta\,T_{\text{curr}}$$

---

## 6. Chống giả mạo khuôn mặt — Liveness Detection (PA 3)

### Mục tiêu
Ngăn kẻ gian dùng **ảnh in giấy** hoặc **mở ảnh/video trên màn hình điện thoại** giơ trước camera để mở ca hộ, nhưng không dùng thêm mạng CNN nặng làm chậm thiết bị biên.

### 6.1. Công thức trên Demo Web (`demo/core/liveness.py` — 4 tín hiệu, ROI 112×112)
$$S_{\text{live}} = 0.35 \cdot S_{\text{texture}} + 0.30 \cdot S_{\text{color}} + 0.20 \cdot S_{\text{moire}} + 0.15 \cdot S_{\text{motion}}$$

1. **Độ nét vi cấu trúc da — Laplacian Variance (`35%`):**
   - Tính phương sai toán tử Laplacian trên ảnh xám $\text{Var}(\nabla^2 I)$.
   - Ảnh in mờ có phương sai quá thấp (`< 18`) → điểm thấp; ảnh màn hình bị sắc gắt lưới pixel (`> 650`) → bị trừ điểm; da người thật nằm trong vùng tự nhiên (`18..650`).
2. **Phân tích chói sáng gương & sắc độ da — HSV + YCrCb (`30%`):**
   - Đếm tỷ lệ điểm ảnh chói sáng đặc trưng của màn hình phát sáng (`V > 245` và `S < 28` trong HSV).
   - Đo độ phong phú sắc độ da `std(Cr) + std(Cb)` trong không gian màu YCrCb.
   - Kết hợp: $S_{\text{color}} = \text{chroma\_richness} \times (1 - \min(0.85,\; 4.5 \times \text{glare\_ratio}))$.
3. **Phát hiện vân màn hình bằng Biến đổi Fourier 2D — FFT Moiré (`20%`):**
   - Biến đổi Fourier 2D `np.fft.fft2(gray)`, dịch tâm và lấy phổ biên độ log $\log(1 + |F|)$.
   - Tính tỷ số năng lượng dải tần cao (bán kính `32–52 px`) chia cho dải tần trung bình (`8–32 px`).
   - Màn hình điện thoại tạo vân sọc Moiré làm tỷ số này vượt `0.88` → giảm mạnh điểm `moire_score`.
4. **Vi chuyển động tương đối của 5 điểm mốc khuôn mặt (`15%`):**
   - Chuẩn hóa tọa độ 5 điểm mốc (mắt, mũi, miệng) tương đối theo khung bao `bbox` để kẻ gian lắc bức ảnh cứng sang trái/phải cũng không đánh lừa được.
   - Tính độ lệch chuẩn qua cửa sổ 8 khung hình gần nhất: ảnh tĩnh hoàn toàn có `rel_std < 0.0025` → bị đánh điểm thấp (`0.35`).

### 6.2. Công thức trên Android Box (`LivenessChecker.kt` — 3 tín hiệu, ROI 64×64)
$$S_{\text{live}} = 0.40 \cdot S_{\text{texture}}(\text{Laplacian}) + 0.35 \cdot S_{\text{color}}(\text{HSV/YCrCb}) + 0.25 \cdot S_{\text{eye}}(\text{ML Kit Blink})$$

Thay vì tính FFT trên CPU ARM, Android Box tận dụng trực tiếp xác suất mở mắt trái/phải từ **ML Kit** lưu trong hàng đợi 10 khung gần nhất để phát hiện biên độ chớp mắt (`span >= 0.18` → `1.0`, mắt đứng yên hoàn toàn → `0.55`).

**Quyết định:** Nếu $S_{\text{live}} \ge 0.45$ → **Người thật (LIVE)**; ngược lại → đưa vào Voting gán nhãn **`SPOOFING`**.

---

## 7. Lọc nhiễu Multi-frame Voting (k=3) & Dual Cooldown (PA 4)

### 7.1. Biểu quyết đa khung hình — Multi-frame Voting (`k = 3`)
- Duy trì bộ đệm cửa sổ trượt `vote_buffer` có kích thước tối đa `k` (mặc định **`k = 3`**).
- Mỗi lần nhánh AI trả về kết quả (`DRIVER:<id>`, `UNKNOWN`, hoặc `SPOOFING`), đẩy nhãn vào `vote_buffer`.
- **Điều kiện chốt sự kiện:** Cả `k = 3` phần tử gần nhất trong bộ đệm **trùng khớp 100% cùng một nhãn**.
- **Tác dụng:** Loại bỏ hoàn toàn hiện tượng nhấp nháy/báo động giả khi 1 khung hình bị nhòe do xe qua ổ gà hoặc lóa đèn ngược chiều.

### 7.2. Chống spam thông báo — Dual Cooldown
Lưu mốc thời gian gửi gần nhất theo từng loại sự kiện (`last_notify_ts[event_key]`):
- **Sự kiện thường** (`CHECK_IN`, `DRIVER_SWITCH`, `UNKNOWN`, `SPOOFING`, `DRIVER_MISSING`): dùng `cooldown_sec` (mặc định **`30 giây`**, chỉnh được `10–60 giây`).
- **Sự kiện quá giờ lái (`OVERTIME`)**: dùng `overtime_cooldown_sec` riêng (mặc định **`300 giây = 5 phút`**, chỉnh được `30–600 giây` khi demo), đúng theo thiết kế chống làm phiền điện thoại chủ xe.

---

## 8. Máy trạng thái ca lái (Shift State Machine), ACC/GPS & Offline-First SQLite

### 8.1. Máy trạng thái ca lái
Hệ thống quản lý vòng đời ca lái theo 5 trạng thái chính:
1. **`IDLE` (Chờ mở ca):** Chưa có ca lái hoạt động. Khi nhận diện tài xế hợp lệ qua Voting `3/3` → mở ca (`CHECK_IN`), lưu snapshot + GPS, khởi động đồng hồ đếm giờ.
2. **`ACTIVE` (Đang lái):** Bám sát bằng CSRT, cộng dồn `shift_duration_sec`.
   - Nếu `shift_duration_sec > T_max` → cảnh báo **`OVERTIME`**.
   - Nếu không thấy mặt liên tục `miss_cnt >= M_max` (mặc định `90` khung) → cảnh báo **`DRIVER_MISSING`** (rời vị trí lái).
3. **`DRIVER_SWITCH` (Đổi tài xế giữa ca):** Đến chu kỳ tái xác thực `N`, nếu phát hiện một tài xế hợp lệ khác (`id_new != id_old`) qua Voting `3/3` → tự động đóng ca cũ (`close_reason = DRIVER_SWITCH`) và mở ngay ca mới cho tài xế mới.
4. **`ACC_OFF` / `CHECK_OUT` (Đóng ca):** Khi có tín hiệu tắt khóa điện **ACC OFF** hoặc bấm nút Đóng ca → tự động kết thúc ca hiện tại, ghi tổng thời lượng, tọa độ GPS và chuyển về trạng thái chờ.

### 8.2. Kiến trúc Offline-First SQLite & Tự động xuất file `.sql`
- Toàn bộ hồ sơ tài xế (`drivers`), lịch sử ca lái (`shifts`), thông báo (`notifications`), cấu hình (`settings`) và hàng đợi đồng bộ (`sync_queue`) được lưu cục bộ trong SQLite (`demo/data/drivers.db` và `android_box_local.db`).
- Khi mất mạng / không có Cloud Relay, sự kiện được đưa vào bảng `sync_queue` để không mất dữ liệu; trên bản Demo Web còn tự động đồng bộ xuất ra file **`demo/data/fleetface_demo.sql`** và **`demo/data/schema.sql`** để mở xem trực tiếp bất kỳ lúc nào.

---

## 9. Gợi ý trả lời nhanh khi Hội đồng hỏi vấn đáp

- **Hỏi: Tại sao dùng MobileFaceNet/SFace INT8 thay vì ArcFace ResNet-50?**
  > *Đáp:* ResNet-50 nặng ~166 MB và tốn >250 ms/frame trên CPU ARM khiến Android Box giật và nóng máy. Bản MobileFaceNet/SFace lượng tử hóa INT8 giảm 74.4% dung lượng (36.9 MB → 9.44 MB), vector đầu ra 128-D gọn nhẹ, chạy mượt trên thiết bị biên mà vẫn giữ độ chính xác cao khi kết hợp đăng ký 5 góc Mean Embedding.
- **Hỏi: Tại sao phải kết hợp CSRT Tracker mà không chạy nhận diện ở mọi khung hình?**
  > *Đáp:* Ở 30 FPS, khuôn mặt tài xế thay đổi rất ít giữa các khung hình kế tiếp. Dùng CSRT trên ảnh `640×360` để bám giữa các chu kỳ `N = 45` khung giúp giảm hơn 90% số lần gọi CNN. CSRT có mặt nạ độ tin cậy không gian (Spatial Reliability Mask) nên bám chắc khi xe rung lắc hơn MOSSE/KCF.
- **Hỏi: Nếu tài xế đổi người giữa đường trong lúc CSRT đang bám thì sao?**
  > *Đáp:* Nhờ cơ chế tái xác thực định kỳ mỗi `N = 45` khung (~1.5–2 giây) hoặc ngay khi CSRT báo mất dấu (khi người cũ đứng dậy rời ghế), hệ thống bắt buộc chạy lại MobileFaceNet + Liveness + Voting `k = 3`, lập tức phát hiện `DRIVER_SWITCH` hoặc `UNKNOWN`.
- **Hỏi: Tại sao Liveness không dùng một mạng CNN chống giả mạo riêng?**
  > *Đáp:* Chạy thêm CNN thứ hai sẽ tăng gánh nặng CPU/RAM trên Android Box không GPU rời. Tổ hợp nhẹ PA 3 (Laplacian + HSV/YCrCb + FFT Moiré / ML Kit Eye-Open) xử lý chỉ vài mili-giây nhưng vẫn bắt tốt các kịch bản phổ biến là ảnh in mờ và màn hình điện thoại bị chói/có vân lưới điểm ảnh.
