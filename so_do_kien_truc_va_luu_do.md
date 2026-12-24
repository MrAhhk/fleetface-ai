# Sơ Đồ Kiến Trúc, Lưu Đồ Giải Thuật & Đánh Giá Giải Pháp

**Đề tài:** *Nghiên cứu giải pháp nhận diện khuôn mặt dựa trên mô hình MobileFaceNet (CNN) trong định danh tài xế và giám sát ca lái thời gian thực trên thiết bị Android Box bằng thuật toán CSRT Tracker*

> **Các cải tiến đã tích hợp trong phiên bản này:**
> - **Tối ưu hiệu năng biên (PA 1):** Giảm độ phân giải khung hình xuống `640×360` cho CSRT Tracker + lượng tử hóa **MobileFaceNet FP16/INT8** chạy qua **TFLite + NNAPI**.
> - **Chống giả mạo khuôn mặt (PA 3):** Bổ sung **Liveness Detection nhẹ** (chớp mắt EAR từ Landmarks / MiniFASNet) nhằm ngăn chặn gian lận bằng ảnh in hoặc màn hình điện thoại.
> - **Lọc nhiễu & chống spam cảnh báo (PA 4):** Áp dụng **Multi-frame Voting ($k = 3$ lần liên tiếp) + Cooldown** trước khi xác nhận sự kiện và gửi thông báo đẩy (FCM) về **App điện thoại của chủ phương tiện**.

---

## 1. Sơ Đồ Kiến Trúc Hệ Thống (System Architecture)

> File vector chèn trực tiếp vào báo cáo Word: `so_do_kien_truc.svg`

### 1.1. Sơ đồ kiến trúc (Mermaid)

```mermaid
flowchart TB
    subgraph ANDROID["THIẾT BỊ BIÊN: ANDROID BOX (TFLite FP16/INT8 — CPU / GPU / NNAPI)"]
        direction TB

        subgraph L1["1. Tầng Thu nhận dữ liệu & Tối ưu khung hình (Input & Resize)"]
            CAM["Camera Cabin (USB UVC)<br/>Luồng video 30 FPS"]
            GRAB["Giải mã & Giảm độ phân giải<br/>YUV → RGB, Resize 640×360 (Tối ưu CPU)"]
            SIG["Tín hiệu xe (ACC / GPS / Clock)<br/>Kích hoạt ca lái & mốc thời gian"]
            CAM --> GRAB
        end

        subgraph L2["2. Tầng Phát hiện khuôn mặt, Liveness Detection & Điều phối"]
            DET["Phát hiện khuôn mặt<br/>MTCNN / RetinaFace / YuNet (5 mốc)"]
            LIVE["Liveness Check & Căn chỉnh<br/>Chớp mắt EAR / MiniFASNet + Align 112×112"]
            FAST["Luồng nhanh (Fast Tracking Path)<br/>Khung 640×360 → CSRT (bỏ qua CNN)"]
            DET --> LIVE
        end

        subgraph L3["3. Tầng Lõi AI: MobileFaceNet (FP16/INT8) & CSRT Tracker"]
            subgraph MFN["Nhánh Định danh — MobileFaceNet (TFLite FP16/INT8 + NNAPI)"]
                CNN["MobileFaceNet (FP16 / INT8)<br/>Depthwise Conv + Linear GDConv"]
                EMB["Face Embedding Vector<br/>128-D / 512-D (Chuẩn hóa L2)"]
                COS["So khớp Cosine Similarity (Khi đạt Liveness)<br/>Max(Sim) ≥ Ngưỡng τ → Driver ID / Unknown"]
                CNN --> EMB --> COS
            end

            subgraph TRK["Nhánh Theo dõi — OpenCV CSRT Tracker (640×360)"]
                CSRT["Bộ lọc tương quan CSRT<br/>Channel & Spatial Reliability (Scale nhẹ)"]
                REID["Kiểm soát mất dấu & Tái xác thực<br/>Định kỳ mỗi N frame hoặc Tracking Lost"]
                CSRT --> REID
            end

            COS -- "Init (BBox + ID)" --> CSRT
            REID -. "Yêu cầu tái xác thực" .-> COS
        end

        subgraph L4["4. Tầng Quản lý ca lái, Lọc nhiễu (Voting) & Chống spam"]
            FSM["Máy trạng thái ca lái<br/>Check-in → Active → Đổi tài → Check-out"]
            VOTE["Lọc nhiễu Voting & Debounce<br/>Xác nhận sau k=3 lần liên tiếp + Cooldown / Quá giờ"]
            LOG["Bộ ghi nhật ký & Tạo sự kiện sạch<br/>Driver ID, Timestamp, GPS, Ảnh minh chứng"]
            FSM --> VOTE --> LOG
        end

        subgraph L5["5. Tầng Lưu trữ cục bộ, Hiển thị & Đồng bộ"]
            SQL["CSDL Cục bộ (SQLite / Room)<br/>Embeddings tài xế & Hàng đợi Log Offline"]
            UI["Giao diện Android Box (UI)<br/>Camera Preview, BBox CSRT, Tên, Liveness, Thời lượng, TTS"]
            SYNC["Dịch vụ Đồng bộ nền (Sync Worker)<br/>Đẩy sự kiện đã lọc Voting & Tải Embeddings (4G/Wi-Fi)"]
        end

        GRAB -- "Chưa track / Tái xác thực" --> DET
        GRAB -. "Đang theo dõi CSRT" .-> FAST
        LIVE -- "Đạt Liveness (Thật)" --> CNN
        FAST --> CSRT
        COS --> FSM
        REID --> VOTE
        SIG -. "Tín hiệu ACC / Thời gian" .-> LOG
        FSM --> SQL
        VOTE --> UI
        LOG --> SYNC
        SYNC -. "Cập nhật Embeddings" .-> SQL
        SQL -. "Nạp Embeddings mẫu (Offline)" .-> COS
    end

    subgraph CLOUD["CLOUD & ỨNG DỤNG CHỦ PHƯƠNG TIỆN"]
        direction TB
        APP["App Mobile Chủ Phương Tiện<br/>Nhận thông báo đã lọc chống spam:<br/>Mở/Đổi ca, Giả mạo, Người lạ, Quá giờ + Ảnh"]
        DASH["Web Dashboard Quản trị<br/>Giám sát đội xe, thống kê giờ lái, báo cáo"]
        ENR["Module Đăng ký tài xế (Enrollment)<br/>Trích xuất Embeddings chuẩn & phân phối"]
        CDB["CSDL Trung tâm & Push Service<br/>Kho Embeddings, Log, Ảnh (S3) & FCM / APNs"]
        GW["API / MQTT Gateway<br/>HTTPS / TLS RESTful API"]

        GW <--> CDB <--> ENR --> DASH
        CDB == "Thông báo đẩy (FCM / Push Notification)" ==> APP
    end

    SYNC <== "Đồng bộ 2 chiều (4G / Wi-Fi)" ==> GW
```

### 1.2. Thuyết minh các tầng kiến trúc

1. **Tầng Thu nhận dữ liệu & Tối ưu khung hình (Input & Resize):**
   - Camera cabin (USB UVC) thu luồng video liên tục 25–30 FPS.
   - Khung hình được chuyển đổi không gian màu `YUV → RGB` và **giảm độ phân giải xuống `640×360` (hoặc `480×360`)** trước khi đưa vào Face Detector và CSRT Tracker, giúp giảm mạnh tải CPU trên các thiết bị Android Box cấu hình trung bình.
   - Tín hiệu xe (ACC/Ignition, GPS, đồng hồ hệ thống) kích hoạt/đóng ca lái tự động và gắn mốc thời gian chính xác cho nhật ký.

2. **Tầng Phát hiện khuôn mặt, Chống giả mạo (Liveness) & Điều phối khung hình:**
   - Áp dụng mô hình **Detect–Recognize–Track**: khi chưa khóa mục tiêu hoặc đến chu kỳ tái xác thực (mỗi $N$ khung hình), khung hình đi qua bộ phát hiện khuôn mặt nhẹ (MTCNN / RetinaFace / YuNet) để lấy `Bounding Box` và 5 điểm mốc khuôn mặt.
   - **Kiểm tra thực thể sống (Liveness Detection):** Thực hiện kiểm tra chớp mắt qua tỷ lệ mở mắt (**EAR — Eye Aspect Ratio**) hoặc mô hình chống giả mạo siêu nhẹ (**MiniFASNet**) để loại bỏ các trường hợp gian lận bằng ảnh in hoặc video trên màn hình điện thoại trước khi cho phép trích xuất đặc trưng.
   - Sau khi đạt Liveness, khuôn mặt được căn chỉnh Affine (`Face Alignment`), cắt chuẩn `112×112` và chuẩn hóa pixel về `[-1, 1]`. Khi CSRT đang bám ổn định, khung hình `640×360` đi thẳng qua **Luồng nhanh (Fast Tracking Path)**.

3. **Tầng Lõi AI — MobileFaceNet lượng tử hóa (FP16/INT8) & CSRT Tracker:**
   - **MobileFaceNet (CNN — TFLite FP16/INT8 + NNAPI):** Sử dụng các khối *Depthwise Separable Convolution*, *Inverted Residual Bottleneck* và lớp *Linear Global Depthwise Convolution (GDConv)*. Việc lượng tử hóa mô hình sang **FP16/INT8** và tăng tốc phần cứng qua **Android NNAPI** giúp giảm dung lượng mô hình và tăng tốc độ suy luận đáng kể trên Android Box. Đầu ra là vector đặc trưng khuôn mặt (**Embedding**) 128-D / 512-D chuẩn hóa L2:
     $$\hat{\mathbf{e}} = \frac{\mathbf{e}}{\|\mathbf{e}\|_2}$$
   - **So khớp định danh:** Tính độ tương đồng **Cosine Similarity** giữa vector hiện tại $\hat{\mathbf{e}}_{\text{curr}}$ và các vector đại diện $\hat{\mathbf{e}}_i$ trong SQLite:
     $$S(\hat{\mathbf{e}}_{\text{curr}}, \hat{\mathbf{e}}_i) = \hat{\mathbf{e}}_{\text{curr}} \cdot \hat{\mathbf{e}}_i = \cos(\theta_i)$$
     Nếu $\max_i S \ge \tau$, ứng viên định danh là `driver_id`; ngược lại là `Unknown`.
   - **CSRT Tracker (640×360):** Chạy trên khung hình đã giảm độ phân giải giúp vừa giữ được độ bám bền vững của bản đồ độ tin cậy không gian (*Spatial Reliability Map*) trước góc xoay đầu/rung lắc cabin, vừa đảm bảo tốc độ khung hình mượt trên Android Box.

4. **Tầng Quản lý ca lái, Lọc nhiễu (Multi-frame Voting) & Chống spam:**
   - **Multi-frame Voting ($k = 3$) & Debounce/Cooldown:** Mọi trạng thái quan trọng (*Mở ca mới, Đổi tài xế, Người lạ `Unknown`, Giả mạo `Spoofing`*) chỉ được xác nhận chính thức khi đạt **đủ $k = 3$ lần quét nhất quán liên tiếp** và đã qua khoảng thời gian nghỉ (**Cooldown $T_{\text{cool}}$**). Cơ chế này loại bỏ triệt để cảnh báo giả do rung mờ nhất thời và tránh spam thông báo tới điện thoại chủ xe.
   - Giám sát đầy đủ vòng đời ca lái: *Check-in → Active → Đổi tài → Cảnh báo quá giờ lái ($T_{\max}$) / Rời vị trí ($M_{\max}$) → Check-out*.

5. **Tầng Lưu trữ cục bộ, Hiển thị, Đồng bộ & App Chủ phương tiện:**
   - Lưu trữ cục bộ bằng **SQLite / Room** giúp Android Box nhận diện và cảnh báo **100% Offline** khi mất sóng 4G.
   - Giao diện Android hiển thị trực quan khung CSRT, tên tài xế, trạng thái Liveness, thời lượng ca lái và phát cảnh báo giọng nói (TTS).
   - Khi có kết nối 4G/Wi-Fi, dịch vụ đồng bộ đẩy sự kiện đã qua lọc Voting kèm ảnh chụp lên Máy chủ trung tâm; **Push Notification Service (FCM / APNs)** gửi ngay thông báo về **App điện thoại của chủ phương tiện**.

---

## 2. Lưu Đồ Giải Thuật Thời Gian Thực (Real-time Algorithm Flowchart)

> File vector chèn trực tiếp vào báo cáo Word: `luu_do_giai_thuat.svg`

### 2.1. Lưu đồ giải thuật tổng thể (Mermaid)

```mermaid
flowchart TD
    START(["BẮT ĐẦU"])
    INIT["Khởi tạo hệ thống tối ưu biên trên Android Box<br/>• Tải MobileFaceNet (TFLite FP16/INT8 + NNAPI) & Liveness Model<br/>• Nạp CSDL Embeddings từ SQLite, mở Camera Cabin<br/>• is_tracking=False, frame_cnt=0, miss_cnt=0, vote_buf=[], last_notify=0"]
    READ[/"Đọc khung hình Camera Cabin & Resize 640×360<br/>(Giảm tải CPU cho CSRT Tracker & Face Detector)"/]
    D_STOP{"Tắt máy (ACC OFF)<br/>hoặc Dừng hệ thống?"}
    SHUT["Đóng ca lái hiện tại (Check-out)<br/>Lưu Log SQLite & gửi tổng kết ca về App chủ xe"]
    STOP(["KẾT THÚC"])

    D_TRK{"is_tracking == True<br/>và frame_cnt < N?"}

    %% Nhánh trái: CSRT Tracker
    P_CSRT["Cập nhật CSRT Tracker (640×360)<br/>success, bbox = CSRT.update(f_small)<br/>frame_cnt += 1"]
    D_CSRT_OK{"Theo dõi thành công<br/>(success == True)?"}
    P_LOST["Mất dấu khuôn mặt<br/>is_tracking = False<br/>miss_cnt += 1"]
    P_KEEP["Giữ nguyên định danh current_driver<br/>miss_cnt = 0<br/>Cập nhật thời gian lái liên tục"]
    D_TIME{"Thời gian lái liên tục<br/>> Ngưỡng quy định (T_max)?"}
    P_WARN_TIME["Cảnh báo quá giờ lái<br/>Loa / TTS + Kiểm Cooldown<br/>→ Bật cờ gửi App chủ xe"]

    %% Nhánh phải: Detect -> Liveness -> MobileFaceNet -> Voting
    P_DET["Phát hiện khuôn mặt & 5 điểm mốc<br/>(MTCNN / RetinaFace / YuNet → BBox)"]
    D_FACE{"Phát hiện thấy<br/>khuôn mặt?"}
    P_NOFACE["miss_cnt += 1<br/>Nếu miss_cnt > M_max:<br/>Cảnh báo rời ghế + Cooldown"]
    D_LIVE{"Đạt Liveness (Người thật)?<br/>(Chớp mắt EAR / MiniFASNet)"}
    P_SPOOF["Phát hiện GIẢ MẠO (Ảnh / Màn hình)<br/>Voting k=3 + Cooldown:<br/>Chụp ảnh + Log → Gửi App chủ xe"]
    P_CNN["Align (112×112) & MobileFaceNet (FP16/INT8)<br/>Suy luận NNAPI → Vector E_curr (L2 Norm)<br/>Tính Cosine Similarity với CSDL Embeddings"]
    D_SIM{"Max(Cosine Sim)<br/>≥ Ngưỡng τ?"}
    P_UNK["Gán nhãn: UNKNOWN<br/>Voting (k=3 lần liên tiếp) & Hết Cooldown:<br/>Lưu Log + Chụp ảnh gửi App chủ xe"]
    P_SHIFT["Lọc Voting (k=3) & Cập nhật ca lái (Shift Logic)<br/>• Đủ k=3 lần khớp: Mở ca / Đổi tài & Chụp ảnh<br/>• Kiểm Cooldown → Bật cờ gửi App chủ xe"]
    P_INIT_CSRT["Khởi tạo CSRT: CSRT.init(frame_640x360, bbox)<br/>is_tracking = True, frame_cnt = 0, miss_cnt = 0"]

    %% Đầu ra & Thông báo App Chủ xe & Vòng lặp
    OUT_UI[/"Hiển thị UI Android Box (BBox CSRT, Tên, Liveness, Thời lượng ca)<br/>Lưu SQLite cục bộ & Hàng đợi sự kiện đồng bộ"/]
    OUT_APP[/"Gửi thông báo về App Chủ phương tiện (4G/Wi-Fi → FCM)<br/>Tên tài xế, Ảnh quét, Trạng thái ca / Cảnh báo giả mạo"/]

    START --> INIT --> READ --> D_STOP
    D_STOP -- "Đúng" --> SHUT --> STOP
    D_STOP -- "Sai" --> D_TRK

    D_TRK -- "Đúng (Track)" --> P_CSRT --> D_CSRT_OK
    D_CSRT_OK -- "Sai (Mất dấu)" --> P_LOST --> P_DET
    D_CSRT_OK -- "Đúng" --> P_KEEP --> D_TIME
    D_TIME -- "Đúng" --> P_WARN_TIME --> OUT_UI
    D_TIME -- "Sai" --> OUT_UI

    D_TRK -- "Sai (Mới / Tái xác thực)" --> P_DET --> D_FACE
    D_FACE -- "Sai" --> P_NOFACE --> OUT_UI
    D_FACE -- "Đúng" --> D_LIVE
    D_LIVE -- "Sai (Giả mạo)" --> P_SPOOF --> OUT_UI
    D_LIVE -- "Đúng (Thật)" --> P_CNN --> D_SIM
    D_SIM -- "Sai" --> P_UNK --> OUT_UI
    D_SIM -- "Đúng" --> P_SHIFT --> P_INIT_CSRT --> OUT_UI

    OUT_UI -. "Đạt Voting & Hết Cooldown" .-> OUT_APP
    OUT_UI --> READ
    OUT_APP --> READ
```

### 2.2. Bảng tham số quan trọng trong giải thuật

| Tham số | Ý nghĩa | Giá trị gợi ý thực nghiệm |
| :--- | :--- | :--- |
| Kích thước khung CSRT | Độ phân giải khung hình resize trước khi đưa vào CSRT & Detector (PA 1) | `640×360` hoặc `480×360` |
| Định dạng mô hình | Lượng tử hóa MobileFaceNet trên Android Box (PA 1) | **TFLite FP16 / INT8** + **NNAPI Delegate** |
| Ngưỡng Liveness | Ngưỡng xác nhận người thật chống ảnh in/màn hình (PA 3) | `MiniFASNet score ≥ 0.8` hoặc `EAR blink < 0.22` |
| $\tau$ (`Threshold`) | Ngưỡng Cosine Similarity xác nhận cùng danh tính | `0.55 – 0.65` (tối ưu theo đường cong ROC/EER) |
| $N$ (`N_reverify`) | Chu kỳ khung hình tái xác thực bằng MobileFaceNet | `30 – 90` frames (1–3 giây ở 30 FPS) |
| $k$ (`Voting Window`) | Số lần nhận diện nhất quán liên tiếp để chốt sự kiện (PA 4) | `3` lần liên tiếp |
| $T_{\text{cool}}$ (`Cooldown`) | Thời gian nghỉ tối thiểu giữa 2 lần gửi Push cùng loại về App chủ xe (PA 4) | `30 – 60 giây` (cảnh báo quá giờ: `5 – 10 phút`) |
| $M_{\max}$ | Số khung hình liên tiếp không thấy khuôn mặt để cảnh báo rời vị trí | `150 – 450` frames (5–15 giây) |
| $T_{\max}$ | Ngưỡng thời gian lái xe liên tục tối đa trong 1 ca | `4 giờ` (có thể cấu hình ngắn hơn khi demo) |

---

## 3. Lưu Đồ Quy Trình Đăng Ký Khuôn Mặt Tài Xế (Enrollment Flow)

> File vector chèn trực tiếp vào báo cáo Word: `luu_do_dang_ky_tai_xe.svg`

```mermaid
flowchart LR
    S(["BẮT ĐẦU"])
    IN[/"Nhập hồ sơ tài xế (ID, Tên)<br/>& Chụp K ảnh đa góc (K = 5–10)"/]
    DET["Phát hiện khuôn mặt & 5 mốc<br/>Kiểm tra độ nét, ánh sáng, duy nhất 1 mặt"]
    Q{"Đạt chất lượng<br/>& đủ K ảnh?"}
    EXT["Căn chỉnh (112×112) & Trích xuất<br/>MobileFaceNet (CNN) → K vector E₁..E_K"]
    AVG["Tổng hợp Vector đại diện<br/>E_mean = (1/K) Σ E_i<br/>Chuẩn hóa L2: E_ref = E_mean / ||E_mean||₂"]
    DB["Lưu (Driver_ID, Tên, E_ref)<br/>vào SQLite Android Box & Server DB"]
    E(["KẾT THÚC"])

    S --> IN --> DET --> Q
    Q -- "Sai (Chụp bổ sung)" --> IN
    Q -- "Đúng" --> EXT --> AVG --> DB --> E
```

---

## 4. Đánh Giá Ưu Điểm, Nhược Điểm & Hướng Phát Triển

### 4.1. Ưu điểm nổi bật
- **Hiệu năng mượt trên Android Box phổ thông:** Nhờ kết hợp MobileFaceNet lượng tử hóa (**FP16/INT8 + NNAPI**), cơ chế **Detect–Recognize–Track** và giảm độ phân giải khung hình xuống `640×360` cho CSRT, hệ thống chạy ổn định thời gian thực mà không gây quá tải CPU hay quá nhiệt.
- **Bám sát khuôn mặt ổn định trong cabin:** CSRT sử dụng bản đồ độ tin cậy không gian và đặc trưng đa kênh (HOG + Color Names), bám chắc hơn KCF/MOSSE khi tài xế quay đầu nhẹ hoặc xe rung lắc.
- **An toàn cao, chống gian lận mở ca:** Tích hợp **Liveness Detection** giúp phát hiện và chặn đứng hành vi dùng ảnh in hoặc điện thoại giả mạo tài xế; tái xác thực định kỳ mỗi $N$ khung hình ngăn tráo người lái giữa ca.
- **Tin cậy, không spam cảnh báo & Offline-first:** **Multi-frame Voting ($k=3$) + Cooldown** lọc bỏ cảnh báo giả trước khi đẩy thông báo (FCM) kèm ảnh chụp về **App Chủ phương tiện**; CSDL SQLite đảm bảo hoạt động độc lập khi mất sóng 4G.

### 4.2. Hạn chế còn tồn tại & Hướng phát triển
- **Điều kiện thiếu sáng ban đêm / ngược sáng mạnh:** Camera USB thường vẫn chịu ảnh hưởng khi cabin tối hoặc ngược nắng; có thể mở rộng nâng cấp sang **Camera hồng ngoại (IR)** kết hợp cân bằng sáng cục bộ (CLAHE).
- **Che khuất nặng (khẩu trang, kính râm dày) và góc quay lớn ($> 45^\circ$):** Độ tương đồng Cosine Similarity có thể giảm; hướng phát triển là huấn luyện/tinh chỉnh thêm dữ liệu khuôn mặt có che khuất (*Masked Face Recognition*).
- **Quy mô đội xe cực lớn:** Khi số lượng tài xế vượt ngưỡng vài nghìn người, cần thay thế so khớp tuyến tính bằng chỉ mục tìm kiếm vector gần đúng (FAISS / HNSW).
