# Phát hiện đeo khẩu trang (3 lớp)

Hệ thống phát hiện khuôn mặt và phân loại **trạng thái đeo khẩu trang** theo thời gian thực, chạy hoàn toàn trên CPU.

| Lớp | Nhãn hiển thị | Ý nghĩa |
|---|---|---|
| `correct_mask` | Mask OK (xanh lá) | Khẩu trang che kín mũi, miệng và cằm |
| `incorrect_mask` | Mask Wrong (cam) | Đeo sai: hở mũi, hoặc hở cằm |
| `without_mask` | No Mask (đỏ) | Không đeo, hoặc khẩu trang kéo xuống dưới cằm |

Dự án **không** nhận diện danh tính (không biết người đó là ai). Hệ thống chỉ xác định trạng thái khẩu trang của từng khuôn mặt.

## Cách hoạt động

```text
Khung hình ──► SSD ResNet-10 (OpenCV DNN) ──► Cắt mặt + 20% lề ──► MobileNetV2 128×128 ──► Làm mượt theo thời gian ──► Nhãn + màu
               phát hiện khuôn mặt                                  phân loại 3 lớp
```

- **Phát hiện khuôn mặt:** OpenCV DNN với mô hình Caffe SSD `res10_300x300` (đặt trong `models/`).
- **Phân loại:** MobileNetV2 (pretrained ImageNet), đầu vào 128×128 RGB. Kiến trúc: GAP → Dropout 0.3 → Dense(3, softmax).
- **Ổn định realtime:** làm mượt xác suất qua các khung hình (`SMOOTHING_ALPHA` trong `config.py`), giúp nhãn không nhấp nháy.

## Kết quả

Kết quả đo trên tập test, được chia **theo danh tính FFHQ** nên một người không xuất hiện ở cả train và test.

| Chỉ số | Giá trị |
|---|---|
| Accuracy | **99,88 %** |
| Balanced accuracy | **99,81 %** |
| Ảnh huấn luyện (duy nhất) | 112.655 |
| Ảnh val / test | 14.083 / 14.078 |

| Lớp | Precision | Recall | Số ảnh test |
|---|---|---|---|
| correct_mask | 99,97 % | 99,86 % | 7.046 |
| incorrect_mask | 99,84 % | 99,94 % | 6.201 |
| without_mask | 99,40 % | 99,64 % | 831 |

Kiểm tra thêm trên ảnh thật trong `data/review/` (gồm cả bước phát hiện mặt):

| Thư mục | Mô hình 3 lớp | Mô hình 2 lớp cũ |
|---|---|---|
| with_mask | 95,4 % | 88,0 % |
| without_mask | 97,7 % | 94,8 % |

**Tốc độ realtime** trên Intel i5-8250U (4 nhân, không dùng GPU), khung hình 1280×720:

| Số mặt / khung hình | FPS | Độ trễ trung bình |
|---|---|---|
| 1 | 24,4 | 41 ms |
| 3 | 16,1 | 62 ms |
| 5 | 14,2 | 71 ms |

Các biểu đồ nằm trong `results/plots/` (training history, confusion matrix, ROC, ảnh dự đoán sai). Số liệu chi tiết nằm trong `results/logs/train_summary.json` và `results/logs/realtime_benchmark.json`.

**Hạn chế:** lớp `incorrect_mask` chỉ có ảnh khẩu trang y tế màu xanh được ghép tổng hợp (MaskedFace-Net), chưa có ảnh thật đeo sai. Với khẩu trang vải, nhiều màu hoặc ánh sáng yếu, nên thử trực tiếp bằng webcam.

## Dữ liệu

| Nguồn | Gán vào lớp |
|---|---|
| `CMFD`, `CMFD1` (`*_Mask.jpg`) | correct_mask |
| `IMFD`, `IMFD1`: `*_Mask_Mouth_Chin` (hở mũi) | incorrect_mask |
| `IMFD`, `IMFD1`: `*_Mask_Nose_Mouth` (hở cằm) | incorrect_mask |
| `IMFD`, `IMFD1`: `*_Mask_Chin` (kéo xuống cằm) | without_mask |
| `data/raw/with_mask` (ảnh thật) | correct_mask |
| `data/raw/without_mask` (ảnh thật) | without_mask |

Các thư mục `CMFD`, `CMFD1`, `IMFD`, `IMFD1` đặt **ngang hàng** với thư mục dự án (đường dẫn khai báo trong `config.py`: `MFN_CORRECT_DIRS`, `MFN_INCORRECT_DIRS`):

```text
2. Computer Vision/
├── CMFD/  CMFD1/  IMFD/  IMFD1/
└── Computer-Vision-masked-face-recognition/
```

## Cài đặt

Yêu cầu Python 3.10 trở lên. Các bước chi tiết cho VS Code có trong [SETUP.md](SETUP.md).

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python config.py                # kiểm tra đường dẫn, in "Config OK!"
```

## Sử dụng

### Chạy demo

Mô hình đã huấn luyện có sẵn tại `models/mask_detector_final.keras`.

```bash
python src/app.py                                   # màn hình chọn Webcam / Ảnh tĩnh
python src/app.py --mode webcam                     # realtime từ webcam
python src/app.py --mode image --input anh.jpg      # một ảnh
python src/app.py --mode batch --input thu_muc/     # cả thư mục
python src/app.py --mode gui                        # giao diện chọn ảnh
```

Nếu webcam không mở được, đổi `CAMERA_ID` trong `config.py` (thử 0, 1, 2).

### Huấn luyện lại từ đầu

```bash
# 1. Cắt mặt từ CMFD/IMFD và ảnh thật → data/processed_3class/
#    Có thể chạy tiếp nếu bị dừng giữa chừng. Mất khoảng 1 giờ trên HDD.
python src/build_mfn_dataset.py

# 2. Huấn luyện: pha 1 đóng băng backbone (5 epoch), pha 2 fine-tune (tối đa 25 epoch)
#    Mất khoảng 2 giờ trên CPU 4 nhân.
python src/train_model.py

# 3. Đo tốc độ realtime
python src/benchmark_realtime.py
```

Lần chạy đầu tiên, `train_model.py` sẽ đóng gói ảnh thành các file `packed_*.bin` để đọc nhanh từ RAM (cần khoảng 1,2 GB). Các tùy chọn: `--epochs1`, `--epochs2`, `--steps`, `--no-finetune`.

### Kiểm thử

```bash
pytest tests/ -v
```

## Cấu trúc thư mục

```text
├── config.py                 # Toàn bộ đường dẫn và siêu tham số
├── src/
│   ├── app.py                # Demo: webcam / ảnh / thư mục / GUI
│   ├── vision_utils.py       # Phát hiện mặt, cắt mặt, giải mã dự đoán, làm mượt
│   ├── build_mfn_dataset.py  # Tạo bộ dữ liệu 3 lớp đã cắt mặt
│   ├── data_preparation.py   # Pipeline tf.data, augmentation, cân bằng lớp
│   ├── train_model.py        # Huấn luyện, đánh giá, vẽ biểu đồ
│   ├── benchmark_realtime.py # Đo FPS
│   ├── audit_dataset.py      # Kiểm tra chất lượng ảnh thô
│   └── image_gui.py          # GUI chọn ảnh (chạy riêng)
├── models/                   # SSD face detector + mô hình khẩu trang (.keras)
├── data/                     # raw/, processed_3class/, review/
├── results/                  # plots/, logs/
└── tests/
```

## Lưu ý kỹ thuật

- `src/app.py` đặt `TF_ENABLE_ONEDNN_OPTS=0` trước khi import TensorFlow. Với TF 2.x trên Windows, oneDNN làm suy luận batch 1 chậm từ khoảng 13 ms lên khoảng 1100 ms mỗi khuôn mặt. Nếu tự viết script suy luận, hãy đặt biến môi trường này trước khi import TensorFlow.
- Mô hình nhận ảnh **RGB, giá trị float trong [0, 1]**. Phép chuẩn hóa về [-1, 1] đã nằm bên trong mô hình.
- `models/legacy_2class/` chứa mô hình 2 lớp cũ (mask / no mask) để so sánh.
