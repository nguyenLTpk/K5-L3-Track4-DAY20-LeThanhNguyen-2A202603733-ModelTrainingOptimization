# Lê Thành Nguyên (2A202603733) · Lab N20: phát hiện đồ bảo hộ lao động

**Tóm tắt.** Đổi YOLO26n sang YOLO26s giúp val mAP50-95 tăng ở cả 3 seed ghép cặp: trung bình **+0.058**, [min, max] = [+0.056, +0.060]. Recall tăng trung bình +0.073. Model chốt đạt mAP50-95 **0.522** và recall **0.691** trên test (đo 1 lần), thấp hơn val (0.583 và 0.753). Vật dưới 16 px và lớp `no_goggle` vẫn là điểm yếu lớn.

## 1. Bài toán và dữ liệu

- **Bài toán:** phát hiện 12 lớp trên ảnh công trường: người, xe nâng, 5 loại đồ bảo hộ và 5 lớp "thiếu đồ" (`no_helmet`, `no_vest`…).
- **Người dùng:** cán bộ an toàn nhận cảnh báo từ camera. Bỏ sót một người thiếu đồ bảo hộ đắt hơn báo nhầm, vì báo nhầm chỉ tốn vài giây xem lại. Báo nhầm quá nhiều vẫn làm họ bỏ qua cảnh báo, nên precision cũng cần được giữ.
- **Metric:** mAP50-95 là metric chính, recall là metric phụ. Cả hai là trung bình 12 lớp.
- **Dữ liệu:** [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe), tháng 11/2026, 1.000 ảnh, license CC BY 4.0. Cạnh dài được thu về tối đa 960 px. Các hình lỗi trong báo cáo là ảnh của bộ này, đã thêm khung và cắt.

**Chia tập không rò rỉ.** Dataset gồm 707 ảnh sinh tự động và 293 ảnh `source-*`. Ảnh sinh tự động lặp theo 50 mẫu: các ảnh có cùng số thứ tự mod 50 thường chung người, xe hoặc bố cục. Ngoài ra có 5 ảnh từ cùng một camera cổng. Nếu chia ngẫu nhiên từng ảnh (mặc định của `prepare_data.py`), 138/200 ảnh val và 147/200 ảnh test sẽ cùng nhóm với ảnh train, làm điểm cao giả.

Tôi viết [`tools/group_ppe.py`](tools/group_ppe.py) để gắn mã nhóm vào tên ảnh rồi chia 60/20/20 theo **nhóm nguồn** (339 nhóm, seed 0). Sau khi chia, không nhóm nào nằm ở hai tập và không cặp ảnh khác tập nào có khoảng cách dHash ≤ 60/256.

| Tập | Ảnh | Box | Ảnh `source-*` | Box dưới 16 px (khi cạnh dài là 640 px) |
|---|---:|---:|---:|---:|
| train | 597 | 8.953 | 29% | 25,6% |
| val | 239 | 3.348 | 23% | 24,2% |
| test | 164 | 2.562 | 40% | 32,0% |

Kích thước ba tập không đúng 600/200/200 vì mỗi nhóm được giữ nguyên.

## 2. Baseline

- **Cấu hình:** `yolo26n.pt` (pretrained COCO), 30 epoch, `imgsz=640`, batch 16, lịch LR linear, mosaic mặc định, seed 0.
- **LR thật sự:** log in ra `optimizer: AdamW(lr=0.002, momentum=0.937)`. Tôi đặt tay `optimizer=AdamW lr0=0.002` cho mọi run vì `optimizer=auto` bỏ qua `lr0`. Theo `results.csv`, LR cao nhất là 0.00185 ở epoch 3, do lịch linear đã giảm trong lúc warmup.
- **Thiết bị:** Google Colab, Tesla T4, 5,87 phút cho run này.

| Run | mAP50-95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| base_s0 (val) | 0.525 | 0.735 | 0.818 | 0.686 |

```bash
python tools/run_experiments.py base_s0
```

## 3. Chẩn đoán

![Đường cong của base_s0](runs/base_s0/n20_curves.png)

**Đường cong:** chưa overfit và chưa hội tụ hẳn. Val box loss vẫn giảm đến epoch 30 (1.63 → 1.09). mAP tốt nhất nằm ở epoch cuối và còn tăng 0.012 trong 7 epoch cuối. Train loss giảm đều nên pipeline và LR không có dấu hiệu hỏng.

**Lỗi theo cỡ vật** (val, confidence 0.25, IoU 0.5): vấn đề chính là vật nhỏ.

| Cạnh vật khi cạnh dài ảnh là 640 px | Số box | Recall của base_s0 |
|---|---:|---:|
| dưới 16 px | 809 | **0.245** |
| 16–32 px | 661 | 0.800 |
| 32–96 px | 1.245 | 0.935 |
| trên 96 px | 633 | 0.957 |

**Lỗi theo lớp:** `no_goggle` gần như không học được (AP50-95 = 0.012, train chỉ có 155 box). `no_helmet` (0.334) và `no_gloves` (0.400) cũng thấp. Đa số lỗi là bỏ sót hẳn, ít khi nhầm lớp.

**Ba ảnh val tiêu biểu.** Khung xanh là nhãn bắt đúng, khung đỏ là nhãn bị sót. Bên trái là baseline, bên phải là cấu hình chốt ở mục 5.

1. Người ở xa: baseline bắt 3/23 nhãn, sót gần hết mũ, găng và giày. Hai người đội mũ trắng giống mũ lưỡi trai được gán `no_helmet`; ở cỡ này mắt người cũng khó phân biệt.
   ![Người ở xa trên đập nước](figures/error_b1fefd20.jpg)
2. Camera kho góc rộng: baseline bắt 15/43 nhãn. Tay và giày chỉ còn vài pixel.
   ![Kho hàng chụp góc rộng](figures/error_93168c94.jpg)
3. Ảnh gần: baseline sót cả ba `no_goggle` dù khuôn mặt lớn, nên lỗi của lớp này không chỉ do kích thước.
   ![Ba công nhân chụp gần](figures/error_555.jpg)

**Giả thuyết.** Tôi ghi vào code ở commit `09443b2`, trước khi chạy các kỹ thuật:

- **H1:** ảnh 640 làm mất chi tiết vật nhỏ. Tăng `imgsz` sẽ tăng recall nhóm dưới 16 px.
- **H2:** bản n (2,5 triệu tham số) thiếu năng lực. Model lớn hơn sẽ giảm cả train loss lẫn val loss.
- **H3:** 30 epoch chưa đủ. Train 60 epoch sẽ tăng mAP.
- **H4:** lịch linear giảm LR quá sớm. Giữ LR cao rồi mới giảm (WSD) sẽ tốt hơn.
- **H5:** mosaic ghép 4 ảnh làm vật nhỏ còn nhỏ hơn. Tắt mosaic sẽ giúp vật nhỏ.

**Quy tắc chốt, đặt trước cùng commit:** chọn cấu hình có val mAP50-95 cao nhất ở seed 0 và recall không thấp hơn baseline, sau đó chạy ghép cặp thêm seed 1 và 2.

## 4. Thí nghiệm

Mỗi kỹ thuật chỉ đổi một yếu tố so với baseline. Mọi số đều trên val.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 (val) | Recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.525 | 0.686 | 5.87 | Mốc so sánh |
| hires_s0 | `imgsz=960` | H1 | 0.561 | 0.722 | 9.92 | Tăng 0.036, khớp H1 |
| big_s0 | `model=yolo26s.pt` | H2 | **0.583** | **0.742** | 7.43 | Tăng 0.058, khớp H2, **được chốt** |
| wsd_s0 | `--schedule wsd --decay 0.2` | H4 | 0.521 | 0.678 | 5.63 | Không giúp (−0.004) |
| nomos_s0 | `mosaic=0` | H5 | 0.519 | 0.666 | 5.47 | Không giúp (−0.006) |
| long_s0 | `epochs=60` | H3 | 0.537 | 0.697 | 10.83 | Tăng nhẹ 0.012, tốn gần gấp đôi thời gian |
| base_s1 | seed 1 | ghép cặp | 0.523 | 0.671 | 5.77 | |
| big_s1 | `model=yolo26s.pt`, seed 1 | ghép cặp | 0.583 | 0.758 | 7.42 | |
| base_s2 | seed 2 | ghép cặp | 0.524 | 0.667 | 5.77 | |
| big_s2 | `model=yolo26s.pt`, seed 2 | ghép cặp | 0.579 | 0.744 | 7.65 | |

Tổng thời gian train: 71,8 phút trên T4.

![Đường cong 6 cấu hình ở seed 0](figures/curves_seed0.png)
![Recall theo cỡ vật và AP từng lớp trên val](figures/analysis_val.png)
![mAP50-95 trên val của từng run](runs/val_bars.png)

**Vì sao có hoặc không có tác dụng:**

- **`big` (H2 khớp).** Cả train loss lẫn val loss đều thấp hơn baseline, đúng kiểu model cũ thiếu năng lực. Recall nhóm dưới 16 px tăng từ 0.245 lên 0.366, nhóm 16–32 px từ 0.800 lên 0.879. AP tăng ở cả 12 lớp. Chi phí là gấp 3,9 lần tham số (2,54 → 9,96 triệu) và thêm 27% thời gian train.
- **`hires` (H1 khớp).** Phần tăng tập trung ở vật nhỏ: nhóm dưới 16 px lên 0.366, bằng `big`, còn nhóm trên 32 px gần như không đổi. AP của `forklift` và `no_vest`, hai lớp có vật lớn, giảm nhẹ (−0.019 và −0.009). Cách này tốn thêm 69% thời gian train.
- **`long` (H3 khớp một phần).** mAP tốt nhất ở epoch 49/60 rồi đi ngang. Baseline còn thiếu epoch, nhưng thiếu epoch không phải nút thắt chính.
- **`wsd` (H4 không được ủng hộ).** Giữ LR 0.002 đến epoch 25 làm val loss cao hơn baseline trong phần lớn quá trình. Đoạn giảm LR cuối kéo lại gần đủ nhưng không vượt. Với 30 epoch, đoạn giảm dài của lịch linear có vẻ đã phù hợp.
- **`nomos` (H5 không được ủng hộ).** Recall nhóm dưới 16 px giảm từ 0.245 xuống 0.221, ngược với dự đoán. Với 597 ảnh train, có thể sự đa dạng mà mosaic tạo ra quan trọng hơn tác hại thu nhỏ vật. Ultralytics cũng đã tự tắt mosaic ở 10 epoch cuối (`close_mosaic=10`).

Các kỹ thuật ngoài `big` chỉ có một seed. Mức giảm 0.004–0.006 của `wsd` và `nomos` vì vậy chỉ cho thấy "không thấy lợi ích", chưa đủ để nói chúng có hại.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: big

Hai bên dùng cùng dữ liệu, số epoch, LR và cùng seed 0, 1, 2.

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/big_s*" --metric map50_95
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5249  B 0.5834  B-A +0.0585
  seed 1:  A 0.5231  B 0.5828  B-A +0.0598
  seed 2:  A 0.5238  B 0.5795  B-A +0.0557
mean B-A +0.0580   [min, max] of 3 paired differences [+0.0557, +0.0598] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ python tools/compare.py --a "runs/base_s*" --b "runs/big_s*" --metric recall
metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6860  B 0.7418  B-A +0.0558
  seed 1:  A 0.6712  B 0.7577  B-A +0.0865
  seed 2:  A 0.6670  B 0.7438  B-A +0.0768
mean B-A +0.0731   [min, max] of 3 paired differences [+0.0558, +0.0865] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

- **Khoảng không cắt 0** ở cả hai metric, và cả 3 cặp cùng chiều. Hiệu mAP (khoảng 0.058) lớn hơn nhiều so với dao động giữa các seed của baseline (0.5231–0.5249).
- **Không đổi metric này lấy metric kia:** recall tăng ở mọi cặp. Precision cũng không giảm: 0.818/0.861/0.842 của base so với 0.876/0.861/0.866 của big.
- **Mức tin cậy:** tôi tin hướng cải thiện trên tập val này. Nhưng 3 seed chỉ cho p nhỏ nhất là 0.25 nên đây chưa phải bằng chứng thống kê. Seed 0 cũng đã được dùng để chọn `big` trong 5 kỹ thuật, nên riêng cặp đó có thể hơi lạc quan. Hai cặp còn lại không dùng để chọn và vẫn cho kết quả tương tự.

## 6. Ngưỡng

**Quy tắc:** lấy ngưỡng cao nhất vẫn giữ recall ≥ 0.75 trên val, vì với cán bộ an toàn bỏ sót đắt hơn báo nhầm. Ngưỡng được chọn trên val của `big_s0`, trước khi đo test.

| Ngưỡng trên val (big_s0) | Precision | Recall |
|---|---:|---:|
| **0.26: recall ≥ 0.75 (được chốt)** | 0.85 | 0.75 |
| 0.25: mặc định của thư viện | 0.84 | 0.75 |
| 0.42: F1 cao nhất | 0.93 | 0.72 |

![Precision, recall và F1 theo ngưỡng](runs/big_s0/threshold.png)

Ngưỡng chốt (0.2603) gần trùng mặc định 0.25, nên ở bài này việc chỉnh ngưỡng hầu như không đổi kết quả. Đường F1 khá phẳng từ 0.25 đến 0.5: nếu người dùng than phiền vì báo nhầm, chuyển sang 0.42 sẽ tăng precision 0.08 và mất khoảng 0.04 recall. Hạ ngưỡng sâu không cứu được vật nhỏ: ở ngưỡng 0.1, recall chỉ khoảng 0.80 trong khi precision chỉ còn khoảng 0.69.

## 7. Test (một lần)

Tôi đo test **1 lần** theo `runs/TEST_LOG.txt`, với `big_s0` và ngưỡng 0.2603 đã khoá. Tôi dùng seed 0 theo quy trình của lab, không chọn seed có điểm cao nhất.

| big_s0 | mAP50-95 | mAP50 | Precision ở 0.2603 | Recall ở 0.2603 |
|---|---:|---:|---:|---:|
| val | 0.583 | 0.799 | 0.851 | 0.753 |
| **test** | **0.522** | **0.744** | **0.809** | **0.691** |

Test thấp hơn val 0.061 mAP50-95, và recall **không đạt** mục tiêu 0.75 đã đặt. Tôi không chỉnh lại gì sau khi thấy số này. Các nguyên nhân có thể:

- **Test khó hơn:** 32,0% box dưới 16 px so với 24,2% ở val, và 40% ảnh `source-*` (thường chụp xa) so với 23%. Đây là so sánh thành phần từ nhãn, tôi chưa kiểm chứng riêng từng nguyên nhân.
- **Val đã bị dùng để chọn** checkpoint `best.pt`, cấu hình và ngưỡng, nên điểm val lạc quan.
- **Test nhỏ và ít đa dạng:** 164 ảnh, chỉ 7 trong 50 mẫu ảnh sinh tự động.

Tôi không đo baseline trên test, nên mức cải thiện so với baseline chỉ được chứng minh trên val. Con số nên báo cho người dùng là con số của test.

## 8. Hạn chế và bước tiếp

**Hạn chế:**

- Chỉ có 3 seed cho cặp chính và 1 seed cho 4 kỹ thuật còn lại. Seed đổi thứ tự dữ liệu và augmentation, không đổi cách chia tập, nên dao động do chọn tập val chưa được đo.
- 71% dữ liệu là ảnh sinh tự động, kết quả trên camera thật có thể khác. Nhóm nguồn được suy từ số thứ tự và dHash; ảnh `source-*` có thể còn cảnh tương tự mà tôi chưa nhận ra.
- `no_goggle` vẫn rất yếu (AP 0.091 với `big_s0`). Không nên dùng model này để cảnh báo thiếu kính.
- Recall nhóm dưới 16 px mới đạt 0.366, nên model chưa phù hợp với camera đặt xa.
- Tôi bật `cache=ram` để chạy nhanh. Ultralytics cảnh báo tuỳ chọn này có thể làm kết quả không lặp lại chính xác, nên chạy lại có thể lệch nhẹ.
- Thời gian trọn một ảnh (batch 1, T4, gồm tiền và hậu xử lý) đều khoảng 13–14 ms cho mọi cấu hình, có vẻ do phần ngoài GPU chiếm đa số. Tôi chưa đo trên thiết bị biên, nơi `big` có thể chậm hơn rõ rệt (20,8 so với 5,4 GFLOPs).

**Nếu có thêm 20 giờ GPU:** thử `yolo26s` với `imgsz=960`, vì `big` và `hires` đều giúp vật nhỏ và có thể cộng hưởng. Tôi chưa chạy tổ hợp này vì nó đổi hai yếu tố cùng lúc và nằm ngoài quy tắc chốt đã đặt. Sau đó chạy 5 seed để có CI bootstrap.

**Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh camera thật, chụp xa, có người không đeo kính và không đội mũ. Cần một tập test mới, vì test hiện tại đã được xem.

## 9. Cách chạy lại

Môi trường đã chạy: Google Colab, Tesla T4, Python 3.13.16, torch 2.14.1+cu130, ultralytics 8.4.226. Cấu hình của mọi run nằm trong [`tools/run_experiments.py`](tools/run_experiments.py). Notebook mẫu trong `notebooks/` dùng cách chia ngẫu nhiên nên **không** cho ra các số ở đây; hãy dùng các lệnh dưới. Trong ô Colab, thêm `%%bash` ở dòng đầu.

```bash
git clone https://github.com/nguyenLTpk/K5-L3-Track4-DAY20-LeThanhNguyen-2A202603733-ModelTrainingOptimization.git lab
cd lab
pip install -r requirements.txt

# 0. log đã nộp nằm trong runs/; chuyển đi để chạy lại từ đầu
mv runs runs_submitted

# 1. dữ liệu: tải, gắn nhóm nguồn, chia theo nhóm, kiểm rò rỉ
mkdir -p ../ds
curl -L -o ../ds/ppe.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
unzip -q ../ds/ppe.zip -d ../ds
python tools/group_ppe.py --src ../ds/construction-ppe --out data/ppe_src
python tools/group_ppe.py --leak data/ppe_src      # 138/200 val và 147/200 test nếu chia ngẫu nhiên
python tools/prepare_data.py --source data/ppe_src --name ppe --group '^((?:tpl|cam)\d+)_'
python tools/group_ppe.py --check data/ppe

# 2. baseline và chẩn đoán
python tools/run_experiments.py base_s0
python tools/plots.py runs/base_s0

# 3. năm kỹ thuật ở seed 0, rồi seed 1 và 2 cho cặp chốt
python tools/run_experiments.py hires_s0 big_s0 wsd_s0 nomos_s0 long_s0
python tools/run_experiments.py base_s1 big_s1 base_s2 big_s2

# 4. so sánh ghép cặp, phân tích lỗi và hình (chỉ dùng val)
python tools/compare.py --a "runs/base_s*" --b "runs/big_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/big_s*" --metric recall
python tools/analyze.py base_s0 hires_s0 big_s0 wsd_s0 nomos_s0 long_s0 --errors base_s0 big_s0
python tools/plots.py runs/base_s0 runs/hires_s0 runs/big_s0 runs/wsd_s0 runs/nomos_s0 runs/long_s0 --out figures/curves_seed0.png
python tools/plots.py runs/base_s0 runs/hires_s0 runs/big_s0 runs/wsd_s0 runs/nomos_s0 runs/long_s0 runs/base_s1 runs/big_s1 runs/base_s2 runs/big_s2 --bars --out runs/val_bars.png

# 5. ngưỡng trên val, rồi test một lần
python tools/calibrate.py runs/big_s0 --rule recall --target 0.75
python tools/evaluate.py runs/big_s0 --data data/ppe/data.yaml --split test --final --reuse
python verify.py
```
