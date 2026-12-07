# Chạy Matched Training Scale trên Windows

Runner dùng epochs của benchmark EEG Oddball, với số trial dùng để fit bằng nhau ở hai giao thức. Điểm khởi đầu là thư mục gốc `C:\EEG_PJ\eeg_oddball`. Trạng thái kiểm chứng của checkout này nằm trong [báo cáo smoke](SMOKE_TEST_REPORT.md).

## Môi trường và dữ liệu

Mở PowerShell. Môi trường riêng đã tạo trên máy này dùng Python 3.11 và kế thừa bản PyTorch có CUDA sẵn trên máy.

```powershell
Set-Location C:\EEG_PJ\eeg_oddball
.\analysis\matched_scale\.venv\Scripts\Activate.ps1
python -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Nếu PowerShell hạn chế activation, gọi trực tiếp `.\analysis\matched_scale\.venv\Scripts\python.exe` ở vị trí của `python`. Trên máy mới, từ một Python 3.11+ đã cài PyTorch phù hợp với CPU/GPU, có thể tạo lại môi trường bằng các lệnh sau.

```powershell
python -m venv --system-site-packages analysis\matched_scale\.venv
.\analysis\matched_scale\.venv\Scripts\Activate.ps1
python -m pip install numpy scipy pandas scikit-learn filelock mne pyriemann PyWavelets braindecode
python -c "from importlib import import_module; from analysis.matched_scale.run import MODELS; print([import_module('models.'+m+'.train').__name__ for m in MODELS.values()])"
```

Đặt `qc_summary.csv` và các file `sub-XX-epo.fif` của cohort benchmark ở `epochs\` cho các lệnh dưới đây. Có thể thêm `--epochs-dir 'D:\duong-dan\epochs'` nếu đã lưu ở nơi khác. Cần 41 người qua QC, 21.990 trial standard/target, đúng thứ tự epoch và cùng tập 126 tên kênh duy nhất. Runner dùng tiêu chí QC và loader gốc, kiểm tra người và chuỗi nhãn từng trial trước khi fit, và căn chỉnh kênh theo sub-01 trong bộ nhớ. Giữ nguyên các CSV metadata M1 trong checkout. Chỉ có metrics hoặc predictions là chưa đủ để huấn luyện.

## Kiểm tra smoke đã hoàn tất

```powershell
python -m unittest -v analysis.matched_scale.test_sampling
python -m analysis.matched_scale.run --smoke --epochs-dir .\epochs --budget 200 --models M1 M2 M3 M4 M5 --protocols within cross --sampling-seed 42 --model-seed 42 --device cuda --run-id aligned-n200-s42 --resume
```

Lệnh resume trên dùng cho run đã căn chỉnh trong checkout này. Run đã hoàn tất sẽ bỏ qua 10 lượt fit đã công bố. Khi bắt đầu trên một checkout mới, bỏ `--resume` và dùng run ID mới. Kiểm tra `complete.json` ghi 10 fits, hai manifest có đúng quota, và `summary.csv` có 10 hàng điểm hợp lệ. Kiểm tra dung lượng RAM cho tensor EEG của cả cohort (~1,32 GiB float32) cộng thêm bộ nhớ cho transform, test và model. Với `--device cuda`, kiểm tra CUDA trả về `True` và đủ VRAM qua smoke. `--device cpu` dùng CPU cho M4/M5. Ba mô hình sklearn chạy CPU ở cả hai cấu hình.

## Lệnh full để chạy thủ công

```powershell
python -m analysis.matched_scale.run --full --epochs-dir .\epochs --budget 200 --models M1 M2 M3 M4 M5 --protocols within cross --sampling-seed 42 --model-seed 42 --device cuda --run-id full-aligned-n200-s42
```

Với một cặp seed, lệnh trên lập 1.050 lượt fit, gồm 205 fold within và 5 fold cross cho mỗi mô hình. Chọn đúng một chế độ `--smoke` hoặc `--full`. Dùng `--budget N` cho ngân sách khác trong một run ID mới. Quota target là `round(0.142 * N)`, quota standard là phần còn lại. Validation luôn có 35 trial. Runner audit cả hai giao thức trước mọi lần chạy và dừng nếu một fold thiếu quota. `--seed` là bí danh của `--sampling-seed`. Seed tách fold của baseline vẫn là 42. Có thể thu hẹp phạm vi bằng `--models M4 M5` hoặc `--protocols cross`.

## Theo dõi, resume và kết quả

Ở cửa sổ PowerShell thứ hai, từ thư mục gốc repository:

```powershell
Get-Content .\analysis\matched_scale\output\full\full-aligned-n200-s42\run.log -Tail 25 -Wait
```

Để tiếp tục sau gián đoạn, giữ nguyên cấu hình và run ID.

```powershell
python -m analysis.matched_scale.run --full --epochs-dir .\epochs --budget 200 --models M1 M2 M3 M4 M5 --protocols within cross --sampling-seed 42 --model-seed 42 --device cuda --run-id full-aligned-n200-s42 --resume
```

Runner khóa từng run và chỉ công bố thư mục của một lượt fit khi đã ghi cả metrics và predictions. Resume đối chiếu cấu hình, manifest, hash dữ liệu, mã huấn luyện và phiên bản thư viện đã lưu. Các fit đã công bố được bỏ qua. Fit gián đoạn bắt đầu lại từ đầu, kể cả khi early stopping đã chạy được vài epoch. Một thư mục `.partial-*` sau sự cố được bỏ qua. Để đổi thiết bị, budget, mô hình hoặc seed, dùng run ID mới.

| Vị trí bên trong `analysis/matched_scale/output/<smoke hoặc full>/<run-id>/` | Nội dung |
|---|---|
| `config.json`, `audit.csv`, `fit_plan.csv` | Cấu hình, số mẫu khả dụng ở tất cả fold và số người/trial dự kiến của từng fit |
| `manifests/<fold_id>.csv` | Vai trò train/validation/test, chỉ số toàn cục, ID trial, người, nhãn, fold và hai seed |
| `data_hashes.json`, `environment.json` | Hash QC/FIF và thông tin tái lập của lần có dữ liệu |
| `run.log` | Tiến độ từng fit và traceback khi gặp lỗi |
| `fits/<fold_id>-<model>/` | `metrics.csv` theo người và `predictions.csv.gz` theo trial của một fit đã hoàn tất |
| `metrics.csv`, `participants.csv`, `summary.csv`, `complete.json` | Các đầu ra khi hoàn tất tất cả fit đã chọn |

Mỗi participant được lấy trung bình qua các fold của họ trong run. Summary lấy trung bình đều giữa các participant, theo cách tính của benchmark. Cross fold có nhiều người test, nên mỗi người được tính metric riêng. Khi có một full run hoàn tất, tạo bảng ghép cặp với điểm baseline đã lưu:

```powershell
python -m analysis.matched_scale.compare .\analysis\matched_scale\output\full\full-aligned-n200-s42
```

Bảng `baseline_comparison.csv` được tạo trong run, một hàng cho mỗi model–protocol–participant, kèm chênh lệch matched trừ baseline. Điểm baseline là trung bình fold/seed đã công bố, còn mỗi matched run ứng với một cặp seed. Script kiểm tra hai tập participant trùng nhau và yêu cầu tên file kết quả so sánh còn trống.
