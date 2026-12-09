# Hướng dẫn chạy & Giải thích kiến trúc: HTTP Server cho Robot trên Arduino UNO Q & Arduino App Lab

Tài liệu này hướng dẫn cách chạy phần mở rộng trong `edge/` cho bài toán **nhận diện vật thể & điều khiển robot theo luật (rule-based)**, thu thập và **số hóa dữ liệu RGB + góc khớp** thành dataset để training model, đồng thời giải thích lý do thiết kế đáp ứng đúng các yêu cầu đặt ra.

---

## 1. Các thành phần đã bổ sung

| Thành phần | Vị trí | Vai trò |
|---|---|---|
| Số hóa dữ liệu robot & ảnh | `edge/features.py` | Chuẩn hóa `q_rad`, `dq_rad_s`, `gripper`, `tcp_pose`; tách đặc trưng 2D từ ảnh RGB (và 3D từ RGB-D nếu có `depth`) thành vector số phẳng 64 chiều (`colors=["red","green","blue"]`). Chỉ dùng `numpy` + stdlib |
| Bộ điều khiển rule-based | `edge/rule_controller.py` | Nhận diện vật thể mục tiêu (theo câu lệnh hoặc vật lớn nhất), tính sai số tâm ảnh `(dx_norm, dy_norm)`, sinh `joint_delta_rad`, `q_target_rad` (kẹp trong giới hạn UR3e), `gripper_cmd`, `cartesian_target` (khi có depth) và `mcu_signal` cho STM32 |
| Lưu & xuất dataset train | `edge/dataset_store.py` | Ghi nối tiếp an toàn luồng ra `samples.jsonl` và `features.csv`; xuất trực tiếp `CSV`, `JSONL`, hoặc `.npz` (`X`, `y`) qua HTTP |
| HTTP Server mở rộng | `edge/server.py` | Giữ nguyên `/health`, `/v1/plan`, `/v1/perceive`; thêm `GET /v1/status`, `POST /v1/ingest`, `POST /v1/predict`, `GET /v1/dataset/stats`, `GET /v1/dataset/export` |
| Mẫu tích hợp Arduino App Lab | `edge/app_lab/` | Gồm `app.yaml`, `python/main.py` (chạy HTTP server + gọi `arduino.app_utils.Bridge.notify`), `sketch/sketch.ino` (STM32U585 nhận trạng thái qua `Arduino_RouterBridge`) |
| Client & Recorder phía PC | `src/fable_robot/runtime/edge_client.py` | Thêm `ingest_parts()`, `env_ingest_parts()`, `read_ingest_reply()`, và `EdgeDatasetRecorder` gắn trực tiếp vào hook `recorder` của `run_episode()` |
| Bộ kiểm thử không cần board/MuJoCo | `tests/test_edge_features_and_rules.py` | Kiểm tra toàn bộ quá trình số hóa, rule-based control, lưu/xuất dataset và gọi HTTP đầu-cuối |

---

## 2. Hướng dẫn chạy từng bước

### Cách A: Chạy nhanh trên PC để kiểm thử (không cần board UNO Q hay llama-server)

1. Khởi động HTTP server từ thư mục gốc repo `Fable_bootcamp`:
   ```bash
   cd Fable_bootcamp
   EDGE_HOST=127.0.0.1 EDGE_PORT=8090 EDGE_DATASET_DIR=./outputs/edge_dataset python3 -m edge.server
   ```

2. Kiểm tra trạng thái server (không yêu cầu `llama-server` khi dùng chế độ rule-based & dataset):
   ```bash
   curl http://127.0.0.1:8090/v1/status
   ```

3. Gửi thử dữ liệu RGB + góc khớp từ Python client (hoặc trong vòng mô phỏng `Environment`):
   ```python
   import numpy as np
   from fable_robot.runtime import edge_client

   # Ảnh RGB giả lập (120x160x3) có một khối màu đỏ bên phải ảnh
   rgb = np.full((120, 160, 3), [140, 107, 76], dtype=np.uint8)
   rgb[40:80, 100:140] = [220, 35, 35]

   parts = edge_client.ingest_parts(
       rgb,
       q_rad=[0.0, -2.149, 1.171, -1.162, -1.5708, 0.0],
       dq_rad_s=[0.0] * 6,
       gripper=0.0,
       tcp_pose=[-0.35, -0.05, 0.25, 0.0, 1.0, 0.0, 0.0],
       action=[0.02, -2.14, 1.17, -1.16, -1.57, 0.0, 0.0],  # nhãn action để train
       instruction="Pick up the red block and place it in the green zone",
       episode_id="ep_001",
       step=0,
       dataset_id="unoq_demo",
   )
   reply = edge_client.read_ingest_reply(
       edge_client.post("http://127.0.0.1:8090", "/v1/ingest", parts, timeout_s=5.0)
   )
   print("Số chiều vector train:", reply["features"]["dim"])
   print("Lệnh rule-based:", reply["decision"]["status"], reply["decision"]["q_target_rad"])
   ```

4. Nếu có môi trường MuJoCo đầy đủ, thu thập dữ liệu tự động khi chạy `expert` bằng `EdgeDatasetRecorder`:
   ```python
   from fable_robot.runtime.edge_client import EdgeDatasetRecorder
   from fable_robot.runtime.inference import run_episode

   recorder = EdgeDatasetRecorder("http://127.0.0.1:8090", dataset_id="ur3e_expert", episode_id="ep_42")
   result = run_episode(env, queue, safety, seed=42, recorder=recorder)
   ```

5. Xem thống kê và tải dataset đã số hóa về để train model:
   ```bash
   curl "http://127.0.0.1:8090/v1/dataset/stats?dataset_id=unoq_demo"
   curl -o features.csv "http://127.0.0.1:8090/v1/dataset/export?dataset_id=unoq_demo&format=csv"
   curl -o dataset.npz  "http://127.0.0.1:8090/v1/dataset/export?dataset_id=unoq_demo&format=npz"
   ```

6. Nạp `dataset.npz` để train model (ví dụ PyTorch / scikit-learn):
   ```python
   import numpy as np

   data = np.load("dataset.npz")
   X = data["X"]                 # (N, 64) float32: đặc trưng khớp + ảnh đã chuẩn hóa
   y = data["y"]                 # (N, 7)  float32: [q0..q5, gripper] mục tiêu
   names = data["feature_names"]
   print(X.shape, y.shape, names[:6])
   ```

---

### Cách B: Chạy trên Arduino UNO Q (theo `edge/README.md`)

1. Chép thư mục `edge/` lên board (thay `<ip>` bằng IP của UNO Q hoặc dùng cáp USB + `adb`):
   ```bash
   ssh arduino@<ip> 'mkdir -p ~/edge_vlm'
   rsync -av edge/ arduino@<ip>:edge_vlm/edge/
   ```

2. Chạy HTTP server trực tiếp trên UNO Q (chế độ rule-based + dataset không cần chạy `llama-server` trước):
   ```bash
   ssh arduino@<ip>
   cd ~/edge_vlm && python3 -m edge.server
   ```

3. Trên PC, mở tunnel cổng (theo đúng quy ước trong `edge/README.md` và `configs/webui.yaml`):
   ```bash
   adb forward tcp:8091 tcp:8090
   # hoặc qua Wi-Fi:
   ssh -N -L 8091:127.0.0.1:8090 arduino@<ip>
   ```
   Sau đó mọi request từ PC gửi tới `http://127.0.0.1:8091/v1/ingest` hoặc `/v1/predict` sẽ đi thẳng vào HTTP server trên UNO Q.

---

### Cách C: Triển khai dưới dạng App trong Arduino App Lab

Thư mục `edge/app_lab/` chứa sẵn cấu trúc chuẩn cho **Arduino App Lab** trên UNO Q:
* `edge/app_lab/app.yaml`: khai báo app `fable_robot_edge` mở cổng `8090`.
* `edge/app_lab/python/main.py`: tự khởi chạy `edge.server` trong thread nền và gọi `App.run()`. Mỗi khi có kết quả từ `/v1/ingest` hoặc `/v1/predict`, hàm `forward_to_mcu()` gửi gói tín hiệu gọn `mcu_signal` (`state`, `led_color`, `gripper_pwm`, `servo_dx_pct`, `servo_dy_pct`) sang chip STM32U585 qua `Bridge.notify("robot_status", ...)`.
* `edge/app_lab/sketch/sketch.ino`: sketch STM32 nhận callback `robot_status` qua `Arduino_RouterBridge`, điều khiển LED báo trạng thái căn chỉnh (`aligned` / `ready_to_grasp`) và in log qua Serial.

Khi đưa vào Arduino App Lab, chép cả thư mục `edge/` vào workspace app trên board (để `edge/app_lab/python/main.py` import được `edge.server`) rồi bấm **Run** trong Arduino App Lab.

---

### Chạy kiểm thử tự động (`pytest`)

```bash
cd Fable_bootcamp
python3 -m pytest tests/test_edge_features_and_rules.py -v
```
Hoặc chạy toàn bộ test `edge/` không phụ thuộc MuJoCo:
```bash
python3 -m pytest tests/test_edge_perception.py tests/test_edge_task_planner.py tests/test_edge_features_and_rules.py -k "not wrist_camera and not stage_a" -v
```

---

## 3. Tại sao kiến trúc này hoàn thành được các yêu cầu đề ra?

1. **Đọc thông tin đa dạng từ robot chuyển lên (`POST /v1/ingest`, `POST /v1/predict`)**:
   * Hỗ trợ chuẩn `multipart/form-data` giống `edge/server.py` ban đầu nhưng mở rộng để nhận đồng thời **ảnh RGB PNG** (bắt buộc), **ảnh Depth 16-bit PNG** (tùy chọn), và **trạng thái robot** (`q_rad`, `dq_rad_s`, `gripper`, `tcp_pose`, cùng `target.action` nếu đang thu dữ liệu).
   * Có sẵn client `edge_client.ingest_parts()` và `EdgeDatasetRecorder` khớp trực tiếp với `Observation` và `run_episode(..., recorder=...)` trong `src/fable_robot/`.

2. **Chuyển hóa thành con số dễ hiểu & sẵn sàng để training model (`edge/features.py`, `edge/dataset_store.py`)**:
   * **Góc khớp & TCP**: thay vì lưu số thô khó học, code chuẩn hóa `q_norm` về `[-1, 1]` theo đúng giới hạn khớp của UR3e (`ur3e.yaml`), tính thêm `(q_sin, q_cos)` để tránh đứt quãng góc ở `±π`, chuẩn hóa vận tốc `dq_norm`, giữ nguyên `gripper ∈ [0, 1]` và `tcp_pos_m`.
   * **Hình ảnh RGB / RGB-D**: biến đổi ma trận ảnh `(H, W, 3)` (hàng trăm nghìn byte) thành các con số đặc trưng ngữ nghĩa theo từng màu vật thể: `detected` (`0/1`), `area_ratio`, tâm ảnh chuẩn hóa `(cx_norm, cy_norm)`, kích thước `(w_norm, h_norm)`, và tọa độ 3D `[world_x_m, world_y_m, world_z_m, yaw_rad]` khi có depth.
   * **Định dạng đầu ra chuẩn ML**: lưu nối tiếp (ít tốn RAM trên board 4 GB) ra `samples.jsonl`, `features.csv` (có tên cột rõ ràng để mở bằng Excel/pandas/scikit-learn), và export `.npz` (`X`, `y` dạng `float32`) cho PyTorch.

3. **Giải quyết bài toán nhận diện vật thể & điều khiển robot theo rule-based (`edge/rule_controller.py`)**:
   * Nhận diện vật thể mục tiêu từ câu lệnh tiếng Anh (hoặc chọn vật lớn nhất trong khung hình).
   * Tính sai số visual servoing `(dx_norm, dy_norm)` so với tâm camera `(0.5, 0.5)`, suy ra bước điều chỉnh khớp tỷ lệ `joint_delta_rad` (bị chặn bởi `MAX_STEP_RAD = 0.08` rad/bước và kẹp trong giới hạn khớp UR3e để đảm bảo an toàn), xuất `q_target_rad`, lệnh đóng/mở `gripper_cmd` (`1.0` khi đã căn tâm và đủ gần), và `cartesian_target` 3D khi có depth.
   * Cơ chế hoàn toàn tất định (deterministic), độ trễ vài mili-giây, không phụ thuộc mạng ngoài hay GPU.

4. **Tuân thủ chặt chẽ rule của `edge/` và tương thích Arduino UNO Q + Arduino App Lab**:
   * Toàn bộ mã xử lý trên board nằm trong `edge/`, **chỉ dùng thư viện chuẩn Python + `numpy` + `Pillow`**, tuyệt đối không import `fable_robot` hay `mujoco` — chạy giống hệt nhau trên Debian `aarch64` của UNO Q và trong `pytest` trên PC.
   * Giao tiếp qua HTTP/1.1 (`adb forward` hoặc SSH tunnel theo đúng `edge/README.md`), không phá vỡ API `/v1/plan` và `/v1/perceive` hiện có, đồng thời tích hợp sẵn `app.yaml` + `Bridge.notify()` + `sketch.ino` cho Arduino App Lab.
