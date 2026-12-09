# edge/ — code chạy trên Arduino UNO Q

Phần board của hệ thống: VLM (llama.cpp), service HTTP và perception. Vai trò, API và quyết định đã chốt
xem `ARCHITECTURE.md` (mục 2, 5, 7, 11). Thư mục này được chép lên board; nó không thuộc package `fable_robot`.

## Quy tắc

- Không import `fable_robot` hay MuJoCo: board chỉ có Debian aarch64 và Python hệ thống. Perception chỉ dùng numpy +
  Pillow, để cùng một code chạy được trên board và trong pytest trên PC.
- llama-server chỉ nghe `127.0.0.1`. PC kết nối qua `adb forward` hoặc SSH tunnel.
- Mỗi số đo trên board phải ghi kèm commit llama.cpp (`~/edge_vlm/llama_cpp_commit.txt`), file model
  (`models/SHA256SUMS`) và tham số chạy.

## Cấu trúc

```
edge/
├── README.md
├── GUIDE_UNO_Q_APP_LAB.md   hướng dẫn chạy & giải thích kiến trúc thu dữ liệu train + rule-based cho UNO Q / App Lab
├── server.py                service HTTP :8090 (`/health`, `/v1/status`, `/v1/plan`, `/v1/perceive`, `/v1/ingest`, `/v1/predict`, `/v1/dataset/*`)
├── task_planner.py          prompt + JSON schema, gọi llama-server, kiểm tra plan (chỉ thư viện chuẩn)
├── perception.py            RGB-D → vị trí, yaw, màu của khối trong hệ world (numpy)
├── features.py              RGB[/D] + góc khớp robot → vector số chuẩn hóa để train model (numpy)
├── rule_controller.py       nhận diện vật thể & sinh lệnh điều khiển robot rule-based + tín hiệu MCU (numpy)
├── dataset_store.py         lưu/xuất dataset JSONL, CSV, NPZ an toàn luồng
├── app_lab/                 template Arduino App Lab (`app.yaml`, `python/main.py`, `sketch/sketch.ino`)
└── setup/
    ├── build_llama_cpp.sh   build llama-server + llama-mtmd-cli, ghi commit
    ├── download_models.sh   tải một VLM Q8_0 + mmproj (VLM=smolvlm hoặc lfm25), ghi SHA256
    ├── run_server.sh        chạy llama-server; tham số qua biến môi trường
    └── edge-vlm.service     unit systemd gọi run_server.sh
```

Test trên PC (llama-server giả ở `tests/llama_stub.py`, không cần model): `tests/test_edge_task_planner.py`,
`tests/test_edge_perception.py` (so với pose thật trong mô phỏng), `tests/test_edge_server.py`,
`tests/test_edge_features_and_rules.py` (số hóa RGB + góc khớp, rule-based, dataset, HTTP end-to-end).
Hướng dẫn chi tiết cho chế độ thu dữ liệu & điều khiển rule-based trên Arduino App Lab xem [GUIDE_UNO_Q_APP_LAB.md](GUIDE_UNO_Q_APP_LAB.md).
Benchmark giai đoạn A chạy từ PC: `scripts/vlm_stage_a.py`, gọi thẳng llama-server.

Trên board:

```
~/edge_vlm/
├── edge/        bản chép của thư mục này
├── llama.cpp/   source + build
└── models/      file GGUF
```

## Phase 1: cài trên board

1. Từ PC, ở repo root, chép thư mục lên board (thay `<ip>`):

   ```bash
   ssh arduino@<ip> 'mkdir -p ~/edge_vlm'
   rsync -av edge/ arduino@<ip>:edge_vlm/edge/
   ```

2. Trên board, kiểm tra hệ thống rồi cài gói build:

   ```bash
   uname -m; lscpu; free -h; df -h; cat /etc/os-release; python3 --version
   sudo apt update
   sudo apt install -y git cmake build-essential libcurl4-openssl-dev wget time htop python3-numpy python3-pil
   ```

3. Build llama.cpp và tải model:

   ```bash
   bash ~/edge_vlm/edge/setup/build_llama_cpp.sh      # LLAMA_CPP_REF=<commit> để cố định phiên bản
   bash ~/edge_vlm/edge/setup/download_models.sh      # WGET_ARGS=-4 nếu wget treo khi thử IPv6
   VLM=lfm25 bash ~/edge_vlm/edge/setup/download_models.sh   # model so sánh LFM2.5-VL-450M (ARCHITECTURE.md mục 8)
   ```

4. Thử với ảnh camera eih. Trên PC: đặt `"mode": "simulation"` và `"headless": True` trong `SETTINGS` của
   `main.py`, chạy `python main.py`, rồi chép `outputs/runs/<lần chạy mới nhất>/eih.png` lên `~/edge_vlm/eih.png`.
   Sau đó, trên board:

   ```bash
   cd ~/edge_vlm
   /usr/bin/time -v llama.cpp/build/bin/llama-mtmd-cli \
       -m models/SmolVLM-500M-Instruct-Q8_0.gguf --mmproj models/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf \
       --image eih.png -p "Identify the objects and their colors in this image." \
       -t 4 -c 2048 -n 128 --temp 0
   ```

   Lặp lại với `-t 1`, `2`, `3`, `4`, cùng ảnh và cùng prompt. Ghi lại wall time, `Maximum resident set size`,
   và thời gian encode ảnh / prompt / sinh token mà llama.cpp in ra.

5. Chạy server và kiểm tra:

   ```bash
   bash ~/edge_vlm/edge/setup/run_server.sh           # THREADS=3 CTX=2048 MLOCK=1 ... để đổi tham số
   curl http://127.0.0.1:8080/health                  # terminal khác trên board
   ```

   Từ PC: `adb forward tcp:8080 tcp:8080` (qua cáp USB) hoặc `ssh -N -L 8080:127.0.0.1:8080 arduino@<ip>`,
   rồi `curl http://localhost:8080/health`.

   Chạy LFM2.5-VL thay SmolVLM:

   ```bash
   MODEL=~/edge_vlm/models/LFM2.5-VL-450M-Q8_0.gguf MMPROJ=~/edge_vlm/models/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
       bash ~/edge_vlm/edge/setup/run_server.sh
   ```

6. Benchmark giai đoạn A từ PC, khi `adb forward tcp:8080 tcp:8080` hoặc tunnel đang mở: ở repo root, chạy
   `python scripts/vlm_stage_a.py`. Muốn so với lần chạy trên PC thì đặt `"dataset"` trong `SETTINGS` của script là
   thư mục `dataset/` của lần chạy đó, để dùng đúng ảnh và câu lệnh cũ. `summary.json` tự ghi file model và bản build
   llama.cpp (lấy từ `/props`); chép thêm `~/edge_vlm/llama_cpp_commit.txt` và `~/edge_vlm/models/SHA256SUMS` vào
   thư mục kết quả. RAM đo bằng `free -h` hoặc `htop` trên board trong lúc chạy.

7. Chạy service edge (cần llama-server đang chạy ở bước 5):

   ```bash
   cd ~/edge_vlm && python3 -m edge.server             # EDGE_PORT, EDGE_LLAMA_URL, EDGE_VLM_TIMEOUT_S, EDGE_MAX_TOKENS
   curl http://127.0.0.1:8090/health
   ```

   Từ PC: `adb forward tcp:8091 tcp:8090` hoặc `ssh -N -L 8091:127.0.0.1:8090 arduino@<ip>`. Cổng 8091 trên PC là
   địa chỉ mà chế độ "Arduino UNO Q" của web UI gọi (`vlm_board_url` trong `configs/webui.yaml`); cổng 8090 trên PC
   dành cho service chạy ngay trên laptop. Service nghe
   `127.0.0.1` (đổi bằng `EDGE_HOST`, chỉ trong mạng tin cậy vì chưa có xác thực), mỗi lúc chỉ nhận một request,
   bận thì trả 503.

8. Khi đã chạy ổn, cài systemd cho llama-server (sửa `User` và đường dẫn trong unit nếu khác):

   ```bash
   sudo cp ~/edge_vlm/edge/setup/edge-vlm.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now edge-vlm
   journalctl -u edge-vlm -f
   ```

   Dừng llama-server đang chạy tay trước, để không trùng cổng 8080. Service edge chưa có unit systemd; chạy tay như
   bước 7.

## Trạng thái

**Chưa chạy gì trên board.** Mọi số đo của board (latency, RAM, tokens/s, nhiệt độ) chưa có.

Đã chạy trên PC x86 (Ubuntu, conda env `humanoid`, `EDGE_ROOT=~/edge_vlm_pc`), chỉ để kiểm code và độ chính xác:

- `build_llama_cpp.sh`: build được `llama-server` và `llama-mtmd-cli`, llama.cpp commit
  `5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566`.
- `download_models.sh` (cần `WGET_ARGS=-4` trên mạng này), SHA256 đầy đủ trong `models/SHA256SUMS`:
  - `VLM=smolvlm`: model `9d4612de…1bf4`, mmproj `d1eb8b6b…5150`.
  - `VLM=lfm25`: model `263aca93…12bc`, mmproj `ebfc428b…8561`, khớp SHA256 do Hugging Face công bố.
- `run_server.sh`:
  - SmolVLM + mmproj nạp được, dùng lại KV cache của phần prompt cố định giữa các request.
  - LFM2.5-VL nạp được, nhưng không dùng lại được KV cache (ARCHITECTURE.md mục 8).
- `server.py` trước llama-server thật: `/v1/plan` và `/v1/perceive` trả kết quả đúng định dạng. Số đo xem
  `ARCHITECTURE.md` mục 7–9.
- Test PC: `tests/test_edge_*.py` và `tests/test_task_plan.py` pass (31 test).
- `edge-vlm.service` chưa được thử (PC không chạy unit này).
