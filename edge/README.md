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
├── server.py                service HTTP :8090 (`/health`, `/v1/plan`, `/v1/perceive`), stdlib + numpy + Pillow
├── color_planner.py         prompt v5: VLM gọi khối theo màu khi mỗi khối một màu (chỉ thư viện chuẩn)
├── task_planner.py          prompt v6: VLM trả số khối khi có màu lặp; gửi HTTP tới llama-server (chỉ thư viện chuẩn)
├── perception.py            RGB-D → vị trí, yaw, màu của khối trong hệ world (numpy)
├── marks.py                 ảnh gửi VLM: xoay để robot ở cạnh dưới, vẽ số của từng khối (numpy)
└── setup/
    ├── build_llama_cpp.sh   build llama-server + llama-mtmd-cli, ghi commit
    ├── download_models.sh   tải một VLM Q8_0 + mmproj (VLM=smolvlm hoặc lfm25), ghi SHA256
    ├── run_server.sh        chạy llama-server; tham số qua biến môi trường
    ├── edge-vlm.service     unit systemd gọi run_server.sh (model chọn trong ~/edge_vlm/edge-vlm.env)
    └── edge-server.service  unit systemd chạy service edge, sau llama-server
```

Test trên PC (llama-server giả ở `tests/llama_stub.py`, không cần model): `tests/test_edge_task_planner.py`,
`tests/test_edge_perception.py` (so với pose thật trong mô phỏng), `tests/test_edge_marks.py`, `tests/test_edge_server.py`.
Benchmark chạy từ PC: `scripts/vlm_benchmark.py`, gửi ảnh RGB-D tới `/v1/plan` của service như web UI.

Trên board:

```
~/edge_vlm/
├── edge/        bản chép của thư mục này
├── llama.cpp/   source + build
└── models/      file GGUF
```

## Phase 1: cài trên board

1. Từ PC, ở repo root, chép thư mục lên board (thay `<ip>`). PC không có `adb` thì dùng bản đi kèm Arduino App Lab:
   `~/.arduino15/packages/arduino/tools/adb/32.0.0/adb` (`adb push`, `adb shell`, `adb forward` như bên dưới).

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

6. Benchmark từ PC, khi service edge (bước 7) đang chạy và cổng đã forward (`adb forward tcp:8091 tcp:8090`, thêm
   `adb forward tcp:8081 tcp:8080` để đọc `/props`): ở repo root, đặt trong `SETTINGS` của `scripts/vlm_benchmark.py`
   `"service": "http://127.0.0.1:8091"`, `"autostart": False`, `"llama_props": "http://127.0.0.1:8081/props"`, rồi chạy
   `python scripts/vlm_benchmark.py`. Muốn so với lần chạy trên PC thì đặt `"dataset"` là thư mục `dataset/` của lần
   chạy đó, để dùng đúng ảnh và câu lệnh cũ. `summary.json` tự ghi file model và bản build llama.cpp (lấy từ
   `/props`); chép thêm `~/edge_vlm/llama_cpp_commit.txt` và `~/edge_vlm/models/SHA256SUMS` vào thư mục kết quả. RAM
   đo bằng `free -h` hoặc `htop` trên board trong lúc chạy.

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

8. Khi đã chạy ổn, cài systemd để llama-server và service edge tự chạy khi board bật (sửa `User` và đường dẫn trong
   unit nếu khác). Model chọn bằng `~/edge_vlm/edge-vlm.env`, không phải sửa unit; không có file này thì dùng mặc
   định của `run_server.sh` (SmolVLM). Ví dụ với LFM2.5-VL:

   ```bash
   printf '%s\n' "MODEL=$HOME/edge_vlm/models/LFM2.5-VL-450M-Q8_0.gguf" \
       "MMPROJ=$HOME/edge_vlm/models/mmproj-LFM2.5-VL-450m-Q8_0.gguf" > ~/edge_vlm/edge-vlm.env
   ```

   Dừng llama-server và service đang chạy tay (bước 5, 7) để không trùng cổng, rồi:

   ```bash
   sudo cp ~/edge_vlm/edge/setup/edge-vlm.service ~/edge_vlm/edge/setup/edge-server.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now edge-vlm edge-server
   journalctl -u edge-vlm -u edge-server -f
   ```

   - Unit đặt `MLOCK=1`: `run_server.sh` truyền `--load-mode mmap+mlock` (llama.cpp `5e070c0` không còn cờ `--mlock`).
   - Sửa code trong `~/edge_vlm/edge` thì `sudo systemctl restart edge-server`; đổi model trong `edge-vlm.env` thì
     `sudo systemctl restart edge-vlm`.
   - `adb forward` mất mỗi khi board khởi động lại hoặc rút cáp: chạy lại lệnh forward trên PC.

## Trạng thái

**Đã chạy trên board (09/12/2026), giai đoạn A.** Arduino UNO Q 4 GB, Debian 13 (trixie), Python 3.13.5, CPU không có
`asimddp`; kết nối qua cáp USB với `adb` của Arduino App Lab. Số đo đầy đủ: `ARCHITECTURE.md` mục 8, "Kết quả trên
Arduino UNO Q".

- Bước 2: các gói `apt` cài được; numpy 2.2.4 và Pillow 11.1.0 từ Debian. `apt` nâng `libc` theo `build-essential`,
  `needrestart` hỏi khởi động lại service: giữ lựa chọn mặc định là đủ, không cần reboot.
- Bước 3: `build_llama_cpp.sh` build được commit `5e070c0` (như PC) trong 2871 s với `JOBS=2`. Model chép từ PC bằng
  `adb push` thay vì tải lại; SHA256 trùng bản của PC. Thư mục `~/edge_vlm` nằm ở `/home/arduino` (phân vùng riêng,
  18 GB); phân vùng `/` chỉ còn khoảng 1,3 GB sau khi cài gói.
- Bước 4: chạy được cả hai model. 4 thread nhanh nhất: LFM2.5-VL 14,4 s, SmolVLM 48,1 s (gồm nạp model và 128 token).
- Bước 5 và 7: llama-server (LFM2.5-VL, `THREADS=4`) và `python3 -m edge.server` chạy tay; PC gọi qua
  `adb forward tcp:8091 tcp:8090`. Benchmark giai đoạn A qua service: đúng 40/40 câu có khối trên bàn, cả vòng p50
  9,6 s. Web UI chế độ "Arduino UNO Q" chạy đầu-cuối (VLM → lập kế hoạch → thực thi thành công).
- Bước 8: `edge-vlm` (LFM2.5-VL qua `edge-vlm.env`) và `edge-server` đã bật bằng `systemctl enable --now`; một request
  `/v1/plan` từ PC trả lời đúng (VLM 9,0 s, perception 651 ms). Lần thử đầu, `edge-vlm` khởi động lại liên tục với lỗi
  `invalid argument: --mlock`; đã sửa `run_server.sh`. Reboot thử: hai service tự chạy lại 15 s sau khi board khởi động,
  request đầu tiên trả lời đúng (cả vòng 9,75 s); `adb forward` trên PC mất và phải chạy lại.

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
- Test PC: `tests/test_edge_*.py`, `tests/test_task_plan.py` và `tests/test_referring.py` pass (50 test, 08/12/2026).
- `edge-vlm.service` không chạy trên PC (chỉ dùng trên board).
