# Kết nối Arduino UNO Q với PC

Board và PC nối bằng một cáp USB-C. `adb forward` chuyển một cổng TCP trên PC tới một cổng loopback trên board, nên
không có cổng nào mở ra mạng LAN. `adb` lấy từ bộ công cụ Arduino App Lab:
`~/.arduino15/packages/arduino/tools/adb/32.0.0/adb`.

![Đường kết nối: 2 cổng forward qua 1 cáp USB-C](images/ket_noi.svg)

Không tiến trình nào nghe trên địa chỉ mạng: muốn gọi board thì phải đi qua adb (cáp USB) hoặc một SSH tunnel.

| Cổng trên PC | Cổng trên board | Tiến trình trên board | Ai gọi |
|---|---|---|---|
| 8091 | 8090 | Service edge (`edge/server.py`) | Web UI chế độ "Arduino UNO Q", `scripts/vlm_benchmark.py` |
| 8081 | 8080 | llama-server | Chỉ benchmark, để đọc `/props` (file model, bản build) |

- Mọi tiến trình chỉ nghe `127.0.0.1`: llama-server và service edge trên board, web UI (`:8765`) trên PC. Chưa có đăng
  nhập nên không mở ra LAN.
- Cổng 8090 trên PC dành cho chế độ "laptop" (service chạy ngay trên PC), nên board dùng 8091.
- `adb forward` mất mỗi khi board khởi động lại hoặc rút cáp: chạy lại `adb forward tcp:8091 tcp:8090`.
- Đường thay thế qua Wi-Fi: `ssh -N -L 8091:127.0.0.1:8090 arduino@<ip>` (chưa thử).
- Không dùng UART: riêng ảnh depth 320 × 240 đã 154 KB chưa nén, mất khoảng 13 s ở 115200 baud. UART trên UNO Q để
  cho Linux nói chuyện với vi điều khiển STM32.

## Chạy bằng systemd

Hai unit systemd giữ llama-server và service edge chạy nền trên board; PC chỉ cần forward cổng rồi mở web UI. Lần
reboot thử ngày 09/12/2026: hai service tự chạy lại 15 s sau khi board khởi động, request đầu tiên trả lời đúng sau
9,75 s.

| Unit | Chạy gì | Cấu hình |
|---|---|---|
| `edge-vlm.service` | `run_server.sh` → llama-server, cổng 8080 | `~/edge_vlm/edge-vlm.env`: `MODEL`, `MMPROJ`, `THREADS`; unit đặt `MLOCK=1` |
| `edge-server.service` | `python3 -m edge.server`, cổng 8090, khởi động sau `edge-vlm` | `~/edge_vlm/edge-server.env` (nếu có): `EDGE_PORT`, `EDGE_LLAMA_URL`, `EDGE_VLM_TIMEOUT_S`, `EDGE_MAX_TOKENS` |

Trên board, mọi thứ nằm trong `~/edge_vlm` (`edge/`, `llama.cpp/`, `models/`, các file `.env`), thuộc phân vùng
`/home/arduino` riêng 18 GB. Board: Debian 13 (trixie), Python 3.13.5, numpy 2.2.4 và Pillow 11.1.0 từ gói Debian.

```bash
# Trên PC
ADB=~/.arduino15/packages/arduino/tools/adb/32.0.0/adb
$ADB forward tcp:8091 tcp:8090     # sau mỗi lần board khởi động lại hoặc cắm lại cáp
curl http://127.0.0.1:8091/health  # {"status": "ok", ..., "prompt_version": "v5/v6"}
python main.py                     # web UI, chọn "Arduino UNO Q"

# Trên board ($ADB shell)
systemctl status edge-vlm edge-server
journalctl -u edge-vlm -u edge-server -f
sudo systemctl restart edge-server  # sau khi chép code mới vào ~/edge_vlm/edge
sudo systemctl restart edge-vlm     # sau khi đổi model trong edge-vlm.env
```

Cài từ đầu (build llama.cpp, tải model, cài unit): [`../edge/README.md`](../edge/README.md), bước 1–8.
