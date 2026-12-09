# Kiến trúc và luồng một lệnh

Board chọn khối và đo vị trí; PC lập và chạy chuyển động. Nguyên tắc chia việc: **VLM quyết định cái gì** (gắp khối
nào, đặt vào ô nào), **perception quyết định ở đâu** (tọa độ và góc của khối). VLM không sinh tọa độ và không điều
khiển robot; mọi chuyển động do PC lập và đều qua `SafetyValidator`.

![Kiến trúc: hai máy, sáu thành phần](images/kien_truc.svg)

Ảnh, câu lệnh và kết quả đi qua một request HTTP duy nhất; perception chạy ngay trong tiến trình service edge. Mũi tên
bên trái là vòng điều khiển: action đã qua validator quay về lái robot trong mô phỏng.

| Thành phần | Chạy ở | Code |
|---|---|---|
| Mô phỏng, camera, web UI | PC | `src/fable_robot/simulation/`, `cameras/`, `webui/` |
| Lập kế hoạch, expert gắp-thả | PC | `src/fable_robot/planning/`, `policies/` |
| Kiểm tra an toàn, controller | PC | `src/fable_robot/safety/`, `controllers/` |
| Client gọi board | PC | `src/fable_robot/runtime/edge_client.py` |
| Service edge + perception | Board | `edge/server.py`, `edge/perception.py`, `edge/color_planner.py`, `edge/task_planner.py` |
| llama-server | Board | llama.cpp build trên board, chạy bằng `edge/setup/run_server.sh` |

## Luồng một lệnh

Mỗi lệnh là một request `POST /v1/plan`: PC gửi ảnh và câu lệnh, board trả vị trí các khối và lựa chọn của VLM. Với
**Chạy VLM**, robot chỉ chạy khi người dùng bấm **Lập kế hoạch** rồi **Thực thi** trong popup; **Chạy luôn** tự làm hai
bước đó (8 và 9 trong hình) ngay khi có kết quả, qua đúng các lệnh và kiểm tra ấy. Bấm DỪNG/Esc trước khi có kết quả
thì kết quả chỉ được hiện.

![Luồng một lệnh: 9 bước trên 2 máy](images/luong_mot_lenh.svg)

Bước 2–6 là một request HTTP, khoảng 9,6 s; thời gian chạy thử (bước 8) là 8–13 s ở các lần đã chạy, tuỳ khối và ô.

**PC gửi** (`multipart/form-data`):

- `rgb`: ảnh màu PNG 320 × 240 của camera cổ tay (eih).
- `depth`: ảnh độ sâu PNG 16-bit, cùng lưới pixel.
- `meta` (JSON): thông số camera (K), tư thế camera trong hệ `world` lúc chụp (`world_T_cam`, PC tính từ góc khớp
  robot), màu và ô thả của cảnh, kích thước khối, độ cao mặt bàn, câu lệnh tiếng Anh.

**Board trả về** (JSON):

- `objects`: mỗi khối một số `id`, màu, tâm `position_m` và góc `yaw_rad` trong hệ `world`.
- `plan`: `status` và một bước `{object, zone}`, ví dụ `{"status":"ok","steps":[{"object":1,"zone":"blue"}]}`.
- `timings_ms` (perception, VLM, tổng), `model.prompt_version`, và `vlm_image_png` (đúng ảnh VLM đã thấy, để popup
  hiện lại).

**PC làm tiếp:** kiểm khối và ô có trong cảnh, cảnh chưa đổi từ lúc chụp. Khi người dùng bấm Lập kế hoạch, expert
gắp-thả chạy thử cả chuỗi trong mô phỏng, lấy pose perception đo làm đích gắp, tâm ô thả từ cấu hình cảnh. Bấm Thực thi
thì robot chạy đúng chuỗi action đã chạy thử, từng action qua `SafetyValidator`; STOP/Esc hủy ngay.
