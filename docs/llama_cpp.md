# llama.cpp trên Arduino UNO Q

llama.cpp được build ngay trên board, chỉ dùng CPU, và chạy `llama-server`: một VLM dạng GGUF Q8_0 cùng file `mmproj`
(phần xử lý ảnh), trả lời theo API kiểu OpenAI `/v1/chat/completions`. Với LFM2.5-VL-450M và 4 thread, mỗi lệnh qua
service mất khoảng 9,6 s và llama-server dùng khoảng 1,06 GB RAM (đo 09/12/2026).

**Build** (`edge/setup/build_llama_cpp.sh`): commit `5e070c0` (build 13094), giống bản trên PC; GCC 14.2.0,
`GGML_NATIVE=ON`, `JOBS=2`, mất 2871 s. Chỉ build `llama-server` và `llama-mtmd-cli`.

| Model | File model + mmproj | Vai trò |
|---|---|---|
| LFM2.5-VL-450M Q8_0 (LiquidAI) | 379 MB + 103 MB | Đang chạy trên board, chọn trong `~/edge_vlm/edge-vlm.env` |
| SmolVLM-500M-Instruct Q8_0 (ggml-org) | 437 MB + 109 MB | Mặc định của `run_server.sh` khi không có file `.env`; chậm hơn khoảng 3 lần trên board |

Model được chép từ PC bằng `adb push`; SHA256 trùng bản trên PC.

## Tham số llama-server

`--host 127.0.0.1 --port 8080 --parallel 1 -t 4 -c 2048 -ngl 0 --load-mode mmap+mlock`

- `--parallel 1`: mỗi lúc một request; service edge trả 503 khi bận thay vì xếp hàng.
- `-t 4`: 4 thread nhanh nhất (biểu đồ bên dưới).
- `--load-mode mmap+mlock`: khoá model trong RAM, không bị đẩy ra swap. llama.cpp bản này đã bỏ cờ `--mlock` cũ.

## Request và prompt

Mỗi request gửi llama-server có ba phần theo thứ tự: đoạn prompt cố định, ảnh PNG (base64), rồi
`Instruction: <câu lệnh>`. Request đặt `temperature` 0, `max_tokens` 128 và `response_format` là một JSON schema.
llama-server biến schema thành grammar, nên model chỉ sinh được JSON đúng schema.

| Prompt | Dùng khi | Ảnh VLM thấy | VLM trả lời |
|---|---|---|---|
| v5 (`edge/color_planner.py`) | Mỗi khối một màu (giai đoạn A) | Ảnh gốc | `{"steps":[{"color":"green","zone":"blue"}]}`; service đổi màu ra số khối |
| v6 (`edge/task_planner.py`) | Có màu lặp (giai đoạn B) | Ảnh xoay cho robot ở cạnh dưới, vẽ số lên từng khối | `{"status":"ok","steps":[{"object":2,"zone":"blue"}]}`, hoặc `ambiguous` / `infeasible` |

Service tự chọn prompt theo màu các khối perception thấy. Cả hai trả PC cùng một dạng, nên PC không phân biệt. Trên
board, v5 đúng 40/40 câu có khối trên bàn còn v6 23/40: v6 chọn đúng ô nhưng hay chọn sai khối, thường là khối số 1
(bảng đầy đủ: [`../ARCHITECTURE.md`](../ARCHITECTURE.md) mục 8, "Kết quả trên Arduino UNO Q").

**KV cache:** với LFM2.5-VL, llama-server không dùng lại được phần prompt đã tính giữa hai câu cùng ảnh, nên mỗi câu
tính lại cả ảnh. Chỉ khi request trùng hệt request trước (cùng ảnh, cùng câu) thì gần như toàn bộ lấy từ cache, cả vòng
còn 1,6 s; con số này không phản ánh lúc chạy thật.

## Thời gian theo số thread

![Thời gian llama-mtmd-cli trên UNO Q theo số thread](images/thoi_gian_theo_thread.svg)

`llama-mtmd-cli` trên board, ảnh eih 320 × 240, 128 token ra, mỗi cấu hình 1 lần. Thêm thread thì nhanh hơn, nhưng từ
3 lên 4 thread LFM2.5 chỉ nhanh thêm 0,6 s. SmolVLM chậm hơn chủ yếu vì llama.cpp chia ảnh của nó làm hai phần và
encode hai lần: 2 × 16 s ở 4 thread, so với 4,7 s của LFM2.5. RAM tối đa: LFM2.5 0,93–0,94 GB, SmolVLM 1,03–1,04 GB.
Nhiệt độ CPU cao nhất 55,8 °C; thời gian không tăng dần qua 8 lần chạy liên tiếp.

Khi chạy qua service với prompt v5 (19 request có ảnh mới): VLM p50 8,97 s; cả vòng `/v1/plan` p50 9,61 s, p95 9,71 s.
Trong đó llama-server xử lý khoảng 200 token prompt (kể cả ảnh) mất 8,1–8,3 s và sinh 16 token trả lời mất khoảng
0,8 s; perception mất 0,62–0,65 s. Cấu hình đo: llama.cpp `5e070c0`, model Q8_0, context 2048, temperature 0,
`max_tokens` 128, ép JSON schema.
