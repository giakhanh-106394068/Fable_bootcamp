# Tài liệu: Arduino UNO Q ↔ PC

Giải thích bằng hình phần edge VLM. Arduino UNO Q chạy perception và VLM (LFM2.5-VL-450M qua llama.cpp) ngay trên
board; PC chạy mô phỏng MuJoCo, lập kế hoạch chuyển động, kiểm tra an toàn và thực thi. Hai máy nói chuyện bằng HTTP
qua một cáp USB-C. Đo ngày 09/12/2026 với cảnh 3 khối khác màu (giai đoạn A): mỗi lệnh mất khoảng 9,6 s ở phía board
và VLM chọn đúng 40/40 câu có khối trên bàn.

| File | Nội dung |
|---|---|
| [kien_truc.md](kien_truc.md) | Chia việc PC / board, sơ đồ kiến trúc, luồng một lệnh và dữ liệu đi qua `/v1/plan` |
| [ket_noi_uno_q.md](ket_noi_uno_q.md) | Kết nối qua USB-C và `adb forward`, các cổng, chạy bằng systemd, lệnh hay dùng |
| [llama_cpp.md](llama_cpp.md) | llama.cpp trên board: build, model, tham số, prompt v5/v6, thời gian theo số thread |

Tài liệu khác của repo: cài đặt từng bước trên board ở [`../edge/README.md`](../edge/README.md); quyết định đã chốt và
bảng số đo đầy đủ ở [`../ARCHITECTURE.md`](../ARCHITECTURE.md) (mục 8 và 11); cách chạy mô phỏng ở
[`../README.md`](../README.md). Ảnh nằm trong `images/` (SVG viết tay, nền trắng).

## Giới hạn hiện tại

- **Chỉ kiểm giai đoạn A** (mỗi khối một màu). Câu nêu màu không có trên bàn không bị từ chối: prompt v5 không có cách
  trả lời "không làm được" (0/20 câu); popup chỉ cảnh báo khi VLM khác cách luật đọc câu.
- **Khoảng 9,6 s mỗi lệnh**, phần lớn là xử lý ảnh và prompt. Chưa thử giảm số token ảnh (`--image-max-tokens`) hay
  lượng tử Q4_0.
- **Chưa đo:** p99 trên ≥ 100 request, xung CPU, chạy lâu dài, SmolVLM qua service.
- **Forward cổng vẫn làm tay:** sau mỗi lần board khởi động lại hoặc cắm lại cáp phải chạy `adb forward` trên PC; hai
  service trên board thì tự chạy lại.
- **Ảnh đầu vào là ảnh mô phỏng**, chưa phải camera RealSense thật; ngưỡng màu và nhiễu depth phải đo lại với camera thật.
- **Kết nối qua cáp USB**; đường SSH qua Wi-Fi chưa thử.
- **Giấy phép LFM Open License v1.0** chưa được xem xét; "model đầu tiên" trong `ARCHITECTURE.md` vẫn ghi SmolVLM.
- **Adapter LoRA** cho giai đoạn B (huấn luyện bằng prompt v6) có dữ liệu và notebook nhưng chưa train. Nếu adapter
  giúp v6 vượt v5 trên khung khác màu thì xem lại lựa chọn v5.
