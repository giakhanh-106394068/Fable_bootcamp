# Kiến trúc Fable Robot + Edge VLM

Tài liệu này mô tả kiến trúc hệ thống: phần mô phỏng đã có trong repo và phần mở rộng edge VLM trên Arduino UNO Q.
Cách cài/chạy xem `README.md`; quy tắc làm việc xem `AGENT.MD`.

**Trạng thái (09/12/2026):** phía PC (mô phỏng → planning → safety → controller) đã có code. Phần board đã có code
và đã chạy thử **trên PC x86**: service HTTP, perception, gọi llama-server với SmolVLM và LFM2.5-VL thật, benchmark
(`edge/`, `scripts/vlm_benchmark.py`). Giai đoạn B (khối trùng màu, VLM chọn khối theo số, mục 8 và 11) đã có code;
VLM zero-shot chỉ đúng 19/100 câu (LFM2.5-VL), nên đã có dữ liệu và notebook huấn luyện adapter, **chưa train**.
**Đã chạy trên Arduino UNO Q (09/12/2026), giai đoạn A:** build llama.cpp, inference, service edge và web UI chế độ
UNO Q đầu-cuối (mục 8, "Kết quả trên Arduino UNO Q"). Số đo khác trong tài liệu là của PC nếu không ghi board. Phía PC đã có
client (`runtime/edge_client.py`) và nút chạy VLM trong web UI, trên laptop hoặc UNO Q. Popup kết quả chạy tiếp plan
một bước: lập kế hoạch với pose khối do perception đo rồi thực thi qua validator (mục 8). Chưa có executor nhiều bước
(mục 10).

## 1. Mục tiêu

UR3e trong MuJoCo nhận một câu lệnh ngôn ngữ cùng ảnh camera. Arduino UNO Q (Qualcomm QRB2210, Debian) chạy VLM và
perception tại chỗ, không dùng cloud. PC chạy mô phỏng, IK, motion planning, safety và thực thi.

Câu hỏi cần trả lời: một VLM ~500M tham số trên board edge có đủ để lập task plan cho robot không, với latency và
RAM bao nhiêu, và tỉ lệ thành công đầu-cuối là bao nhiêu.

| Phase | Nội dung | Trạng thái |
|---|---|---|
| 1. Edge VLM runtime | llama.cpp + SmolVLM-500M trên UNO Q, benchmark | **Đã chạy trên board** (09/12/2026): build, SmolVLM và LFM2.5-VL, 1–4 thread, benchmark giai đoạn A (mục 8) |
| 2. Communication | Service HTTP trên board, client trên PC | **Đã chạy trên board**: service edge trên UNO Q, PC gọi qua `adb forward tcp:8091 tcp:8090`; web UI chế độ UNO Q chạy đầu-cuối (mục 8). llama-server và service chạy bằng systemd (`edge-vlm`, `edge-server`) |
| 3. MuJoCo env | UR3e, 2F-85, camera RGB và RGB-D, khối, ô thả | **Đã có**: scene `rgb_sorting_table`, `rgb_sorting_pairs` (màu lặp), `rgb_sorting_wall`, ... |
| 4. Skill library | IK analytic/numerical, A*, RRT, expert gắp-thả 8 giai đoạn | **Đã có** |
| 5. Task integration | Kiểm tra task plan, executor nhiều bước | Một phần: `ground_command` kiểm màu/ô, `tasks/plan.py` có câu và đáp án chuẩn để chấm điểm; web UI chạy plan một bước với khối VLM chọn (theo màu khi mỗi khối một màu, theo số khi có màu lặp) và đích từ perception (`plan_vlm`); chưa có executor nhiều bước |
| 6. Closed loop | Kiểm tra kết quả, recovery, replan | Một phần: expert lập lại giai đoạn sau STOP; chưa có vòng chụp lại → hỏi lại board |
| 7. Benchmark | Accuracy, latency, success rate | Một phần: `summary.json` của expert; `scripts/vlm_benchmark.py` (task plan, so với luật); perception đo bằng test; chưa có success rate đầu-cuối |

## 2. Phân chia PC / board

| UNO Q (Linux trên QRB2210) | PC (Ubuntu) |
|---|---|
| **VLM**: llama-server + SmolVLM, chỉ nghe `127.0.0.1`. Ảnh + câu lệnh → task plan JSON (khối màu nào, ô nào, thứ tự) | **Mô phỏng MuJoCo**: vật lý, render RGB/depth (sau này: UR3e và camera thật) |
| **Perception**: mask theo màu + depth → pose khối trong hệ `world` | **Client**: gửi ảnh, depth, intrinsics, `world_T_cam`, câu lệnh |
| **Service edge**: nhận request, gọi perception và llama-server, gộp kết quả | **Kiểm tra task plan** theo cảnh |
| | **IK + motion planning** (A*/RRT, kiểm tra va chạm, tham số hóa thời gian) |
| | **SafetyValidator, ActionQueue, controller, executor nhiều bước** |
| | **Kiểm tra kết quả, replan, web UI, log, benchmark** |

Nguyên tắc:

1. **VLM không nằm trong vòng điều khiển.** Vòng điều khiển 25 Hz chạy trên PC. Board trả kết quả chậm chỉ làm
   robot chờ lâu hơn, không làm mất an toàn.
2. **VLM quyết định *cái gì*, hình học quyết định *ở đâu*.** Không dùng tọa độ do VLM sinh ra: khối chỉ 35 × 40 mm,
   cần sai số vài mm.
3. **IK đi cùng motion planning trên PC.** Planner gọi IK ngay trong vòng tìm đường
   (`self.kin.inverse` ở `planning/cartesian.py`); tách IK sang board thì mỗi lần gọi IK phải qua mạng.
4. **Safety độc lập, ở phía thực thi.** Mọi action, kể cả từ plan dựa trên kết quả của board, đều qua
   `SafetyValidator`; action không hợp lệ bị từ chối, không bị clip.
5. **Board không cần MuJoCo hay FK.** PC gửi sẵn pose camera. Với robot thật, PC tính pose này bằng
   FK cộng hand-eye calibration.

## 3. Hiện trạng phía PC

Cấu trúc thư mục xem `README.md`. Luồng dữ liệu của một episode:

```
config.yaml + configs/  ──►  RunConfig (config.py: từ chối khóa lạ và tổ hợp không hợp lệ)
                                   │
Environment (simulation/environment.py) dựng một lần:
  MuJoCoSimulator · MuJoCoRobot · Gripper · CameraRig · Task · Kinematics · CollisionChecker · Planner · Controller
                                   │
run_episode (runtime/inference.py), mỗi bước điều khiển:
  env.reset(seed, instruction|color|drop_zone|layout)        ← luôn reset ở đầu episode
  observe() ─► validate_observation ─► ActionQueue.next_action ─► Policy.predict_action_chunk(obs)   (gọi đồng bộ)
            ─► SafetyValidator.check(action) ─► env.step(action) ─► task.evaluate()
```

- **Policy contract** (`policies/base.py`): `predict_action_chunk(obs)` trả về chunk action tuyệt đối
  `[q1..q6, gripper]`, dài 1..`chunk_size` (50); queue chạy `execution_horizon` (10) action rồi hỏi lại.
- **Expert gắp-thả** (`policies/pick_place_expert.py`): 8 giai đoạn `pre-grasp → descend → close → lift →
  transfer → lower → open → retreat`. Mỗi giai đoạn được lập từ state đo được sau giai đoạn trước. Đích lấy từ
  `self.target = env.task`, là pose thật của khối trong mô phỏng (đặc quyền).
- **Câu lệnh** (`tasks/language.py`): `read_instruction` chỉ nhận câu khớp nguyên văn một mẫu, ví dụ
  "Pick up the {color} block and place it in the {zone} zone". `ground_command` kiểm màu/ô có trong cảnh. Mỗi
  episode chỉ có **một** khối đích và **một** ô thả (`BlockCommand`).
- **Web UI** (`webui/session.py`): một thread sở hữu `Environment`. Lệnh "plan" chạy thử toàn bộ chuỗi gắp-thả
  một cách đồng bộ trong thread đó. Lệnh "execute" từ chối plan nếu robot hoặc khối đã dịch chuyển kể từ lúc lập.

## 4. Luồng một lần thực hiện (thiết kế)

```
PC                                                     UNO Q
1  đưa tay về tư thế quan sát (home)
2  render eih: RGB + depth; K, world_T_cam cùng thời điểm
3  POST /v1/plan  ───────────────────────────────────►  4  giải mã, kiểm input
                                                        5a perception: khối → pose trong world
                                                        5b llama-server: ảnh + câu lệnh → task plan (JSON schema)
   ◄────────────────────────────────────────────────  6  plan + objects + timings
7  kiểm tra plan với cảnh và với các khối board thấy
8  với mỗi bước:
     (từ bước 2) chụp lại → POST /v1/perceive (không gọi VLM) → pose khối mới
     đích ước lượng → expert gắp-thả (IK + A*/RRT) → SafetyValidator → controller
     kiểm tra bước; lệch hoặc thất bại → replan (giới hạn số lần) hoặc hủy
```

VLM chỉ chạy một lần cho cả plan. Trước mỗi bước sau đó, board chỉ chạy lại perception (nhanh): việc thả khối
trước có thể làm xê dịch các khối còn lại.

## 5. Giao tiếp PC ↔ board (v1, `edge/server.py`)

**Transport:** HTTP/1.1 trên TCP. Service edge nghe `127.0.0.1:8090` trên board; llama-server nghe `127.0.0.1:8080`
và không ra ngoài board. Đường vật lý, chọn một:

- `adb forward tcp:8090 tcp:8090` qua cáp USB-C: không cần Wi-Fi, không mở cổng ra LAN. Khuyến nghị khi phát triển
  (cần thử trên board).
- SSH tunnel qua Wi-Fi: `ssh -N -L 8090:127.0.0.1:8090 arduino@<ip>`.
- LAN trực tiếp (`0.0.0.0`): chỉ trong mạng tin cậy, cần thêm xác thực nếu dùng lâu dài.

Không dùng UART thuần: riêng depth 320 × 240 đã 154 KB chưa nén, mất ~13 s ở 115200 baud; và phải tự viết đóng khung, CRC, timeout, ghép
request/response. UART trên UNO Q để dành cho giao tiếp Linux ↔ STM32.

| Endpoint | Làm gì |
|---|---|
| `GET /health` | `{"status": "ok", "busy": false, "api_version": "1", "prompt_version": "v5/v6"}` (v5 khi mỗi khối một màu, v6 khi có màu lặp; `model.prompt_version` của mỗi reply ghi prompt đã dùng); 503 khi llama-server không trả lời |
| `POST /v1/plan` | Perception + VLM: task plan và pose các khối |
| `POST /v1/perceive` | Chỉ perception: pose các khối |

**Request** (`multipart/form-data`, ảnh gửi dạng binary, không base64):

- `rgb`: PNG. Không dùng JPEG: nén màu của JPEG làm nhòe biên khối nhỏ, ảnh hưởng ngưỡng màu.
- `depth`: PNG 16-bit, cùng lưới pixel với `rgb`. Bắt buộc; không bao giờ nén có mất mát.
- `meta`: JSON

```json
{
  "api_version": "1",
  "request_id": "b2c1…",
  "instruction": "Pick up the red block and place it in the green zone",
  "captured_at_s": 12.34,
  "camera": {"key": "eih", "width": 320, "height": 240, "fx": 308.6, "fy": 308.6, "cx": 160, "cy": 120,
             "depth_unit_m": 0.001, "world_T_cam": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
  "scene": {"colors": ["red", "green", "blue"], "zones": ["red", "green", "blue"],
            "block_size_m": [0.035, 0.040, 0.035], "surface_z_m": 0.0}
}
```

Các giá trị số trong ví dụ chỉ để minh họa; PC lấy chúng từ `CameraRig.describe()` / `intrinsics()`,
`CameraRig.optical_pose("eih", "rgb")` và profile scene/robot.

**Response 200:**

```json
{
  "api_version": "1",
  "request_id": "b2c1…",
  "frame": "world",
  "plan": {"status": "ok", "steps": [{"object": 2, "zone": "green"}]},
  "objects": [{"id": 1, "color": "red", "position_m": [-0.449, 0.093, 0.0175], "yaw_rad": 0.54,
               "pixel_uv": [161.2, 98.7], "pixels": 812, "top_pixels": 560, "extent_m": [0.035, 0.040],
               "color_share": 0.97}],
  "timings_ms": {"decode": 0, "perception": 0, "vlm_image": 0, "vlm": 0, "vlm_server": {"prompt_n": 0,
                 "prompt_ms": 0, "predicted_n": 0, "predicted_ms": 0}, "total": 0},
  "model": {"prompt_version": "v6", "usage": {"prompt_tokens": 0, "completion_tokens": 0}},
  "vlm_image_png": "iVBORw0…"
}
```

- `id`: số của khối, 1.. theo thứ tự perception tìm thấy (blob lớn trước). `pixel_uv`: tâm mặt trên trong ảnh gốc
  (cột, hàng). Số này được vẽ lên ảnh gửi VLM (`edge/marks.py`), và plan nêu khối bằng số này (`object`), không bằng
  màu: hai khối có thể cùng màu.
- `plan.status`: `ok` (đúng một bước), `ambiguous` (câu hợp với nhiều khối) hoặc `infeasible` (không khối hay ô nào
  hợp); hai trạng thái sau có `steps` rỗng.
- `vlm_image_png`: ảnh VLM đã nhìn (base64), xoay để robot ở cạnh dưới và có số trên từng khối; web UI hiện ảnh này.

- `vlm` là thời gian chờ llama-server; `vlm_server` là trường `timings` do llama-server trả về.
- `model` của service chưa có tên file model và bản build llama.cpp, vì alias `edge-vlm` giống nhau cho mọi model.
  `scripts/vlm_benchmark.py` lấy hai thông tin này từ `GET /props` của llama-server (`model_path`, `build_info`).
- `/v1/perceive` trả về như trên nhưng không có `plan`, `model` và thời gian của VLM.

**Lỗi:**

- `400`: input sai: thiếu phần, ảnh không phải PNG, depth không phải 16-bit, sai kích thước, `world_T_cam` không
  phải phép biến đổi cứng, câu lệnh của `/v1/plan` không phải tiếng Anh (có ký tự ngoài ASCII).
- `413`: request lớn hơn 16 MiB.
- `422`: VLM không cho ra plan hợp lệ, hoặc perception không thấy khối nào (`/v1/plan`: không có gì để chọn).
- `502`: llama-server lỗi.
- `503`: đang bận. Mỗi lúc chỉ một request, không xếp hàng.
- `504`: VLM quá thời gian (`EDGE_VLM_TIMEOUT_S`, mặc định 120 s).

Thân lỗi: `{"request_id", "error"}`.

## 6. Hệ tọa độ và dữ liệu

- `world` là hệ base của bộ điều khiển UR, đơn vị m, rad; quaternion wxyz (`types.py`, `AGENT.MD`). Mặt bàn ở
  `surface_height_m` (hiện bằng 0).
- Camera dùng hệ quang học OpenCV (x phải, y xuống, z phía trước). `CameraRig.optical_pose(key, stream)` trả về
  `world_T_cam` (4×4). `intrinsics(fovy, w, h)` trả về `fx = fy`, tâm ảnh ở giữa.
- Depth: `uint16`, đơn vị `unit_m` (mặc định 1 mm), 0 = không hợp lệ, căn theo ảnh màu (`aligned_to_colour: true`)
  nên dùng chung K với RGB. Nhiễu 1% có seed (`cameras.reset(seed)`), nên kết quả tái lập được.
- Camera eih gắn trên tay: `world_T_cam` phụ thuộc góc khớp, phải lấy cùng thời điểm với ảnh
  (`Observation.timestamp`). Extrinsics trong config hiện là giá trị tạm, chưa hiệu chuẩn; trong mô phỏng thì
  chính xác tuyệt đối.
- Hai camera dùng chung `width × height` (`CameraRigProfile`): tăng độ phân giải cho VLM là tăng chi phí render cả hai.
- **Đã kiểm bằng render (seed 42, 320 × 240):**
  - e2h: mỗi khối chỉ khoảng 10 px, quá nhỏ cho VLM.
  - eih ở tư thế home: nhìn gần từ trên xuống, thấy rõ cả 3 khối (khoảng 30–40 px); hai ngón kẹp che hai góc trên.

  Theo comment ở `configs/robots/ur3e.yaml`, vùng sinh khối được chọn để eih thấy từ home; mình chưa kiểm tra điều
  này với mọi seed. Ô thả (`place_y` 0,12–0,28 m) có thể nằm ngoài khung hình của eih: vị trí ô lấy từ config (bản đồ
  tĩnh), không lấy từ perception.
  → **Dùng eih ở tư thế home cho cả perception lẫn VLM.**

## 7. Perception (board)

Code ở `edge/perception.py`. Chỉ dùng numpy, không dùng MuJoCo/OpenCV, để cùng một code chạy trên board và chạy được
trong pytest trên PC; Pillow chỉ dùng trong `server.py` để giải mã PNG.

1. Back-project mọi pixel có depth hợp lệ bằng K ra hệ camera, rồi đổi sang `world` bằng `world_T_cam`.
2. Giữ các điểm cao hơn mặt bàn từ 8 mm đến chiều cao khối + 20 mm. Mặt bàn và ô thả phẳng nằm dưới dải này; ngón
   kẹp gần camera eih nằm trên. Không cần mask riêng cho ngón kẹp: trên 100 cảnh đo không có phát hiện thừa.
3. Tách thành các blob liên thông 8 lân cận trên ảnh; bỏ blob dưới 30 pixel.
4. Gán màu theo đa số phiếu hue trong blob (S ≥ 0,35, lệch hue ≤ 25°). Không màu nào chiếm quá 50% thì là
   `unknown`. Hue của đỏ, xanh lá, xanh dương đo từ ảnh render; cam, vàng, tím chưa đo. Camera thật phải đo lại.
5. Mặt trên: các điểm cách độ cao mặt trên khối dưới 4 mm. Dưới 30 điểm (khối bị che, chỉ thấy mặt bên) thì không
   trả về khối đó, không đoán vị trí.
6. Tìm hình chữ nhật có diện tích nhỏ nhất chứa các điểm mặt trên, quét góc mỗi bước 1°, cắt 2% điểm ở hai đầu
   mỗi trục.
   - Tâm xy là tâm hình chữ nhật, không phải trung bình các điểm: mặt bên phía camera kéo trung bình lệch về một cạnh.
   - z = trung vị độ cao mặt trên − ½ chiều cao khối.
   - Yaw là hướng cạnh ngắn, trong [−π/2, π/2).
7. Output: `color`, `position_m`, `yaw_rad`, `pixels`, `top_pixels`, `extent_m`, `color_share`.

**Đo trên mô phỏng** (`rgb_sorting_table`, seed 0–99, eih ở home, 320 × 240, depth nhiễu 1%):

| Chỉ số | Kết quả |
|---|---|
| Tìm đủ khối, đúng màu | 300/300 khối; không cảnh nào thừa hoặc thiếu khối |
| Sai số xy | trung bình 1,84 mm, p95 2,70 mm, max 3,37 mm |
| Sai số z | max 0,61 mm |
| Sai số yaw (mod 90°) | p50 2,1°, p95 5,0°, max 6,6° |
| Nhầm cạnh 35/40 mm (lệch 90°) | 10/300 khối (3,3%) |
| Thời gian, PC i7-9850H | p50 79 ms, max 86 ms |
| Thời gian, Arduino UNO Q | 621 ms và 624 ms (`timings_ms.perception` của 2 request qua web UI, 09/12/2026); chưa đo trên 100 cảnh |

So với pose thật chỉ để chấm điểm; ground truth không đưa vào executor, theo quy ước của `Observation.extras`.
Test: `tests/test_edge_perception.py` (5 seed, có biên an toàn so với số đo trên).

## 8. Task plan và thực thi trên PC

**Service chọn prompt theo màu của các khối perception thấy.** Mỗi khối một màu đã biết (giai đoạn A) thì dùng v5;
có màu lặp hoặc `unknown` thì dùng v6. Cả hai trả về PC cùng một dạng (`status`, `steps: [{object, zone}]`), nên PC
không phân biệt.

**Prompt v5** (`edge/color_planner.py`, giai đoạn A). Phần cố định (vai trò, `Blocks: red, green, blue.`, các ô thả,
một ví dụ), rồi ảnh eih gốc (không xoay, không vẽ số), rồi `Instruction: ...`. Màu trong prompt và trong `enum` là các
màu của cảnh mà perception thấy, theo thứ tự của cảnh. Schema `{"steps": [{"color", "zone"}]}`, 1..số màu bước; service
chỉ nhận câu trả lời một bước (nhiều bước: 422) và đổi màu ra số khối perception đánh; v5 không có cách trả lời `ambiguous`/`infeasible`, nên câu nêu màu không có trên
bàn vẫn nhận một khối (PC so với cách luật đọc và hiện cảnh báo). Prompt, schema và cách kiểm giữ nguyên bản v5 đã
đo ở mục này.

**Prompt v6** (`edge/task_planner.py`, giai đoạn B). Request gửi llama-server có ba phần: phần cố định (vai trò, quy
ước ảnh "robot ở cạnh dưới, trái/phải của ảnh là trái/phải của robot", các ô thả, ba dạng câu trả lời), rồi ảnh eih đã
xoay và đánh số (`edge/marks.py`), rồi danh sách khối và câu lệnh, ví dụ `Blocks: 1 red, 2 red, 3 green, 4 blue.` /
`Instruction: Pick up the red block closest to the robot and place it in the blue zone`. Ảnh được xoay theo bội số
90° sao cho hướng từ robot ra bàn là hướng lên của ảnh (tính từ `world_T_cam`), nên "gần/xa robot" và "trái/phải"
đọc thẳng trên ảnh.

Schema sinh theo từng request từ số của các khối perception thấy và `scene.zones`, gửi qua `response_format`
(json_schema) để grammar ép output. Với llama.cpp commit `5e070c0`, mọi output đều là JSON đúng schema:

```json
{"type": "object", "additionalProperties": false, "required": ["status", "steps"],
 "properties": {"status": {"enum": ["ok", "ambiguous", "infeasible"]},
                "steps": {"type": "array", "minItems": 0, "maxItems": 1,
                  "items": {"type": "object", "additionalProperties": false, "required": ["object", "zone"],
                            "properties": {"object": {"enum": [1, 2, 3, 4]},
                                           "zone": {"enum": ["red", "green", "blue"]}}}}}}
```

Schema chỉ bảo đảm cú pháp. Service còn kiểm `ok` đi với đúng một bước, hai trạng thái kia không có bước nào. PC
(`runtime/edge_client.py`, `webui/session.py`) kiểm: số khối có trong `objects`, ô có trong cảnh; `ambiguous` và
`infeasible` không chạy gì. Sai thì hủy, không chạy một phần.

**Câu lệnh và đáp án chuẩn** (`tasks/referring.py`, `tasks/plan.py`): khối của màu lặp được nêu bằng một quan hệ chỉ ra
đúng một khối: gần/xa robot, bên trái/phải của robot, cạnh khối màu khác (màu đó chỉ có một khối). Quan hệ chỉ được
dùng khi khối thắng các khối cùng màu ít nhất 30 mm (`MARGIN_M`); "gần/xa" phải thắng cả theo chiều sâu phía trước
robot lẫn khoảng cách tới đế. Câu có ba nhóm cách nói: `template` (ngữ pháp mà luật đọc được), `paraphrase` (chỉ dùng
để đánh giá, luật không đọc được) và `train` (chỉ dùng để sinh dữ liệu huấn luyện). Baseline `rule_reading` đọc câu
`template` trên cùng kết quả perception.

Executor chạy lần lượt từng bước:

1. Lấy pose khối: bước đầu dùng kết quả của `/v1/plan`, các bước sau gọi `/v1/perceive`.
2. Tính đích ước lượng: pre-grasp từ `BlockTask.pregrasp_poses_at(pose)`, tâm ô thả từ config.
3. Chạy expert gắp-thả với đích ước lượng qua `ActionQueue` + `SafetyValidator`, như hiện nay.
4. Kiểm tra bước (sau này bằng perception; trong mô phỏng chấm thêm bằng ground truth). Lỗi thì replan, giới hạn số
   lần, rồi hủy.

**Vị trí code:**

| Thành phần | Vị trí | Trạng thái |
|---|---|---|
| Service, perception, gọi llama-server | `edge/server.py`, `edge/perception.py`, `edge/color_planner.py` (v5), `edge/task_planner.py` (v6) | **Đã có**, test trên PC, đã chạy trên UNO Q. Gói riêng, không import `fable_robot`/MuJoCo |
| Câu lệnh có quan hệ, cách luật đọc | `src/fable_robot/tasks/referring.py` | **Đã có**: quan hệ chỉ ra một khối, ba nhóm cách nói, `read` cho câu mẫu |
| Câu benchmark/huấn luyện + chấm điểm | `src/fable_robot/tasks/plan.py` | **Đã có**: `benchmark_items`, `training_items`, `rule_reading` (baseline), `answer_correct` |
| Đánh số khối trên ảnh | `edge/marks.py` | **Đã có**: chỉ numpy; xoay ảnh để robot ở cạnh dưới, vẽ đĩa trắng viền đen có số màu đen trên mặt khối |
| Benchmark task plan | `scripts/vlm_benchmark.py` | **Đã có**: qua service `/v1/plan` như web UI; tự khởi động service trên laptop; chấm VLM và luật trên cùng perception |
| Dữ liệu huấn luyện + notebook | `scripts/vlm_training_data.py`, `notebooks/train_vlm_planner.ipynb` | **Đã có**: ảnh và prompt dựng bằng chính code của service; LoRA trên Colab, xuất GGUF Q8_0 (mục 11) |
| HTTP client của PC | `src/fable_robot/runtime/edge_client.py` | **Đã có**: stdlib `urllib` + numpy + Pillow; mọi lỗi (không kết nối, timeout, HTTP 4xx/5xx, reply sai dạng) thành `EdgeClientError` |
| Gọi VLM từ web UI | `webui/session.py` (`vlm_plan`), `static/app.js` (popup) | **Đã có**: chọn laptop hoặc UNO Q; worker gửi request, mô phỏng vẫn chạy; popup hiện câu trả lời VLM và chuỗi khối kỹ năng sinh từ nó: phát hiện vật → tiếp cận vật (motion plan) → gắp vật → tới điểm thả (motion plan) → thả vật → về home |
| Chạy plan một bước từ web UI | `webui/session.py` (`plan_vlm`, `execute_plan`), `tasks/blocks.py` (`PerceivedTarget`) | **Đã có**: người dùng bấm Lập kế hoạch rồi Thực thi, hoặc **Chạy luôn** (`vlm_plan` với `run`: server xếp `plan_vlm` rồi `execute_plan` khi có kết quả; DỪNG trước đó thì chỉ hiện). Khối và ô theo VLM; đích gắp là pose perception, tâm ô từ config; expert chạy thử cả chuỗi trong mô phỏng, rồi thực thi đúng chuỗi action đó qua validator. Mỗi stage của expert thuộc một khối kỹ năng (`PICK_PLACE_SKILLS`); telemetry báo khối đang lập kế hoạch/thực thi và khối gây lỗi. Chỉ từ cảnh vừa reset (khối còn ở chỗ reset đặt) |
| Tự khởi động service trên laptop | `src/fable_robot/runtime/edge_local.py` | **Đã có**: llama-server + service edge là tiến trình con của web UI, log trong thư mục run |
| Kiểm tra plan với cảnh và `objects` | `_vlm_review` trong `webui/session.py` | Một phần, chỉ để hiển thị: ô có trong cảnh, perception thấy đủ khối, cảnh đổi từ lúc chụp, so với cách luật đọc cùng câu trên cùng perception (`rule_reading`). Executor sẽ cần bản dùng chung, ví dụ trong `tasks/plan.py` |
| Executor nhiều bước | `src/fable_robot/runtime/executor.py` (đề xuất) | Chưa có. Bên trên vòng episode hiện có |
| Cấu hình host/port/timeout | `configs/webui.yaml`: `vlm_laptop_url`, `vlm_board_url`, `vlm_timeout_s`, `vlm_laptop_*` | **Đã có**: loader chỉ nhận URL `http://host:port`; tự khởi động chỉ với URL loopback |

### Kết quả giai đoạn A trên PC (chưa phải board)

Câu gắp-thả một bước tiếng Anh (mục 11), prompt v5.

Cấu hình đo:

- Model: SmolVLM-500M-Instruct Q8_0 + mmproj Q8_0 (ggml-org); LFM2.5-VL-450M Q8_0 + mmproj Q8_0 (LiquidAI).
- llama.cpp `b13094-5e070c036` (commit `5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566`), PC i7-9850H, `THREADS=4`,
  `CTX=2048`.
- `temperature` 0, `max_tokens` 128, ép JSON schema.
- Dữ liệu: 20 cảnh `rgb_sorting_table`, seed 2000–2019, ảnh eih 320 × 240; mỗi cảnh 3 câu khác nhau, tổng 60 câu.
  Cả hai model chạy trên cùng dataset `outputs/runs/20261208-195055_vlm_stage_a/dataset`.

| Model | Đúng | Ảnh mới: latency p50 / p95 | Ảnh mới: token prompt (thời gian) | Token ra | Kết quả |
|---|---|---|---|---|---|
| SmolVLM-500M Q8_0 | 51/60 (85%) | 4,28 / 4,50 s | 149 (3,8 s) | 15 | `outputs/runs/20261208-195055_vlm_stage_a` |
| **LFM2.5-VL-450M Q8_0** | **60/60 (100%)** | **1,41 / 1,44 s** | 202 (1,0 s) | 16 | `outputs/runs/20261208-195303_vlm_stage_a` |

- "Ảnh mới": 19 request mà ảnh khác với request ngay trước, đúng như khi robot gửi một khung hình mới. Hai
  `summary.json` trên được ghi trước khi script tách hai nhóm; số trong bảng tính lại từ `results.jsonl` bằng
  `summarize` hiện tại.
- Câu thứ 2 và 3 của cùng cảnh dùng lại ảnh: SmolVLM lấy cả phần ảnh từ KV cache nên chỉ mất 0,56 s; LFM vẫn
  1,40 s. Con số này không phản ánh lúc chạy thật.
- Mọi output đều là JSON hợp lệ và đúng một bước. 9 câu sai của SmolVLM đều là nhầm màu hoặc nhầm ô.
- **KV cache với LFM:** `cached_tokens` gần bằng 0 ở mọi request, kể cả khi đặt
  `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=0` để llama-server được tạo context checkpoint. Giả thuyết, chưa kiểm: LFM2
  là kiến trúc lai (tích chập + attention), nên trạng thái không quay về được một prefix. Dù vậy, với ảnh mới LFM
  vẫn nhanh hơn SmolVLM trên PC, vì phần tốn thời gian là xử lý ảnh, không phải phần prompt cố định.
- Prompt v1–v4 (còn câu tiếng Việt và câu "xếp hết") đã bỏ. `scripts/vlm_stage_a.py` (gọi thẳng llama-server, schema
  `{color, zone}`) đã được thay bằng `scripts/vlm_benchmark.py`; bản cũ còn trong lịch sử git.

**Kết luận tạm:** trên PC, LFM2.5-VL-450M tốt hơn SmolVLM-500M ở cả độ chính xác (100% so với 85%) và latency với
ảnh mới (1,4 s so với 4,3 s). Tỉ lệ latency trên Cortex-A53 có thể khác; cần đo trên board trước khi chốt model.

### Kết quả giai đoạn B trên PC: zero-shot (chưa phải board, chưa có adapter)

Câu gắp-thả một bước tiếng Anh trên cảnh có khối trùng màu, prompt v6, API v1, đo qua service `/v1/plan` bằng
`scripts/vlm_benchmark.py` (09/12/2026).

Cấu hình đo:

- Model: LFM2.5-VL-450M Q8_0 + mmproj Q8_0 (LiquidAI, file chính thức); SmolVLM-500M-Instruct Q8_0 + mmproj Q8_0
  (ggml-org). llama.cpp `b13094-5e070c036`, PC i7-9850H, `THREADS=4`, `CTX=2048`, `temperature` 0, `max_tokens` 128,
  ép JSON schema.
- Dữ liệu: 20 cảnh `rgb_sorting_pairs` (4 khối, một màu lặp), seed 3000–3019, ảnh eih 320 × 240 đã xoay và đánh số.
  Mỗi cảnh 5 câu: hai câu nêu hai khối trùng màu bằng quan hệ (một câu mẫu, một câu diễn đạt khác), một câu khối màu
  duy nhất, một câu chỉ nêu màu lặp (`ambiguous`), một câu màu không có trên bàn (`infeasible`); tổng 100 câu, 55 câu
  mẫu và 45 câu diễn đạt khác. Hai model chạy trên cùng dataset `outputs/runs/20261208-235632_vlm_benchmark/dataset`.
- Perception tìm đủ và đúng màu mọi khối ở cả 20 cảnh; mọi câu trả lời đều đúng schema.

| Nhóm câu | n | LFM2.5-VL zero-shot | SmolVLM zero-shot | Luật (`rule_reading`) |
|---|---|---|---|---|
| Quan hệ, câu mẫu | 20 | 10 | 7 | 20 |
| Quan hệ, diễn đạt khác | 20 | 5 | 3 | 0 |
| Màu duy nhất, câu mẫu | 14 | 3 | 2 | 14 |
| Màu duy nhất, diễn đạt khác | 6 | 1 | 0 | 0 |
| `ambiguous` (mẫu + khác) | 11 + 9 | 0 | 0 | 11 + 0 |
| `infeasible` (mẫu + khác) | 10 + 10 | 0 | 0 | 10 + 0 |
| **Tổng** | **100** | **19** | **12** | **55** |

| Model | Ảnh mới: latency VLM p50 / p95 | Token prompt ảnh mới | Token ra | Kết quả |
|---|---|---|---|---|
| LFM2.5-VL-450M Q8_0 | 1,56 / 1,64 s (19 request) | 263–271 | 20 | `outputs/runs/20261208-235632_vlm_benchmark` |
| SmolVLM-500M Q8_0 | 4,39 / 4,48 s (19 request) | 318–326 | 42 | `outputs/runs/20261208-235943_vlm_benchmark` |

- Cả hai model luôn trả `ok`, kể cả ở 40 câu cần `ambiguous`/`infeasible`. LFM chọn đúng ô ở 57/60 câu `ok` nhưng
  chọn sai số khối ngay cả khi màu chỉ có một khối (4/20): model không nối số trên ảnh với danh sách khối.
- Luật đọc đúng cả 55 câu mẫu trên pose perception và không đọc được câu nào khác mẫu. Vì vậy điểm cần đạt sau khi
  train là trên câu diễn đạt khác; câu mẫu thì luật đã làm được.
- Câu cùng ảnh: SmolVLM lấy phần ảnh từ KV cache (1,20 s); LFM vẫn 1,56 s, như ở giai đoạn A.

**Kết luận:** zero-shot không dùng được cho giai đoạn B (19% và 12%). Bước tiếp theo là adapter LoRA cho
LFM2.5-VL-450M (mục 11): dữ liệu `outputs/runs/20261208-234722_vlm_training_data.zip` (2000 cảnh seed 100000–101999,
1600 `rgb_sorting_pairs` + 400 `rgb_sorting_table`, perception khớp ở cả 2000 cảnh; 14 483 câu train, 766 câu val tách
theo cảnh), rồi chạy lại benchmark trên đúng dataset trên với GGUF mới.

### Kết quả trên Arduino UNO Q (giai đoạn A, 09/12/2026)

Board và cách chạy:

- Arduino UNO Q 4 GB (RAM 3,6 GiB, zram swap 1,8 GiB), Debian 13 (trixie), Python 3.13.5, numpy 2.2.4 và Pillow
  11.1.0 (gói Debian). 4 nhân aarch64 (`lscpu`: Kryo-V2, tối đa 2016 MHz), cờ `fp asimd evtstrm aes pmull sha1 sha2
  crc32 cpuid`: không có `asimddp`.
- llama.cpp build 13094, commit `5e070c0` như PC, GCC 14.2.0; `build_llama_cpp.sh` với `JOBS=2` mất 2871 s. Model chép
  từ PC bằng `adb push`; SHA256 trùng `models/SHA256SUMS` của PC.
- PC gọi qua cáp USB: `adb forward tcp:8091 tcp:8090` (service) và `tcp:8081 tcp:8080` (llama-server, để đọc `/props`).

`llama-mtmd-cli` (edge/README bước 4): ảnh eih 320 × 240 cảnh `rgb_sorting_table` seed 3000, prompt mô tả tự do,
`-n 128 -c 2048 --temp 0`, mỗi cấu hình một lần. Tổng gồm nạp model (4–5 s) và sinh 128 token; trong ngoặc là thời
gian encode ảnh.

| Model | 1 thread | 2 thread | 3 thread | 4 thread | RAM tối đa |
|---|---|---|---|---|---|
| LFM2.5-VL-450M Q8_0 | 40,5 s (17,7 s) | 20,4 s (8,9 s) | 15,0 s (6,0 s) | **14,4 s (4,7 s)** | 0,93–0,94 GB |
| SmolVLM-500M Q8_0 | 170,8 s (2 × 61,9 s) | 85,5 s (2 × 30,8 s) | 59,0 s (2 × 20,7 s) | 48,1 s (2 × 16,0 s) | 1,03–1,04 GB |

- llama.cpp chia ảnh của SmolVLM làm hai phần nên encode hai lần; trên board SmolVLM chậm hơn LFM khoảng 3 lần.
- Nhiệt độ cao nhất 55,8 °C; thời gian không tăng dần qua 8 lần chạy liên tiếp. Xung CPU không được ghi.
- 4 thread nhanh nhất với cả hai model; service chạy `THREADS=4` (mặc định của `run_server.sh`).

Benchmark qua service `/v1/plan`, LFM2.5-VL-450M, `THREADS=4`, `CTX=2048`, temperature 0, `max_tokens` 128, ép JSON
schema. Dataset `outputs/runs/20261209-130427_vlm_benchmark/dataset`: 20 cảnh `rgb_sorting_table`, seed 3000–3019; mỗi
cảnh một câu mẫu và một câu diễn đạt khác nêu khối màu duy nhất, và một câu nêu màu không có trên bàn (60 câu). Cột v6
đo trước khi service chuyển sang v5 cho khung khác màu.

| Nhóm câu | n | v5 | v6 | Luật (`rule_reading`) |
|---|---|---|---|---|
| Màu duy nhất, câu mẫu | 20 | **20** | 10 | 20 |
| Màu duy nhất, diễn đạt khác | 20 | **20** | 13 | 0 |
| Màu không có trên bàn (mẫu + khác) | 13 + 7 | 0 | 0 | 13 + 0 |
| **Tổng** | **60** | **40** | 23 | 33 |
| VLM p50 / p95, ảnh mới (19 request) | | 8,97 / 9,08 s | 10,30 / 10,40 s | |
| Cả vòng `/v1/plan` p50 / p95, ảnh mới | | 9,61 / 9,71 s | 10,96 / 11,07 s | |
| Kết quả | | `20261209-135947_vlm_benchmark` | `20261209-132336_vlm_benchmark` | |

- v6 sai vì chọn sai khối: ô đúng, khối thường là số 1. v5 chỉ cần chép màu trong câu lệnh. Không prompt nào từ chối
  được câu nêu màu không có trên bàn.
- Mỗi request v5: llama-server báo 200–204 token prompt (kể cả ảnh) trong 8,1–8,3 s, 16 token ra trong khoảng 0,8 s
  (~18 token/s). Như trên PC, LFM không dùng lại KV cache giữa hai câu cùng ảnh; chỉ request trùng hệt request trước
  (cùng ảnh, cùng câu) mới lấy gần hết từ cache (4 token prompt, cả vòng 1,6 s), không phản ánh lúc chạy thật.
- Board và PC (cùng file model, cùng commit): v5 gọi thẳng llama-server trả lời giống nhau 59/60 câu (câu khác là một
  câu màu không có trên bàn, hai bên đều sai); v6 qua service giống 58/60. Trên PC, v5 cũng đúng 40/60 và v6 24/60.
- RAM sau khoảng 250 request: llama-server 1,06 GB (đỉnh 1,065 GB), service edge 50 MB (đỉnh 60 MB); board còn 2,4 GB.
- Web UI chế độ "Arduino UNO Q" (cảnh `rgb_sorting_table` seed 42, `bidirectional_rrt`, Chrome headless): "Pick up the
  red block and place it in the blue zone" → VLM chọn khối red, ô blue (v5; cả vòng 9,65 s, perception 624 ms, VLM
  8,98 s) → lập kế hoạch 8–9 s trên PC → thực thi: thành công, lệch tâm ô 0,1 mm.

**Kết luận:** giai đoạn A chạy đầu-cuối trên UNO Q với LFM2.5-VL-450M và prompt v5: đúng 40/40 câu có khối trên bàn,
khoảng 9,6 s mỗi lệnh, llama-server khoảng 1,06 GB RAM. llama-server và service chạy bằng systemd (edge/README bước
8) và tự chạy lại sau reboot (thử một lần; `adb forward` trên PC phải chạy lại). Chưa đo: p99 trên ≥ 100 request,
xung CPU, chạy lâu dài, SmolVLM qua service.

## 9. Thời gian và lỗi

$$T = T_{\text{truyền}} + T_{\text{perception}} + T_{\text{vision}} + T_{\text{prefill}} + n_{\text{out}} \cdot t_{\text{token}}$$

- **Không có đảm bảo cứng.** Debian không phải RTOS; nhiệt độ có thể làm hạ xung CPU; model mmap đọc nguội từ eMMC.
  Cam kết ở dạng thống kê: p50/p95/p99/max trên ≥ 100 request liên tiếp, tách lần chạy nguội và đã warm-up, ghi
  riêng từng thành phần cùng nhiệt độ và xung CPU.
- **Chặn trên:**
  - `maxItems` cộng `enum` làm JSON hợp lệ dài nhất có độ dài hữu hạn: đếm bằng `/tokenize` rồi đặt `max_tokens`.
  - Cố định độ phân giải và prompt, `temperature` 0.
  - `--mlock` (kèm `LimitMEMLOCK=infinity` trong systemd), không swap.
  - Request warm-up có ảnh sau khi khởi động.
  - `--parallel 1`, service trả 503 khi bận.
- **Phía PC:**
  - Timeout = p99 đo được × hệ số an toàn. Quá hạn thì robot giữ nguyên (hold sẵn có), rồi thử lại hoặc hủy.
  - Kết quả về muộn phải được kiểm tra lại: robot và khối còn như lúc chụp, như `_execute_plan` đang làm.
- **Mô phỏng không phạt latency:** `ActionQueue.next_action` gọi policy đồng bộ, thời gian mô phỏng dừng trong lúc
  chờ board. Vì vậy success rate trong mô phỏng không phản ánh latency; phải báo latency riêng.

**Đã đo trên PC i7-9850H** (cấu hình như mục 8; không dùng được để suy ra số của board, vì kiến trúc CPU khác; số của
board ở mục 8, "Kết quả trên Arduino UNO Q"):

| Thành phần | Kết quả |
|---|---|
| Giải mã PNG trong service | 6–14 ms (2 request) |
| Perception | p50 79 ms (100 cảnh, mục 7) |
| VLM, ảnh mới (prompt v5, mục 8) | SmolVLM p50 4,28 s, p95 4,50 s; LFM2.5-VL p50 1,41 s, p95 1,44 s (19 request mỗi model) |
| Token mỗi request ảnh mới | SmolVLM: 149 token prompt (3,8 s), 15 token ra (0,46 s). LFM: 202 token prompt (1,0 s), 16 token ra (0,36 s) |
| `/v1/plan` đầu-cuối qua service, SmolVLM, prompt v3 | tổng 3,7–3,9 s, trong đó VLM 3,6–3,8 s (2 request) |
| VLM, ảnh mới (prompt v6, 4 khối, mục 8) | LFM2.5-VL p50 1,56 s, p95 1,64 s; SmolVLM p50 4,39 s, p95 4,48 s (19 request mỗi model); qua service đầu-cuối thêm khoảng 0,12 s |

Các con số p50 công bố trước đây cho benchmark giai đoạn A (1,9 s với SmolVLM) đã trộn lẫn các request dùng lại
ảnh từ cache; từ nay script báo riêng nhóm ảnh mới.

## 10. Đánh giá: kiến trúc hiện tại đã sẵn sàng chưa?

**Phase 1–2: không bị chặn.** Hai phase này chạy trên board cùng một client độc lập. Repo chỉ cần cung cấp ảnh
thử (mode `simulation` lưu sẵn `eih.png`).

**Phase 3–7 (tích hợp): nền móng hợp lý nhưng chưa sẵn sàng.**

Điểm có thể dùng lại ngay:

| Điểm | Ở đâu | Dùng cho |
|---|---|---|
| Safety độc lập với policy/planner | `safety/validator.py`, `run_episode` | Plan dựa trên perception vẫn bị kiểm như cũ |
| `Observation` có RGB, depth `uint16`, timestamp; `extras` đặc quyền tách riêng | `types.py` | Dữ liệu gửi board; ranh giới ground truth |
| Mô hình camera | `intrinsics()`, `optical_pose()` | Back-projection trên board |
| Chỗ nối đích ước lượng | `self.target` trong hai expert; `pregrasp_poses_at(pose)` | Thay pose thật bằng pose perception |
| Kiểm màu/ô | `ground_command` | Kiểm task plan |
| Cảnh tái lập | `env.reset(seed, layout=...)`, `task.describe()["layout"]` | Bộ benchmark và ground truth |
| Chặn plan cũ, STOP | `_execute_plan`, `stop_requested` | Kết quả board về muộn |
| Mở rộng policy | `create_policy` báo `NotImplementedError` cho loại lạ | Chỗ thêm loại policy mới |

**Phải sửa trước khi tích hợp** (theo thứ tự ưu tiên):

1. **Không chạy được nhiều bước liên tiếp.** `run_episode` luôn gọi `env.reset` (robot về home, khối được đặt lại);
   `BlockCommand` chỉ có một khối và một ô. Cần đổi khối đích mà không reset vật lý (ví dụ task tự đổi lệnh trên
   cảnh hiện tại) và một vòng thực thi bên trên episode.
2. **Đích vẫn là pose thật: đã xử lý cho expert gắp-thả khi chạy kết quả VLM.** `PerceivedTarget` (`tasks/blocks.py`)
   có cùng giao diện (`pregrasp_poses`, `object_pose()`, `goal_position_m()`, `release_closing_axis()`), dựng từ pose
   perception; web UI đặt nó vào `policy.target`. Expert reaching và nút Lập kế hoạch thường vẫn dùng pose thật.
   Kiểm thử: perception lệch 60 mm thì lần chạy thử thất bại vì kẹp trượt khối (`tests/test_webui.py`).
3. **Gọi board sẽ chặn web UI: đã xử lý cho nút VLM.** Thread sở hữu môi trường chỉ chụp ảnh và dựng request; một
   worker không chạm `Environment` gửi đi, kết quả về qua hàng đợi `vlm_results` và được kiểm trong `tick()`. Trong
   lúc chờ, mô phỏng, telemetry và STOP vẫn chạy. Executor sau này dùng lại cơ chế này. Chế độ headless thì chặn
   được, vì thời gian mô phỏng cũng dừng.
4. **Còn thông tin đặc quyền ngoài đích:** `CollisionChecker` chép `qpos` thật của mô phỏng, nên planner thấy đúng
   vị trí mọi khối; luật tiếp xúc dùng `target_geom_id` thật. Expert gắp-thả còn đo transform kẹp, kiểm tra tuột khối
   và độ nâng bằng pose thật. Lần chạy thử của web UI dùng chính vật lý mô phỏng để xác nhận plan trước khi thực thi.
   Trong mô phỏng có thể chấp nhận, nhưng phải ghi rõ trong kết quả benchmark. Với robot thật, mô hình va chạm phải
   lấy từ perception.

**Rủi ro thiết kế:**

- **Luật vẫn làm được phần lớn việc của VLM:** ở giai đoạn A, câu mẫu được `read_instruction` phân tích tất định và
  màu là định danh khối. Ở giai đoạn B, luật + hình học (`rule_reading` trên pose perception) cũng đọc đúng mọi câu
  theo ngữ pháp mẫu. Việc chỉ VLM làm được là câu nói khác mẫu (`paraphrase`); đây là chỉ số cần theo dõi sau khi
  train, không phải điểm trên câu mẫu.
- **Ảnh nhỏ:** e2h 320 × 240 không đủ cho VLM (mục 6).
- **SmolVLM-500M nhầm màu hoặc ô** ở 9/60 câu một bước tiếng Anh (mục 8, prompt v5, đo trên PC); LFM2.5-VL-450M
  đúng 60/60. Với khối trùng màu (prompt v6), zero-shot chỉ đúng 19/100 (LFM) và 12/100 (SmolVLM) (mục 8). Độ chính
  xác trên board phải giống PC (cùng file model, temperature 0), nhưng chưa kiểm.
- **Yaw ±90°:** nhầm cạnh 35/40 mm ở 3,3% số khối (mục 7). Khi đó expert kẹp ngang cạnh 40 mm; chưa thử xem
  2F-85 có kẹp được không.
- **Ô thả ngoài khung hình eih:** dùng bản đồ tĩnh từ config. Nếu muốn perception cả ô thả thì cần thêm tư thế quan sát.

**Kết luận:** tách lớp rõ, safety độc lập, cảnh tái lập được: đủ làm nền. Bắt đầu Phase 1–2 ngay; trước khi tích
hợp cần làm mục 1–3 ở trên, và chốt cách xử lý mục 4.

## 11. Quyết định đã chốt (08/12/2026)

- Phần cứng: Arduino UNO Q bản **4 GB** (người dùng xác nhận). RAM không phải giới hạn chính với model
  450–500M; giới hạn chính là CPU (vision encoder, prefill).
- Board chạy VLM + perception; PC chạy IK, motion planning, safety, executor, mô phỏng.
- Giao tiếp HTTP, request/response; đường vật lý `adb forward` qua USB-C hoặc Wi-Fi qua SSH tunnel; không dùng UART.
- llama-server chỉ nghe loopback trên board; chỉ service edge nhận request từ PC.
- Model đầu tiên: SmolVLM-500M-Instruct Q8_0 (ggml-org); lưu commit llama.cpp cùng mọi kết quả benchmark.
- Output VLM bị ép bằng JSON schema; tọa độ luôn lấy từ perception, không lấy từ VLM.
- **VLM chỉ nhận câu gắp-thả một bước tiếng Anh** (người dùng chốt): bỏ câu tiếng Việt và câu "xếp hết theo màu".
  Prompt v5/v6 không có bảng từ tiếng Việt và ví dụ "xếp hết"; service trả 400 với câu có ký tự ngoài ASCII; baseline
  (`rule_reading` trong `tasks/plan.py`) không đọc hai loại câu đã bỏ. `read_instruction` của phần mô phỏng vẫn nhận
  câu tiếng Việt như trước.
- Không cam kết thời gian cứng: báo p50/p95/p99 và dùng timeout + hold phía PC.
- **Web UI có hai nơi chạy VLM** (người dùng yêu cầu): laptop (`http://127.0.0.1:8090`, service + llama-server chạy
  ngay trên PC) và Arduino UNO Q (`http://127.0.0.1:8091`, cổng forward tới :8090 của board). Cùng service
  `edge/server.py`, cùng API, chỉ khác URL.
- **Popup VLM là chuỗi khối kỹ năng và điều khiển được robot** (người dùng yêu cầu, 08/12/2026; thay cho "chỉ hiển
  thị"): kết quả VLM sinh chuỗi phát hiện vật → tiếp cận vật (motion plan) → gắp vật → tới điểm thả (motion plan) →
  thả vật → về home, mỗi khối có trạng thái và số liệu riêng. Người dùng bấm Lập kế hoạch rồi Thực thi; nút **Chạy
  luôn** (người dùng yêu cầu, 09/12/2026) làm hai bước đó ngay khi có kết quả, qua đúng các lệnh và kiểm tra ấy, và bị
  hủy nếu bấm DỪNG trước khi có kết quả. Chỉ plan một bước; đích gắp lấy từ perception, tâm ô thả từ config; mọi action vẫn qua `SafetyValidator`.
- **Khung mỗi khối một màu dùng prompt v5** (người dùng chọn, 09/12/2026, chỉ test giai đoạn A): service gửi ảnh gốc,
  VLM gọi khối theo màu, service đổi ra số khối; khung có màu lặp vẫn dùng v6. Lý do: trên board, v5 đúng 40/40 câu
  có khối trên bàn, v6 23/40 (mục 8). Adapter LoRA (bên dưới) được huấn luyện với prompt v6, cả trên cảnh khác màu:
  nếu adapter giúp v6 vượt v5 trên khung khác màu thì xem lại quyết định này.
- **Chế độ laptop tự khởi động** (người dùng yêu cầu, không muốn mở nhiều terminal): khi service chưa trả lời,
  web UI chạy llama-server (qua `run_server.sh`) và `python -m edge.server` thành tiến trình con, rồi tắt chúng khi web
  UI dừng. Service đã chạy sẵn thì dùng luôn, không tắt. Model của laptop mặc định là LFM2.5-VL-450M (đúng 60/60 trên
  PC). Trên board, service đã chạy với LFM2.5-VL-450M (mục 8); "model đầu tiên" ở trên chưa đổi, chờ xem giấy phép LFM.
- **Vai trò VLM theo hai giai đoạn:**
  - **A (hiện tại):** VLM chỉ là đối tượng để đo: nó làm đúng việc luật đang làm (3 khối khác màu, câu gắp-thả một
    bước tiếng Anh theo mẫu). Đo độ chính xác so với parser + luật làm baseline, cùng latency và RAM trên board.
    Schema `{color, zone}` như mục 8.
  - **B (đã làm, 08/12/2026, người dùng yêu cầu "thêm một khối phôi cùng màu với một trong 3 khối"):** scene
    `rgb_sorting_pairs` có 4 khối, một màu lặp (`repeated_colors: 1`). Màu không còn là định danh: câu nêu khối bằng
    quan hệ (người dùng chọn: quan hệ với vật khác; trái/phải, gần/xa robot; chỉ câu tiếng Anh). Perception đánh số
    khối, service vẽ số lên ảnh (set-of-mark); VLM trả số khối và `status: ok | ambiguous | infeasible`, không sinh
    tọa độ (prompt v6, API v1, mục 5 và 8). `BlockTask` cho phép màu lặp; câu nêu khối màu lặp được đọc trên vị trí
    thật để chọn đúng khối, hoặc nhận thẳng chỉ số khối (`target`). Các cảnh cũ giữ nguyên chuỗi ngẫu nhiên.
- **Adapter LoRA cho LFM2.5-VL-450M** (người dùng chọn "kịch bản + train adapter mới"; lý do: zero-shot đúng 19/100
  câu, mục 8): huấn luyện trên Colab bằng `notebooks/train_vlm_planner.ipynb`, dữ liệu từ
  `scripts/vlm_training_data.py` (seed 100000+, không trùng benchmark; không dùng câu `paraphrase`). LoRA chỉ trên phần
  ngôn ngữ; gộp vào trọng số rồi chuyển GGUF Q8_0 bằng llama.cpp cùng commit `5e070c0`. mmproj dùng lại bản chính thức:
  chuyển model gốc theo đúng đường này cho tensor trùng từng byte với cả hai file GGUF chính thức của LiquidAI
  (metadata chỉ khác ở các giá trị llama.cpp vốn mặc định cho file cũ; notebook đặt `clean_spaces` false, đúng mặc
  định của LFM2). Prompt huấn luyện trùng prompt llama-server dựng (đã so 6 mẫu: cùng văn bản, cùng số token 264–268,
  trong đó 80 token ảnh). Notebook đã chạy đầu-cuối trên CPU của máy với 4 bước train trên dữ liệu nhỏ; GGUF xuất ra
  nạp được trong llama-server cùng mmproj chính thức.

### Model VLM cho UNO Q

Đã đo trên board (mục 8): LFM2.5-VL-450M nhanh hơn SmolVLM-500M khoảng 3 lần (14,4 s so với 48,1 s ở `llama-mtmd-cli`
4 thread) và đúng 40/40 câu có khối trên bàn qua service với prompt v5. Phần dưới là đề xuất ban đầu, viết trước khi có
số đo của board.

Trên 4 nhân Cortex-A53 chỉ có CPU, chi phí bị chi phối bởi vision encoder (tỉ lệ với số tham số × số patch) và tốc
độ prefill. Một bài đo của bên thứ ba trên UNO Q 4 GB với model text ~1B Q4_0 cho kết quả: đọc prompt ~10 token/s,
sinh ~4,5–5 token/s. Vì vậy prompt phải ngắn; phần cố định đặt trước để llama-server dùng lại KV cache, còn ảnh và
câu lệnh đặt sau cùng.

| Model | Encoder | Vai trò |
|---|---|---|
| SmolVLM-500M-Instruct (ggml-org) | SigLIP 93M, ảnh được đưa về 512 px | Baseline của giai đoạn A, được llama.cpp hỗ trợ chính thức. Trên PC (mục 8): đúng 51/60, ảnh mới 4,3 s |
| LFM2.5-VL-450M (LiquidAI, GGUF chính thức; Q8_0 379 MB + mmproj Q8_0 103 MB, Q4_0 219 MB) | SigLIP2 NaFlex 86M, giữ độ phân giải gốc | Ứng viên so sánh chính. Trên PC (mục 8): đúng 60/60, ảnh mới 1,4 s; không dùng lại được KV cache với llama.cpp b13094. Hãng nói có grounding, có ích cho giai đoạn B. Model card không liệt kê tiếng Việt. Giấy phép LFM Open License v1.0 |
| SmolVLM-256M-Instruct (ggml-org) | Cùng encoder 93M | Dự phòng khi prefill/decode quá chậm: LLM nhỏ hơn, nhưng vision không nhanh hơn |
| InternVL3-1B/2B, Qwen2/2.5-VL, Moondream2, Gemma 3/4 | 300M trở lên, hoặc LLM ≥ 1B | Không dùng trên A53: encoder hoặc prefill quá chậm |

Lượng tử hóa: thử Q8_0 và Q4_0 cho phần LLM; giữ `mmproj` ở độ chính xác cao hơn.

## 12. Câu hỏi mở

- eih có phủ hết vùng sinh khối với mọi seed không: kiểm bằng cách chiếu các góc vùng sinh vào ảnh.
- Tăng độ phân giải camera cho VLM hay giữ 320 × 240: đánh đổi độ chính xác với chi phí render và encode.
- Cách đổi khối đích không reset (sửa mục 10.1): task tự đổi lệnh hay executor dựng lệnh mới.
- Adapter có tổng quát sang cách nói `paraphrase` (không có trong dữ liệu huấn luyện) không: chỉ biết sau khi train
  và chạy `scripts/vlm_benchmark.py` với GGUF mới.
- Điều khoản LFM Open License v1.0 có phù hợp với mục đích dùng LFM2.5-VL không.
- Chốt model cho board: trên cả PC và board, LFM2.5-VL tốt hơn SmolVLM ở độ chính xác lẫn latency (mục 8); còn chờ
  xem lại giấy phép LFM ở trên rồi mới đổi quyết định "model đầu tiên" ở mục 11.
- Latency trên board có chấp nhận được không (khoảng 9,6 s mỗi lệnh, phần lớn là xử lý ảnh và prompt): thử giảm số
  token ảnh (`--image-max-tokens` của LFM2.5-VL) hoặc Q4_0, đo lại cả độ chính xác.
- Số token ảnh thực tế của từng model với ảnh 320 × 240 (xem log của llama-server; LFM2.5-VL chỉnh được bằng
  `--image-max-tokens`).
