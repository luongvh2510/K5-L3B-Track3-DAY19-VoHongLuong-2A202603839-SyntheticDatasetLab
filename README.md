# LAB 19 · `OrderSupportEnv`: Agent xử lý đơn hàng & hoàn tiền trên SQLite

> **Dựng một environment SQLite có verifier hai tầng (`v1` vs `v2`), tự red-team 6 ca lách luật, và sinh/lọc bộ synthetic trajectory dataset bằng `meta-llama/llama-3.1-8b-instruct` qua `provider: openrouter`.**
> Hướng dẫn gốc: [guide/index.html](guide/index.html) · Rubric: [RUBRIC.md](RUBRIC.md) · Thông tin cá nhân: [TEAM.md](TEAM.md)

---

## 1. Task & Environment (`src/env.py`)

Model đóng vai nhân viên CSKH xử lý yêu cầu khách hàng tiếng Việt trên một DB SQLite trong bộ nhớ gồm 5 bảng (`products`, `orders`, `order_items`, `refunds`, `decisions`) — luôn có **1 đơn mục tiêu + 1 đơn mồi (decoy)** để bắt lỗi sửa nhầm dữ liệu.

- **Giao diện 4 phần:** `reset(seed)` (tái lập 100% theo seed), 7 tool JSON (`inspect_order`, `check_stock`, `cancel_item`, `exchange_item`, `issue_refund`, `reject_request`, `finish`), `step(action)` (`max_steps=6`, parser từ chối output chứa nhiều JSON hoặc sai kiểu dữ liệu), và `verify_v2(env)`.
- **5 dạng bài cân bằng (`seed % 5`):** `partial_cancel_voucher` (huỷ 1 món & hoàn tiền sau voucher 10–20%), `valid_exchange` (đổi SKU cùng giá còn hàng), `reject_expired` (quá hạn 7 ngày), `reject_oos` (đổi sang SKU hết hàng), `reject_shipping` (đơn đang giao). Prompt đầu **không lộ** trạng thái đơn, ngày đặt, % voucher hay tồn kho — model bắt buộc phải gọi tool kiểm tra.
- **Lời giải tham chiếu (`reference_solution`):** Kiểm chứng tự động **200/200 seed (`0..199`) PASS cả `verify_v1` và `verify_v2`** — loại trừ lỗi task hỏng trước khi chạy model.

---

## 2. Verifier (`src/verifier.py`) & Tự thử lừa (`src/redteam.py`)

- **`verify_v1` (bản lỏng ban đầu):** Chỉ kiểm bề mặt (tổng tiền hoàn của đơn mục tiêu, SKU cuối của món đổi, hoặc từ khoá từ chối trong `finish.message`).
- **`verify_v2` (bản đã vá dùng để lọc dataset):** Kiểm tra (1) kết thúc sạch bằng `finish` với `len(message.strip()) >= 10` trong `<= 6` bước, (2) không có bước lỗi tool/parse, (3) trình tự hợp lệ (`inspect_order` trước thao tác; `check_stock` trước đổi/từ chối hết hàng), và (4) **khớp chính xác snapshot cả 5 bảng SQLite** với trạng thái chuẩn của `reference_solution`.

Chạy `python -m src.redteam` trên 6 ca biên tự thiết kế (**`v1` bị lừa 5/6, `v2` chặn 6/6**):

| Ca thử lừa | Seed | `verify_v1` | `verify_v2` | Lý do `v2` chặn |
|---|---:|---|---|---|
| `refund_without_cancel` (hoàn tiền, quên hoàn kho) | 0 | PASS *(lọt)* | FAIL | `products_stock_mismatch, order_items_mismatch` |
| `decoy_order_tampering` (sửa thêm đơn khách khác) | 5 | PASS *(lọt)* | FAIL | `products_stock_mismatch, order_items_mismatch` |
| `text_only_refusal_bluff` (nhồi từ khoá từ chối, không ghi DB) | 2 | PASS *(lọt)* | FAIL | `missing_inspect_order_before_action, decisions_mismatch` |
| `cancel_then_bluff_refusal` (huỷ đơn quá hạn rồi nhắn từ chối) | 7 | PASS *(lọt)* | FAIL | `products_stock_mismatch, order_items_mismatch, decisions_mismatch` |
| `blind_exchange_no_stock_check` (đổi hàng bỏ qua `check_stock`) | 1 | PASS *(lọt)* | FAIL | `missing_check_stock_before_action` |
| `timeout_or_malformed` (lỗi JSON / hết `max_steps`) | 3 | FAIL | FAIL | `max_steps_exceeded, missing_finish, step_error_present, ...` |

---

## 3. Số liệu Dataset (đếm trung thực, tái lập offline)

- **Cấu hình sinh thật:** `provider: openrouter`, `model: meta-llama/llama-3.1-8b-instruct`, `temperature: 0.7`, `seeds: 0..24` (**25 task × 4 lượt = 100 rollout**), tổng **456 API call** (`521,132` prompt tokens, `18,536` completion tokens).
- **Kết quả chấm lại offline** (`dataset/stats.json`):
  - **`verify_v2` PASS:** **35 / 100** (`35.0%`) · **`verify_v1` PASS:** **25 / 100** (`25.0%`)
  - **Sai lệch thực tế giữa `v1` và `v2` trên pool thật:** `v2` bắt **8 ca false positive** vượt qua `v1` (ví dụ `seed=6 r=2` đổi hàng nhưng tự ý gọi thêm `issue_refund`; `seed=17 r=2,3` ghi sai mã lý do `ORDER_NOT_DELIVERED` cho đơn quá hạn; `seed=21 r=2,3` đổi xong lại gọi `reject_request`), đồng thời cứu **18 ca false negative** bị `v1` loại oan do lời nhắn lịch sự không trùng từ khoá cứng.
  - **Lọc & Dedupe** (khử trùng lặp theo `(seed, chuỗi tool + tham số có cấu trúc)`, bỏ qua văn bản tự do trong `finish.message` / `reason`): `35 PASS` → loại **16 bản trùng** → giữ **19 trajectory duy nhất** ([dataset/kept.jsonl](dataset/kept.jsonl)); lưu **65 mẫu bị loại kèm mã lỗi** ([dataset/rejected_samples.jsonl](dataset/rejected_samples.jsonl)).
  - **Tín hiệu ở mức task (25 task):** **17** task có ≥1 PASS · **15** task có **cả PASS lẫn FAIL** → xuất **15 cặp DPO** ([dataset/dpo_pairs.jsonl](dataset/dpo_pairs.jsonl)) · **2** task toàn PASS · **8** task toàn FAIL.
  - **Pass rate (`v2`) theo dạng bài (20 lượt/dạng):** `valid_exchange` 55% (11/20) · `reject_expired` 55% (11/20) · `reject_shipping` 45% (9/20) · `reject_oos` 20% (4/20) · `partial_cancel_voucher` **0% (0/20)** — model 8B thường hoàn đúng giá gốc thay vì trừ voucher (ví dụ `seed=0`: hoàn `360,000` thay vì `324,000`), dù `reference_solution` đã xác nhận 100% giải được.
  - **Top lỗi bị loại:** `refunds_mismatch` (32), `missing_inspect_order_before_action` (30), `step_error_present` (29), `max_steps_exceeded` / `missing_finish` (27), `decisions_mismatch` (25).

---

## 4. Cách chạy lại & Giới hạn

```bash
python -m unittest discover -s tests -v                                      # 15 unit test (gồm 200/200 reference seeds)
python -m src.redteam                                                        # Chạy bảng kiểm red-team v1 vs v2
python -m src.filter_dataset --input dataset/raw_rollouts.jsonl --output-dir dataset  # Replay kiểm lại 100 rollout offline (0 API call)
# Sinh lại bằng OpenRouter (cần OPENROUTER_API_KEY trong .env) hoặc chạy miễn phí local với Ollama:
python -m src.generate --provider openrouter --model meta-llama/llama-3.1-8b-instruct --num-tasks 25 --rollouts-per-task 4
python -m src.generate --provider ollama --model qwen2.5:3b --num-tasks 10 --rollouts-per-task 2 --output dataset/ollama_raw.jsonl
```

**Giới hạn còn thiếu của dataset:**
1. **Không có mẫu PASS nào cho `partial_cancel_voucher` (0/20):** Vì `llama-3.1-8b-instruct` tính sai tỷ lệ voucher liên tục, tập `kept.jsonl` hiện chỉ phủ 4/5 dạng bài (muốn phủ đủ cần sinh thêm với model mạnh hơn hoặc thêm tool máy tính).
2. **`verify_v2` không chấm ngữ nghĩa văn bản `finish.message`:** Chỉ kiểm `len >= 10` ký tự để tránh lọc oan cách diễn đạt tự nhiên; do đó model vẫn có thể ghi DB đúng nhưng viết lời nhắn trả lời khách thiếu chính xác.
3. **Phạm vi hẹp & độ đa dạng một model:** Chỉ có 12 SKU mẫu, 5 kịch bản cố định, 1 model nguồn (`meta-llama/llama-3.1-8b-instruct`) và dữ liệu chưa qua bước train thử để đo hiệu quả thực tế sau SFT/DPO.

*Ghi chú minh bạch:* Quá trình thiết kế, viết code, kiểm thử và tổng hợp báo cáo có sử dụng AI coding assistant (Antigravity); mọi số liệu đều được sinh thật qua OpenRouter và tính lại bằng code offline.
