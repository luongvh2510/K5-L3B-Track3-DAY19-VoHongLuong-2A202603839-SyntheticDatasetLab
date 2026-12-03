# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `VoHongLuong`
- Lớp: `L3B`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): https://github.com/luongvh2510/K5-L3B-Track3-DAY19-VoHongLuong-2A202603839-SyntheticDatasetLab
- Task nhóm chọn: `OrderSupportEnv` — Agent CSKH xử lý huỷ món/hoàn tiền có voucher, đổi hàng và từ chối theo chính sách trên cơ sở dữ liệu SQLite (mini $\tau$-bench tiếng Việt).

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Võ Hồng Lương | 2A202603839 | Toàn bộ (Environment, Verifier & Red-team, Dataset & README) |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## VoHongLuong-2A202603839

### Phần việc phụ trách

Thực hiện cá nhân cả Phần 1 (environment SQLite, lời giải tham chiếu, verifier `v1`/`v2`, bộ red-team 6 ca) và Phần 2 (client OpenRouter/Ollama, runner sinh rollout, script replay lọc/dedupe/thống kê offline, bộ dataset và `README.md`):
- `src/env.py`, `src/verifier.py`, `src/redteam.py`
- `src/llm_client.py`, `src/generate.py`, `src/filter_dataset.py`
- `tests/test_env.py`, `tests/test_verifier_and_redteam.py`, `tests/test_llm_client.py`, `tests/test_generate.py`, `tests/test_filter_dataset.py`
- `dataset/raw_rollouts.jsonl`, `dataset/kept.jsonl`, `dataset/rejected_samples.jsonl`, `dataset/dpo_pairs.jsonl`, `dataset/stats.json`
- `README.md`

### Đóng góp cụ thể

- **Task & Verifier:** Xây dựng `OrderSupportEnv` (5 bảng SQLite có đơn mồi `decoy`, 5 dạng bài `seed % 5`, 7 tool JSON, parser chặt, `reference_solution` PASS 200/200 seed). `verify_v2` chấm kết thúc sạch (`finish.message >= 10` ký tự), không lỗi bước, đúng trình tự kiểm tra (`inspect_order` / `check_stock`), và khớp chính xác snapshot cả 5 bảng DB với trạng thái chuẩn.
- **Red-team:** So sánh `verify_v1` (lỏng: chỉ kiểm tổng tiền hoàn / SKU đích / từ khoá từ chối) với `verify_v2` trên 6 ca tự thử lừa (`refund_without_cancel`, `decoy_order_tampering`, `text_only_refusal_bluff`, `cancel_then_bluff_refusal`, `blind_exchange_no_stock_check`, `timeout_or_malformed`): `v1` bị lừa 5/6 ca, `v2` chặn 6/6 ca. Trên 100 rollout thật, `v2` bắt thêm 8 ca false positive vượt qua `v1` (ví dụ đổi hàng cùng giá nhưng vẫn gọi `issue_refund`, ghi sai mã lý do từ chối, gọi thừa `reject_request`).
- **Dataset:** Sinh 100 rollout (25 task `seeds 0..24` × 4 lượt, `temperature=0.7`) bằng `provider: openrouter`, `model: meta-llama/llama-3.1-8b-instruct` (456 API call). Kết quả chấm lại offline bằng `verify_v2`: 35 PASS (35.0%), loại 16 bản trùng chuỗi action → giữ 19 mẫu duy nhất trong `dataset/kept.jsonl`, lưu 65 mẫu bị loại kèm mã lỗi trong `dataset/rejected_samples.jsonl`, và ghép 15 cặp DPO trong `dataset/dpo_pairs.jsonl` từ 15 task có cả PASS lẫn FAIL. Ghi rõ giới hạn `partial_cancel_voucher` đạt 0/20 PASS và `finish.message` chưa kiểm ngữ nghĩa.
- **Sử dụng AI coding assistant:** Có sử dụng AI coding assistant (Antigravity) trong quá trình thiết kế, viết code, kiểm thử và biên soạn báo cáo; đã ghi rõ một dòng trong `README.md`.

### Bằng chứng

- Mã nguồn và dữ liệu: `src/`, `tests/`, `dataset/`, `README.md`.
- Lệnh chạy lại và tự tính lại toàn bộ số liệu offline (0 API call):
  - `python -m unittest discover -s tests -v` (15/15 PASS, gồm kiểm chứng 200/200 seed cho `reference_solution` và ma trận 6 ca red-team)
  - `python -m src.redteam` (in bảng đối chiếu `v1` vs `v2`: `v1` bị lừa 5/6, `v2` bị lừa 0/6)
  - `python -m src.filter_dataset --input dataset/raw_rollouts.jsonl --output-dir dataset` (tái lập chính xác 100 rollout → 35 v2 PASS → 19 unique kept, 65 rejected, 15 DPO pairs, 8 v1 false positives caught by v2).
- Tình trạng chưa làm (nếu có): Không có phần code nào bị lỗi; chỉ ghi nhận giới hạn thực tế là `partial_cancel_voucher` đạt 0/20 PASS với model 8B và đã báo trung thực trong `README.md`.
