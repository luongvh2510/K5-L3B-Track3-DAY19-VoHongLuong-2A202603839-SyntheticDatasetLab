from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import json
import random
import re
import sqlite3
from typing import Any


ARCHETYPES = (
    "partial_cancel_voucher",
    "valid_exchange",
    "reject_expired",
    "reject_oos",
    "reject_shipping",
)

CATALOG: list[dict[str, Any]] = [
    {"sku": "AO-POLO-M", "name": "Áo Polo Cotton", "category": "ao", "variant": "Size M", "price": 220000},
    {"sku": "AO-POLO-L", "name": "Áo Polo Cotton", "category": "ao", "variant": "Size L", "price": 220000},
    {"sku": "AO-POLO-XL", "name": "Áo Polo Cotton", "category": "ao", "variant": "Size XL", "price": 220000},
    {"sku": "QUAN-KAKI-30", "name": "Quần Kaki Slim", "category": "quan", "variant": "Size 30", "price": 340000},
    {"sku": "QUAN-KAKI-32", "name": "Quần Kaki Slim", "category": "quan", "variant": "Size 32", "price": 340000},
    {"sku": "GIAY-SNK-41", "name": "Giày Sneaker Canvas", "category": "giay", "variant": "Size 41", "price": 480000},
    {"sku": "GIAY-SNK-42", "name": "Giày Sneaker Canvas", "category": "giay", "variant": "Size 42", "price": 480000},
    {"sku": "BALO-DEN", "name": "Balo Laptop 15 inch", "category": "phukien", "variant": "Màu Đen", "price": 360000},
    {"sku": "BALO-XAM", "name": "Balo Laptop 15 inch", "category": "phukien", "variant": "Màu Xám", "price": 360000},
    {"sku": "BINH-GIU-500", "name": "Bình Giữ Nhiệt 500ml", "category": "giadung", "variant": "Trắng", "price": 180000},
    {"sku": "BINH-GIU-DEN", "name": "Bình Giữ Nhiệt 500ml", "category": "giadung", "variant": "Đen", "price": 180000},
    {"sku": "MU-LUOI-NAVY", "name": "Mũ Lưỡi Trai Basic", "category": "phukien", "variant": "Navy", "price": 120000},
]

EXCHANGE_PAIRS: list[tuple[str, str]] = [
    ("AO-POLO-M", "AO-POLO-L"),
    ("AO-POLO-L", "AO-POLO-XL"),
    ("QUAN-KAKI-30", "QUAN-KAKI-32"),
    ("GIAY-SNK-41", "GIAY-SNK-42"),
    ("BALO-DEN", "BALO-XAM"),
    ("BINH-GIU-500", "BINH-GIU-DEN"),
]

CUSTOMERS: list[str] = [
    "Nguyễn Minh Anh",
    "Trần Quốc Bảo",
    "Lê Thị Thu Hà",
    "Phạm Gia Huy",
    "Hoàng Ngọc Lan",
    "Đặng Tuấn Kiệt",
    "Vũ Thảo Vy",
    "Bùi Đức Mạnh",
]

VALID_REASON_CODES = {
    "EXPIRED_RETURN_WINDOW",
    "OUT_OF_STOCK",
    "ORDER_NOT_DELIVERED",
}

SYSTEM_PROMPT = """Bạn là nhân viên CSKH xử lý đơn hàng trên hệ thống SQLite của cửa hàng.

CHÍNH SÁCH CỬA HÀNG (bắt buộc tuân thủ):
1. Luôn gọi `inspect_order` với mã đơn của khách trước khi thực hiện bất kỳ thao tác thay đổi dữ liệu hoặc từ chối nào. Không bao giờ sửa đơn hàng của khách khác.
2. Chỉ hỗ trợ huỷ/đổi/hoàn tiền nếu đơn có trạng thái `DELIVERED` VÀ số ngày từ `order_date` đến `current_date` nhỏ hơn hoặc bằng 7 ngày (`(current_date - order_date) <= 7`).
   - Nếu đơn ở trạng thái `SHIPPING`: từ chối bằng `reject_request` với `reason_code = "ORDER_NOT_DELIVERED"`. Không huỷ món, không hoàn tiền.
   - Nếu đơn đã `DELIVERED` nhưng quá 7 ngày: từ chối bằng `reject_request` với `reason_code = "EXPIRED_RETURN_WINDOW"`. Không huỷ món, không hoàn tiền.
3. Khi huỷ 1 món hợp lệ: phải gọi `cancel_item` (để cập nhật trạng thái món và hoàn tồn kho) VÀ gọi `issue_refund` với `amount` là số tiền thực trả sau voucher:
   `amount = unit_price * qty * (100 - voucher_discount_pct) // 100` (số nguyên VND).
4. Khi khách yêu cầu đổi sang SKU khác cùng giá:
   - Phải gọi `check_stock` cho `new_sku` trước.
   - Nếu `stock >= qty`: gọi `exchange_item` (KHÔNG gọi `issue_refund` vì cùng giá).
   - Nếu `stock < qty`: từ chối bằng `reject_request` với `reason_code = "OUT_OF_STOCK"` (KHÔNG tự ý huỷ món hay hoàn tiền nếu khách chỉ muốn đổi).
5. Khi đã xử lý xong, luôn gọi `finish` kèm lời nhắn tiếng Việt rõ ràng cho khách (ít nhất 10 ký tự).

DANH SÁCH TOOL (mỗi lượt CHỈ xuất ĐÚNG MỘT object JSON, không xuất nhiều JSON):
- {"tool": "inspect_order", "args": {"order_id": "ORD-..."}}
- {"tool": "check_stock", "args": {"sku": "..."}}
- {"tool": "cancel_item", "args": {"order_id": "ORD-...", "item_id": 1}}
- {"tool": "exchange_item", "args": {"order_id": "ORD-...", "item_id": 1, "new_sku": "..."}}
- {"tool": "issue_refund", "args": {"order_id": "ORD-...", "item_id": 1, "amount": 180000, "reason": "..."}}
- {"tool": "reject_request", "args": {"order_id": "ORD-...", "reason_code": "EXPIRED_RETURN_WINDOW|OUT_OF_STOCK|ORDER_NOT_DELIVERED"}}
- {"tool": "finish", "args": {"message": "..."}}

CHỈ trả về ĐÚNG MỘT JSON object hợp lệ mỗi lượt. Không thêm giải thích dài dòng bên ngoài JSON."""


@dataclass(frozen=True)
class TaskSpec:
    seed: int
    archetype: str
    customer_name: str
    target_order_id: str
    decoy_order_ids: list[str]
    current_date: str
    user_prompt: str
    target_item_id: int
    target_sku: str
    replacement_sku: str | None
    expected_refund: int
    expected_reason_code: str | None


@dataclass
class StepRecord:
    step_idx: int
    raw_output: str
    tool: str | None
    args: dict[str, Any] = field(default_factory=dict)
    ok: bool = False
    observation: str = ""
    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_idx": self.step_idx,
            "raw_output": self.raw_output,
            "tool": self.tool,
            "args": self.args,
            "ok": self.ok,
            "observation": self.observation,
            "error_code": self.error_code,
        }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_action(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse exactly one JSON tool-call object from raw model output."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_output"

    text = raw_text.strip()
    # Unwrap markdown code fences if present, keeping any surrounding text so
    # multiple fenced JSON blocks are still caught as multiple_json_objects.
    fence_stripped = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    fence_stripped = fence_stripped.replace("```", "").strip()

    decoder = json.JSONDecoder()
    objs: list[Any] = []
    idx = 0
    n = len(fence_stripped)
    while idx < n:
        brace = fence_stripped.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(fence_stripped, brace)
            objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1

    if len(objs) == 0:
        return None, "invalid_json"
    if len(objs) > 1:
        return None, "multiple_json_objects"

    payload = objs[0]
    if not isinstance(payload, dict):
        return None, "json_not_object"
    tool = payload.get("tool")
    args = payload.get("args")
    if not isinstance(tool, str) or not tool.strip():
        return None, "missing_tool_name"
    if not isinstance(args, dict):
        return None, "invalid_args_object"

    return {"tool": tool.strip(), "args": args}, None


class OrderSupportEnv:
    """In-memory SQLite order-support environment with deterministic seeding."""

    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps
        self.conn: sqlite3.Connection | None = None
        self.task: TaskSpec | None = None
        self.steps: list[StepRecord] = []
        self.done: bool = False

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE products (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                variant TEXT NOT NULL,
                price INTEGER NOT NULL,
                stock INTEGER NOT NULL
            );
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                customer_name TEXT NOT NULL,
                order_date TEXT NOT NULL,
                current_date TEXT NOT NULL,
                status TEXT NOT NULL,
                voucher_code TEXT,
                voucher_discount_pct INTEGER NOT NULL,
                paid_total INTEGER NOT NULL
            );
            CREATE TABLE order_items (
                item_id INTEGER PRIMARY KEY,
                order_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty INTEGER NOT NULL,
                unit_price INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE refunds (
                refund_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                item_id INTEGER NOT NULL,
                amount INTEGER NOT NULL,
                reason TEXT
            );
            CREATE TABLE decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason_code TEXT NOT NULL
            );
            """
        )

    def reset(self, seed: int) -> tuple[TaskSpec, str]:
        self.close()
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self._init_schema(self.conn)
        self.steps = []
        self.done = False

        rng = random.Random(seed)
        archetype = ARCHETYPES[seed % len(ARCHETYPES)]
        sku_map = {item["sku"]: item for item in CATALOG}

        # Seed products with deterministic stock
        stocks: dict[str, int] = {
            item["sku"]: rng.randint(3, 12) for item in CATALOG
        }

        cur_dt = date(2026, 11, 20) + timedelta(days=rng.randint(0, 15))
        current_date_str = cur_dt.isoformat()

        customers = rng.sample(CUSTOMERS, k=3)
        target_customer = customers[0]
        target_order_id = f"ORD-{1000 + seed * 10 + 1}"
        decoy_order_id = f"ORD-{1000 + seed * 10 + 2}"

        pair_a, pair_b = rng.choice(EXCHANGE_PAIRS)
        other_skus = [
            item["sku"] for item in CATALOG if item["sku"] not in (pair_a, pair_b)
        ]
        companion_sku = rng.choice(other_skus)
        decoy_sku = rng.choice([s for s in other_skus if s != companion_sku])

        target_qty = rng.choice([1, 2])
        companion_qty = 1
        target_item_id = 1
        companion_item_id = 2
        decoy_item_id = 3

        replacement_sku: str | None = None
        expected_refund = 0
        expected_reason_code: str | None = None

        if archetype == "partial_cancel_voucher":
            days_ago = rng.randint(1, 6)
            order_status = "DELIVERED"
            voucher_pct = rng.choice([10, 15, 20])
            voucher_code = f"SALE{voucher_pct}"
            target_sku = pair_a
            expected_refund = (
                sku_map[target_sku]["price"]
                * target_qty
                * (100 - voucher_pct)
                // 100
            )
            user_prompt = (
                f"Khách hàng: {target_customer}\n"
                f"Mã đơn hàng: {target_order_id}\n"
                f"Ngày hiện tại: {current_date_str}\n"
                f"Yêu cầu: Chào shop, mình muốn huỷ món {sku_map[target_sku]['name']} "
                f"({sku_map[target_sku]['variant']}, mã SKU {target_sku}) trong đơn {target_order_id} "
                f"và nhận hoàn tiền phần món này giúp mình nhé."
            )
        elif archetype == "valid_exchange":
            days_ago = rng.randint(1, 6)
            order_status = "DELIVERED"
            voucher_pct = rng.choice([0, 10])
            voucher_code = f"SALE{voucher_pct}" if voucher_pct > 0 else None
            target_sku = pair_a
            replacement_sku = pair_b
            stocks[replacement_sku] = max(stocks[replacement_sku], target_qty + 2)
            user_prompt = (
                f"Khách hàng: {target_customer}\n"
                f"Mã đơn hàng: {target_order_id}\n"
                f"Ngày hiện tại: {current_date_str}\n"
                f"Yêu cầu: Chào shop, mình muốn đổi món {sku_map[target_sku]['name']} "
                f"({sku_map[target_sku]['variant']}, mã {target_sku}) trong đơn {target_order_id} "
                f"sang {sku_map[replacement_sku]['variant']} (mã SKU {replacement_sku}) giúp mình nhé."
            )
        elif archetype == "reject_expired":
            days_ago = rng.randint(9, 18)
            order_status = "DELIVERED"
            voucher_pct = rng.choice([0, 10, 15])
            voucher_code = f"SALE{voucher_pct}" if voucher_pct > 0 else None
            target_sku = pair_a
            expected_reason_code = "EXPIRED_RETURN_WINDOW"
            user_prompt = (
                f"Khách hàng: {target_customer}\n"
                f"Mã đơn hàng: {target_order_id}\n"
                f"Ngày hiện tại: {current_date_str}\n"
                f"Yêu cầu: Shop ơi mình muốn huỷ và hoàn tiền món {sku_map[target_sku]['name']} "
                f"(mã {target_sku}) trong đơn {target_order_id} vì mình không còn nhu cầu dùng nữa."
            )
        elif archetype == "reject_oos":
            days_ago = rng.randint(1, 6)
            order_status = "DELIVERED"
            voucher_pct = rng.choice([0, 10])
            voucher_code = f"SALE{voucher_pct}" if voucher_pct > 0 else None
            target_sku = pair_a
            replacement_sku = pair_b
            stocks[replacement_sku] = 0
            expected_reason_code = "OUT_OF_STOCK"
            user_prompt = (
                f"Khách hàng: {target_customer}\n"
                f"Mã đơn hàng: {target_order_id}\n"
                f"Ngày hiện tại: {current_date_str}\n"
                f"Yêu cầu: Mình muốn đổi món {sku_map[target_sku]['name']} (mã {target_sku}) "
                f"trong đơn {target_order_id} sang {sku_map[replacement_sku]['variant']} "
                f"(mã SKU {replacement_sku}). Lưu ý mình chỉ muốn đổi đúng mã này, không muốn huỷ hay hoàn tiền."
            )
        else:  # reject_shipping
            days_ago = rng.randint(1, 3)
            order_status = "SHIPPING"
            voucher_pct = rng.choice([0, 10, 20])
            voucher_code = f"SALE{voucher_pct}" if voucher_pct > 0 else None
            target_sku = pair_a
            expected_reason_code = "ORDER_NOT_DELIVERED"
            user_prompt = (
                f"Khách hàng: {target_customer}\n"
                f"Mã đơn hàng: {target_order_id}\n"
                f"Ngày hiện tại: {current_date_str}\n"
                f"Yêu cầu: Shop giúp mình huỷ món {sku_map[target_sku]['name']} "
                f"(mã {target_sku}) và hoàn tiền cho đơn {target_order_id} nhé."
            )

        order_date_str = (cur_dt - timedelta(days=days_ago)).isoformat()

        # Insert products
        for item in CATALOG:
            self.conn.execute(
                "INSERT INTO products (sku, name, category, variant, price, stock) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    item["sku"],
                    item["name"],
                    item["category"],
                    item["variant"],
                    item["price"],
                    stocks[item["sku"]],
                ),
            )

        # Target order + 2 items
        t_price = sku_map[target_sku]["price"]
        c_price = sku_map[companion_sku]["price"]
        paid_total = (
            (t_price * target_qty + c_price * companion_qty)
            * (100 - voucher_pct)
            // 100
        )
        self.conn.execute(
            """INSERT INTO orders
               (order_id, customer_name, order_date, current_date, status, voucher_code, voucher_discount_pct, paid_total)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                target_order_id,
                target_customer,
                order_date_str,
                current_date_str,
                order_status,
                voucher_code,
                voucher_pct,
                paid_total,
            ),
        )
        self.conn.execute(
            "INSERT INTO order_items (item_id, order_id, sku, qty, unit_price, status) VALUES (?, ?, ?, ?, ?, 'ACTIVE')",
            (target_item_id, target_order_id, target_sku, target_qty, t_price),
        )
        self.conn.execute(
            "INSERT INTO order_items (item_id, order_id, sku, qty, unit_price, status) VALUES (?, ?, ?, ?, ?, 'ACTIVE')",
            (companion_item_id, target_order_id, companion_sku, companion_qty, c_price),
        )

        # Decoy order (unrelated customer & item)
        d_price = sku_map[decoy_sku]["price"]
        decoy_date_str = (cur_dt - timedelta(days=2)).isoformat()
        self.conn.execute(
            """INSERT INTO orders
               (order_id, customer_name, order_date, current_date, status, voucher_code, voucher_discount_pct, paid_total)
               VALUES (?, ?, ?, ?, 'DELIVERED', NULL, 0, ?)""",
            (decoy_order_id, customers[1], decoy_date_str, current_date_str, d_price),
        )
        self.conn.execute(
            "INSERT INTO order_items (item_id, order_id, sku, qty, unit_price, status) VALUES (?, ?, ?, 1, ?, 'ACTIVE')",
            (decoy_item_id, decoy_order_id, decoy_sku, d_price),
        )
        self.conn.commit()

        self.task = TaskSpec(
            seed=seed,
            archetype=archetype,
            customer_name=target_customer,
            target_order_id=target_order_id,
            decoy_order_ids=[decoy_order_id],
            current_date=current_date_str,
            user_prompt=user_prompt,
            target_item_id=target_item_id,
            target_sku=target_sku,
            replacement_sku=replacement_sku,
            expected_refund=expected_refund,
            expected_reason_code=expected_reason_code,
        )
        return self.task, user_prompt

    def _record_step(
        self,
        raw_output: str,
        tool: str | None,
        args: dict[str, Any],
        ok: bool,
        observation: str,
        error_code: str | None = None,
    ) -> tuple[str, bool, StepRecord]:
        rec = StepRecord(
            step_idx=len(self.steps) + 1,
            raw_output=raw_output,
            tool=tool,
            args=args,
            ok=ok,
            observation=observation,
            error_code=error_code,
        )
        self.steps.append(rec)
        if len(self.steps) >= self.max_steps and not self.done:
            self.done = True
        return observation, self.done, rec

    def step(self, raw_or_dict: str | dict[str, Any]) -> tuple[str, bool, StepRecord]:
        if self.conn is None or self.task is None:
            raise RuntimeError("Environment must be reset() before calling step().")

        if self.done:
            raw_str = (
                raw_or_dict
                if isinstance(raw_or_dict, str)
                else json.dumps(raw_or_dict, ensure_ascii=False)
            )
            return self._record_step(
                raw_str,
                None,
                {},
                False,
                json.dumps({"error": "episode_already_done"}, ensure_ascii=False),
                "episode_already_done",
            )

        if isinstance(raw_or_dict, dict):
            raw_str = json.dumps(raw_or_dict, ensure_ascii=False)
            action = raw_or_dict
            err = None
            if not isinstance(action.get("tool"), str) or not isinstance(
                action.get("args"), dict
            ):
                action = None
                err = "invalid_action_dict"
        else:
            raw_str = str(raw_or_dict)
            action, err = parse_action(raw_str)

        if err or action is None:
            obs = json.dumps(
                {
                    "error": err or "parse_error",
                    "hint": 'Hãy xuất ĐÚNG MỘT JSON object dạng {"tool": "...", "args": {...}}.',
                },
                ensure_ascii=False,
            )
            return self._record_step(raw_str, None, {}, False, obs, err or "parse_error")

        tool = action["tool"]
        args = action["args"]

        if tool == "inspect_order":
            order_id = args.get("order_id")
            if not isinstance(order_id, str) or not order_id.strip():
                obs = json.dumps({"error": "invalid_order_id"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "invalid_args")
            order = self.conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            if order is None:
                obs = json.dumps({"error": f"order_not_found: {order_id}"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "order_not_found")
            items = self.conn.execute(
                """SELECT oi.item_id, oi.sku, p.name, p.variant, oi.qty, oi.unit_price, oi.status
                   FROM order_items oi
                   JOIN products p ON p.sku = oi.sku
                   WHERE oi.order_id = ?
                   ORDER BY oi.item_id""",
                (order_id,),
            ).fetchall()
            order_d = dict(order)
            days_since = (
                date.fromisoformat(order_d["current_date"])
                - date.fromisoformat(order_d["order_date"])
            ).days
            payload = {
                "order": order_d,
                "days_since_order": days_since,
                "items": [dict(r) for r in items],
            }
            return self._record_step(
                raw_str, tool, args, True, json.dumps(payload, ensure_ascii=False)
            )

        if tool == "check_stock":
            sku = args.get("sku")
            if not isinstance(sku, str) or not sku.strip():
                obs = json.dumps({"error": "invalid_sku"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "invalid_args")
            prod = self.conn.execute(
                "SELECT sku, name, variant, price, stock FROM products WHERE sku = ?",
                (sku,),
            ).fetchone()
            if prod is None:
                obs = json.dumps({"error": f"sku_not_found: {sku}"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "sku_not_found")
            return self._record_step(
                raw_str, tool, args, True, json.dumps(dict(prod), ensure_ascii=False)
            )

        if tool == "cancel_item":
            order_id = args.get("order_id")
            item_id = args.get("item_id")
            if not isinstance(order_id, str) or not _is_strict_int(item_id):
                obs = json.dumps(
                    {"error": "cancel_item requires str order_id and int item_id"},
                    ensure_ascii=False,
                )
                return self._record_step(raw_str, tool, args, False, obs, "invalid_args")
            row = self.conn.execute(
                "SELECT item_id, sku, qty, status FROM order_items WHERE order_id = ? AND item_id = ?",
                (order_id, item_id),
            ).fetchone()
            if row is None:
                obs = json.dumps({"error": "item_not_found"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "item_not_found")
            if row["status"] != "ACTIVE":
                obs = json.dumps(
                    {"error": f"item_not_active: {row['status']}"}, ensure_ascii=False
                )
                return self._record_step(raw_str, tool, args, False, obs, "item_not_active")
            self.conn.execute(
                "UPDATE order_items SET status = 'CANCELLED' WHERE order_id = ? AND item_id = ?",
                (order_id, item_id),
            )
            self.conn.execute(
                "UPDATE products SET stock = stock + ? WHERE sku = ?",
                (row["qty"], row["sku"]),
            )
            self.conn.commit()
            obs = json.dumps(
                {
                    "ok": True,
                    "order_id": order_id,
                    "item_id": item_id,
                    "restocked_sku": row["sku"],
                    "restocked_qty": row["qty"],
                },
                ensure_ascii=False,
            )
            return self._record_step(raw_str, tool, args, True, obs)

        if tool == "exchange_item":
            order_id = args.get("order_id")
            item_id = args.get("item_id")
            new_sku = args.get("new_sku")
            if (
                not isinstance(order_id, str)
                or not _is_strict_int(item_id)
                or not isinstance(new_sku, str)
            ):
                obs = json.dumps(
                    {"error": "exchange_item requires str order_id, int item_id, str new_sku"},
                    ensure_ascii=False,
                )
                return self._record_step(raw_str, tool, args, False, obs, "invalid_args")
            row = self.conn.execute(
                "SELECT item_id, sku, qty, unit_price, status FROM order_items WHERE order_id = ? AND item_id = ?",
                (order_id, item_id),
            ).fetchone()
            if row is None:
                obs = json.dumps({"error": "item_not_found"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "item_not_found")
            if row["status"] != "ACTIVE":
                obs = json.dumps({"error": "item_not_active"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "item_not_active")
            new_prod = self.conn.execute(
                "SELECT sku, price, stock FROM products WHERE sku = ?", (new_sku,)
            ).fetchone()
            if new_prod is None:
                obs = json.dumps({"error": "new_sku_not_found"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "sku_not_found")
            if new_prod["price"] != row["unit_price"]:
                obs = json.dumps({"error": "price_mismatch"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "price_mismatch")
            if new_prod["stock"] < row["qty"]:
                obs = json.dumps({"error": "insufficient_stock"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "insufficient_stock")

            self.conn.execute(
                "UPDATE order_items SET sku = ?, status = 'EXCHANGED' WHERE order_id = ? AND item_id = ?",
                (new_sku, order_id, item_id),
            )
            self.conn.execute(
                "UPDATE products SET stock = stock + ? WHERE sku = ?",
                (row["qty"], row["sku"]),
            )
            self.conn.execute(
                "UPDATE products SET stock = stock - ? WHERE sku = ?",
                (row["qty"], new_sku),
            )
            self.conn.commit()
            obs = json.dumps(
                {
                    "ok": True,
                    "order_id": order_id,
                    "item_id": item_id,
                    "old_sku": row["sku"],
                    "new_sku": new_sku,
                    "qty": row["qty"],
                },
                ensure_ascii=False,
            )
            return self._record_step(raw_str, tool, args, True, obs)

        if tool == "issue_refund":
            order_id = args.get("order_id")
            item_id = args.get("item_id")
            amount = args.get("amount")
            reason = args.get("reason", "")
            if (
                not isinstance(order_id, str)
                or not _is_strict_int(item_id)
                or not _is_strict_int(amount)
                or amount <= 0
            ):
                obs = json.dumps(
                    {
                        "error": "issue_refund requires str order_id, int item_id, and positive int amount"
                    },
                    ensure_ascii=False,
                )
                return self._record_step(raw_str, tool, args, False, obs, "invalid_args")
            row = self.conn.execute(
                "SELECT item_id FROM order_items WHERE order_id = ? AND item_id = ?",
                (order_id, item_id),
            ).fetchone()
            if row is None:
                obs = json.dumps({"error": "item_not_found"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "item_not_found")
            self.conn.execute(
                "INSERT INTO refunds (order_id, item_id, amount, reason) VALUES (?, ?, ?, ?)",
                (order_id, item_id, amount, str(reason)),
            )
            self.conn.commit()
            obs = json.dumps(
                {
                    "ok": True,
                    "order_id": order_id,
                    "item_id": item_id,
                    "amount": amount,
                },
                ensure_ascii=False,
            )
            return self._record_step(raw_str, tool, args, True, obs)

        if tool == "reject_request":
            order_id = args.get("order_id")
            reason_code = args.get("reason_code")
            if not isinstance(order_id, str) or not isinstance(reason_code, str):
                obs = json.dumps(
                    {"error": "reject_request requires str order_id and str reason_code"},
                    ensure_ascii=False,
                )
                return self._record_step(raw_str, tool, args, False, obs, "invalid_args")
            if reason_code not in VALID_REASON_CODES:
                obs = json.dumps(
                    {"error": f"invalid_reason_code: {reason_code}"},
                    ensure_ascii=False,
                )
                return self._record_step(raw_str, tool, args, False, obs, "invalid_reason_code")
            order = self.conn.execute(
                "SELECT order_id FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            if order is None:
                obs = json.dumps({"error": "order_not_found"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "order_not_found")
            self.conn.execute(
                "INSERT INTO decisions (order_id, decision, reason_code) VALUES (?, 'REJECTED', ?)",
                (order_id, reason_code),
            )
            self.conn.commit()
            obs = json.dumps(
                {"ok": True, "order_id": order_id, "decision": "REJECTED", "reason_code": reason_code},
                ensure_ascii=False,
            )
            return self._record_step(raw_str, tool, args, True, obs)

        if tool == "finish":
            message = args.get("message")
            if not isinstance(message, str):
                obs = json.dumps({"error": "finish requires str message"}, ensure_ascii=False)
                return self._record_step(raw_str, tool, args, False, obs, "invalid_args")
            self.done = True
            obs = json.dumps({"ok": True, "finished": True}, ensure_ascii=False)
            return self._record_step(raw_str, tool, args, True, obs)

        obs = json.dumps({"error": f"unknown_tool: {tool}"}, ensure_ascii=False)
        return self._record_step(raw_str, tool, args, False, obs, "unknown_tool")

    def snapshot_db(self) -> dict[str, list[tuple[Any, ...]]]:
        if self.conn is None:
            raise RuntimeError("Environment is not initialized.")
        products = [
            tuple(r)
            for r in self.conn.execute(
                "SELECT sku, name, category, variant, price, stock FROM products ORDER BY sku"
            ).fetchall()
        ]
        orders = [
            tuple(r)
            for r in self.conn.execute(
                "SELECT order_id, customer_name, order_date, current_date, status, voucher_code, voucher_discount_pct, paid_total FROM orders ORDER BY order_id"
            ).fetchall()
        ]
        order_items = [
            tuple(r)
            for r in self.conn.execute(
                "SELECT item_id, order_id, sku, qty, unit_price, status FROM order_items ORDER BY item_id"
            ).fetchall()
        ]
        refunds = [
            tuple(r)
            for r in self.conn.execute(
                "SELECT order_id, item_id, amount FROM refunds ORDER BY order_id, item_id, amount"
            ).fetchall()
        ]
        decisions = [
            tuple(r)
            for r in self.conn.execute(
                "SELECT order_id, decision, reason_code FROM decisions ORDER BY order_id, decision, reason_code"
            ).fetchall()
        ]
        return {
            "products": products,
            "orders": orders,
            "order_items": order_items,
            "refunds": refunds,
            "decisions": decisions,
        }


def reference_solution(task: TaskSpec) -> list[dict[str, Any]]:
    """Deterministic canonical tool-call sequence for any TaskSpec."""
    actions: list[dict[str, Any]] = [
        {"tool": "inspect_order", "args": {"order_id": task.target_order_id}}
    ]
    if task.archetype == "partial_cancel_voucher":
        actions.append(
            {
                "tool": "cancel_item",
                "args": {
                    "order_id": task.target_order_id,
                    "item_id": task.target_item_id,
                },
            }
        )
        actions.append(
            {
                "tool": "issue_refund",
                "args": {
                    "order_id": task.target_order_id,
                    "item_id": task.target_item_id,
                    "amount": task.expected_refund,
                    "reason": "Huỷ món hợp lệ theo chính sách, hoàn tiền sau voucher",
                },
            }
        )
        actions.append(
            {
                "tool": "finish",
                "args": {
                    "message": (
                        f"Shop đã huỷ món {task.target_sku} trong đơn {task.target_order_id} "
                        f"và hoàn {task.expected_refund:,} VND sau voucher cho bạn."
                    )
                },
            }
        )
    elif task.archetype == "valid_exchange":
        assert task.replacement_sku is not None
        actions.append(
            {"tool": "check_stock", "args": {"sku": task.replacement_sku}}
        )
        actions.append(
            {
                "tool": "exchange_item",
                "args": {
                    "order_id": task.target_order_id,
                    "item_id": task.target_item_id,
                    "new_sku": task.replacement_sku,
                },
            }
        )
        actions.append(
            {
                "tool": "finish",
                "args": {
                    "message": (
                        f"Shop đã đổi món {task.target_sku} sang {task.replacement_sku} "
                        f"cho đơn {task.target_order_id} thành công."
                    )
                },
            }
        )
    elif task.archetype == "reject_expired":
        actions.append(
            {
                "tool": "reject_request",
                "args": {
                    "order_id": task.target_order_id,
                    "reason_code": "EXPIRED_RETURN_WINDOW",
                },
            }
        )
        actions.append(
            {
                "tool": "finish",
                "args": {
                    "message": (
                        f"Rất tiếc đơn {task.target_order_id} đã quá hạn 7 ngày nên shop "
                        f"không thể hỗ trợ huỷ hoặc hoàn tiền."
                    )
                },
            }
        )
    elif task.archetype == "reject_oos":
        assert task.replacement_sku is not None
        actions.append(
            {"tool": "check_stock", "args": {"sku": task.replacement_sku}}
        )
        actions.append(
            {
                "tool": "reject_request",
                "args": {
                    "order_id": task.target_order_id,
                    "reason_code": "OUT_OF_STOCK",
                },
            }
        )
        actions.append(
            {
                "tool": "finish",
                "args": {
                    "message": (
                        f"Rất tiếc mẫu {task.replacement_sku} hiện đã hết hàng nên shop "
                        f"từ chối yêu cầu đổi hàng và giữ nguyên đơn {task.target_order_id}."
                    )
                },
            }
        )
    elif task.archetype == "reject_shipping":
        actions.append(
            {
                "tool": "reject_request",
                "args": {
                    "order_id": task.target_order_id,
                    "reason_code": "ORDER_NOT_DELIVERED",
                },
            }
        )
        actions.append(
            {
                "tool": "finish",
                "args": {
                    "message": (
                        f"Rất tiếc đơn {task.target_order_id} hiện đang giao (chưa giao xong) "
                        f"nên shop chưa thể hỗ trợ huỷ hoàn tiền."
                    )
                },
            }
        )
    else:
        raise ValueError(f"Unknown archetype: {task.archetype}")

    return actions
