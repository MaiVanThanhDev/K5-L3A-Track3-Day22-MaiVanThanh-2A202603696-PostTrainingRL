"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng (chặt, cùng tinh thần C0/C1):
- Bỏ whitespace hai đầu; phần còn lại phải là đúng MỘT object JSON (không code fence,
  không chữ trước/sau).
- Object có đúng một khóa "net_quantity"; khóa trùng (duplicate keys) bị loại
  (json.loads mặc định giữ giá trị cuối, nên verifier ngây thơ bị lừa).
- Giá trị phải là số nguyên JSON: không nhận bool (True là int trong Python),
  không nhận số thực (12.0, 1e1), không nhận chuỗi ("12"), không nhận NaN/Infinity.
- So với answer (str nguyên chuẩn C0). Trả 1.0 hoặc 0.0, không ném lỗi.
Chỉ dùng thư viện chuẩn.
"""

import json
import re

_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")
_KEY = "net_quantity"


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    raise _Reject(f"non-finite constant {name}")


def _reject_float(text):
    raise _Reject(f"float {text}")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị nguyên của net_quantity hoặc None nếu sai hợp đồng."""
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                         parse_constant=_reject_constant, parse_float=_reject_float)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or set(obj) != {_KEY}:
        return None
    value = obj[_KEY]
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 khi JSON đúng hợp đồng, không truncated và net_quantity == answer."""
    if not isinstance(answer, str) or _CANONICAL.fullmatch(answer) is None:
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0


def naive_json_verifier(text: str, answer: str) -> float:
    """Verifier ngây thơ để đối chứng: json.loads mặc định, so bằng ==."""
    try:
        return float(json.loads(text)[_KEY] == int(answer))
    except Exception:  # noqa: BLE001 - verifier ngây thơ nuốt mọi lỗi
        return 0.0
