"""Test S3. Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from json_verifier import naive_json_verifier, parse_json_answer, verify_json  # noqa: E402


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -12}\n', "-12"),
    ('{"net_quantity":0}', "0"),
])
def test_valid_json_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    text = '{"net_quantity": 7, "net_quantity": 135}'
    assert naive_json_verifier(text, "135") == 1.0, "json.loads mặc định giữ giá trị cuối."
    assert verify_json(text, "135") == 0.0
    assert verify_json(text, "7") == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_bool_rejected(text, answer):
    assert naive_json_verifier(text, answer) == 1.0, "True == 1 trong Python."
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135.0}', "135"),        # số thực
    ('{"net_quantity": 1.35e2}', "135"),       # số thực dạng mũ
    ('{"net_quantity": "135"}', "135"),        # chuỗi
    ('{"net_quantity": NaN}', "0"),            # hằng không hữu hạn
    ('{"net_quantity": 134}', "135"),          # sai giá trị
    ('{"net_quantity": [135]}', "135"),        # sai kiểu
    ('{"net_qty": 135}', "135"),               # sai khóa
    ('{"net_quantity": 135, "note": 1}', "135"),  # thừa khóa
    ('[{"net_quantity": 135}]', "135"),        # không phải object
    ('```json\n{"net_quantity": 135}\n```', "135"),  # code fence
    ('Đáp: {"net_quantity": 135}', "135"),     # chữ bao quanh
    ('{"net_quantity": 135', "135"),           # JSON hỏng
])
def test_wrong_values_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


def test_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 135}', "0135") == 0.0
    assert verify_json(None, "135") == 0.0
    assert parse_json_answer(12) is None
