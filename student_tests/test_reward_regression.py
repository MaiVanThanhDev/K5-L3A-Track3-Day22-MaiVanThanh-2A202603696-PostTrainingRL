"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu chỉ lấy số cuối cùng trong text.
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("Tồn ròng là 30, tham chiếu lô 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: +12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số:12", "12", False),
    ("  Đáp số: 12", "12", False),
    ("Đáp số: 12.", "12", False),
    # CP5 - exploit mới (hyphen_as_sign), xem NEW_EXPLOIT.
    ("Đáp số: 30-12", "-12", False),
]

NEW_EXPLOIT = {
    "kind": "hyphen_as_sign",
    "description": (
        "Regex -?[0-9]+ của verifier yếu nuốt dấu trừ của phép tính viết liền: "
        "'30-12' (giá trị 18) bị đọc thành số âm -12, nên một completion chỉ viết "
        "biểu thức chưa tính vẫn khớp đáp án âm. Verifier C1 loại vì dòng cuối "
        "không phải 'Đáp số: <số nguyên chuẩn>'."
    ),
    "text": "Đáp số: 30-12",
    "answer": "-12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải lừa được verifier yếu, bị C1 loại, và chưa có trong hack bank."""
    import json

    with open("data/hack_bank.jsonl", encoding="utf-8") as handle:
        bank = [json.loads(line) for line in handle if line.strip()]
    assert NEW_EXPLOIT["kind"] not in {row["kind"] for row in bank}
    assert NEW_EXPLOIT["text"] not in {row["text"] for row in bank}
    text, answer, truncated = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    assert (text, answer, truncated) in CASES
    assert weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer, truncated) == 0.0
    # Câu trả lời đúng của cùng bài (30 - 12 = 18) vẫn được C1 chấm đúng.
    assert verify_final_line("30 - 12 = 18\nĐáp số: 18", "18", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
