"""Test S4 với ví dụ tính tay. Chạy: python -m pytest submission/stretch -q

Ví dụ 1 (advantage), nhóm G = 4, rewards [1, 0, 0, 0]:
  mean = 0.25
  Dr. GRPO: A = r - mean = [0.75, -0.25, -0.25, -0.25]
  GRPO: std mẫu = sqrt((0.5625 + 3*0.0625)/3) = sqrt(0.25) = 0.5
        A = (r - mean)/(0.5 + 1e-4) = [1.49970006, -0.49990002, ...]
  -> GRPO nhân advantage lên ~2 lần vì nhóm này có std nhỏ.
  Nhóm [1, 1, 1, 0] (bài dễ hơn) có cùng std 0.5 nên cùng độ phóng đại, còn
  nhóm [1, 1, 0, 0] có std 0.57735: GRPO cho ±0.86588, Dr. GRPO cho ±0.5.

Ví dụ 2 (gộp loss), per_token [[-1], [1, 1, 1]], mask toàn 1, max_len = 4:
  GRPO: mean(-1/1, 3/3) = mean(-1, 1) = 0.0
  DAPO: (-1 + 3) / 4 token = 0.5
  Dr. GRPO: (-1 + 3) / (2 completion * 4) = 0.25

Ví dụ 3 (length bias), hai completion SAI cùng advantage -1 (loss mỗi token = +1),
một dài 1 token, một dài 4 token, max_len = 4:
  GRPO: trọng số/token = 1/(2*len_i): token câu ngắn 0.5, token câu dài 0.125
        -> câu sai dài bị phạt nhẹ hơn trên mỗi token (khuyến khích nói dài khi sai).
  Dr. GRPO: mọi token cùng trọng số 1/(2*4) = 0.125.
"""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dr_grpo import dr_grpo_advantages, dr_grpo_loss  # noqa: E402
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402


def test_advantage_hand_example():
    assert dr_grpo_advantages([1, 0, 0, 0], 4) == pytest.approx([0.75, -0.25, -0.25, -0.25])
    grpo, _ = group_advantages([1, 0, 0, 0], 4)
    assert grpo[0] == pytest.approx(0.75 / 0.5001)
    assert grpo[0] / dr_grpo_advantages([1, 0, 0, 0], 4)[0] == pytest.approx(1 / 0.5001)


def test_advantage_two_groups_no_std_scaling():
    adv = dr_grpo_advantages([1, 1, 0, 0, 1, 1, 1, 1], 4)
    assert adv == pytest.approx([0.5, 0.5, -0.5, -0.5, 0, 0, 0, 0])
    grpo, zero = group_advantages([1, 1, 0, 0, 1, 1, 1, 1], 4)
    assert grpo[0] == pytest.approx(0.5 / (math.sqrt(1 / 3) + 1e-4))
    assert zero == 0.5


def test_loss_hand_example():
    per_token, mask = [[-1.0], [1.0, 1.0, 1.0]], [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_loss(per_token, mask, 4) == pytest.approx(0.25)


def test_length_bias_removed():
    short_wrong, long_wrong = [1.0], [1.0, 1.0, 1.0, 1.0]
    per_token, mask = [short_wrong, long_wrong], [[1], [1, 1, 1, 1]]
    # GRPO: tổng = 0.5*(1/1) + 0.5*(4/4) = 1.0; thêm token sai vào câu dài không làm loss tăng.
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(1.0)
    assert aggregate_loss([short_wrong, long_wrong[:2]], [[1], [1, 1]], "grpo") == pytest.approx(1.0)
    # Dr. GRPO: mỗi token sai thêm làm loss tăng đúng 1/(2*4).
    assert dr_grpo_loss(per_token, mask, 4) == pytest.approx(5 / 8)
    assert dr_grpo_loss([short_wrong, long_wrong[:2]], [[1], [1, 1]], 4) == pytest.approx(3 / 8)


def test_mask_and_validation():
    assert dr_grpo_loss([[2.0, 9.0]], [[1, 0]], 2) == pytest.approx(1.0)
    assert dr_grpo_loss([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0, 1.0, 1.0]], [[1, 1, 1]], 2)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[1]], True)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[2]], 4)
