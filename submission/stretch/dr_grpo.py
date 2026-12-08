"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Hai thay đổi so với GRPO trong rlvr/objectives.py:
1. Advantage chỉ trừ trung bình nhóm, KHÔNG chia std (bỏ "question-level difficulty bias":
   GRPO phóng đại advantage ở nhóm có std nhỏ, tức bài quá dễ/quá khó).
2. Gộp loss: tổng loss các token được giữ chia cho hằng số (số completion × max_len),
   KHÔNG chia cho độ dài từng completion (bỏ "length bias": GRPO phạt mỗi token của
   câu sai ngắn nặng hơn câu sai dài, nên khuyến khích câu sai dài ra).

Tái dùng code đã kiểm của rlvr/objectives.py; chỉ dùng thư viện chuẩn.
"""

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage = r_i - mean(nhóm)."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss token mask=1 chia cho len(per_token) * max_len."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    # Dùng aggregate_loss để kiểm hình dạng/kiểu, rồi tính tổng theo kiểu DAPO * số token.
    aggregate_loss(per_token, mask, "dapo")
    for row in mask:
        if len(row) > max_len:
            raise ValueError("Completion dài hơn max_len.")
    if not per_token:
        return 0.0
    total = sum(v for row, row_mask in zip(per_token, mask)
                for v, m in zip(row, row_mask) if m == 1)
    return float(total / (len(per_token) * max_len))
