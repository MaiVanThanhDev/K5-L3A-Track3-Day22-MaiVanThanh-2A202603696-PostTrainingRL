"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require(row, fields: dict) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key, check in fields.items():
        if key not in row or not check(row[key]):
            raise ValueError(f"Trường {key} thiếu hoặc sai kiểu.")


_IS_BOOL = lambda v: isinstance(v, bool)  # noqa: E731


_IS_STR = lambda v: isinstance(v, str)  # noqa: E731


_IS_NONEMPTY = lambda v: isinstance(v, str) and bool(v)  # noqa: E731


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    fields = {"label": _IS_BOOL, "truncated": _IS_BOOL, "text": _IS_STR, "answer": _IS_STR}
    for row in rows:
        _require(row, fields)
    negatives = [row for row in rows if row["label"] is False]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict = sum(1 for r in negatives
                 if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    selector = {"checkpoint": _IS_STR, "greedy": _IS_BOOL}
    fields = {"family": _IS_NONEMPTY, "id": _IS_NONEMPTY, "text": _IS_STR, "answer": _IS_STR,
              "sample_idx": _is_int, "truncated": _IS_BOOL}
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    deltas: dict[str, list[float]] = {}
    for row in rows:
        _require(row, selector)
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _require(row, fields)
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        key = (task_id, row["sample_idx"])
        if key in seen:
            raise ValueError(f"Trùng cặp ID và sample_idx: {key}")
        seen.add(key)
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas.setdefault(task_id, []).append(delta)
    per_family: dict[str, list[float]] = {}
    for task_id in sorted(deltas):
        values = deltas[task_id]
        per_family.setdefault(family_of[task_id], []).append(sum(values) / len(values))
    return {family: sum(v) / len(v) for family, v in sorted(per_family.items())}
