"""Bước 2.3 — Gán nhãn possession.

Tham chiếu: docs/decisions/0001-quy-tac-gan-nhan.md.

Module hỗ trợ cấu hình gán nhãn chính thức và bảng đối chiếu các phương án
nhãn để phân tích độ nhạy trên dữ liệu thật:

    Phương án chính thức (`possession_level` / `shot`) — nhãn 1 nếu
        possession chứa ít nhất một cú sút của đội kiểm soát bóng;
        một possession = một đồ thị = một nhãn (Quyết định 0001 đã chốt).
    Các phương án đối chiếu (`goal` và `pass_level` với cửa sổ N giây) —
        dùng để kiểm định mức độ mất cân bằng lớp và tác động quy tắc gán nhãn.

Quy tắc chính thức đọc từ `configs/data.yaml` → `labeling` và được khóa nhất
quán xuyên suốt huấn luyện, đánh giá và giải thích XAI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .possession import PassEvent, Possession, ShotInfo

Mode = Literal["possession_level", "pass_level"]
Target = Literal["shot", "goal"]


def is_shot_after_pass(
    pass_event: PassEvent,
    shot: ShotInfo,
    window_seconds: float = 10.0,
) -> bool:
    """Xác định cú sút `shot` có xảy ra SAU đường chuyền `pass_event` trong cửa sổ `window_seconds`.

    Nguyên tắc xác định thứ tự thời gian & chống rò rỉ:
    1. Period: Nếu có thông tin period ở cả hai sự kiện, cả hai phải cùng period.
    2. Thứ tự sự kiện (Event Order Key):
       - Nếu cả pass và shot đều có `index` hợp lệ (> 0):
         Cú sút bắt buộc phải có `shot.index > pass_event.index`.
         Nếu `shot.index <= pass_event.index`, cú sút xảy ra TRƯỚC hoặc ĐỒNG THỜI -> return False.
       - Nếu một trong hai thiếu index (None hoặc <= 0):
         So sánh theo mốc thời gian `pass_time` và `shot.time_seconds`.
         Nếu `shot.time_seconds == pass_time`: Thiếu chỉ số thứ tự trong cùng giây, không thể chứng minh
         cú sút xảy ra sau đường chuyền. Chính sách bảo thủ: return False để ngăn chặn việc dùng
         cú sút xảy ra trước đó trong cùng 1 giây để gán nhãn cho đường chuyền sau.
         Nếu `shot.time_seconds > pass_time`: Cú sút xảy ra sau đường chuyền.
    3. Kiểm tra tính nhất quán của mốc thời gian:
       - Khoảng cách thời gian dt = shot.time_seconds - pass_time.
       - Cú sút chỉ hợp lệ khi 0 <= dt <= window_seconds.
       - Nếu dt < 0 (timestamp đi ngược với index), dữ liệu bất nhất -> return False.
    """
    if shot.period is not None and pass_event.period is not None:
        if shot.period != pass_event.period:
            return False

    pass_time = pass_event.minute * 60 + pass_event.second
    shot_time = shot.time_seconds
    dt = shot_time - pass_time

    if dt < 0 or dt > window_seconds:
        return False

    has_pass_index = pass_event.index is not None and pass_event.index > 0
    has_shot_index = shot.index is not None and shot.index > 0

    if has_pass_index and has_shot_index:
        return bool(shot.index > pass_event.index)

    if dt == 0:
        return False

    return True


@dataclass
class LabelStats:
    """Tỉ lệ lớp dương của một cách gán nhãn — căn cứ chốt quyết định 0001."""

    mode: str
    target: str
    n_units: int
    n_positive: int
    shot_window_seconds: float | None = None

    @property
    def positive_rate(self) -> float:
        return self.n_positive / self.n_units if self.n_units else 0.0

    def as_row(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "target": self.target,
            "shot_window_seconds": self.shot_window_seconds,
            "n_units": self.n_units,
            "n_positive": self.n_positive,
            "positive_rate": round(self.positive_rate, 4),
            "positive_rate_pct": round(self.positive_rate * 100, 2),
        }


def _hit(possession: Possession, target: Target) -> bool:
    return possession.has_goal if target == "goal" else possession.has_shot


def label_possession(possession: Possession, target: Target = "shot") -> int:
    """Phương án A — nhãn ở mức possession.

    Nhãn 1 nếu possession chứa ít nhất một cú sút (hoặc bàn thắng nếu
    target="goal") từ đội kiểm soát bóng.
    """
    return int(_hit(possession, target))


def label_passes(
    possession: Possession,
    target: Target = "shot",
    window_seconds: float = 10.0,
) -> list[int]:
    """Phương án B — nhãn ở mức đường chuyền.

    Gán 1 cho đường chuyền nếu có ÍT NHẤT MỘT cú sút (phù hợp với target)
    xảy ra SAU đường chuyền (dựa theo index và timestamp) và trong vòng `window_seconds`.
    """
    valid_shots = [s for s in possession.shots if (target != "goal" or s.is_goal)]
    if not valid_shots:
        return [0] * possession.n_passes

    labels = []
    for p in possession.passes:
        is_pos = any(is_shot_after_pass(p, s, window_seconds) for s in valid_shots)
        labels.append(int(is_pos))
    return labels


def resolve_labeling(config: dict[str, Any]) -> tuple[Mode, Target, float | None]:
    """Đọc quy tắc gán nhãn chính thức từ cấu hình, báo lỗi rõ nếu chưa chốt."""
    labeling = config.get("labeling") or {}
    mode, target = labeling.get("mode"), labeling.get("target")

    if mode is None or target is None:
        raise ValueError(
            "configs/data.yaml -> labeling.mode / labeling.target chưa được điền. "
            "Đây là quyết định nghiên cứu chặn toàn bộ pipeline — xem "
            "docs/decisions/0001-quy-tac-gan-nhan.md, phải chốt trước khi huấn luyện."
        )
    if mode not in ("possession_level", "pass_level"):
        raise ValueError(f"labeling.mode không hợp lệ: {mode!r}")
    if target not in ("shot", "goal"):
        raise ValueError(f"labeling.target không hợp lệ: {target!r}")

    window = labeling.get("shot_window_seconds")
    if mode == "pass_level" and window is None:
        raise ValueError("labeling.mode = 'pass_level' thì bắt buộc phải có shot_window_seconds.")
    return mode, target, window


def apply_labeling(
    possessions: list[Possession], config: dict[str, Any]
) -> list[tuple[Possession, int | list[int]]]:
    """Gán nhãn theo đúng quy tắc đã chốt trong cấu hình."""
    mode, target, window = resolve_labeling(config)
    if mode == "possession_level":
        return [(p, label_possession(p, target)) for p in possessions]
    return [(p, label_passes(p, target, window or 10.0)) for p in possessions]


def compare_labeling_schemes(
    possessions: list[Possession],
    pass_level_windows: tuple[float, ...] = (5.0, 10.0, 15.0),
) -> list[LabelStats]:
    """Bảng so sánh tỉ lệ lớp dương của mọi cách gán nhãn.

    Đây chính là bằng chứng định lượng nhóm đã hứa mang tới buổi 26/09 để
    chốt quyết định 0001, thay vì chọn theo cảm tính.
    """
    stats: list[LabelStats] = []

    for target in ("shot", "goal"):
        stats.append(
            LabelStats(
                mode="possession_level",
                target=target,
                n_units=len(possessions),
                n_positive=sum(label_possession(p, target) for p in possessions),
            )
        )

    n_passes = sum(p.n_passes for p in possessions)
    for target in ("shot", "goal"):
        for window in pass_level_windows:
            stats.append(
                LabelStats(
                    mode="pass_level",
                    target=target,
                    n_units=n_passes,
                    n_positive=sum(sum(label_passes(p, target, window)) for p in possessions),
                    shot_window_seconds=window,
                )
            )

    return stats
