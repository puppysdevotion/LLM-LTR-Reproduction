from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_time: int
    output_length: int
    predicted_score: float


@dataclass
class PendingRequest:
    request: Request
    token_times: list[int] = field(default_factory=list)
    missed_steps: int = 0
    priority_remaining: int = 0


def select(queue: list[PendingRequest], algorithm: str, batch_size: int) -> list[PendingRequest]:
    """从按到达顺序排列的候选队列中选择本步的批次，排序并列时保留队列顺序。"""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if algorithm == 'FCFS':
        return queue[:batch_size]
    if algorithm == 'ORACLE_SJF':
        ordered = sorted(queue, key=lambda item: item.request.output_length)
    elif algorithm == 'LTR':
        ordered = sorted(queue, key=lambda item: item.request.predicted_score)
    elif algorithm == 'LTR_FAIR':
        ordered = sorted(
            queue,
            key=lambda item: (item.priority_remaining == 0, item.request.predicted_score),
        )
    else:
        raise ValueError(f"Unknown scheduling algorithm: {algorithm}")
    return ordered[:batch_size]
