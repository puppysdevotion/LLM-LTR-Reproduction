from itertools import pairwise
from typing import Sequence


def measure(timestamps: Sequence[int], arrival_time: int) -> dict[str, int | float]:
    """根据已完成请求的 token 时间戳计算三个延迟指标。"""
    latency = timestamps[-1] - arrival_time
    first_wait = timestamps[0] - arrival_time
    token_gap = max((end - start for start, end in pairwise(timestamps)), default=0)
    return {
        'latency': latency,
        'latency_per_token': latency / len(timestamps),
        'max_waiting_time': max(first_wait, token_gap),
    }
