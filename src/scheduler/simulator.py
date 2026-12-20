from collections import deque
from typing import Iterable

from config import ALGORITHMS, PRIORITY_QUANTUM, STARVATION_THRESHOLD
from src.scheduler.metrics import measure
from src.scheduler.scheduler import PendingRequest, Request, select


def simulate(
    requests: Iterable[Request],
    algorithm: str,
    batch_size: int,
    *,
    starvation_threshold: int = STARVATION_THRESHOLD,
    priority_quantum: int = PRIORITY_QUANTUM,
) -> list[dict[str, int | float]]:
    """逐步生成 token，返回按到达顺序排列的逐请求指标。"""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown scheduling algorithm: {algorithm}")
    if min(batch_size, starvation_threshold, priority_quantum) <= 0:
        raise ValueError("batch size, starvation threshold and priority quantum must be positive")

    ordered = sorted(requests, key=lambda request: request.arrival_time)
    if len({request.request_id for request in ordered}) != len(ordered):
        raise ValueError("request IDs must be unique")
    if any(request.arrival_time < 0 or request.output_length <= 0 for request in ordered):
        raise ValueError("arrival times must be nonnegative and output lengths must be positive")

    arrivals = deque(ordered)
    queue: list[PendingRequest] = []
    results = {}
    time = 0
    fair = algorithm == 'LTR_FAIR'
    while arrivals or queue:
        if not queue:
            time = arrivals[0].arrival_time
        while arrivals and arrivals[0].arrival_time <= time:
            queue.append(PendingRequest(arrivals.popleft()))

        batch = select(queue, algorithm, batch_size)
        time += 1
        for item in batch:
            request = item.request
            item.token_times.append(time)
            if len(item.token_times) == request.output_length:
                results[request.request_id] = {
                    'request_id': request.request_id,
                    'arrival_time': request.arrival_time,
                    'first_token_time': item.token_times[0],
                    'finish_time': time,
                    'output_length': request.output_length,
                    **measure(item.token_times, request.arrival_time),
                }

        if fair:
            selected_ids = {item.request.request_id for item in batch}
            for item in queue:
                if item.request.request_id in selected_ids:
                    item.missed_steps = 0
                    if item.priority_remaining:
                        item.priority_remaining -= 1
                elif item.priority_remaining == 0:
                    item.missed_steps += 1
                    if item.missed_steps >= starvation_threshold:
                        item.priority_remaining = priority_quantum
                        item.missed_steps = 0
        queue = [item for item in queue if item.request.request_id not in results]

    return [results[request.request_id] for request in ordered]
