"""Run paired scheduling experiments from the team's test and prediction CSVs."""

import argparse
import csv
import math
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import Iterable

from config import (
    ALGORITHMS,
    CONCURRENCY_LIST,
    DATA_DIR,
    POISSON_RATE,
    RANDOM_SEED,
    REQUEST_COUNTS,
    RESULT_DIR,
    ROOT_DIR,
)
from src.scheduler.scheduler import Request
from src.scheduler.simulator import simulate

RESULT_FIELDS = (
    'run_id', 'algorithm', 'request_id', 'num_requests', 'batch_size',
    'arrival_time', 'first_token_time', 'finish_time', 'output_length',
    'latency', 'latency_per_token', 'max_waiting_time',
)
SCENARIOS = ('poisson', 'burst')
SMOKE_PATH = ROOT_DIR / 'runs' / 'scheduler_smoke' / 'simulation_results.csv'
RESULT_PATH = RESULT_DIR / 'simulation_results.csv'


def _keyed_csv(path: Path, fields: tuple[str, ...]) -> dict[int, dict[str, str]]:
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'request_id', *fields}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected CSV fields {', '.join(sorted(required))}")
        for row in reader:
            try:
                request_id = int(row['request_id'])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid request_id") from error
            if request_id in rows:
                raise ValueError(f"{path}:{reader.line_num}: duplicate request_id {request_id}")
            rows[request_id] = row
    return rows


def load_requests(test_path: Path, predictions_path: Path) -> list[Request]:
    """按请求 ID 校验并连接两个输入文件，按 ID 升序返回请求。"""
    test = _keyed_csv(test_path, ('input_length', 'output_length'))
    predictions = _keyed_csv(predictions_path, ('predicted_score',))
    if test.keys() != predictions.keys():
        missing = sorted(test.keys() - predictions.keys())[:5]
        extra = sorted(predictions.keys() - test.keys())[:5]
        raise ValueError(f"Prediction request IDs do not match test IDs. Missing: {missing}; extra: {extra}")

    requests = []
    for request_id in sorted(test):
        row = test[request_id]
        try:
            input_length = int(row['input_length'])
            output_length = int(row['output_length'])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{test_path}: invalid length for request {request_id}") from error
        if min(input_length, output_length) <= 0:
            raise ValueError(f"{test_path}: lengths must be positive for request {request_id}")
        try:
            score = float(predictions[request_id]['predicted_score'])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{predictions_path}: invalid score for request {request_id}") from error
        if not math.isfinite(score):
            raise ValueError(f"{predictions_path}: non-finite score for request {request_id}")
        requests.append(Request(request_id, 0, output_length, score))
    return requests


def arrival_times(scenario: str, count: int, seed: int) -> list[int]:
    if scenario == 'burst':
        return [0] * count
    if scenario != 'poisson':
        raise ValueError(f"Unknown arrival scenario: {scenario}")
    random = Random(seed + 1000)
    arrivals = []
    elapsed = 0.0
    for _ in range(count):
        elapsed += random.expovariate(POISSON_RATE)
        arrivals.append(math.floor(elapsed))
    return arrivals


def experiment_rows(
    requests: list[Request],
    seeds: tuple[int, ...],
    request_counts: Iterable[int],
    batch_sizes: Iterable[int],
) -> Iterable[dict[str, str | int | float]]:
    counts = tuple(request_counts)
    batches = tuple(batch_sizes)
    largest = max(counts)
    if len(requests) < largest:
        raise ValueError(f"Need {largest} test requests, found {len(requests)}")
    for seed in seeds:
        shuffled = requests.copy()
        Random(seed).shuffle(shuffled)
        sampled = shuffled[:largest]
        for scenario in SCENARIOS:
            workload = [
                replace(request, arrival_time=time)
                for request, time in zip(sampled, arrival_times(scenario, largest, seed))
            ]
            for count in counts:
                subset = workload[:count]
                for batch_size in batches:
                    run_id = f'{scenario}-s{seed}-n{count}-b{batch_size}'
                    for algorithm in ALGORITHMS:
                        for result in simulate(subset, algorithm, batch_size):
                            yield {
                                'run_id': run_id,
                                'algorithm': algorithm,
                                'num_requests': count,
                                'batch_size': batch_size,
                                **result,
                            }


def write_results(path: Path, rows: Iterable[dict[str, str | int | float]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    stream = NamedTemporaryFile(
        mode='w', encoding='utf-8-sig', newline='', dir=path.parent, delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
                count += 1
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Run 100 requests per scenario with batch size 4')
    args = parser.parse_args()
    try:
        requests = load_requests(DATA_DIR / 'test.csv', RESULT_DIR / 'predictions.csv')
        if args.smoke:
            rows = experiment_rows(requests, (RANDOM_SEED,), (100,), (4,))
            output = SMOKE_PATH
        else:
            seeds = (RANDOM_SEED, RANDOM_SEED + 1, RANDOM_SEED + 2)
            rows = experiment_rows(requests, seeds, REQUEST_COUNTS, CONCURRENCY_LIST)
            output = RESULT_PATH
        count = write_results(output, rows)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {count:,} rows to {output}")


if __name__ == '__main__':
    main()
