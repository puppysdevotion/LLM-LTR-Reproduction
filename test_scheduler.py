import csv
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from config import ALGORITHMS, POISSON_RATE
from src.scheduler.metrics import measure
from src.scheduler.run import RESULT_FIELDS, arrival_times, experiment_rows, load_requests, write_results
from src.scheduler.scheduler import Request
from src.scheduler.simulator import simulate


class SchedulerTest(unittest.TestCase):
    def test_single_token_and_idle_periods(self):
        requests = [Request(9, 0, 1, 1.0), Request(2, 10, 1, 0.1)]
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                results = simulate(requests, algorithm, 1)
                self.assertEqual([row['finish_time'] for row in results], [1, 11])
                self.assertEqual([row['latency'] for row in results], [1, 1])
                self.assertEqual([row['max_waiting_time'] for row in results], [1, 1])

    def test_policy_order_and_stable_ties(self):
        requests = [Request(9, 0, 3, 2.0), Request(2, 0, 1, 3.0), Request(4, 0, 2, 2.0)]
        for algorithm, times in {
            'FCFS': [1, 4, 5],
            'ORACLE_SJF': [4, 1, 2],
            'LTR': [1, 6, 4],
            'LTR_FAIR': [1, 6, 4],
        }.items():
            with self.subTest(algorithm=algorithm):
                results = simulate(requests, algorithm, 1)
                self.assertEqual([row['request_id'] for row in results], [9, 2, 4])
                self.assertEqual([row['first_token_time'] for row in results], times)
        results = simulate(requests, 'FCFS', 2)
        self.assertEqual([row['first_token_time'] for row in results], [1, 1, 2])

    def test_first_token_and_midstream_wait_intervals(self):
        requests = [Request(1, 0, 2, 3.0), Request(2, 1, 3, 1.0)]
        waiting_request, _ = simulate(requests, 'LTR', 1)
        self.assertEqual(waiting_request['finish_time'], 5)
        self.assertEqual(waiting_request['max_waiting_time'], 4)
        self.assertEqual(waiting_request['latency_per_token'], 2.5)
        self.assertEqual(measure([4, 5], 0)['max_waiting_time'], 4)

    def test_promotion_and_quantum_expiry(self):
        requests = [Request(1, 0, 50, 0.0), Request(2, 0, 5, 9.0)]
        _, fair = simulate(requests, 'LTR_FAIR', 1)
        _, ltr = simulate(requests, 'LTR', 1)
        self.assertEqual((fair['first_token_time'], fair['finish_time']), (17, 37))
        self.assertEqual(fair['max_waiting_time'], 17)
        self.assertEqual((ltr['first_token_time'], ltr['finish_time']), (51, 55))

    def test_arrivals_reproduce_and_keep_fractional_intervals(self):
        random = Random(1042)
        expected = []
        elapsed = 0.0
        for _ in range(100):
            elapsed += random.expovariate(POISSON_RATE)
            expected.append(int(elapsed))
        self.assertEqual(arrival_times('poisson', 100, 42), expected)
        self.assertNotEqual(arrival_times('poisson', 100, 43), expected)
        self.assertEqual(arrival_times('burst', 100, 42), [0] * 100)

    def test_paired_csv_and_reproducibility(self):
        requests = [Request(i, 0, i % 3 + 1, i / 4) for i in range(1, 9)]
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ('first.csv', 'second.csv'))
            for path in (first, second):
                rows = experiment_rows(requests, (42,), (4, 8), (1, 2))
                self.assertEqual(write_results(path, rows), 192)
            self.assertTrue(first.read_bytes().startswith(b'\xef\xbb\xbf'))
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with first.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(RESULT_FIELDS))
                rows = list(reader)
            for scenario in ('poisson', 'burst'):
                expected = [
                    (row['request_id'], row['arrival_time'], row['output_length'])
                    for row in rows
                    if row['run_id'] == f'{scenario}-s42-n8-b1' and row['algorithm'] == 'FCFS'
                ]
                for count in (4, 8):
                    for batch_size in (1, 2):
                        for algorithm in ALGORITHMS:
                            actual = [
                                (row['request_id'], row['arrival_time'], row['output_length'])
                                for row in rows
                                if row['run_id'] == f'{scenario}-s42-n{count}-b{batch_size}'
                                and row['algorithm'] == algorithm
                            ]
                            self.assertEqual(actual, expected[:count])

    def test_input_join_and_invalid_data(self):
        with TemporaryDirectory() as directory:
            test, pred = (Path(directory) / name for name in ('test.csv', 'pred.csv'))
            test_header = 'request_id,input_length,output_length\n'
            pred_header = 'request_id,predicted_score\n'
            test.write_text(test_header + '2,10,3\n1,20,4\n', encoding='utf-8')
            pred.write_text(pred_header + '1,0.8\n2,0.1\n', encoding='utf-8')
            self.assertEqual(load_requests(test, pred), [Request(1, 0, 4, 0.8), Request(2, 0, 3, 0.1)])
            for contents, error in (
                ('1,0.8\n1,0.1\n', 'duplicate request_id'),
                ('1,0.8\n3,0.1\n', 'do not match'),
                ('1,nan\n2,0.1\n', 'non-finite score'),
            ):
                with self.subTest(error=error):
                    pred.write_text(pred_header + contents, encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, error):
                        load_requests(test, pred)
            pred.write_text(pred_header + '1,0.8\n2,0.1\n', encoding='utf-8')
            test.write_text(test_header + '2,10,0\n1,20,4\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'lengths must be positive'):
                load_requests(test, pred)


if __name__ == '__main__':
    unittest.main()
