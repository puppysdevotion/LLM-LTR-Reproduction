"""Offline, read-only checks for the 50k handoff. Does not load pickle files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def verify(root):
    manifest = json.loads((root/'results/tables/data_manifest.json').read_text(encoding='utf-8'))
    splits = {'train': 40000, 'val': 5000, 'test': 5000}
    if manifest['splits'] != splits or manifest['dimensions'] != 2000:
        raise SystemExit('Unexpected dataset version.')
    ids = set()
    for name, size in splits.items():
        file = root / f'data/processed/{name}.csv'
        if not file.is_file():
            raise SystemExit('Copy the 50k data folders first. Missing: ' + str(file))
        with file.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        current = {r['request_id'] for r in rows}
        if len(current) != size or len(rows) != size or ids & current:
            raise SystemExit('Invalid IDs or size: ' + name)
        ids.update(current)
        print(name, size)
    for path, expected in manifest['sha256'].items():
        h = hashlib.sha256()
        with (root/path).open('rb') as f:
            for block in iter(lambda: f.read(1048576), b''):
                h.update(block)
        if h.hexdigest() != expected:
            raise SystemExit('Checksum mismatch: ' + path)
    print('PASS - 50000 unique requests; all manifest checksums verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    verify(parser.parse_args().root)
