"""运行独立的合成数据检查，不写入正式数据目录。"""
import csv
import tempfile
from pathlib import Path
from config import ROOT_DIR, BUCKET_SIZE
from src.preprocessing.preprocess import prepare


def check(features=False):
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        prepare(ROOT_DIR / 'examples' / 'requests.csv', dest)
        ids = set()
        for split in ['train', 'val', 'test']:
            with (dest / (split+'.csv')).open(encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(f):
                    assert row['request_id'] not in ids
                    ids.add(row['request_id'])
                    assert int(row['length_bucket']) == int(row['output_length'])//BUCKET_SIZE
        assert len(ids) == 30
        if features:
            from src.preprocessing.feature_extract import extract
            from scipy.sparse import load_npz
            extract(dest, dest)
            dims = [load_npz(dest / ('X_'+s+'.npz')).shape for s in ('train','val','test')]
            assert [d[0] for d in dims] == [24,3,3] and len({d[1] for d in dims}) == 1
        print('PASS - synthetic data only')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', action='store_true')
    check(parser.parse_args().features)
