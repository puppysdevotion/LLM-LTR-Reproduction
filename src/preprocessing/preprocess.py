"""输入为每段对话取一轮后、已统计 token 长度的 requests.csv。"""
import csv
import random
from config import RAW_DIR, DATA_DIR, RANDOM_SEED, SAMPLE_SIZE, BUCKET_SIZE

FIELDS = ['request_id', 'prompt', 'input_length', 'output_length', 'length_bucket']


def prepare(source, dest):
    rows, seen = [], set()
    with source.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            text = (row['prompt'] or '').strip()
            key = ' '.join(text.split()).casefold()
            if not text or key in seen:
                continue
            try:
                x, y = int(row['input_length']), int(row['output_length'])
            except (ValueError, TypeError):
                continue
            if min(x, y) < 1:
                continue
            seen.add(key)
            rows.append((len(rows)+1, text, x, y, y//BUCKET_SIZE))
    random.Random(RANDOM_SEED).shuffle(rows)
    rows = rows[:SAMPLE_SIZE]
    n = len(rows)
    if n < 10:
        raise ValueError('有效样本不足 10 条')
    dest.mkdir(exist_ok=True, parents=True)
    a, b = n*8//10, n*9//10
    for name, chunk in [('train', rows[:a]), ('val', rows[a:b]), ('test', rows[b:])]:
        with (dest / (name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(chunk)
        print(name, len(chunk))


if __name__ == '__main__':
    prepare(RAW_DIR / 'requests.csv', DATA_DIR)
