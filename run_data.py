"""CPU preprocessing for the LTR project. See DATA.md."""
import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import tempfile
import urllib.request
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import ijson
import joblib
import numpy as np
import tiktoken
from scipy.sparse import load_npz
from scipy.stats import kendalltau

import config as cfg
from src.preprocessing.feature_extract import extract
from src.preprocessing.preprocess import FIELDS

ALPACA = 'https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json'
ALPACA_HASH = '2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419'
SPLITS = ('train', 'val', 'test')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def download():
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = cfg.RAW_DIR / 'alpaca_data.json'
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cfg.RAW_DIR) as tmp:
            target = Path(tmp) / 'download.json'
            with urllib.request.urlopen(ALPACA, timeout=90) as response, target.open('wb') as f:
                shutil.copyfileobj(response, f)
            if digest(target) != ALPACA_HASH:
                raise ValueError('下载内容与已验证的版本不一致，请核实来源后使用 --input')
            target.replace(path)
    if digest(path) != ALPACA_HASH:
        raise ValueError('本地文件版本不一致，已保留。请确认后用 --input 指定文件')
    return path


def records(path):
    if path.suffix.lower() in ('.jsonl', '.ndjson'):
        with path.open(encoding='utf-8-sig') as fp:
            for line in fp:
                if line.strip():
                    yield json.loads(line)
    else:
        with path.open('rb') as fp:
            if fp.read(3) != b'\xef\xbb\xbf':
                fp.seek(0)
            yield from ijson.items(fp, 'item')


def clean(x):
    return x.strip() if isinstance(x, str) else ''


def pair(row):
    """One first exchange per conversation. Do not expose answers as features."""
    if 'instruction' in row:
        prompt = clean(row['instruction'])
        context = clean(row.get('input'))
        if prompt and context:
            prompt += '\n\n' + context
        return prompt, clean(row.get('output'))
    turns = row.get('conversations', row.get('messages'))
    if isinstance(turns, list):
        prompt = ''
        for turn in turns:
            if not isinstance(turn, dict):
                return '', ''
            role = clean(turn.get('from', turn.get('role'))).lower()
            text = clean(turn.get('value', turn.get('content')))
            if not prompt and role == 'system':
                continue
            if not prompt and role in ('human', 'user') and text:
                prompt = text
            elif prompt and role in ('gpt', 'assistant'):
                return prompt, text
            else:
                break
        return '', ''
    return clean(row.get('prompt')), clean(row.get('response') or row.get('output'))


def key(text):
    return hashlib.sha256(' '.join(text.split()).casefold().encode()).digest()


def sample(source, size, seed):
    rng = random.Random(seed)
    enc = tiktoken.get_encoding('cl100k_base')
    seen, groups, pool, counts = set(), set(), [], Counter()
    for i, row in enumerate(records(source), 1):
        counts['read'] += 1
        if not isinstance(row, dict):
            counts['invalid'] += 1
            continue
        prompt, answer = pair(row)
        if not prompt or not answer or '\x00' in prompt + answer:
            counts['invalid'] += 1
            continue
        group = row.get('conversation_id') or row.get('id')
        p = key(prompt)
        if group is not None and str(group) in groups:
            counts['duplicate_id'] += 1
            continue
        if p in seen:
            counts['duplicate_prompt'] += 1
            continue
        # Reservoir sampling retains a uniform subset without holding every response.
        seen.add(p)
        if group is not None:
            groups.add(str(group))
        counts['eligible'] += 1
        n = counts['eligible']
        pos = n - 1 if n <= size else rng.randrange(n)
        if pos >= size:
            continue
        x = len(enc.encode_ordinary(prompt))
        y = len(enc.encode_ordinary(answer))
        item = (i, prompt, x, y, y // cfg.BUCKET_SIZE)
        if n <= size:
            pool.append(item)
        else:
            pool[pos] = item
    if len(pool) < size:
        raise ValueError(f'仅有 {len(pool)} 条有效样本，目标 {size}。请检查文件格式或调小 --size')
    rng.shuffle(pool)
    return pool, dict(counts)


def split(rows, root):
    ratios = [cfg.TRAIN_RATIO, cfg.VAL_RATIO, cfg.TEST_RATIO]
    if min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError('划分比例无效')
    n = len(rows)
    a, b = int(n * ratios[0]), int(n * sum(ratios[:2]))
    if not 0 < a < b < n:
        raise ValueError('样本太少，无法划分三个集合')
    root.mkdir(parents=True, exist_ok=True)
    for name, chunk in zip(SPLITS, (rows[:a], rows[a:b], rows[b:])):
        with (root / (name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(chunk)


def verify(data, features, vectorizer):
    seen, prompts, arrays = set(), set(), {}
    for name in SPLITS:
        with (data / (name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError('CSV 字段不一致')
            rows = list(reader)
        for r in rows:
            i, p = int(r['request_id']), key(r['prompt'])
            x, y = int(r['input_length']), int(r['output_length'])
            if i in seen or p in prompts or min(x,y) <= 0 or int(r['length_bucket']) != y//cfg.BUCKET_SIZE:
                raise ValueError(f'请求 {i} 存在重复、无效长度或错误分桶')
            seen.add(i)
            prompts.add(p)
        actual = load_npz(features / ('X_'+name+'.npz'))
        expected = vectorizer.transform([r['prompt'] for r in rows])
        if actual.shape != expected.shape or not np.isfinite(actual.data).all() or np.any(
                np.abs((actual-expected).data) > 1e-10):
            raise ValueError(name + ' 矩阵与 CSV 行序或内容不匹配')
        arrays[name] = np.array([(int(r['input_length']), int(r['output_length'])) for r in rows])
    return arrays


def plot_lengths(rows, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest.mkdir(parents=True, exist_ok=True)
    for i, label, color in [(0, 'Input', '#006D77'), (1, 'Output', '#3C529B')]:
        x = rows[:,i]
        fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
        ax.hist(x, bins=np.geomspace(max(1,x.min()), max(x.min()+1,x.max()+1), 40),
                color=color, edgecolor='white', linewidth=.6)
        ax.set_xscale('log')
        for q, style in [(50,'--'),(90,':')]:
            v = np.percentile(x,q)
            ax.axvline(v, ls=style, color='#BA4A24', label=f'P{q} = {v:g}')
        ax.set(xlabel='Tokens (log scale)', ylabel='Requests', title=f'{label} length distribution   |   n = {len(x):,}')
        ax.legend(frameon=False)
        fig.savefig(dest / (label.lower()+'_length_distribution.png'), dpi=240)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
    ax.scatter(*rows.T, s=10, alpha=.28, color='#006D77', linewidth=0)
    ax.set(xscale='log', yscale='log', xlabel='Input tokens (log scale)',
           ylabel='Output tokens (log scale)', title='Input and output lengths')
    fig.savefig(dest / 'length_correlation.png', dpi=240)
    plt.close(fig)


def analyze(arrays, root):
    rows = np.vstack(list(arrays.values()))
    table = root / 'results/tables'
    table.mkdir(parents=True, exist_ok=True)
    with (table/'length_stats.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['split','field','count','min','mean','median','p90','p95','max'])
        for name, arr in list(arrays.items()) + [('all',rows)]:
            for field, x in zip(['input_length','output_length'], arr.T):
                w.writerow([name,field,len(x),x.min(),round(x.mean(),3),*np.round(np.percentile(x,[50,90,95]),3),x.max()])
    plot_lengths(rows, root / 'results/figures')
    tau = kendalltau(*rows.T).statistic
    return float(tau) if np.isfinite(tau) else None


def run(source, root, size, seed, overwrite=False):
    if size < 10:
        raise ValueError('--size 至少为 10')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        data, features = stage/'data/processed', stage/'data/features'
        rows, counts = sample(source, size, seed)
        print(counts)
        split(rows, data)
        extract(data, features)
        # Only load the object created by this run.
        vec = joblib.load(features/'vectorizer.pkl')
        arrays = verify(data, features, vec)
        tau = analyze(arrays, stage)
        paths = [p.relative_to(stage) for p in stage.rglob('*') if p.is_file()]
        manifest = dict(source=source.name, source_sha256=digest(source), seed=seed,
                        tokenizer='cl100k_base / encode_ordinary', bucket_size=cfg.BUCKET_SIZE,
                        counts=counts, samples=size, splits={k:len(v) for k,v in arrays.items()},
                        dimensions=len(vec.vocabulary_), input_output_tau_b=tau,
                        python=platform.python_version(),
                        versions={k:version(k) for k in ['numpy','scipy','scikit-learn','ijson','tiktoken','matplotlib','joblib']},
                        sha256={p.as_posix():digest(stage/p) for p in paths})
        report = Path('results/tables/data_manifest.json')
        (stage/report).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        paths.append(report)
        if not overwrite and any((root/p).exists() for p in paths):
            raise FileExistsError('已有输出，使用 --out 指定新目录，或 --overwrite 替换同名生成文件')
        for p in paths:
            (root/p).parent.mkdir(parents=True, exist_ok=True)
            (stage/p).replace(root/p)
        print('PASS', manifest['splits'], root.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path, help='ShareGPT/Alpaca JSON array or JSONL')
    source.add_argument('--alpaca', action='store_true', help='Download Stanford Alpaca')
    parser.add_argument('--out', type=Path, default=cfg.ROOT_DIR)
    parser.add_argument('--size', type=int, default=cfg.SAMPLE_SIZE)
    parser.add_argument('--seed', type=int, default=cfg.RANDOM_SEED)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    run(download() if args.alpaca else args.input, args.out, args.size, args.seed, args.overwrite)
