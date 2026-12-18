import csv
import joblib
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from config import DATA_DIR, FEATURE_DIR, MAX_FEATURES


def extract(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    v = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), max_features=MAX_FEATURES)
    for name in ['train', 'val', 'test']:
        with (source / (name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
            texts = [r['prompt'] for r in csv.DictReader(f)]
        x = v.fit_transform(texts) if name == 'train' else v.transform(texts)
        save_npz(dest / ('X_'+name+'.npz'), x)
        print(name, x.shape)
    joblib.dump(v, dest / 'vectorizer.pkl')


if __name__ == '__main__':
    extract(DATA_DIR, FEATURE_DIR)
