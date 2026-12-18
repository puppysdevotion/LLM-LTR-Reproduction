"""Run with python -m unittest -v test_data."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import joblib
from scipy.sparse import load_npz, save_npz
import run_data as rd


class DataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'chat.jsonl'
        rows = [dict(id=str(i), conversations=[
            dict(from_='human', value='第'+str(i)+'题，求解'),
            dict(from_='gpt', value='答案 '+str(i)),
            dict(from_='human', value='追问不单独拆分')]) for i in range(25)]
        rows += [rows[0], dict(prompt='  第0题，求解 ',output='重复'), {},
                 dict(id='3',prompt='同一对话',output='重复编号')]
        self.source.write_text('\n'.join(json.dumps(r).replace('"from_"','"from"') for r in rows), encoding='utf-8-sig')

    def test_formats(self):
        self.assertEqual(rd.pair(dict(instruction='a',input='b',output='c')),('a\n\nb','c'))
        self.assertEqual(rd.pair(dict(messages=[dict(role='system',content='rules'),
            dict(role='user',content='问'),dict(role='assistant',content='答')])),('问','答'))
        self.assertEqual(rd.pair(dict(conversations=[])),('',''))

    def test_seed_and_sampling(self):
        rows, counts = rd.sample(self.source,20,42)
        self.assertEqual(counts,dict(read=29, eligible=25, duplicate_id=2, duplicate_prompt=1, invalid=1))
        self.assertEqual(rows, rd.sample(self.source,20,42)[0])
        self.assertNotEqual(rows, rd.sample(self.source,20,99)[0])
        self.assertTrue(all(r[4]==r[3]//10 for r in rows))
        with self.assertRaises(ValueError):
            rd.sample(self.source,26,42)

    def test_alignment_and_train_only(self):
        data, features = self.root/'data', self.root/'features'
        rows = rd.sample(self.source,20,42)[0]
        rows[-1] = (999, 'ZZZZ', 2, 10, 1)
        rd.split(rows,data)
        rd.extract(data,features)
        vec = joblib.load(features/'vectorizer.pkl')
        self.assertNotIn('zz',vec.vocabulary_)
        arrays = rd.verify(data,features,vec)
        self.assertEqual([len(a) for a in arrays.values()],[16,2,2])
        path = features/'X_test.npz'
        save_npz(path,load_npz(path)[::-1])
        with self.assertRaises(ValueError):
            rd.verify(data,features,vec)

    def test_overwrite_protection(self):
        dest = self.root/'out'
        f = dest/'data/processed/train.csv'
        f.parent.mkdir(parents=True)
        f.write_text('existing')
        with self.assertRaises(FileExistsError):
            rd.run(self.source,dest,20,42)
        self.assertEqual(f.read_text(),'existing')


if __name__ == '__main__':
    unittest.main()
