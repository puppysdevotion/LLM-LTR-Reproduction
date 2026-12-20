"""离线验证评估逻辑。仅用手算小例和固定随机轨迹，不读取课程数据。"""
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.evaluation.experiment import ALGORITHMS
from src.evaluation.team import identify, directions, congestion, KEY, M
from src.evaluation.experiment import (check_grid, evaluate, paired_scores, read_records,
                                       summarize, validate)
from src.evaluation.replay import replay
from run_evaluation import save_csv, verify_summary


def example(run="001", lengths=(3,1)):
    trace = [(i+1,0,n,float(n)) for i,n in enumerate(lengths)]
    return pd.DataFrame([row for alg in ALGORITHMS for row in replay(trace,alg,1,run)])


def tick_by_tick(trace, policy, size, threshold, quantum):
    """故意逐步记录完整 token 时刻，独立检查快速回放的事件合并和间隔。"""
    times = {i:[] for i,_,_,_ in trace}
    waited = {i:0 for i in times}
    boosted = waited.copy()
    def order(row):
        i,a,n,s = row
        if policy=="FCFS":
            return a,i
        if policy=="ORACLE_SJF":
            return n,a,i
        return (-int(boosted[i]>0),s,a,i)
    budget = sum(r[2] for r in trace)+max(r[1] for r in trace)
    for t in range(budget):
        pending = [x for x in trace if x[1]<=t and len(times[x[0]])<x[2]]
        for j,(i,a,n,s) in enumerate(sorted(pending,key=order)):
            if j<size:
                times[i].append(t+1)
                waited[i]=0
                boosted[i]=max(0,boosted[i]-1)
            elif policy=="LTR_FAIR" and not boosted[i]:
                waited[i]+=1
                if waited[i]==threshold:
                    boosted[i]=quantum
                    waited[i]=0
    ans={}
    for i,a,_,_ in trace:
        tok=times[i]
        ans[i]=(tok[0],tok[-1],max(y-x for x,y in zip([a]+tok,tok)))
    return ans


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.data=example()
        self.test=pd.DataFrame({"request_id":[2,1],"output_length":[1,3]})

    def test_hand_calculation(self):
        a=validate(self.data.sample(frac=1,random_state=13),self.test)
        out=evaluate(a)
        r=out["summary"].set_index("algorithm").loc["FCFS"]
        self.assertEqual(r.latency_mean,3.5)
        self.assertEqual(r.latency_p90,3.9)
        self.assertEqual(r.latency_per_token_mean,2.5)
        self.assertAlmostEqual(r.latency_per_token_p90,3.7)
        self.assertAlmostEqual(r.max_waiting_time_p90,3.7)
        self.assertAlmostEqual(r.ttft_mean,2.5)
        v=out["ablation"].iloc[0]
        self.assertEqual(v.latency_mean_change_pct,0.)
        self.assertEqual(out["paired_fcfs"].iloc[0].faster,1)

    def test_pooled_quantile_not_average_of_p90s(self):
        df=validate(pd.concat([self.data,example("002",(13,1))]))
        result=evaluate(df)
        # FCFS 总延迟为 3、4、13、14，P90 位于 13 与 14 之间。
        r=result["pooled_summary"].set_index("algorithm").loc["FCFS"]
        self.assertAlmostEqual(r.latency_p90,13.7)
        self.assertEqual(r.n_runs,2)
        self.assertEqual(len(result["summary"]),8)

    def test_missing_extra_and_duplicate(self):
        for df in [self.data.iloc[1:],self.data.drop(columns="latency"),
                   pd.concat([self.data,self.data.iloc[:1]]),
                   self.data[self.data.algorithm!="LTR_FAIR"]]:
            with self.subTest(rows=len(df)):
                self.assertRaises(ValueError,validate,df)

    def test_bad_fields(self):
        mutations={"request_id":10,"output_length":0,"latency":-2,
                   "latency_per_token":float("inf"),"finish_time":0,
                   "first_token_time":4,"max_waiting_time":0,"run_id":"",
                   "num_requests":99,"batch_size":0,"algorithm":"unknown"}
        for key,val in mutations.items():
            df=self.data.copy()
            df.loc[0,key]=val
            with self.subTest(field=key):
                self.assertRaises(ValueError,validate,df)

    def test_arrival_mismatch_even_when_metrics_match(self):
        df=self.data.copy()
        df.loc[0,["arrival_time","first_token_time","finish_time"]]+=1
        self.assertRaisesRegex(ValueError,"未对齐",validate,df)

    def test_mismatched_test_set_or_b5(self):
        self.assertRaises(ValueError,validate,self.data,self.test.assign(output_length=6))
        a=validate(self.data,self.test)
        self.assertRaises(ValueError,paired_scores,a,example("002").query("algorithm=='LTR'"))

    def test_incomplete_grid(self):
        self.assertRaises(ValueError,check_grid,self.data)
        self.assertEqual(check_grid(self.data,True),[(2,1)])

    def test_csv_readback_and_leading_zero(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"a.csv"
            save_csv(self.data,p)
            self.assertTrue(p.read_bytes().startswith(b"\xef\xbb\xbf"))
            df=validate(read_records(p))
            self.assertEqual(df.run_id.iloc[0],"001")
            tab=summarize(df)
            save_csv(tab,p)
            verify_summary(df,p)
            tab.loc[0,"latency_p90"]+=1
            save_csv(tab,p)
            self.assertRaises(ValueError,verify_summary,df,p)

    def test_preemption_and_gap(self):
        # 长请求在第 1 步后被抢占 3 步，时刻 1、5、6、7，最大间隔为 4。
        trace=[(1,0,4,5.),(2,1,3,1.)]
        r=replay(trace,"LTR",1,"x")[0]
        self.assertEqual((r["first_token_time"],r["finish_time"],r["max_waiting_time"]),(1,7,4))
        self.assertLess(replay(trace,"LTR_FAIR",1,"x",2,1)[0]["max_waiting_time"],4)

    def test_batch_covers_all(self):
        trace=[(1,0,4,5.),(2,0,3,1.),(3,20,1,0.)]
        for alg in ALGORITHMS:
            for r in replay(trace,alg,2,"x"):
                self.assertEqual((r["latency_per_token"],r["max_waiting_time"]),(1,1))

    def test_event_replay_matches_explicit_timestamps(self):
        rng=random.Random(42)
        for _ in range(35):
            trace=[(i,rng.randrange(10),rng.randint(1,11),rng.randint(0,5)) for i in range(15)]
            size,th,q=rng.randint(1,5),rng.randint(1,7),rng.randint(1,4)
            for alg in ALGORITHMS:
                expected=tick_by_tick(trace,alg,size,th,q)
                actual={r["request_id"]:(r["first_token_time"],r["finish_time"],r["max_waiting_time"])
                        for r in replay(trace,alg,size,"x",th,q)}
                self.assertEqual(actual,expected)


    def test_both_scenarios_separate(self):
        a=example("poisson-s42-n2-b1")
        b=example("burst-s42-n2-b1",(12,2))
        tagged=identify(validate(pd.concat([a,b])),False)
        table=summarize(tagged,[*KEY,"algorithm"])
        self.assertEqual(len(table),8)
        self.assertTrue((table.n_records==2).all())
        self.assertRaises(ValueError,identify,tagged)
        self.assertRaises(ValueError,identify,validate(example("burst-s42-n3-b1")),False)
        self.assertRaises(ValueError,identify,validate(example("preview_42")),False)

    def test_queue_accounting(self):
        batch=identify(validate(example("burst-s42-n2-b1")),False)
        row=congestion(batch).iloc[0]
        self.assertEqual((row.peak_pending,row.over_capacity_steps,row.total_steps),(2,3,4))

    def test_stable_tie_and_preserved_quota(self):
        trace=[(7,0,3,1.),(6,0,2,1.),(5,0,6,1.)]
        fc=replay(trace,"LTR",1,"x")
        self.assertEqual([r["finish_time"] for r in fc],[3,5,11])
        self.assertEqual([r["request_id"] for r in fc],[7,6,5])

    def test_directions_are_paired(self):
        frames=[example(f"poisson-s{i}-n2-b1",lens) for i,lens in
                zip([42,43,44],[(3,1),(1,3),(1,1)])]
        runs=evaluate(validate(pd.concat(frames)))["comparison_runs"]
        a=directions(runs.assign(scenario='poisson'))
        row=a.query("contrast=='ranking' and metric==@M").iloc[0]
        self.assertEqual((row.lower,row.equal,row.higher),(1,2,0))


if __name__ == "__main__":
    unittest.main()
