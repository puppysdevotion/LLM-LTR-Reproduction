"""组员三。读取第五章正式记录，验证、配对、消融、绘图、生成第六章。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import matplotlib

from src.evaluation.audit import check_chapters
from src.evaluation.chapter import chapter, markdown
from src.evaluation.experiment import GROUP, METRICS, read_records
from src.evaluation.replay import read_inputs, check_times
from src.evaluation.team import build_tables, KEY
from src.evaluation.visualize import plot_results

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"src/evaluation"
WORK = ROOT/"runs/evaluation_official"
RESULT = "results/simulation_results.csv"
TEST = "data/processed/test.csv"
B6 = "results/predictions.csv"
B5 = "results/tables/predictor_test_diagnostics.csv"
RL = "results/tables/rl_finetune_comparison.csv"
SNAPSHOT = "chapter5_checked_tables.json"
# 分析程序可用于同一实验矩阵的新数据。出版正文绑定本次回放的原始数据和模型分数。
EDITION = {
    RESULT:"b68953d7d794f4206242678e09e13504c8779006fb06cfac4aa2e212ac8be65f",
    B5:"59757621b72b6b7db9ba79092c9c4655ff1d697ee7dd82bb595d0ca4c43dfd4f",
    B6:"230bb9db5940f2a50159838acd5630f433b6de9051067efeb6516e6048ecf244",
    RL:"3c6475fbffef1c099ecadff99d98205d04970cbefeed86e0864a6af938d8581e"
}


def sha(path,normalize=False):
    data=path.read_bytes()
    return sha256(data.replace(b"\r\n",b"\n") if normalize else data).hexdigest()


def write_json(path,info):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def verify_summary(df, csv_path, group=GROUP):
    """用独立的 numpy 计算路径逐组核对导出的均值及 P90。"""
    data = read_records(csv_path).set_index(group)
    groups = df.groupby(group)
    if len(data) != groups.ngroups or not data.index.is_unique:
        raise ValueError("summary.csv 分组数错误")
    for key, part in groups:
        actual = data.loc[key]
        x = part[METRICS].to_numpy(dtype=float)
        expected = np.column_stack((x.mean(axis=0),np.percentile(x,90,axis=0,method="linear")))
        names = [f"{m}_{s}" for m in METRICS for s in ("mean","p90")]
        if actual["n_records"] != len(x) or not np.allclose(expected.ravel(), actual[names].to_numpy(float),
                                                            rtol=1e-10, atol=1e-9):
            raise ValueError(f"导出数据复算失败 {key}")


def locate(args):
    root=(args.scheduler_root or ROOT).resolve()
    if not (root/"src/scheduler/run.py").is_file() or not (args.input or root/RESULT).is_file():
        raise FileNotFoundError("请用 --scheduler-root 指向含第五章 src/scheduler/run.py 和正式结果的项目。详见 docs/evaluation.md。")
    return root


def analyze(args,stage,root,chapter5):
    inputs={k:root/k for k in [TEST,B6,B5,RESULT,RL]}
    if args.input:
        inputs[RESULT]=args.input.resolve()
    if not args.tables_only:
        for k,digest in EDITION.items():
            if sha(inputs[k],True)!=digest:
                raise ValueError(f"{k} 与正文采用的版本不同，可用 --tables-only 重新计算图表并单独审阅。")
    scores=read_inputs(inputs[TEST],inputs[B6],inputs[B5])
    test=scores[["request_id","output_length"]]
    scores=scores.set_index("request_id")
    if test.output_length.quantile(.90)!=120 and not args.tables_only:
        raise ValueError("测试集长度 P90 与正文不同")
    raw=WORK/"records"
    subprocess.run([sys.executable,"-B",str(SOURCE/"paired_replay.py"),str(raw),
                    *[str(inputs[x]) for x in [TEST,B6,B5,RESULT]]],cwd=root,check=True)
    tables,main,b5,sweep=build_tables(inputs[RESULT],raw,test)
    check_times(main,scores.B6)
    check_times(b5,scores.B5)
    check_times(sweep,scores.B6,True)
    print("事件复核通过。",len(main)+len(b5)+len(sweep),"条记录",flush=True)
    td,fd,rd=stage/"results/tables",stage/"results/figures",stage/"report"
    for name,frame in tables.items():
        save_csv(frame,td/(name+".csv"))
    verify_summary(main,td/"summary.csv")
    verify_summary(main,td/"pooled_summary.csv",[*KEY,"algorithm"])
    verify_summary(b5,td/"b5_summary.csv")
    verify_summary(sweep,td/"parameter_sweep.csv",[*KEY,"H","Q"])
    verify_summary(sweep,td/"parameter_runs.csv",[*KEY,"H","Q","run_id","seed"])
    plot_results(tables,fd)
    if not args.tables_only:
        rd.mkdir(parents=True,exist_ok=True)
        blocks=chapter(tables)
        (rd/"chapter6_analysis.md").write_text(markdown(blocks),encoding="utf-8")
        template=args.template
        output=rd/"chapter6_analysis.docx"
        payload=dict(blocks=blocks,output=str(output),figures=str(fd),
                     template=str(template) if template else None)
        subprocess.run([args.word_python,str(SOURCE/"word.py")],check=True,
                       input=json.dumps(payload,ensure_ascii=False).encode("utf-8"))
        checks=check_chapters(tables,main,b5,sweep,scores,pd.read_csv(inputs[RL]),
                              chapter5,output)
        save_csv(checks,td/"crosscheck.csv")
        print("跨章及正文核对通过",len(checks),"项",flush=True)
        if template:
            inputs["template"]=template
        if chapter5:
            inputs["chapter5"]=chapter5
    audit=dict(
        inputs={k:sha(p) for k,p in inputs.items() if p.is_file()},
        identical_bytes=sha(raw/"replayed.csv")==sha(inputs[RESULT]),
        replay_matches_after_newline_normalization=True,
        rows={"main":len(main),"B5":len(b5),"H_Q_including_default":len(sweep),
              "H_Q_added":int(((sweep.H!=16)|(sweep.Q!=4)).sum())},
        paired_batches=int(main.run_id.nunique()),distinct_ids=int(main.request_id.nunique()),
        seeds=[42,43,44],loads=["poisson","burst"],rate=.15,H=16,Q=4,
        p90="linear across request observations within each group",
        event_replay_records=len(main)+len(b5)+len(sweep),
        tables={p.name:len(pd.read_csv(p)) for p in sorted(td.glob("*.csv"))},
        runtime=dict(python=sys.version.split()[0],pandas=pd.__version__,numpy=np.__version__,
                     matplotlib=matplotlib.__version__),
        scheduler={p.name:sha(p) for p in sorted((root/"src/scheduler").glob("*.py"))
                   if p.name in ("metrics.py","run.py","scheduler.py","simulator.py")})
    write_json(td/"evaluation_manifest.json",audit)


def copy(path,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,destination)


def publish(stage,destination):
    for path in sorted(stage.rglob("*")):
        if path.is_file():
            copy(path,destination/path.relative_to(stage))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scheduler-root",type=Path,help="组员二的项目根目录")
    p.add_argument("--input",type=Path,help="指定逐请求 CSV")
    p.add_argument("--template",type=Path,help="教师提供的 Word 模板")
    p.add_argument("--chapter5",type=Path,help="用于直接核对两张表的第五章 Word")
    p.add_argument("--word-python",default=sys.executable,help="已安装 python-docx 的 Python")
    p.add_argument("--tables-only",action="store_true",help="只重算图表，输出到 runs/evaluation_official/tables_only")
    p.add_argument("--out",type=Path,help="指定复算输出目录")
    args=p.parse_args(argv)
    source=locate(args)
    chapter5=args.chapter5
    if chapter5 is None and (source/SNAPSHOT).exists():
        chapter5=source/SNAPSHOT
    target=args.out or (WORK/"tables_only" if args.tables_only else ROOT)
    WORK.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=WORK) as folder:
        stage=Path(folder)
        analyze(args,stage,source,chapter5)
        publish(stage,target)
        print("已生成",target/"results/tables/summary.csv",flush=True)


if __name__=="__main__":
    main()
