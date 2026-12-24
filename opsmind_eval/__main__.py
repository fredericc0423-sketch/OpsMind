"""python -m opsmind_eval  默认评测只用 Python 3.10+ 标准库。"""
import argparse
import json
import hashlib
from pathlib import Path
from datetime import datetime
from .data import HERE, frozen, from_zip
from .diagnosis import analyze
from .retrieval import read_chunks, experiment, summarize


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,help='含 summary 和 scores 的最终 ZIP')
    parser.add_argument('--official',nargs=2,metavar=('BENCH_ROOT','DATA_ROOT'),
                        help='用本人信任的本地官方代码和本地标签逐个评分')
    parser.add_argument('--out',type=Path,default=Path('outputs/opsmind_eval'))
    parser.add_argument('--questions',type=Path,default=HERE/'questions.json')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--chroma',type=Path,help='原始 chroma.sqlite3 或所在目录，只读文本，不调用向量服务')
    group.add_argument('--native',action='store_true',help='原项目 B/C/D，本地 Ollama 与离线重排模型')
    opts=parser.parse_args()
    rows=from_zip(opts.results) if opts.results else frozen()
    grade=None
    if opts.official:
        from .official import official_grade
        grade=official_grade(rows,*opts.official)
    questions=json.loads(opts.questions.read_text(encoding='utf-8-sig'))
    qhash=hashlib.sha256(json.dumps(questions,sort_keys=True).encode()).hexdigest()
    if opts.native:
        from .native import compare
        retrieval=compare(questions)
        source='本机原生 B/C/D 检索，按前 k 个片段中不同来源页计分'
    elif opts.chroma:
        retrieval=experiment(read_chunks(opts.chroma),questions)
        source='本机 Chroma 文本页级 BM25 对照'
    else:
        retrieval=json.loads((HERE/'retrieval_snapshot.json').read_text(encoding='utf-8'))
        if qhash!=retrieval['questions_sha256']:
            raise ValueError('题目已变更，请用 --chroma 或 --native 重新检索')
        source='随包保存的 BM25 检索排名与计时回放，不代表本机延迟'
    out=opts.out/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(exist_ok=False,parents=True)
    summary=analyze(rows,out,grade)
    rag=summarize(questions,retrieval,out)
    method='本地官方评分器单候选重放，首选分数已核对' if grade else '按历史首选得分推断上下界，非置信区间'
    print(method)
    def fmt(a,b):
        return f'{a:.2%}' if a==b else f'{a:.2%} ~ {b:.2%}'
    for r in summary:
        print(r['group'], 'N=',r['n'],'Top1', f"{r['top1']:.2%}", 'Top3',
              fmt(r['top3_min'],r['top3_max']),'规则回放',
              fmt(r['rule_min'],r['rule_max']),'待核实',r['unknown'])
    print(source)
    for row in rag:
        if row['k']==5:
            print(row['split'],row['method'],'MRR@5',row['mrr'],'Recall@5',row['recall'])
    meta=dict(diagnosis=method,records=len(rows),retrieval=source,questions_sha256=qhash,
              pages=retrieval['pages'],chunks=retrieval['chunks'],
              input='user zip' if opts.results else 'included final_v2 summary')
    (out/'method.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    from .report import render
    render(out)
    print('CSV 输出目录',out.resolve())
    return out


if __name__=='__main__':
    run()
