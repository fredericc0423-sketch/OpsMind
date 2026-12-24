"""严格区分已知命中、已知未中和未知。未确定的候选只进入上界。"""
from collections import defaultdict
from .data import casekey, write_csv
from .rerank import propose


def infer(rows):
    # 在同一系统/类别/案例内，用其他实验的首选 CA 和 FA 逐字段验算。
    # 假设官方每例有唯一的对象和类型，且采用项目的 canonical ID。仅用于评测。
    facts = defaultdict(dict)
    for r in rows:
        if not r['valid']:
            continue
        record = facts[casekey(r)]
        for i, field in enumerate(('ca','fa')):
            key = (i,r['pred'][0][i])
            if record.setdefault(key, r[field]) != r[field]:
                raise ValueError(f'同一案例标签冲突，不能跨批次推断 {casekey(r)}')
    labels = {}
    for key, values in facts.items():
        for field in [0,1]:
            positive = [x for (i,x), v in values.items() if i==field and v==1]
            if len(positive) > 1:
                raise ValueError(f'出现多个官方命中值，请改用独立评分 {key}')
            if positive:
                labels[key,field] = positive[0]
    def grade(r,p):
        key = casekey(r)
        matches = [int(labels[key,i] == x) if (key,i) in labels
                   else facts[key].get((i,x)) for i,x in enumerate(p)]
        if 0 in matches:
            return 0
        return 1 if matches == [1,1] else None
    return grade


def assess(r, grade):
    pred = list(map(tuple,r['pred']))
    # proposed 只依赖本条候选和从本条 YAML 提取的信号。评分在排序后进行。
    proposed = propose(pred,list(map(tuple,r['signals'])))
    verdicts = [grade(r,p) for p in pred]
    if verdicts and verdicts[0] != r['jra']:
        raise ValueError(f'首选重算不一致，已停止 {casekey(r)}')
    lo = next((i for i,v in enumerate(verdicts,1) if v==1),0)
    hi = next((i for i,v in enumerate(verdicts,1) if v!=0),0)
    after = verdicts[proposed-1] if verdicts else 0
    return dict(jra=r['jra'], rank_confirmed=lo, rank_possible=hi,
                uncertain=lo!=hi, rule_jra=after, changed=proposed!=1)


def metrics(rows):
    n = len(rows)
    hits = sum(r['jra'] for r in rows)
    info = dict(n=n, top1_hits=hits, top1=hits/n,
                reordered=sum(r['changed'] for r in rows))
    for name,key in [('min','rank_confirmed'),('max','rank_possible')]:
        for k in [2,3]:
            info[f'top{k}_{name}'] = sum(0<r[key]<=k for r in rows)/n
        info['mrr_'+name] = sum(1/r[key] for r in rows if r[key])/n
    info.update(unknown=sum(r['uncertain'] for r in rows),
        rule_min=sum(r['rule_jra']==1 for r in rows)/n,
        rule_max=sum(r['rule_jra']!=0 for r in rows)/n)
    return {k:round(v,6) if type(v)==float else v for k,v in info.items()}


def analyze(records, out, grade=None):
    if grade is None:
        grade = infer(records)
    groups = defaultdict(list)
    for record in records:
        groups[record['group']].append(assess(record, grade))
    result = [dict(group=g, **metrics(groups[g])) for g in sorted(groups)]
    write_csv(out/'ranking.csv', result)
    return result
