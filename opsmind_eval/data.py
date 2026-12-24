"""将用户原始 zip 变成脱敏的评测记录，不保存原始日志、私有路径、模型证据和提示词。"""
from pathlib import Path
import csv
import gzip
import json
import zipfile
from .rerank import port_signals

MODES = dict(zip(('baseline','dense','hybrid','rag','raw_metrics','statistical'), 'ABCDEF'))
HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # CSV 可能会被 Excel 打开。文本不允许被解释为公式。
            writer.writerow({k: ("'" + v if isinstance(v, str) and v.lstrip().startswith(
                ('=', '+', '-', '@')) else v) for k,v in row.items()})


def casekey(x):
    return (x['system'], x['category'], str(x['case_id']))


def compact(row, score):
    if any(row[k] != score[k] for k in ('mode','status','category','system','case_id')):
        raise ValueError('同一 run_id 的运行记录与成绩不一致')
    valid = row['status'] == 'completed' and score.get('evaluation_error') is None
    pred, signals = [], set()
    if valid:
        predictions = json.loads(row['answer'])['top_3_predictions']
        pred = [(p['fault_object'], p['root_cause']) for p in predictions]
        if not 1 <= len(pred) <= 3 or any(not all(p) for p in pred):
            raise ValueError('候选答案格式错误')
        for msg in row['messages']:
            if msg.get('type') != 'tool' or msg.get('status') == 'error':
                continue
            content = msg.get('content')
            if isinstance(content, list):
                content = '\n'.join(x.get('text','') for x in content if isinstance(x,dict))
            if not isinstance(content, str):
                continue
            if msg.get('name') == 'GetAppYAML' and len(pred) > 1:
                signals.update(port_signals(content))
    ca, fa, jra = [score[m] if valid else 0 for m in ['CA','FA','JRA']]
    if not all(v in (0,1) for v in (ca,fa,jra)) or jra != ca * fa:
        raise ValueError('此脚本要求二元且一致的 CA、FA、JRA')
    return dict(system=row['system'], category=row['category'],case_id=str(row['case_id']),
                group=MODES[row['mode']],status=row['status'],valid=valid,
                pred=pred, signals=sorted(signals), ca=int(ca),fa=int(fa),jra=int(jra))


def from_zip(path):
    import yaml  # 仅在需要重新提取原始 YAML 时使用
    with zipfile.ZipFile(path) as z:
        names = [f for f in z.namelist() if Path(f).name.startswith('summary-')
                 and f.endswith('.json') and not f.endswith('-scores.json')]
        if not names:
            raise ValueError('压缩包里没有 summary-*.json 和对应 -scores.json')
        used, rows = set(), []
        for name in names:
            def load(n):
                with z.open(n) as f:
                    return json.load(f)
            scores = load(name[:-5]+'-scores.json')
            lookup = {s['run_id']:s for s in scores}
            if len(lookup) != len(scores):
                raise ValueError('重复评分记录')
            for row in load(name):
                k = (*casekey(row),row['mode'])
                if k in used:
                    raise ValueError(f'同一案例和模式出现多次，请分开实验批次 {k}')
                used.add(k)
                rows.append(compact(row,lookup.pop(row['run_id'])))
            if lookup:
                raise ValueError('存在未配对的评分记录')
    return rows


def frozen():
    with gzip.open(HERE/'runs.json.gz','rt',encoding='utf-8') as f:
        return json.load(f)
