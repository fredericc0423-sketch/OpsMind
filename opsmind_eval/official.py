"""只用官方评估器为单个候选打分，保留原始 Top-1，不将标签带入推理。"""
import importlib
import json
import sys
import tempfile
from pathlib import Path
from .data import casekey


def official_grade(rows, repo, root):
    folder = Path(repo).resolve() / 'agents' / 'cloudops_agent'
    if not (folder / 'evaluation.py').is_file():
        raise FileNotFoundError(folder / 'evaluation.py')
    sys.path.insert(0,str(folder))
    module = importlib.import_module('evaluation')
    if Path(module.__file__).resolve() != (folder/'evaluation.py').resolve():
        raise RuntimeError('加载了错误的评分器')
    labels = Path(root).resolve() / 'process-label'
    cache = {}
    # 独立临时目录，原运行文件和原评分保持不动。不重评 ECR、工具步骤等过程分。
    with tempfile.TemporaryDirectory(prefix='opsmind_grade_') as tmp:
        for r in rows:
            if not r['valid']:
                continue
            system,category,cid = key = casekey(r)
            if not cid.isdecimal() or not all(s.replace('_','').replace('-','').isalnum()
                                              for s in (system,category)):
                raise ValueError('案例编号或分类非法')
            label_root = labels/system/category
            loc = label_root/cid/'milestone.json'
            if not loc.is_file():
                raise FileNotFoundError(loc)
            for index, p in enumerate(r['pred']):
                obj, cause = pair = tuple(p)
                ck = key, pair
                if ck not in cache:
                    agent_root = Path(tmp)/str(len(cache))
                    (agent_root/cid).mkdir(parents=True)
                    answer = {'top_3_predictions':[dict(fault_object=obj,root_cause=cause,
                                                       evidence='Offline outcome scoring only')]}
                    record = dict(steps=[],final_answer=json.dumps(answer))
                    (agent_root/cid/(cid+'.json')).write_text(json.dumps(record),encoding='utf-8')
                    detail = module.evaluate_case(case_name=cid,label_root=label_root,agent_root=agent_root)
                    if detail.get('error'):
                        raise ValueError(f'官方评分器不接受单候选重放 {key}：{detail["error"]}')
                    values = tuple(detail['metrics'][f] for f in ('CA','FA','JRA'))
                    if not all(v in (0,1) for v in values):
                        raise ValueError('评分器未返回二元结果')
                    cache[ck] = values
                if index == 0 and cache[ck] != (r['ca'],r['fa'],r['jra']):
                    raise ValueError(f'首选结果与原 CA/FA/JRA 不一致 {key}，请核对版本')
    return lambda r,p: cache[casekey(r),tuple(p)][2]
