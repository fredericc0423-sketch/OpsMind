"""本地报告只嵌入候选排名和检索汇总数据，不包含原始消息，也不访问网络。"""
import csv
import html
import json
from pathlib import Path

def render(out):
    def rows(name):
        with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    def table(heading, records):
        tag=lambda el,s:'<'+el+'>'+html.escape(str(s))+'</'+el+'>'
        return ('<div class="overflow"><table><thead><tr>'+''.join(tag('th',s) for s in heading)+
                '</tr></thead><tbody>'+''.join('<tr>'+''.join(tag('td',s) for s in line)+
                '</tr>' for line in records)+'</tbody></table></div>')
    def percent(n):
        return f'{float(n):.2%}'
    def interval(r,k):
        a,b = percent(r[k+'_min']),percent(r[k+'_max'])
        return a if a==b else a+' – '+b
    meta=json.loads((out/'method.json').read_text(encoding='utf8'))
    rank=table(['组','例数','历史 Top-1','Top-2','Top-3','排名待核实','MRR@3','端口规则回放'],[
        [r['group'],r['n'],percent(r['top1']),interval(r,'top2'),interval(r,'top3'),r['unknown'],
         interval(r,'mrr'),
         interval(r,'rule')] for r in rows('ranking')])
    rag=table(['方法','K','题数','Recall','Precision','MRR','nDCG'],[
        [r['method'],r['k'],r['n']]+[f"{float(r[k]):.4f}" for k in ('recall','precision','mrr','ndcg')]
        for r in rows('retrieval') if r['split']=='test'])
    template=Path(__file__).with_name('view.html').read_text(encoding='utf-8')
    for key, value in [('RANK',rank),('RAG',rag),('NOTE',html.escape(meta['diagnosis'])),
                        ('SOURCE',html.escape(meta['retrieval']))]:
        template=template.replace('@@'+key+'@@',value)
    (out/'OpsMind_Eval.html').write_text(template,encoding='utf-8')
