import unittest
import json
import tempfile
import importlib.util
from types import SimpleNamespace
from pathlib import Path
from .data import frozen,HERE
from .diagnosis import analyze,infer,assess
from .retrieval import PageSearch,measures
from .rerank import propose,port_signals


class TestOffline(unittest.TestCase):
    def test_all_six(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats=analyze(frozen(),Path(tmp))
            self.assertEqual([x['top1_hits'] for x in stats],[389,392,394,383,41,40])
            self.assertEqual(sum(x['n'] for x in stats),2426)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['ranking.csv'])
            self.assertEqual(stats[2]['unknown'],33)
            self.assertEqual(stats[2]['reordered'],2)
            self.assertEqual(stats[2]['rule_min'],.72)
            for x in stats:
                self.assertTrue(x['top1']<=x['top2_min']<=x['top3_min']<=x['top3_max']<=1)

    def test_unknown_is_not_hit(self):
        x=dict(system='s',category='cat',case_id='1',ca=1,fa=0,jra=0,valid=True,
               pred=[('a','b'),('a','c')])
        grade=infer([x])
        self.assertEqual(grade(x,('a','b')),0)
        self.assertIsNone(grade(x,('a','c')))
        self.assertEqual(grade(x,('x','y')),0)

    def test_consistency(self):
        x=dict(system='s',category='cat',case_id='1',ca=1,fa=0,jra=0,valid=True,pred=[('a','b')])
        with self.assertRaises(ValueError):
            infer([x,dict(x,fa=1,jra=1)])

    def test_duplicate_page(self):
        m=measures(['x','x','y'],['x','z'],5)
        self.assertEqual((m['precision'],m['recall'],m['mrr']),(.2,.5,1))

    def test_zero_and_second(self):
        self.assertEqual(measures(['x','x','p'],['p'],5)['mrr'],1/3)
        self.assertEqual(measures([],['p'],5)['ndcg'],0)
        self.assertEqual(measures(['x','y'],['y'],5)['mrr'],.5)

    def test_guard_preserves_pool(self):
        model=PageSearch([(str(i),'timeout' if i==6 else 'other','timeout '*i+'some text') for i in range(1,8)])
        self.assertEqual(set(model.search('timeout')),set(model.search('timeout','guarded')))
        self.assertEqual(model.search('none','guarded'),[])

    def test_saved_rankings(self):
        a=json.loads((HERE/'retrieval_snapshot.json').read_text())
        self.assertEqual(a['pages'],69)
        base={x['id']:set(x['urls']) for x in a['records'] if x['method']=='body'}
        guard={x['id']:set(x['urls']) for x in a['records'] if x['method']=='guarded'}
        self.assertEqual(base,guard)
        self.assertEqual(len(base),32)

    def test_no_cross_component(self):
        preds=[('a','service_selector_mismatch'),('b','service_port_mapping_mismatch')]
        self.assertEqual(propose(preds,[preds[1]]),1)

    @unittest.skipUnless(importlib.util.find_spec('yaml'),'PyYAML required for YAML parser')
    def test_yaml(self):
        text="""kind: Deployment
metadata: {name: checkout}
spec:
  template:
    metadata: {labels: {app: checkout}}
    spec:
      containers:
      - ports: [{name: grpc, containerPort: 5000}]
        livenessProbe: {grpc: {port: 5002}}
        readinessProbe: {grpc: {port: 5000}}
---
kind: Service
metadata: {name: checkout}
spec:
  selector: {app: checkout}
  ports: [{port: 5000, targetPort: wrong}]
"""
        service=('app/checkout','service_port_mapping_mismatch')
        self.assertEqual(port_signals(text),{service})
        self.assertFalse(port_signals(text.replace('wrong','grpc')))
        self.assertFalse(port_signals(text.replace('selector: {app: checkout}', 'selector: {app: wrong}')))
        self.assertEqual(port_signals(text.replace('wrong','5000')),
                         {('app/checkout','liveness_probe_incorrect_port')})
        self.assertFalse(port_signals('invalid: ['))
        from .integration import reorder
        preds=[SimpleNamespace(fault_object=service[0],root_cause=k)
               for k in ['service_selector_mismatch',service[1]]]
        parsed=SimpleNamespace(top_3_predictions=preds,model_copy=lambda update:update)
        result,pos=reorder(parsed,[SimpleNamespace(type='tool',name='GetAppYAML',content=text)])
        self.assertEqual(pos,2)
        self.assertIs(result['top_3_predictions'][0],preds[1])
        self.assertEqual(preds[0].root_cause,'service_selector_mismatch')


if __name__=='__main__':
    unittest.main()
