"""可选的推理侧挂钩。仅获取当前任务消息，无需评分文件。"""
from .rerank import port_signals, propose


def reorder(parsed, messages):
    signals = set()
    predictions = parsed.top_3_predictions
    if len(predictions) < 2:
        return parsed, 1
    for m in messages:
        if getattr(m,'type','')!='tool' or m.name!='GetAppYAML' or getattr(m,'status','')=='error':
            continue
        data = m.content
        if isinstance(data,list):
            data = '\n'.join(i.get('text','') for i in data if isinstance(i,dict))
        if isinstance(data,str):
            signals.update(port_signals(data))
    position=propose([(p.fault_object,p.root_cause) for p in predictions],sorted(signals))
    if position==1:
        return parsed,1
    copy=list(predictions)
    copy.insert(0,copy.pop(position-1))
    return parsed.model_copy(update={'top_3_predictions':copy}),position
