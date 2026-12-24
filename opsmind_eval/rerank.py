"""可选的证据规则。只看本次调查已返回的 YAML，不读答案、评分或其他组的预测。"""


def port_signals(text):
    """范围限定为一个同名 Deployment + Service，单容器、单端口。"""
    import yaml
    try:
        docs = [d for d in yaml.safe_load_all(text) if d]
        if not all(isinstance(d, dict) for d in docs):
            return set()
        dep, = [d for d in docs if d.get('kind') == 'Deployment']
        svc, = [d for d in docs if d.get('kind') == 'Service']
        name = dep['metadata']['name']
        if not name or svc['metadata']['name'] != name:
            return set()
        if svc['metadata'].get('namespace') != dep['metadata'].get('namespace'):
            return set()
        template = dep['spec']['template']
        labels = template['metadata']['labels']
        selector = svc['spec']['selector']
        if not selector or any(labels.get(k) != v for k, v in selector.items()):
            return set()
        container, = template['spec']['containers']
        exposed, = container['ports']
        port = exposed['containerPort']
        entry, = svc['spec']['ports']
        target = entry.get('targetPort', entry['port'])
        signals = set()
        # 具名 targetPort 找不到同名容器端口。不能把字符串端口直接与数字比较。
        if isinstance(target, str) and target and target != exposed.get('name'):
            signals.add('service_port_mapping_mismatch')
        # 仅处理两种 gRPC 探针都在的情况。另一探针、端口声明和服务映射须一致。
        if target == port and type(port) is int:
            for kind, other in [('liveness', 'readiness'), ('readiness', 'liveness')]:
                a = container.get(kind + 'Probe', {}).get('grpc', {}).get('port')
                b = container.get(other + 'Probe', {}).get('grpc', {}).get('port')
                if type(a) is int and a != port and b == port:
                    signals.add(kind + '_probe_incorrect_port')
        return {('app/' + name, reason) for reason in signals}
    except (KeyError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return set()


def propose(predictions, signals):
    """只允许同一组件、唯一匹配、替换指定的相似根因。其余保留原顺序。"""
    if len(predictions) < 2:
        return 1
    obj, top = predictions[0]
    alternative = {
        'service_selector_mismatch': 'service_port_mapping_mismatch',
        'liveness_probe_incorrect_timing': 'liveness_probe_incorrect_port',
        'readiness_probe_incorrect_timing': 'readiness_probe_incorrect_port'
    }.get(top)
    matching = [cause for service, cause in signals if service == obj]
    if alternative and matching == [alternative] and (obj, alternative) in predictions:
        return predictions.index((obj, alternative)) + 1
    return 1
