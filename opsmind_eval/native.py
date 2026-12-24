"""可选。按原项目的 B/C/D 检索接口实测，不创建聊天模型。"""
import os
import ipaddress
from urllib.parse import urlparse
from time import perf_counter


def compare(questions):
    base = os.getenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')
    host = urlparse(base).hostname
    if host != 'localhost' and not ipaddress.ip_address(host).is_loopback:
        raise ValueError('本测试仅允许本机 Ollama')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['ANONYMIZED_TELEMETRY']='False'
    os.environ['NO_PROXY']='localhost,127.0.0.1,::1'
    from app.rag_store import CHROMA_DIR, RUNBOOK_PATH
    from app.retrieval_pipeline import retrieve_runbooks
    from app.runbook_loader import load_runbook_documents
    from .retrieval import read_chunks
    chunks = read_chunks(CHROMA_DIR)
    urls = {u for u,t,b in chunks}
    pages = {doc.metadata['section'].rpartition(' | ')[2] for doc in load_runbook_documents()}
    if not RUNBOOK_PATH.is_file() or pages!=urls or any(
            not set(q['relevant']).issubset(pages) for q in questions):
        raise ValueError('请核对完整手册、Chroma 和参考页')
    records=[]
    original=os.getenv('OPSMIND_RETRIEVAL_MODE')
    original_page=os.getenv('OPSMIND_PAGE_BM25')
    try:
        for mode in ('dense','hybrid','hybrid_page','rerank'):
            os.environ['OPSMIND_RETRIEVAL_MODE']='hybrid' if mode=='hybrid_page' else mode
            os.environ['OPSMIND_PAGE_BM25']='1' if mode=='hybrid_page' else '0'
            retrieve_runbooks(questions[0]['query'], k=5)
            for q in questions:
                start=perf_counter()
                docs=retrieve_runbooks(q['query'], k=5)
                duration=(perf_counter()-start)*1000
                ranking=[d.metadata['section'].rpartition(' | ')[2] for d in docs]
                if not set(ranking).issubset(pages):
                    raise ValueError('意外来源 URL，请核对索引')
                # 这里保存按片段排序的前五项，在汇总时用唯一页计算 Top-5。
                records.append(dict(id=q['id'],method=mode,urls=ranking,ms=round(duration,3)))
    finally:
        if original_page is None:
            os.environ.pop('OPSMIND_PAGE_BM25',None)
        else:
            os.environ['OPSMIND_PAGE_BM25']=original_page
        if original is None:
            os.environ.pop('OPSMIND_RETRIEVAL_MODE',None)
        else:
            os.environ['OPSMIND_RETRIEVAL_MODE']=original
    return dict(chunks=len(chunks),pages=len(pages),records=records,native=True)
