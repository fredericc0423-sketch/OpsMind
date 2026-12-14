import re
import json
import time
import hashlib
import argparse
import requests
import trafilatura

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from bs4 import BeautifulSoup
from urllib.parse import urlsplit, urljoin
from urllib.robotparser import RobotFileParser


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

CACHE_DIR = DATA_DIR / "official_docs"

USER_AGENT = "OpsMindResearchBot/1.0"

REQUEST_INTERVAL = 1.5

MIN_CONTENT_LENGTH = 300


# 1. 官方文档配置

SOURCES = {

    "kubernetes": {
        "base": "https://kubernetes.io/docs/",
        "license": "CC BY 4.0",
        "license_url": (
            "https://github.com/kubernetes/website/blob/main/LICENSE"
        ),
        "attribution": "The Kubernetes Authors",

        "paths": [

            "concepts/workloads/pods/pod-lifecycle/",
            "concepts/workloads/pods/probes/",
            "concepts/containers/images/",
            "concepts/containers/container-lifecycle-hooks/",

            "concepts/configuration/manage-resources-containers/",
            "concepts/configuration/configmap/",
            "concepts/configuration/secret/",

            "concepts/scheduling-eviction/node-pressure-eviction/",
            "concepts/scheduling-eviction/taint-and-toleration/",
            "concepts/scheduling-eviction/assign-pod-node/",

            "concepts/services-networking/service/",
            "concepts/services-networking/network-policies/",
            "concepts/services-networking/dns-pod-service/",
            "concepts/services-networking/endpoint-slices/",
            "concepts/services-networking/ingress/",

            "concepts/workloads/controllers/deployment/",
            "concepts/workloads/controllers/statefulset/",
            "concepts/workloads/autoscaling/horizontal-pod-autoscale/",

            "concepts/architecture/nodes/",
            "concepts/storage/persistent-volumes/",
            "concepts/storage/storage-classes/",

            "tasks/debug/debug-application/debug-pods/",
            "tasks/debug/debug-application/debug-running-pod/",
            "tasks/debug/debug-application/debug-service/",
            "tasks/debug/debug-cluster/",
            "tasks/debug/debug-cluster/kubectl-node-debug/",
            "tasks/administer-cluster/dns-debugging-resolution/",

            "tasks/configure-pod-container/assign-memory-resource/",
            "tasks/configure-pod-container/assign-cpu-resource/",
            "tasks/configure-pod-container/configure-liveness-readiness-startup-probes/",

            "tasks/debug/debug-cluster/resource-metrics-pipeline/",
            "concepts/cluster-administration/logging/"
        ]
    },

    "istio": {
        "base": "https://istio.io/latest/docs/",
        "license": "Apache-2.0",
        "license_url": (
            "https://github.com/istio/istio.io/blob/master/LICENSE"
        ),
        "attribution": "Istio documentation contributors",

        "paths": [

            "ops/common-problems/network-issues/",
            "ops/common-problems/injection/",
            "ops/common-problems/security-issues/",
            "ops/common-problems/observability-issues/",
            "ops/diagnostic-tools/proxy-cmd/",
            "ops/diagnostic-tools/istioctl-analyze/",

            "concepts/traffic-management/",
            "concepts/security/",
            "concepts/observability/",

            "tasks/traffic-management/request-routing/",
            "tasks/traffic-management/request-timeouts/",
            "tasks/traffic-management/circuit-breaking/"
        ]
    },

    "prometheus": {
        "base": "https://prometheus.io/docs/",
        "license": "Apache-2.0",
        "license_url": (
            "https://github.com/prometheus/docs/blob/main/LICENSE"
        ),
        "attribution": "Prometheus documentation contributors",

        "paths": [

            "concepts/data_model/",
            "concepts/metric_types/",
            "concepts/jobs_instances/",

            "prometheus/latest/querying/basics/",
            "prometheus/latest/querying/operators/",
            "prometheus/latest/querying/functions/",
            "prometheus/latest/querying/examples/",

            "prometheus/latest/configuration/alerting_rules/",
            "prometheus/latest/configuration/recording_rules/",

            "practices/alerting/",
            "practices/instrumentation/",
            "practices/histograms/"
        ]
    },

    "postgresql": {
        "base": "https://www.postgresql.org/docs/18/",
        "license": "PostgreSQL License",
        "license_url": (
            "https://www.postgresql.org/about/licence/"
        ),
        "attribution": (
            "PostgreSQL Global Development Group"
        ),

        "paths": [

            "monitoring-stats.html",
            "monitoring-locks.html",
            "monitoring-ps.html",

            "runtime-config-connection.html",
            "runtime-config-resource.html",
            "runtime-config-logging.html",

            "performance-tips.html",
            "using-explain.html",
            "sql-explain.html",

            "explicit-locking.html",
            "transaction-iso.html",
            "routine-vacuuming.html",
            "indexes.html"
        ]
    }
}


# 2. 计算 SHA-256

def sha256(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# 3. 安全保存文件

def save_text(path, text):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        text,
        encoding="utf-8"
    )

    temp.replace(path)


def save_json(path, data):

    save_text(
        path,
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        )
    )


# 4. 初始化 HTTP Session

session = requests.Session()

session.headers.update({
    "User-Agent": USER_AGENT,
    "Accept-Language": "en-US,en;q=0.9"
})

robots_cache = {}
blocked_hosts = set()


# 5. 检查网站 robots.txt

def check_robots(url):

    parsed = urlsplit(url)

    origin = (
        f"{parsed.scheme}://{parsed.netloc}"
    )

    if origin not in robots_cache:

        robots_url = origin + "/robots.txt"

        time.sleep(REQUEST_INTERVAL)

        response = session.get(
            robots_url,
            timeout=30
        )

        parser = RobotFileParser()
        parser.set_url(robots_url)

        if response.status_code == 404:

            parser.parse([])

        else:

            response.raise_for_status()

            parser.parse(
                response.text.splitlines()
            )

        robots_cache[origin] = parser

    parser = robots_cache[origin]

    if not parser.can_fetch(
        USER_AGENT,
        url
    ):
        raise PermissionError(
            f"Blocked by robots.txt: {url}"
        )

    delay = (
        parser.crawl_delay(USER_AGENT)
        or parser.crawl_delay("*")
        or 0
    )

    return max(
        REQUEST_INTERVAL,
        delay
    )


# 6. 下载网页

def download_page(url):

    original_host = urlsplit(url).netloc

    current_url = url

    for _ in range(5):

        parsed = urlsplit(current_url)

        if (
            parsed.scheme != "https"
            or parsed.netloc != original_host
        ):
            raise RuntimeError(
                "Unexpected redirect destination"
            )

        if parsed.netloc in blocked_hosts:

            raise RuntimeError(
                "Host temporarily blocked "
                "after rate limiting"
            )

        delay = check_robots(current_url)

        time.sleep(delay)

        response = session.get(
            current_url,
            timeout=(15, 60),
            allow_redirects=False
        )

        if response.status_code == 429:

            blocked_hosts.add(parsed.netloc)

            raise RuntimeError(
                "HTTP 429: rate limited"
            )

        if response.is_redirect:

            current_url = urljoin(
                current_url,
                response.headers["Location"]
            )

            continue

        response.raise_for_status()

        content_type = response.headers.get(
            "Content-Type", ""
        )

        if "text/html" not in content_type.lower():

            raise RuntimeError(
                f"Unexpected content type: "
                f"{content_type}"
            )

        return response.content, current_url

    raise RuntimeError(
        "Too many redirects"
    )


# 7. 提取正文

def extract_document(html, url):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    heading = soup.find("h1")

    if heading:

        title = heading.get_text(
            " ", strip=True
        )

    elif soup.title:

        title = soup.title.get_text(
            " ", strip=True
        )

    else:

        title = url

    title = " ".join(title.split())

    content = trafilatura.extract(
        html,
        url=url,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        include_links=True,
        favor_recall=True
    )

    if not content:

        raise RuntimeError(
            "No document body extracted"
        )

    content = content.strip()

    # 避免正文中的分隔线被误认为文档边界

    content = re.sub(
        r"(?m)^[ \t]*-{3,}[ \t]*$",
        "",
        content
    )

    # 减少连续空行

    content = re.sub(
        r"\n{3,}",
        "\n\n",
        content
    )

    if len(content) < MIN_CONTENT_LENGTH:

        raise RuntimeError(
            "Extracted document is too short"
        )

    return title, content


# 8. 下载并缓存单篇文档

def collect_document(source_name, url):

    source = SOURCES[source_name]

    cache_name = sha256(url)[:24]

    cache_path = (
        CACHE_DIR
        / source_name
        / f"{cache_name}.json"
    )

    # 已经成功采集过的文档直接读取

    if cache_path.exists():

        document = json.loads(
            cache_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            document["url"] == url
            and sha256(document["content"])
            == document["sha256"]
        ):

            print("Using cache:", url)

            return document

        raise RuntimeError(
            f"Invalid cache: {cache_path}"
        )

    html, final_url = download_page(url)

    title, content = extract_document(
        html,
        final_url
    )

    document = {

        "source": source_name,

        "title": title,

        "url": url,

        "final_url": final_url,

        "license": source["license"],

        "license_url": source["license_url"],

        "attribution": source["attribution"],

        "collected_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "characters": len(content),

        "sha256": sha256(content),

        "content": content
    }

    save_json(
        cache_path,
        document
    )

    return document


# 9. 转换为现有 Runbook 格式

def format_document(document):

    source = document["source"]
    title = document["title"]
    url = document["final_url"]

    return (

        f"# [{source}] {title} | {url}\n\n"

        f"Source: {url}\n"

        f"Attribution: "
        f"{document['attribution']}\n"

        f"License: "
        f"{document['license']}\n"

        f"License URL: "
        f"{document['license_url']}\n\n"

        f"{document['content']}"
    )


# 10. 生成文档任务列表

def build_jobs():

    jobs = []

    for source_name, config in SOURCES.items():

        for path in config["paths"]:

            url = urljoin(
                config["base"],
                path
            )

            jobs.append(
                (source_name, url)
            )

    return jobs


# 11. 主程序

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--allow-partial",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and args.limit < 1
    ):
        parser.error(
            "--limit must be positive"
        )

    jobs = build_jobs()

    if args.limit is not None:
        jobs = jobs[:args.limit]

    documents = []
    failures = []

    seen_hashes = set()

    duplicates = 0

    print("\n===== Document Collection =====")
    print("Target pages:", len(jobs))

    # 12. 逐篇采集

    for index, (source_name, url) in enumerate(
        jobs,
        start=1
    ):

        print(
            f"\n[{index}/{len(jobs)}] "
            f"{source_name}"
        )

        print(url)

        try:

            document = collect_document(
                source_name,
                url
            )

            digest = document["sha256"]

            if digest in seen_hashes:

                duplicates += 1

                print("Duplicate document skipped")

                continue

            seen_hashes.add(digest)

            documents.append(document)

            print(
                "Collected:",
                document["title"]
            )

            print(
                "Characters:",
                document["characters"]
            )

        except Exception as exc:

            failures.append({
                "source": source_name,
                "url": url,
                "error": repr(exc)
            })

            print("Failed:", repr(exc))

    # 13. 保存失败记录

    save_json(
        DATA_DIR / "collection_failures.json",
        failures
    )

    # 14. 防止空知识库

    if not documents:

        raise RuntimeError(
            "No documents collected"
        )

    if failures and not args.allow_partial:

        raise RuntimeError(

            f"{len(failures)} pages failed. "

            "Successful pages have been cached. "

            "Review collection_failures.json "
            "and rerun."

        )

    # 15. 合并成现有 Runbook 格式

    sections = [
        format_document(document)
        for document in documents
    ]

    combined = "\n\n---\n\n".join(
        sections
    )

    combined += "\n"

    # 小规模测试不覆盖完整版

    if args.limit is not None:

        filename = "runbooks_preview.md"

        manifest_name = (
            "corpus_preview_manifest.json"
        )

    else:

        filename = "runbooks_full.md"

        manifest_name = (
            "corpus_manifest.json"
        )

    output_path = DATA_DIR / filename

    save_text(
        output_path,
        combined
    )

    # 16. 创建知识库 Manifest

    manifest = {

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "output": filename,

        "requested_pages": len(jobs),

        "documents": len(documents),

        "failed_pages": len(failures),

        "duplicates": duplicates,

        "characters": len(combined),

        "corpus_sha256": sha256(combined),

        "sources": dict(
            Counter(
                doc["source"]
                for doc in documents
            )
        ),

        "document_metadata": [

            {
                key: value
                for key, value in doc.items()
                if key != "content"
            }

            for doc in documents
        ]
    }

    save_json(
        DATA_DIR / manifest_name,
        manifest
    )

    # 17. 输出采集结果

    print("\n===== Collection Finished =====")

    print(
        "Documents:",
        len(documents)
    )

    print(
        "Failed:",
        len(failures)
    )

    print(
        "Duplicates:",
        duplicates
    )

    print(
        "Characters:",
        len(combined)
    )

    print(
        "Sources:",
        manifest["sources"]
    )

    print(
        "Corpus SHA-256:",
        manifest["corpus_sha256"]
    )

    print(
        "Output:",
        output_path
    )


if __name__ == "__main__":

    main()