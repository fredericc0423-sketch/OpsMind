import json
import random
import argparse

from pathlib import Path
from collections import Counter
from statistics import mean


def load_results(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def case_key(row):
    return (
        row["system"],
        row["category"],
        str(row["case_id"])
    )


def get_rows(results, mode):
    return [
        r for r in results
        if r["mode"] == mode
    ]


def get_completed(rows):
    return [
        r for r in rows
        if r["status"] == "completed"
    ]


def get_tool_counts(row):
    messages = row.get("messages") or []

    tools = [
        m.get("name")
        for m in messages
        if m.get("type") == "tool"
    ]

    if not tools or any(not t for t in tools):
        return None

    rag = tools.count("search_runbook")

    mcp = len(tools) - rag

    return mcp, rag


def get_tokens(row):
    usages = [
        m["usage_metadata"]
        for m in row.get("messages", [])
        if m.get("usage_metadata")
    ]

    if not usages:
        return None

    total = 0

    for usage in usages:
        if (
            "input_tokens" not in usage
            or "output_tokens" not in usage
        ):
            return None

        total += (
            usage["input_tokens"]
            + usage["output_tokens"]
        )

    return total


def audit_failures(results):
    print("\n===== FAILURE ANALYSIS =====")

    failed = [
        r for r in results
        if r["status"] != "completed"
    ]

    print("Total failures:", len(failed))

    print("\nFailures by mode:")

    print(Counter(
        r["mode"] for r in failed
    ))

    print("\nFailures by category:")

    print(Counter(
        r["category"] for r in failed
    ))

    print("\nTop failure reasons:")

    errors = Counter(
        str(r.get("error", "Unknown"))
        for r in failed
    )

    for error, count in errors.most_common(20):
        print(count, "|", error)


def audit_tools(results):

    print("\n===== TOOL ANALYSIS =====")

    modes = [
        "baseline",
        "dense",
        "hybrid",
        "rag",
        "raw_metrics",
        "statistical"
    ]

    for mode in modes:

        rows = get_rows(results, mode)

        completed = get_completed(rows)

        counts = [
            get_tool_counts(r)
            for r in completed
        ]

        counts = [
            c for c in counts
            if c is not None
        ]

        if not counts:
            continue

        print("\nMode:", mode)

        print("Completed:", len(completed))

        print("Usable tool records:", len(counts))

        print("Mean MCP calls:",
              round(mean(c[0] for c in counts), 3))

        print("Mean RAG calls:",
              round(mean(c[1] for c in counts), 3))

        print("Mean total calls:",
              round(mean(sum(c) for c in counts), 3))

        print("RAG share:",
              round(
                  100 * sum(c[1] for c in counts)
                  / max(1, sum(sum(c) for c in counts)),
                  2
              ), "%")

        print("20-call budget reached:",
              round(
                  100 * sum(sum(c) >= 20 for c in counts)
                  / len(counts),
                  2
              ), "%")


def percentile(values, p):

    values = sorted(values)

    index = (len(values) - 1) * p

    lower = int(index)

    upper = min(lower + 1, len(values) - 1)

    weight = index - lower

    return (
        values[lower] * (1 - weight)
        + values[upper] * weight
    )


def paired_token_analysis(results):

    e_rows = get_rows(results, "raw_metrics")

    f_rows = get_rows(results, "statistical")

    e_keys = {case_key(r) for r in e_rows}

    f_keys = {case_key(r) for r in f_rows}

    print("\n===== PAIRED TOKEN ANALYSIS =====")

    print("E cases:", len(e_keys))

    print("F cases:", len(f_keys))

    if (
        e_keys != f_keys
        or len(e_rows) != len(e_keys)
        or len(f_rows) != len(f_keys)
    ):
        raise ValueError(
            "E/F case sets differ or contain duplicates"
        )

    e = {
        case_key(r): get_tokens(r)
        for r in get_completed(e_rows)
    }

    f = {
        case_key(r): get_tokens(r)
        for r in get_completed(f_rows)
    }

    keys = sorted(e.keys() & f.keys())

    pairs = [
        (e[k], f[k])
        for k in keys
        if e[k] is not None
        and f[k] is not None
        and e[k] > 0
    ]

    if not pairs:
        print("No valid paired token records")
        return

    mean_e = mean(a for a, b in pairs)

    mean_f = mean(b for a, b in pairs)

    reduction = 100 * (1 - mean_f / mean_e)

    rng = random.Random(42)

    bootstrap = []

    for _ in range(10000):

        sample = rng.choices(
            pairs,
            k=len(pairs)
        )

        total_e = sum(a for a, b in sample)

        total_f = sum(b for a, b in sample)

        saving = 100 * (
            1 - total_f / total_e
        )

        bootstrap.append(saving)

    lower = percentile(bootstrap, 0.025)

    upper = percentile(bootstrap, 0.975)

    print("Valid paired cases:", len(pairs))

    print("Mean E tokens:", round(mean_e))

    print("Mean F tokens:", round(mean_f))

    print("Token reduction:",
          round(reduction, 2), "%")

    print("95% confidence interval:",
          round(lower, 2),
          round(upper, 2))

    print("CI above zero:", lower > 0)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--ad", required=True)

    parser.add_argument("--ef", required=True)

    args = parser.parse_args()

    ad = load_results(args.ad)

    ef = load_results(args.ef)

    results = ad + ef

    print("Total experiments:", len(results))

    audit_failures(results)

    audit_tools(results)

    paired_token_analysis(ef)


if __name__ == "__main__":
    main()