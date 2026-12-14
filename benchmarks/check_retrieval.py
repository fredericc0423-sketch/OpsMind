import os

from time import perf_counter
from app.retrieval_pipeline import retrieve_runbooks


TEST_QUERIES = [
    "Container CPU throttling and high latency",
    "Pod repeatedly restarts after liveness probe failure",
    "Service DNS resolution failure",
    "Database connection pool exhausted",
    "Node memory pressure and pod eviction",
    "Network policy blocks service communication",
    "Container image pull failure",
    "Persistent volume claim remains pending",
    "Database transaction lock contention",
    "Service selector does not match pod labels"
]

MODES = ["dense", "hybrid", "rerank"]


def main():

    for mode in MODES:

        os.environ["OPSMIND_RETRIEVAL_MODE"] = mode

        durations = []

        print("\n===== MODE:", mode, "=====")

        for query in TEST_QUERIES:

            start = perf_counter()

            docs = retrieve_runbooks(
                query=query,
                k=2
            )

            elapsed = perf_counter() - start

            durations.append(elapsed)

            print("\nQuery:", query)
            print(f"Latency: {elapsed * 1000:.2f} ms")

            for rank, doc in enumerate(docs, 1):

                print(
                    "Rank:", rank,
                    "Section:", doc.metadata.get("section")
                )

                print(doc.page_content[:250])

        print(
            "\nFirst query:",
            round(durations[0] * 1000, 2),
            "ms"
        )

        print(
            "Mean subsequent latency:",
            round(
                sum(durations[1:])
                / len(durations[1:]) * 1000,
                2
            ),
            "ms"
        )


if __name__ == "__main__":
    main()