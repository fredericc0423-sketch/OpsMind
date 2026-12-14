import os
import re
import ast

from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=2)
def load_contract(system="boutique"):

    root = Path(
        os.getenv("CLOUDOPS_BENCH_ROOT", r"D:\Cloud-OpsBench")
    )

    path = root / "agents/cloudops_agent/runtime/contracts.py"

    tree = ast.parse(path.read_text(encoding="utf-8"))

    constants = {}

    required = {
        "VALID_NODES",
        "SYSTEM_VALID_SERVICES",
        "SYSTEM_VALID_NAMESPACES",
        "root_cause_list_str"
    }

    for node in tree.body:

        if isinstance(node, ast.Assign):

            for target in node.targets:

                if (
                    isinstance(target, ast.Name)
                    and target.id in required
                ):
                    constants[target.id] = ast.literal_eval(
                        node.value
                    )

    if not required.issubset(constants):
        raise RuntimeError("Official contract is incomplete")

    services = constants["SYSTEM_VALID_SERVICES"][system]
    namespaces = constants["SYSTEM_VALID_NAMESPACES"][system]
    nodes = constants["VALID_NODES"]

    objects = {
        "app": [f"app/{name}" for name in services],
        "node": [f"node/{name}" for name in nodes],
        "namespace": [
            f"namespace/{name}" for name in namespaces
        ]
    }

    root_causes = dict(
        re.findall(
            r"(?m)^\s*-\s*(\w+)\s+\(Requires Target:\s*(\w+)\)",
            constants["root_cause_list_str"]
        )
    )

    root_causes = {
        name: target.lower()
        for name, target in root_causes.items()
    }

    if not root_causes:
        raise RuntimeError("No root causes found")

    return {
        "objects": objects,
        "root_causes": root_causes,
        "descriptions": constants["root_cause_list_str"]
    }


def build_contract_prompt(system="boutique"):

    contract = load_contract(system)

    objects = [
        name
        for names in contract["objects"].values()
        for name in names
    ]

    return (
        "\nValid fault objects:\n"
        + "\n".join(objects)
        + "\nValid root causes:\n"
        + contract["descriptions"]
        + "\nSelect fault_object and root_cause "
          "strictly from these lists."
        + "\nThe object type must match the required target."
        + "\nChoose based on observed evidence."
    )


def validate_diagnosis(diagnosis, system="boutique"):

    contract = load_contract(system)

    for prediction in diagnosis.top_3_predictions:

        cause = prediction.root_cause

        if cause not in contract["root_causes"]:
            raise ValueError(f"Unknown root cause: {cause}")

        target = contract["root_causes"][cause]

        if prediction.fault_object not in contract["objects"][target]:
            raise ValueError(
                f"Invalid fault object: {prediction.fault_object}"
                f" for root cause: {cause}"
            )