"""Estimated-plan structure comparison; never execute EXPLAIN ANALYZE.

Matches the prior repair-data screening's physical-plan key selection. Costs,
row estimates, aliases and expression text alone do not constitute structural
change. Child order is retained (including outer/inner join branches).
"""

import hashlib
import json

EXPLAIN_SQL = "EXPLAIN (FORMAT JSON, VERBOSE TRUE) "
STRUCTURE_VERSION = "physical_plan_tree_v1"
PLAN_KEYS = (
    "Node Type",
    "Join Type",
    "Strategy",
    "Partial Mode",
    "Relation Name",
    "Index Name",
    "Parent Relationship",
    "Scan Direction",
    "Operation",
    "Parallel Aware",
)


def tree_structure(node):
    if not isinstance(node, dict) or not isinstance(node.get("Node Type"), str):
        raise ValueError("Expected a PostgreSQL plan node with Node Type")
    children = node.get("Plans", [])
    if not isinstance(children, list):
        raise ValueError("Plan children must be a list")
    return {
        **{key: node[key] for key in PLAN_KEYS if key in node},
        "Plans": [tree_structure(child) for child in children],
    }


def plan_structure(document):
    if not isinstance(document, list) or len(document) != 1 or not isinstance(document[0], dict):
        raise ValueError("Expected one EXPLAIN JSON document")
    return tree_structure(document[0].get("Plan"))


def digest(structure):
    return hashlib.sha256(json.dumps(structure, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compare_plans(base_plan, candidate_plan):
    base = plan_structure(base_plan)
    candidate = plan_structure(candidate_plan)
    return dict(
        status="compared",
        measurement=EXPLAIN_SQL.strip(),
        structure_version=STRUCTURE_VERSION,
        changed=base != candidate,
        base_structure_sha256=digest(base),
        candidate_structure_sha256=digest(candidate),
        base_plan=base_plan,
        candidate_plan=candidate_plan,
    )


def checked_change(evidence):
    """Reject missing/stale/inconsistent evidence instead of assuming change."""
    if not isinstance(evidence, dict) or evidence.get("status") != "compared":
        raise ValueError("Missing completed EXPLAIN comparison")
    if (
        evidence.get("measurement") != EXPLAIN_SQL.strip()
        or evidence.get("structure_version") != STRUCTURE_VERSION
    ):
        raise ValueError("QEP evidence must use the ordinary EXPLAIN structure contract")
    expected = compare_plans(evidence.get("base_plan"), evidence.get("candidate_plan"))
    for key in ("changed", "base_structure_sha256", "candidate_structure_sha256"):
        if evidence.get(key) != expected[key] or (key == "changed" and type(evidence.get(key)) is not bool):
            raise ValueError("Inconsistent QEP comparison: " + key)
    return expected["changed"]
