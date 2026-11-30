"""Diagnostics from the ANALYZE execution used for timing."""

from .qep import STRUCTURE_VERSION, digest, tree_structure


def summarize_analyze(document):
    root = document["Plan"]
    gathers, spills = [], []

    def walk(node, path):
        if "Workers Planned" in node:
            planned = node["Workers Planned"]
            launched = node.get("Workers Launched")
            gathers.append(
                dict(
                    path=path,
                    node_type=node["Node Type"],
                    planned=planned,
                    launched=launched,
                    shortfall=None if launched is None else max(0, planned - launched),
                )
            )
        fields = (
            "Sort Method",
            "Sort Space Used",
            "Sort Space Type",
            "Hash Batches",
            "Original Hash Batches",
            "Peak Memory Usage",
            "Disk Usage",
        )
        for label, data in [(path, node)] + [
            (path + "/worker/" + str(w.get("Worker Number")), w) for w in node.get("Workers", [])
        ]:
            if any(k in data for k in fields):
                spills.append(dict(path=label, **{k: data[k] for k in fields if k in data}))
        for i, child in enumerate(node.get("Plans", [])):
            walk(child, path + "/" + str(i))

    walk(root, "0")
    # Node buffer counters include their children: retain root totals, never sum them.
    io = {
        k: v
        for k, v in root.items()
        if k.endswith(" Blocks") or k.endswith(" Read Time") or k.endswith(" Write Time")
    }
    return dict(
        version="analyze_diagnostics_v1",
        structure_version=STRUCTURE_VERSION,
        plan_structure_sha256=digest(tree_structure(root)),
        gathers=gathers,
        worker_shortfall=sum(g["shortfall"] or 0 for g in gathers),
        worker_counts_complete=all(g["launched"] is not None for g in gathers),
        root_io=io,
        memory_and_spill=spills,
        jit=document.get("JIT"),
    )
