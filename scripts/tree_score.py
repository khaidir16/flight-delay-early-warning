"""Batch tree inference for finite float32 inputs with numerical splits only."""

import numpy as np
import torch
import triton
import triton.language as tl
from scipy.special import expit


@triton.jit
def _score(
    X,
    roots,
    left,
    right,
    feature,
    value,
    out,
    ncols: tl.constexpr,
    trees: tl.constexpr,
    depth: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.arange(0, block)
    node = tl.load(roots + idx, idx < trees, 0)
    for _ in range(depth):
        col = tl.load(feature + node)
        cond = tl.load(X + row * ncols + col).to(tl.float64) <= tl.load(value + node)
        node = tl.where(cond, tl.load(left + node), tl.load(right + node))
    total = tl.sum(tl.where(idx < trees, tl.load(value + node), 0.0), axis=0)
    tl.store(out + row, total)


def pack(model, boost):
    roots, left, right, feature, values = [], [], [], [], []

    def walk(node):
        i = len(values)
        left.append(i)
        right.append(i)
        feature.append(0)
        values.append(0.0)
        if "leaf_value" in node:
            values[i] = node["leaf_value"]
            return i, 0
        if node["decision_type"] != "<=":
            raise ValueError("Non-numeric split")
        feature[i] = node["split_feature"]
        values[i] = node["threshold"]
        left[i], l = walk(node["left_child"])
        right[i], r = walk(node["right_child"])
        return i, max(l, r) + 1

    depth = 0
    if boost:
        for tree in model.dump_model()["tree_info"]:
            root, d = walk(tree["tree_structure"])
            depth = max(depth, d)
            roots.append(root)
    else:
        for tree in model:
            t = tree.tree_
            base = len(values)
            roots.append(base)
            depth = max(depth, t.max_depth)
            leaf = t.children_left < 0
            left.extend(base + np.where(leaf, np.arange(t.node_count), t.children_left))
            right.extend(base + np.where(leaf, np.arange(t.node_count), t.children_right))
            feature.extend(np.maximum(t.feature, 0))
            values.extend(np.where(leaf, t.value[:, 0, 1], t.threshold))
    packed = [
        torch.tensor(arr, dtype=torch.int32, device="cuda") for arr in (roots, left, right, feature)
    ]
    return depth, *packed, torch.tensor(values, dtype=torch.float64, device="cuda")


def tree_predict(model, x, boost):
    if not np.isfinite(x).all():
        raise ValueError("Unimputed input")
    depth, roots, left, right, feature, values = pack(model, boost)
    result = []
    for i in range(0, len(x), 300000):
        batch = torch.as_tensor(np.ascontiguousarray(x[i : i + 300000]), device="cuda")
        out = torch.empty(len(batch), dtype=torch.float64, device="cuda")
        _score[(len(batch),)](
            batch,
            roots,
            left,
            right,
            feature,
            values,
            out,
            x.shape[1],
            len(roots),
            depth,
            triton.next_power_of_2(len(roots)),
        )
        result.append(out.cpu().numpy())
    scores = np.concatenate(result)
    return expit(scores) if boost else scores / len(roots)
