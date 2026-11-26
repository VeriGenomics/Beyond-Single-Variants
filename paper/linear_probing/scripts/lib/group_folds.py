"""Outcome-blind connected-component grouping and deterministic nested folds."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import pandas as pd


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item: str) -> str:
        self.add(item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while item != root:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def component_ids(records: Iterable[tuple[str, Iterable[str]]], dataset: str) -> dict[str, str]:
    """Join observation keys sharing any nonempty dependence token."""
    dsu = DisjointSet()
    token_owner: dict[str, str] = {}
    keys: list[str] = []
    for key, tokens in records:
        key = str(key)
        keys.append(key)
        dsu.add(key)
        for raw in tokens:
            token = str(raw).strip()
            if not token or token.lower() in {"nan", "na", "none", "+", "-"}:
                continue
            owner = token_owner.setdefault(token, key)
            dsu.union(key, owner)
    members: dict[str, list[str]] = defaultdict(list)
    for key in sorted(set(keys)):
        members[dsu.find(key)].append(key)
    result: dict[str, str] = {}
    for values in members.values():
        canonical = "\n".join(sorted(values)).encode()
        group_id = f"{dataset}_group_{hashlib.sha256(canonical).hexdigest()[:20]}"
        for key in values:
            result[key] = group_id
    return result


def _tie(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()


def balanced_group_folds(group_sizes: pd.Series, n_splits: int, seed: int) -> dict[str, int]:
    """Greedily balance counts without consulting outcomes."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    sizes = {str(k): int(v) for k, v in group_sizes.items()}
    if len(sizes) < n_splits:
        raise ValueError(f"only {len(sizes)} groups for {n_splits} folds")
    loads = [0] * n_splits
    counts = [0] * n_splits
    assignment: dict[str, int] = {}
    ordered = sorted(sizes, key=lambda g: (-sizes[g], _tie(seed, g), g))
    for group in ordered:
        fold = min(range(n_splits), key=lambda f: (loads[f], counts[f], _tie(seed, f"{group}|{f}"), f))
        assignment[group] = fold
        loads[fold] += sizes[group]
        counts[fold] += 1
    return assignment


def add_nested_folds(frame: pd.DataFrame, *, dataset: str, n_splits: int, seed: int) -> pd.DataFrame:
    required = {"observation_id", "variant_key", "group_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing fold columns: {sorted(missing)}")
    result = frame.copy()
    if "dataset" in result:
        observed = set(result["dataset"].dropna().astype(str))
        if observed and observed != {dataset}:
            raise ValueError(f"dataset column disagrees with argument {dataset}: {sorted(observed)}")
        result = result.drop(columns="dataset")
    sizes = result.groupby("group_id", sort=False).size()
    outer = balanced_group_folds(sizes, n_splits, seed)
    result["outer_fold"] = result.group_id.map(outer).astype("int8")
    for heldout in range(n_splits):
        training = result.loc[result.outer_fold.ne(heldout)]
        inner_sizes = training.groupby("group_id", sort=False).size()
        inner = balanced_group_folds(inner_sizes, n_splits, seed + 1000 + heldout)
        column = f"inner_fold_outer_{heldout}"
        result[column] = result.group_id.map(inner).fillna(-1).astype("int8")
    result.insert(0, "dataset", dataset)
    return result


def leakage_report(frame: pd.DataFrame, n_splits: int = 5) -> dict:
    checks: dict[str, bool] = {}
    checks["observation_keys_unique"] = not frame[["dataset", "observation_id"]].duplicated().any()
    checks["variant_one_outer_fold"] = bool(frame.groupby(["dataset", "variant_key"]).outer_fold.nunique().max() == 1)
    checks["group_one_outer_fold"] = bool(frame.groupby(["dataset", "group_id"]).outer_fold.nunique().max() == 1)
    checks["all_outer_folds_present_per_dataset"] = all(
        set(group.outer_fold.unique()) == set(range(n_splits))
        for _, group in frame.groupby("dataset", sort=False)
    )
    inner_ok = True
    for _, dataset_frame in frame.groupby("dataset", sort=False):
        for heldout in range(n_splits):
            column = f"inner_fold_outer_{heldout}"
            test = dataset_frame.outer_fold.eq(heldout)
            inner_ok &= bool((dataset_frame.loc[test, column] == -1).all())
            inner_ok &= bool(set(dataset_frame.loc[~test, column].unique()) == set(range(n_splits)))
            inner_ok &= bool(dataset_frame.loc[~test].groupby("group_id")[column].nunique().max() == 1)
    checks["inner_group_separation"] = inner_ok
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "rows": int(len(frame)),
        "variants": int(frame[["dataset", "variant_key"]].drop_duplicates().shape[0]),
        "groups": int(frame[["dataset", "group_id"]].drop_duplicates().shape[0]),
    }
