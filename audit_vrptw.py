"""Check VRPTW via backwards latest service times. After installing this branch, run
OPSGYM_SEAL_TEST=1 python audit_vrptw.py with Python 3.11+ and assertions enabled.
"""

import itertools
import json
import math
import os
import random
from collections import Counter
from copy import deepcopy

import opsgym
from opsgym import splits
from opsgym.core import make_rng
from opsgym.families.vrptw import generate_with_witness

assert os.environ["OPSGYM_SEAL_TEST"] == "1" and splits.is_sealed()
family = opsgym.get_family("vrptw")
assert family.name not in opsgym.FAMILIES and family.answer_keys() == ("routes",)
assert family.sense == "min" and family.objective_name == "total distance"


def geom(p, q):
    d2 = sum((x - y) ** 2 for x, y in zip(p, q, strict=True))
    f = math.isqrt(d2)
    return f + int(d2 - f**2 > f)


def lengths(ins):
    points = ins["coordinates"]
    return [[geom(x, y) for y in points] for x in points]


def audit(ins, routes, d):
    # Backward latest feasible times, independent of the checker/generator's forward recurrence.
    demand, capacity = ins["demands"], ins["capacity"]
    service = ins["service_times"]
    windows = ins["time_windows"]
    total = 0
    feasible = True
    for path in routes:
        total += sum(d[a][b] for a, b in itertools.pairwise([0, *path, 0]))
        if sum(demand[node] for node in path) > capacity:
            feasible = False
        target, latest = 0, windows[0][1]
        for c in reversed(path):
            latest = min(windows[c][1], latest - d[c][target] - service[c])
            if latest < windows[c][0]:
                feasible = False
            target = c
        if d[0][target] > latest:
            feasible = False
    return feasible, total


def compare(ins, routes, d):
    expected, dist = audit(ins, routes, d)
    actual = family.check(ins, {"routes": routes})
    assert type(actual.objective) is int and actual.objective == dist, (expected, dist, actual)
    assert actual.feasible == expected, (expected, actual)
    assert actual.metrics == {"vehicles": sum(bool(route) for route in routes)}
    return actual


def witness(s, difficulty):
    assert splits.split_of(s) in ("train", "dev")
    first = opsgym.generate("vrptw", seed=s, difficulty=difficulty)
    again = opsgym.generate("vrptw", seed=s, difficulty=difficulty)
    assert first.instance == again.instance and first.prompt == again.prompt and first.prompt.isascii()
    assert "witness" not in first.instance and "routes" not in first.instance
    ins, plan = generate_with_witness(make_rng("opsgym", "vrptw", f"v{family.version}", difficulty, s), first.params)
    assert ins == first.instance
    n = ins["n_customers"]
    assert n == {"easy": 6, "medium": 9, "hard": 12}[difficulty]
    routes = plan["routes"]
    assert sorted(itertools.chain.from_iterable(routes)) == list(range(1, n + 1))
    windows = ins["time_windows"]
    assert len(windows) == len(ins["service_times"]) == n + 1
    assert all(type(a) is type(b) is int and 0 <= a <= b for a, b in windows)
    assert windows[0][0] == ins["service_times"][0] == 0
    assert all(type(x) is int and x > 0 for x in ins["service_times"][1:])
    d = lengths(ins)
    assert d == ins["distances"]
    result = compare(ins, routes, d)
    assert result.feasible
    # Public verification path, no reference solver.
    score = opsgym.verify(first, json.dumps(plan), reward_mode="feasibility")
    assert score.parsed and score.feasible and score.reward == 1 and score.objective == result.objective
    tight = deepcopy(ins)
    tight["time_windows"][0][1] -= 1
    assert not compare(tight, routes, d).feasible
    return ins, d


def exercise():
    counts = Counter()
    for level in family.presets:
        for split in ("dev", "train"):
            for s in opsgym.split_seeds(split, 200):
                ins, d = witness(s, level)
                counts[split + "-" + level] += 1
                order = list(range(1, ins["n_customers"] + 1))
                prng = random.Random(s)
                for _ in range(4):
                    prng.shuffle(order)
                    parts = [[]]
                    for node in order:
                        if prng.random() < 0.4:
                            parts.append([])
                        parts[-1].append(node)
                    status = compare(ins, parts, d)
                    counts["shuffled-ok" if status.feasible else "shuffled-rejected"] += 1
    print("witnesses, deadline -1 checks and shuffled comparisons", dict(counts), flush=True)
    for s in (11007, 20117, 21334):
        ins, d = witness(s, "easy")
        n = ins["n_customers"]
        counts = Counter()
        for perm in itertools.permutations(range(1, n + 1)):
            for cuts in range(1 << (n - 1)):
                paths = [[perm[0]]]
                for i, c in enumerate(perm[1:]):
                    if (cuts >> i) & 1:
                        paths.append([])
                    paths[-1].append(c)
                res = compare(ins, paths, d)
                counts["accepted" if res.feasible else "rejected"] += 1
        print("all ordered partitions", s, dict(counts), flush=True)


def edges():
    ins = {
        "n_customers": 2,
        "capacity": 2,
        "coordinates": [[0, 0], [3, 4], [6, 8]],
        "demands": [0, 1, 1],
        "service_times": [0, 2, 3],
        "time_windows": [[0, 30], [10, 10], [17, 17]],
    }
    ins["distances"] = lengths(ins)
    assert compare(ins, [[1, 2]], ins["distances"]).feasible
    assert compare(ins, [[], [1, 2], []], ins["distances"]).feasible
    impossible = deepcopy(ins)
    impossible["time_windows"][2] = [16, 16]
    assert compare(impossible, [[1, 2]], ins["distances"]).violations == [
        "route 0: arrives at customer 2 at 17, after its window closes at 16"
    ]
    impossible = deepcopy(ins)
    impossible["time_windows"][0] = [0, 29]
    assert compare(impossible, [[1, 2]], ins["distances"]).violations == [
        "route 0: returns to the depot at 30, after the horizon at 29"
    ]
    impossible = deepcopy(ins)
    impossible["capacity"] = 1
    assert compare(impossible, [[1, 2]], ins["distances"]).violations == ["route 0: load 2 exceeds capacity 1"]
    assert family.check(ins, {"routes": [[1]]}).violations == ["customer 2 is not visited"]
    assert family.check(ins, {"routes": [[2, 1, 1]]}).violations == ["customer 1 is visited 2 times"]
    capped = family.check(ins, {"routes": [[0] * 244]})
    assert len(capped.violations) == 21 and capped.violations[-1] == "... and 226 more violations"
    bad = [10**5000, None, True, False, 0, 1.0, -1, 3, "", {}, [], [1], [[1]], float("nan"), float("inf")]
    malformed = bad + [{"routes": x} for x in bad] + [{"routes": [x]} for x in bad] + [{"routes": [[x, 2]]} for x in bad]
    for obj in malformed:
        failure = family.check(ins, obj)
        assert not failure.feasible and failure.violations
    print("specific boundaries and malformed checks", len(malformed), flush=True)


with splits.watch() as watched, splits.sealed():
    edges()
    exercise()
assert not watched
print("sealed and no held-out tasks generated")
