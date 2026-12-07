#!/usr/bin/env python3
"""Paired A/B evaluation for Looped Qwen4-35B-A3B (T=3 vs Stock T=1).

Tests 16 genuinely hard tasks (8 competitive-coding + 8 AIME-level math) with
thinking enabled and temperature=0.0 (greedy), measuring:
  - Pass/Fail (executable test harnesses + exact boxed integer answers)
  - Total completion tokens (reasoning + answer) to measure <think> compression
  - Wall time and decode tok/s

Usage:
  python3 scripts/eval_loop_ab.py --label T3 --out logs/eval_loop_t3.json
  python3 scripts/eval_loop_ab.py --compare logs/eval_loop_t1.json logs/eval_loop_t3.json
"""
import argparse
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8888/v1/chat/completions"
MODEL = "Qwen4-35B-FP8"
MAX_TOKENS = 8192


def call_model(prompt: str, max_tokens: int = MAX_TOKENS) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    ct = int(usage.get("completion_tokens") or 0)
    pt = int(usage.get("prompt_tokens") or 0)
    finish = data["choices"][0].get("finish_reason") or ""
    return {
        "content": content,
        "reasoning": reasoning,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "wall_s": round(dt, 3),
        "tps": round(ct / dt, 2) if dt > 0 else 0.0,
        "finish_reason": finish,
    }


def extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    return text


def run_code_test(code: str, harness: str, timeout: int = 10) -> tuple[bool, str]:
    full = code + "\n\n" + harness + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(full)
        fname = f.name
    try:
        r = subprocess.run([sys.executable, fname], capture_output=True, text=True, timeout=timeout)
        if r.returncode == 0:
            return True, "OK"
        err = (r.stderr or r.stdout or "").strip().splitlines()
        return False, " | ".join(err[-3:])[:240]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        Path(fname).unlink(missing_ok=True)


def extract_boxed_int(text: str) -> int | None:
    # Match \boxed{...} possibly nested or with commas/spaces
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        raw = matches[-1].replace(",", "").replace(" ", "").strip()
        m = re.search(r"-?\d+", raw)
        if m:
            return int(m.group(0))
    # Fallback: last integer in final line
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


# --- 8 Hard Competitive-Coding Tasks ---
CODE_TASKS = [
    {
        "id": "code_union_area",
        "category": "code",
        "prompt": (
            "Write a Python function `rect_union_area(rects: list[tuple[int, int, int, int]]) -> int` "
            "that computes the exact area of the union of axis-aligned rectangles, where each rectangle is "
            "`(x1, y1, x2, y2)` with `x1 < x2` and `y1 < y2`. Coordinates can be negative and up to `±10^9`, "
            "and `len(rects)` can be up to `5000`, so use an $O(n \\log n)$ sweep-line + segment tree (not $O(n^2)$). "
            "Output only a single Python code block."
        ),
        "harness": """
assert rect_union_area([]) == 0
assert rect_union_area([(0, 0, 2, 2), (1, 1, 3, 3)]) == 7
assert rect_union_area([(-10**9, -10**9, 10**9, 10**9)]) == 4 * 10**18
assert rect_union_area([(0, 0, 10, 10), (2, 2, 8, 8), (5, 5, 12, 12)]) == 100 + 49 - 25
# Stress + random exact comparison against O(n^2) coordinate compression
import random
rng = random.Random(42)
rects = []
for _ in range(40):
    x1 = rng.randint(-50, 40)
    y1 = rng.randint(-50, 40)
    rects.append((x1, y1, x1 + rng.randint(1, 25), y1 + rng.randint(1, 25)))
xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
ys = sorted({r[1] for r in rects} | {r[3] for r in rects})
expected = 0
for i in range(len(xs) - 1):
    for j in range(len(ys) - 1):
        cx, cy = xs[i], ys[j]
        if any(r[0] <= cx and cx + 1 <= r[2] and r[1] <= cy and cy + 1 <= r[3] for r in rects):
            expected += (xs[i+1] - xs[i]) * (ys[j+1] - ys[j])
assert rect_union_area(rects) == expected
# Performance test (2500 rects)
big = [(i, i % 100, i + 50, (i % 100) + 50) for i in range(2500)]
assert rect_union_area(big) > 0
""",
    },
    {
        "id": "code_alien_lex",
        "category": "code",
        "prompt": (
            "Write a Python function `alien_order(words: list[str]) -> str` that takes a list of lowercase strings "
            "sorted lexicographically in an alien language and returns the **lexicographically smallest** valid "
            "character ordering (using standard ASCII `'a' < 'b' < ...`) containing every unique character that appears "
            "in `words`. If no valid ordering exists (cycle or invalid prefix like `['abc', 'ab']`), return `''`. "
            "Output only a single Python code block."
        ),
        "harness": """
assert alien_order(["wrt", "wrf", "er", "ett", "rftt"]) == "wertf"
assert alien_order(["z", "x"]) == "zx"
assert alien_order(["z", "x", "z"]) == ""
assert alien_order(["abc", "ab"]) == ""
assert alien_order(["ab", "abc"]) == "abc"
assert alien_order(["baa", "abcd", "abca", "cab", "cad"]) == "bdac"
assert alien_order(["z", "z"]) == "z"
assert alien_order(["ac", "ab", "zc", "zb"]) == "acbz"
""",
    },
    {
        "id": "code_expr_full",
        "category": "code",
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> int` that evaluates an integer arithmetic expression "
            "containing non-negative integer literals, whitespace, parentheses `(...)`, binary operators `+`, `-`, `*`, `/`, `^`, "
            "and unary operators `+`, `-`. Rules:\n"
            "1. Precedence (highest to lowest): parentheses, `^` (right-associative), unary `+/-`, `*` and `/` (left-associative), binary `+` and `-` (left-associative).\n"
            "2. Specifically, `-2^2 == -4` and `2^-3` is not tested (exponents are non-negative), while `(-2)^2 == 4`, `2^3^2 == 512`, `-(2^3) == -8`, `--3 == 3`, `2*-3 == -6`.\n"
            "3. Division `/` truncates toward zero (e.g. `-7 / 2 == -3`, `7 / -2 == -3`).\n"
            "Do NOT use `eval()`. Output only a single Python code block."
        ),
        "harness": """
assert eval_expr("2^3^2") == 512
assert eval_expr("-2^2") == -4
assert eval_expr("(-2)^2") == 4
assert eval_expr("-2^3^2") == -512
assert eval_expr("--5 + -3 * -2") == 11
assert eval_expr("-7 / 2") == -3
assert eval_expr("7 / -2") == -3
assert eval_expr("-7 / -2") == 3
assert eval_expr("10 - 2 * 3^2 + (4 - 9) / 2") == 10 - 18 + (-2)
assert eval_expr("+(+3 - -2) * -(1 + 2^2)") == -25
assert eval_expr("2^0^0") == 2  # 0^0 == 1 in Python pow, 2^1 == 2
""",
    },
    {
        "id": "code_dyn_conn",
        "category": "code",
        "prompt": (
            "Write a Python function `dynamic_connectivity(n: int, ops: list[tuple]) -> list[bool]` for an undirected "
            "graph on vertices `0..n-1` starting with no edges. Each operation in `ops` is one of:\n"
            "- `('add', u, v)`: add an undirected edge `(u, v)` (assume it is not currently present)\n"
            "- `('del', u, v)`: delete an existing undirected edge `(u, v)` (assume it is currently present)\n"
            "- `('ask', u, v)`: append `True` if `u` and `v` are currently in the same connected component, else `False`.\n"
            "Support up to `n = 20000`, `len(ops) = 40000` in $O((n + q) \\log q \\log n)$ using offline segment tree over time + rollback DSU. "
            "Output only a single Python code block."
        ),
        "harness": """
ops = [
    ('ask', 0, 1),
    ('add', 0, 1),
    ('ask', 0, 1),
    ('add', 1, 2),
    ('ask', 0, 2),
    ('del', 0, 1),
    ('ask', 0, 2),
    ('ask', 1, 2),
    ('add', 2, 0),
    ('ask', 0, 1),
]
assert dynamic_connectivity(3, ops) == [False, True, True, False, True, True]
# Randomized comparison against BFS
import random
from collections import deque
rng = random.Random(123)
n = 30
edges = set()
ops2 = []
expected = []
for _ in range(300):
    r = rng.random()
    if r < 0.45:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            e = (min(u, v), max(u, v))
            if e not in edges:
                edges.add(e)
                ops2.append(('add', u, v))
    elif r < 0.75 and edges:
        e = rng.choice(sorted(edges))
        edges.remove(e)
        ops2.append(('del', e[0], e[1]))
    else:
        u, v = rng.randrange(n), rng.randrange(n)
        ops2.append(('ask', u, v))
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a].append(b); adj[b].append(a)
        vis = {u}
        q = deque([u])
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if nb not in vis:
                    vis.add(nb); q.append(nb)
        expected.append(v in vis)
assert dynamic_connectivity(n, ops2) == expected
""",
    },
    {
        "id": "code_min_cost_flow",
        "category": "code",
        "prompt": (
            "Write a Python function `min_cost_max_flow(n: int, edges: list[tuple[int, int, int, int]], s: int, t: int) -> tuple[int, int]` "
            "for a directed graph on `0..n-1` where each edge is `(u, v, cap, cost)` (costs may be negative, no negative cycles). "
            "Return `(max_flow, min_cost)`. Handle parallel edges and negative initial edge costs correctly (e.g. SPFA or Bellman-Ford potentials + Dijkstra). "
            "Output only a single Python code block."
        ),
        "harness": """
# Simple network
edges = [(0, 1, 2, 1), (0, 2, 2, 5), (1, 2, 1, 1), (1, 3, 1, 4), (2, 3, 2, 1)]
assert min_cost_max_flow(4, edges, 0, 3) == (3, 12)
# Negative edge cost (no negative cycles)
edges2 = [(0, 1, 2, -3), (1, 2, 2, 2), (0, 2, 1, 1)]
assert min_cost_max_flow(3, edges2, 0, 2) == (3, -1)
# Parallel edges with different costs
edges3 = [(0, 1, 3, 5), (0, 1, 2, 1), (1, 2, 4, 2)]
assert min_cost_max_flow(3, edges3, 0, 2) == (4, 2*1 + 2*5 + 4*2)
# Disconnected
assert min_cost_max_flow(3, [(0, 1, 5, 1)], 0, 2) == (0, 0)
""",
    },
    {
        "id": "code_bitmask_dag_tsp",
        "category": "code",
        "prompt": (
            "Write a Python function `min_precedence_tour(dist: list[list[int]], prereqs: list[tuple[int, int]]) -> int` "
            "that starts at node `0`, visits every node `0..n-1` (`n <= 15`) **at least once** (actually exactly once in order, "
            "moving directly from the current node `u` to the next unvisited node `v` with cost `dist[u][v]`), and returns to node `0` "
            "at the end (cost `dist[last][0]`). For every `(a, b)` in `prereqs`, node `a` must be visited BEFORE node `b` "
            "(node `0` is visited first at the start). Return the minimum total tour cost, or `-1` if no valid tour exists. "
            "Output only a single Python code block."
        ),
        "harness": """
dist = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0],
]
# Unconstrained optimal: 0->1->3->2->0 = 10+25+30+15 = 80
assert min_precedence_tour(dist, []) == 80
# Require 2 before 1 and 1 before 3: only order 0->2->1->3->0 = 15+35+25+20 = 95
assert min_precedence_tour(dist, [(2, 1), (1, 3)]) == 95
# Cycle in prereqs
assert min_precedence_tour(dist, [(1, 2), (2, 1)]) == -1
# Prereq requiring something before 0 (impossible since 0 is visited first)
assert min_precedence_tour(dist, [(1, 0)]) == -1
# Single node
assert min_precedence_tour([[0]], []) == 0
""",
    },
    {
        "id": "code_kth_subarray_sum",
        "category": "code",
        "prompt": (
            "Write a Python function `count_range_sum(nums: list[int], lower: int, upper: int) -> int` "
            "that returns the number of contiguous subarrays `(i, j)` (`0 <= i <= j < len(nums)`) whose sum lies in `[lower, upper]` inclusive. "
            "`nums` can contain negative numbers and `len(nums)` up to `50000`, so use $O(n \\log n)$ (merge sort or Fenwick tree). "
            "Output only a single Python code block."
        ),
        "harness": """
assert count_range_sum([-2, 5, -1], -2, 2) == 3
assert count_range_sum([0], 0, 0) == 1
assert count_range_sum([2147483647, -2147483648, -1, 0], -1, 0) == 4
import random
rng = random.Random(7)
arr = [rng.randint(-10, 10) for _ in range(120)]
lo, hi = -5, 7
exp = 0
for i in range(len(arr)):
    s = 0
    for j in range(i, len(arr)):
        s += arr[j]
        if lo <= s <= hi:
            exp += 1
assert count_range_sum(arr, lo, hi) == exp
""",
    },
    {
        "id": "code_regex_quant",
        "category": "code",
        "prompt": (
            "Write a Python function `match_full(pattern: str, text: str) -> bool` that checks whether the ENTIRE string `text` "
            "matches `pattern` (without using `re` module!). `pattern` supports:\n"
            "- literal lowercase letters `a-z`\n"
            "- `.` matching any single character\n"
            "- `*` (0 or more of preceding atom), `+` (1 or more), `?` (0 or 1)\n"
            "- `{m}` (exactly `m`), `{m,}` (at least `m`), `{m,n}` (between `m` and `n` inclusive)\n"
            "- grouping `(...)` with alternation `|` inside or at top level (groups can be nested and quantified!).\n"
            "Avoid catastrophic exponential backtracking (e.g. `(a+)+b` on `'a'*30`). Output only a single Python code block."
        ),
        "harness": """
assert match_full("a(b|c){2,3}d", "abcb d".replace(" ", "")) is True
assert match_full("a(b|c){2,3}d", "abd") is False
assert match_full("a(b|c){2,3}d", "abcbcd") is False
assert match_full("(ab|a)+c?", "aababc") is True
assert match_full("(ab|a)+c?", "aababb") is False
assert match_full("((a|b){2}|c){2}", "abcc"[:-1]) is True
assert match_full("a{0,2}b{1,}c{2}", "bbcc") is True
assert match_full("a{0,2}b{1,}c{2}", "aaabcc") is False
# Catastrophic backtracking test (must finish in << 1s)
assert match_full("(a+)+b", "a" * 35) is False
assert match_full("(a|aa)+b", "a" * 35 + "b") is True
""",
    },
]

# --- 8 AIME-Level Hard Competition Math Tasks (all ground truths verified in Python) ---
MATH_TASKS = [
    {
        "id": "math_aime24_walk",
        "category": "math",
        "prompt": (
            "Every morning Aya goes for a 9-kilometer-long walk and stops at a coffee shop afterwards. "
            "When she walks at a constant speed of s kilometers per hour, the walk takes her 4 hours, including t minutes spent in the coffee shop. "
            "When she walks s+2 kilometers per hour, the walk takes her 2 hours and 24 minutes, including t minutes spent in the coffee shop. "
            "Suppose Aya walks at s+1/2 kilometers per hour. Find the number of minutes the walk takes her, including the t minutes spent in the coffee shop. "
            "Put your final integer answer inside \\boxed{}."
        ),
        "answer": 204,
    },
    {
        "id": "math_aime24_lottery",
        "category": "math",
        "prompt": (
            "Jen enters a lottery by picking 4 distinct numbers from S={1,2,3,...,10}. 4 numbers are randomly chosen from S. "
            "She wins a prize if at least two of her numbers were among the 4 randomly chosen numbers, and wins the grand prize if all four of her numbers were the randomly chosen numbers. "
            "The probability of her winning the grand prize given that she won a prize is m/n where m and n are relatively prime positive integers. "
            "Find m+n. Put your final integer answer inside \\boxed{}."
        ),
        "answer": 116,
    },
    {
        "id": "math_aime24_tokens",
        "category": "math",
        "prompt": (
            "Alice and Bob play the following game. A stack of n tokens lies before them. The players take turns with Alice going first. "
            "On each turn, the player removes either 1 token or 4 tokens from the stack. Whoever removes the last token wins. "
            "Find the number of positive integers n less than or equal to 2024 for which there exists a strategy for Bob that guarantees that Bob will win the game regardless of Alice's play. "
            "Put your final integer answer inside \\boxed{}."
        ),
        "answer": 809,
    },
    {
        "id": "math_aime24_complex",
        "category": "math",
        "prompt": (
            "Find the largest possible real part of (75 + 117i)z + (96 + 144i)/z where z is a complex number with |z| = 4. "
            "Put your final integer answer inside \\boxed{}."
        ),
        "answer": 540,
    },
    {
        "id": "math_aime24_digit7",
        "category": "math",
        "prompt": (
            "Let N be the greatest four-digit positive integer with the property that whenever one of its digits is changed to 1, "
            "the resulting number is divisible by 7. Let Q and R be the quotient and remainder, respectively, when N is divided by 1000. "
            "Find Q + R. Put your final integer answer inside \\boxed{}."
        ),
        "answer": 699,
    },
    {
        "id": "math_aime24_grid",
        "category": "math",
        "prompt": (
            "Find the number of ways to place a digit in each cell of a 2x3 grid so that the sum of the two numbers formed by reading left to right is 999, "
            "and the sum of the three numbers formed by reading top to bottom is 99. (Leading zeros are allowed in all numbers.) "
            "Put your final integer answer inside \\boxed{}."
        ),
        "answer": 45,
    },
    {
        "id": "math_aime24_palin",
        "category": "math",
        "prompt": (
            "Call a positive integer b-eautiful if it has exactly two digits when expressed in base b, and these two digits sum to sqrt(n), where n is the integer. "
            "For example, 81 is 13-eautiful because 81 = 6*13 + 3 and 6 + 3 = 9 = sqrt(81). "
            "Find the least integer b >= 2 for which there are more than ten b-eautiful integers. "
            "Put your final integer answer inside \\boxed{}."
        ),
        "answer": 211,
    },
    {
        "id": "math_aime24_mod1000",
        "category": "math",
        "prompt": (
            "Let p be the least prime number for which there exists a positive integer n such that n^4 + 1 is divisible by p^2. "
            "Find the least positive integer m such that m^4 + 1 is divisible by p^2. "
            "Put your final integer answer inside \\boxed{}."
        ),
        "answer": 110,
    },
]

ALL_TASKS = CODE_TASKS + MATH_TASKS


def eval_one(task: dict) -> dict:
    res = call_model(task["prompt"])
    if task["category"] == "code":
        code = extract_python(res["content"])
        ok, detail = run_code_test(code, task["harness"])
    else:
        got = extract_boxed_int(res["content"])
        ok = (got == task["answer"])
        detail = f"got={got} exp={task['answer']}"
    return {
        "id": task["id"],
        "category": task["category"],
        "pass": ok,
        "detail": detail,
        "completion_tokens": res["completion_tokens"],
        "wall_s": res["wall_s"],
        "tps": res["tps"],
        "finish_reason": res["finish_reason"],
    }


def compare(path_a: str, path_b: str):
    a = json.loads(Path(path_a).read_text())
    b = json.loads(Path(path_b).read_text())
    ma = {r["id"]: r for r in a["results"]}
    mb = {r["id"]: r for r in b["results"]}
    print(f"\n=== PAIRED A/B COMPARISON: {a['label']} vs {b['label']} ===")
    print(f"{'Task':<22} {'Cat':<5} {a['label']:>6} {b['label']:>6} {'Tok A':>7} {'Tok B':>7} {'dTok%':>7} {'Note'}")
    print("-" * 82)
    wins, losses, both_pass = 0, 0, 0
    tok_a_both, tok_b_both = 0, 0
    for r in a["results"]:
        tid = r["id"]
        rb = mb[tid]
        pa, pb = r["pass"], rb["pass"]
        ta, tb = r["completion_tokens"], rb["completion_tokens"]
        dtok = ((tb - ta) / ta * 100.0) if ta > 0 else 0.0
        note = ""
        if not pa and pb:
            wins += 1
            note = "FLIP: FAIL -> PASS (+)"
        elif pa and not pb:
            losses += 1
            note = "FLIP: PASS -> FAIL (-)"
        elif pa and pb:
            both_pass += 1
            tok_a_both += ta
            tok_b_both += tb
        print(f"{tid:<22} {r['category']:<5} {'PASS' if pa else 'FAIL':>6} {'PASS' if pb else 'FAIL':>6} {ta:>7} {tb:>7} {dtok:>+6.1f}%  {note}")
    pa_tot = sum(r["pass"] for r in a["results"])
    pb_tot = sum(r["pass"] for r in b["results"])
    n = len(a["results"])
    ta_tot = sum(r["completion_tokens"] for r in a["results"])
    tb_tot = sum(r["completion_tokens"] for r in b["results"])
    wa_tot = sum(r["wall_s"] for r in a["results"])
    wb_tot = sum(r["wall_s"] for r in b["results"])
    print("-" * 82)
    print(f"Score:        {a['label']} = {pa_tot}/{n} ({100*pa_tot/n:.1f}%)  |  {b['label']} = {pb_tot}/{n} ({100*pb_tot/n:.1f}%)  |  Flips: +{wins} / -{losses}")
    print(f"Total Tokens: {a['label']} = {ta_tot}  |  {b['label']} = {tb_tot} ({(tb_tot-ta_tot)/ta_tot*100:+.1f}%)")
    if tok_a_both > 0:
        print(f"Both-Pass Tok:{a['label']} = {tok_a_both}  |  {b['label']} = {tok_b_both} ({(tok_b_both-tok_a_both)/tok_a_both*100:+.1f}%) across {both_pass} tasks")
    print(f"Sum Wall (s): {a['label']} = {wa_tot:.1f}s  |  {b['label']} = {wb_tot:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()

    if args.compare:
        compare(args.compare[0], args.compare[1])
        return

    t0 = time.perf_counter()
    results = [None] * len(ALL_TASKS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(eval_one, task): i for i, task in enumerate(ALL_TASKS)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            r = fut.result()
            results[i] = r
            tag = "PASS" if r["pass"] else "FAIL"
            print(f"[{tag}] {r['id']:<22} tok={r['completion_tokens']:>5} wall={r['wall_s']:>6.1f}s tps={r['tps']:>5.1f} fin={r['finish_reason']} | {r['detail']}", flush=True)
    wall = time.perf_counter() - t0
    passed = sum(r["pass"] for r in results)
    tot_tok = sum(r["completion_tokens"] for r in results)
    print(f"\n=== {args.label}: {passed}/{len(results)} PASS ({100*passed/len(results):.1f}%), total_tok={tot_tok}, wall={wall:.1f}s ===")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"label": args.label, "wall_s": round(wall, 2), "results": results}, indent=2))


if __name__ == "__main__":
    main()
