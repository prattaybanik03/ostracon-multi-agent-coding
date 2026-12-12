"""Descriptive tables for the final run: 48 fresh held-out tasks, configurations B0, B2 and B3.

Run from this folder:  python analysis.py > analysis_output.txt
It reads final_fresh48.json (one row per task and configuration) and prints the tables saved in
analysis_output.txt. Only this docstring differs from the script that produced that file.
"""
import collections, json, math

rows = json.load(open("final_fresh48.json", encoding="utf-8"))["rows"]
by = {(r["task_id"], r["rung"]): r for r in rows}
tasks = sorted({r["task_id"] for r in rows})
norm = lambda v: v.replace("rejected", "reject")


def mcnemar(a, b):
    x = sum(1 for t in tasks if by[(t, a)]["solved"] and not by[(t, b)]["solved"])
    y = sum(1 for t in tasks if by[(t, b)]["solved"] and not by[(t, a)]["solved"])
    n, k = x + y, min(x, y)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return x, y, p


print("solved per rung")
for g in ("b0", "b2", "b3"):
    print(" ", g, sum(r["solved"] for r in rows if r["rung"] == g), "/ 48")
print("paired (only first, only second, exact two-sided McNemar p)")
for a, b in (("b3", "b2"), ("b3", "b0"), ("b2", "b0")):
    print(" ", a, "vs", b, mcnemar(a, b))
print("per tier (solved/total)")
for t in ("simple", "moderate", "difficult", "edge"):
    print(" ", t, {g: "%d/%d" % (sum(r["solved"] for r in rows if r["rung"] == g and r["tier"] == t),
                                  sum(1 for r in rows if r["rung"] == g and r["tier"] == t))
                   for g in ("b0", "b2", "b3")})
print("P(solved | verdict)")
for g in ("b0", "b2", "b3"):
    c = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        if r["rung"] == g:
            v = norm(r["self_reported_verdict"]); c[v][1] += 1; c[v][0] += r["solved"]
    print(" ", g, {k: "%d/%d" % tuple(v) for k, v in sorted(c.items())})
print("halt reasons")
for g in ("b0", "b2", "b3"):
    print(" ", g, dict(collections.Counter(r["halt_reason"][:40] for r in rows if r["rung"] == g)))
print("mean cost per run")
for g in ("b0", "b2", "b3"):
    rs = [r for r in rows if r["rung"] == g]
    m = lambda k: round(sum(r[k] for r in rs) / len(rs), 1)
    print(" ", g, "tokens", m("tokens"), "wall_s", m("wall_s"), "repairs", m("iterations"), "replans", m("replans"))
print("tasks B0 solved and B2 did not")
for t in tasks:
    if by[(t, "b0")]["solved"] and not by[(t, "b2")]["solved"]:
        r = by[(t, "b2")]
        print(" ", t, norm(r["self_reported_verdict"]), "|", r["halt_reason"][:50], "| ref", r["ref_passed"], "/", r["ref_total"])
print("rejected runs whose code passed every reference test:",
      sum(1 for r in rows if r["rung"] in ("b2", "b3") and norm(r["self_reported_verdict"]) == "reject"
          and r["ref_total"] and r["ref_passed"] == r["ref_total"]))
