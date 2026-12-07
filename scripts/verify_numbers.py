"""Recomputes derived quantities (network size, worst-case accumulator widths, maximum clock, logic power,
voting bounds) from results/ and the implementation reports. Run from the repository root."""
import json, re
from math import sqrt
def wilson(k, n, z=1.96):
    p = k/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/d; return 100*(c-h), 100*(c+h)
r1 = lambda x: round(x + 1e-9, 1)
print("== network size")
conv, fc = 6*1*25 + 16*6*25, 1200*120 + 120*84 + 84*2
print("   weights:", conv, "+", fc, "=", conv + fc, "| biases:", 6 + 16 + 120 + 84 + 2, "| kB at 4 bit:", (conv + fc)/2/1000, "| kB at 32 bit:", (conv + fc)*4/1000)
print("== worst-case signed accumulator widths (no biases, no rescaling)")
def widths(a):
    out = []; m = a
    for fan in (25, 150, 1200, 120, 84): m = fan*7*m; out.append(m.bit_length() + 1)
    return out
print("   8-bit input:", widths(255), "| 1-bit input:", widths(1))
D = "results/"
u = open(D + "reports/Super_Top_System_utilization_placed.rpt").read()
for name in ("Slice LUTs", "Slice Registers", "Block RAM Tile", "DSPs"):
    c = [x.strip() for x in re.search(r"\|\s*%s\s*\|([^\n]*)" % re.escape(name), u).group(1).split("|")]; print(f"   {name}: {c[0]} of {c[3]} ({c[4]} %)")
t = open(D + "reports/Super_Top_System_timing_summary_routed.rpt").read()
m = re.search(r"Setup :\s*(\d+)\s+Failing Endpoints,\s+Worst Slack\s+(-?[\d.]+)ns,\s+Total Violation\s+(-?[\d.]+)ns", t)
wns = float(m.group(2)); print(f"== timing: {m.group(1)} failing endpoints, WNS {wns} ns, TNS {m.group(3)} ns -> max clock {1000/(20 - wns):.1f} MHz at a 20 ns constraint")
p = open(D + "reports/Super_Top_System_power_routed.rpt").read()
g = lambda k: float(re.search(r"\|\s*%s\s*\|\s*([\d.]+)" % re.escape(k), p).group(1))
print("== power (W): total", g("Total On-Chip Power (W)"), "PS7", g("PS7"), "static", g("Device Static (W)"), "-> PL dynamic", round(g("Dynamic (W)") - g("PS7"), 3))
r = json.load(open(D + "results.json"))
print("== inflation of balanced accuracy, image-level minus participant-level split (points):", [round(100*x["inflation_bal"], 1) for x in r["matched_protocol"]["inflation"]])
for v in r["three_expert_vote"]:
    ok = all(d["frechet_lo"] - 1e-12 <= d["recall"] <= d["frechet_hi"] + 1e-12 for d in v["per_class"].values())
    print(f"== vote {v['arm']}: 3-class {100*v['accuracy_3class']:.1f} in [{100*v['frechet_lo']:.1f}, {100*v['frechet_hi']:.1f}]; class recalls inside bounds: {ok}")
for k, n in ((135+41, 194), (100+34, 186), (36+43, 80)): print("   Wilson", k, n, [round(x, 1) for x in wilson(k, n)])
