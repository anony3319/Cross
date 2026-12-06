#!/usr/bin/env bash
# Validation (EMA teacher, AP / AP50) of the PLGJCL-v2 study runs next to the Unbiased Teacher baseline run.
cd "$(dirname "$0")/.."
python - <<'PY'
import json, os
runs = {"UT(base)": "output/m3fd_base_p10_s0"}
ROOTS = ["output", "$ROOT/msdet/det/output",
         "$ROOT/msdet/det/output"]  # this account first, then both accounts
for t in ("ctl", "full", "fullL5", "fullc10", "fullx20", "fullsc", "fulldh", "c5", "c5sa", "c5c10", "cap10", "c10", "cap05", "clsonly", "xsonly", "def", "cap20"):
    runs[t] = next((r + "/m3fd_v2pseudo_%s_p10_s0" % t for r in ROOTS
                    if os.access(r + "/m3fd_v2pseudo_%s_p10_s0/metrics.json" % t, os.R_OK)), "")
V, L = {}, {}
UT = {4999: "22.53/44.32", 7499: "23.32/47.34", 9999: "24.09/46.04", 12499: "25.22/49.21", 14999: "24.42/46.42"}
for n, d in runs.items():
    V[n] = dict(UT) if n.startswith("UT") else {}
    try:
        for l in (open(d + "/metrics.json") if d else []):
            x = json.loads(l)
            if "bbox/AP" in x and x["iteration"] > 2500:
                V[n][x["iteration"]] = "%.2f/%.2f" % (x["bbox/AP"], x["bbox/AP50"])
            if "total_loss" in x:
                L[n] = (x["iteration"], x.get("loss_xs", 0), x.get("loss_plgjcl", 0), x["total_loss"], x.get("skipped_steps", 0))
    except OSError:
        pass
print("iteration  " + "".join("%-12s" % n for n in runs))
for it in sorted(set().union(*V.values())):
    print("%-11d" % it + "".join("%-12s" % V[n].get(it, "-") for n in runs))
print("\nnow (iteration, loss_xs, loss_plgjcl, total_loss, skipped):")
for n in runs:
    if n in L: print("  %-6s" % n, L[n])
PY
