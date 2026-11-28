# -*- coding: utf-8 -*-
"""Location-independent verification of the six reported numbers.

Run from anywhere:  python verify.py
It re-derives the six unit scores from the CSVs that ship with the repository and
compares them with the values printed in the paper. Exit code 0 means all six match.
"""
import io, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

EXPECT = {
    "en-nn Mod": 0.5387,
    "en-nn Head": 0.5399,
    "en-pv": 0.6883,
    "de-nn Mod": 0.4243,
    "de-nn Head": 0.7288,
    "de-pv": 0.6667,
}
TOL = 5e-4


def run(script):
    path = os.path.join(ROOT, "scripts", script)
    r = subprocess.run([PY, path], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit("failed: %s exited with %d" % (script, r.returncode))


def main():
    need = ["scripts/diag/unified.py", "data/en-nn-train-dev.tsv", "data/de-nn-train-dev.tsv"]
    missing = [p for p in need if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        raise SystemExit("missing files: %s" % ", ".join(missing))

    run("diag/unified.py")
    d = json.load(io.open(os.path.join(ROOT, "results/diag/unified.json"), encoding="utf-8"))
    rows = d["units"] if isinstance(d, dict) and "units" in d else d

    ok = True
    print("%-12s %10s %10s %8s" % ("unit", "recomputed", "in paper", "diff"))
    for r in rows:
        u = r["unit"]
        got = float(r["rho_final"])
        exp = EXPECT.get(u)
        if exp is None:
            continue
        diff = got - exp
        flag = "OK" if abs(diff) <= TOL else "MISMATCH"
        ok &= abs(diff) <= TOL
        print("%-12s %10.4f %10.4f %+8.4f  %s" % (u, got, exp, diff, flag))

    print("\nsix-unit mean %.4f" % (sum(x["rho_final"] for x in rows) / len(rows)))
    print("result: %s" % ("all consistent" if ok else "mismatch found"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
