"""Parse INP-Former few-shot logs -> results/metrics.json and tables/summary.csv.

Each log results/logs/fewshot<K>_<dataset>.txt holds the lines printed by the authors' INP_Former_Few_Shot.py:
  <class>: I-Auroc:x, I-AP:x, I-F1:x, P-AUROC:x, P-AP:x, P-F1:x, P-AUPRO:x      and the same for 'Mean'
(fractions with four decimals; multiplied by 100 here).
"""
import csv, glob, json, os, re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KEYS = {"I-Auroc": "I-AUROC", "I-AP": "I-AP", "I-F1": "I-F1max", "P-AUROC": "P-AUROC", "P-AP": "P-AP", "P-F1": "P-F1max", "P-AUPRO": "PRO"}
DS = {"MVTec-AD": "mvtec", "VisA": "visa"}


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "logs", "fewshot*_*.txt"))):
        k, ds = re.match(r"fewshot(\d)_(.+)\.txt", os.path.basename(p)).groups()
        rec = {}
        for m in re.finditer(r"(\w+): (I-Auroc:[^\n]+)", open(p, encoding="utf-8", errors="ignore").read()):
            rec[m.group(1)] = {KEYS[a]: round(100 * float(b), 2) for a, b in re.findall(r"([\w-]+):([\d.]+)", m.group(2))}
        if "Mean" in rec:
            runs.setdefault(DS[ds], {})[k] = rec
    json.dump(runs, open(os.path.join(ROOT, "results", "metrics.json"), "w"), indent=1)
    paper = json.load(open(os.path.join(ROOT, "paper_values.json")))
    rows = []
    for ds in ("mvtec", "visa"):
        for k in ("1", "2", "4"):
            if k in runs.get(ds, {}):
                for m, p in zip(paper["metrics"], paper[ds][k]):
                    v = runs[ds][k]["Mean"][m]
                    rows.append(dict(dataset=ds, shots=k, metric=m, paper=p, mine=f"{v:.2f}", diff=f"{v - p:+.2f}"))
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "tables", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "shots", "metric", "paper", "mine", "diff"], lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print("| {dataset} | {metric} | {shots} | {paper} | {mine} | {diff} |".format(**r))


if __name__ == "__main__":
    main()
