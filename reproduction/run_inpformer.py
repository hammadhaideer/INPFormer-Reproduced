"""Launcher around the authors' unmodified INP_Former_Few_Shot.py for NumPy 2.

adeval 1.1.0 (the authors' metric package) calls np.trapz, which NumPy 2.4 no longer has; np.trapezoid is the same function under its new name.
Nothing else is changed. With the authors' pinned NumPy this launcher does nothing.
usage: python reproduction/run_inpformer.py <arguments of INP_Former_Few_Shot.py>

Diagnostic only (never used for the main table): INP_OLD_GT=1 switches the ground-truth rule to the one left as a commented-out line in the
authors' utils.py (`# gt = gt.bool()`): a resized mask pixel counts as anomalous when it is > 0 instead of > 0.5. Their README says the mask
handling was corrected after the paper's numbers were produced; the public code has used 0.5 since its first commit. Model and scores are identical.
"""
import os, runpy, sys
import numpy as np

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
if os.environ.get("INP_OLD_GT") == "1":
    import types
    src = open(os.path.join(ROOT, "utils.py"), encoding="utf-8").read()
    assert src.count("gt[gt > 0.5] = 1") == 2 and src.count("gt[gt <= 0.5] = 0") == 2
    src = src.replace("gt[gt > 0.5] = 1", "gt[gt > 0] = 1").replace("gt[gt <= 0.5] = 0", "gt[gt <= 0] = 0")
    mod = types.ModuleType("utils"); mod.__file__ = os.path.join(ROOT, "utils.py"); sys.modules["utils"] = mod
    exec(compile(src, "utils.py (old ground-truth rule)", "exec"), mod.__dict__)
    print("DIAGNOSTIC: old ground-truth rule (mask > 0)", flush=True)
sys.argv = ["INP_Former_Few_Shot.py"] + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "INP_Former_Few_Shot.py"), run_name="__main__")
