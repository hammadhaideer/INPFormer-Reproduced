"""Launcher around the authors' unmodified INP_Former_Few_Shot.py for NumPy 2.

adeval 1.1.0 (the authors' metric package) calls np.trapz, which NumPy 2.4 no longer has; np.trapezoid is the same function under its new name.
Nothing else is changed. With the authors' pinned NumPy this launcher does nothing.
usage: python reproduction/run_inpformer.py <arguments of INP_Former_Few_Shot.py>
"""
import os, runpy, sys
import numpy as np

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.argv = ["INP_Former_Few_Shot.py"] + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "INP_Former_Few_Shot.py"), run_name="__main__")
