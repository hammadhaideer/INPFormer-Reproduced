"""Arrange VisA in the 1-class layout INP-Former expects (<out>/<class>/{train/good,test/good,test/bad,ground_truth/bad}).
Uses the official split split_csv/1cls.csv; images are symlinks, masks are binarised to 0/255 PNG (as in the spot-diff preparation code).
usage: python reproduction/scripts/prepare_visa.py --visa <VisA root> --out data/VisA_pytorch/1cls
"""
import argparse, os
import cv2, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--visa", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
n = 0
for r in pd.read_csv(os.path.join(a.visa, "split_csv", "1cls.csv")).itertuples():
    kind = "good" if r.label == "normal" else "bad"
    src = os.path.abspath(os.path.join(a.visa, r.image)); dst = os.path.join(a.out, r.object, r.split, kind, os.path.basename(r.image))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(src): raise SystemExit("missing " + src)
    if not os.path.lexists(dst): os.symlink(src, dst)
    if r.split == "test" and kind == "bad":
        m = cv2.imread(os.path.join(a.visa, r.mask), cv2.IMREAD_GRAYSCALE)
        d = os.path.join(a.out, r.object, "ground_truth", "bad"); os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, os.path.splitext(os.path.basename(r.image))[0] + ".png"), (m > 0).astype("uint8") * 255)
    n += 1
print("VisA files arranged:", n)
