"""Common evaluation entry point of the *-Reproduced repositories (INP-Former, CVPR 2025).

Runs the frozen official few-shot model on a folder of query images:
  out_dir/scores.csv        filename,image_score       (higher = more anomalous; mean of the top 1 % map pixels, as in the authors' code)
  out_dir/maps/<stem>.npy   float16 anomaly map        (higher = more anomalous; covers the full image, the caller resizes it)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, shots, seed, versions, wall-clock time

The few-shot INP-Former is TRAINED on its K normal images per class. The released weights already contain that training, on the images the authors
sampled, so --ref_dir is accepted and IGNORED; --shots (1, 2 or 4) selects the released weights. --weights is chosen from --category when it is an
MVTec AD or VisA class name and must be given otherwise.
The model sees the central 392x392 crop of the 448x448 image; the border it never sees is filled with the lowest value of the map.
Images are processed one by one and nothing is random, so scores do not depend on --seed or on the other query images. No tuning, no labels.

example:
  python eval_protocol.py --query_dir Q --out_dir out --ref_dir R --category screw --shots 1 --seed 1 --device cuda:0 --img_size 448
"""
import argparse, csv, hashlib, json, os, sys, time
from functools import partial

MVTEC = "carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper".split()
VISA = "candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum".split()
ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", default=None, help="ignored (see above)")
ap.add_argument("--query_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", required=True); ap.add_argument("--shots", type=int, default=1, choices=[1, 2, 4])
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--img_size", type=int, default=448, choices=[448], help="native size; the released weights are fixed to it")
ap.add_argument("--weights", choices=["mvtec", "visa"], default=None)
a = ap.parse_args()
weights = a.weights or ("mvtec" if a.category in MVTEC else "visa" if a.category in VISA else None)
if weights is None:
    sys.exit(f"'{a.category}' is not an MVTec AD or VisA class: choose --weights mvtec or --weights visa")
t0 = time.time()
query_dir, out_dir = os.path.abspath(a.query_dir), os.path.abspath(a.out_dir)
exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
names = sorted(f for f in os.listdir(query_dir) if f.lower().endswith(exts))
if not names:
    sys.exit(f"no images in {query_dir}")
if len({os.path.splitext(n)[0] for n in names}) != len(names):
    sys.exit("two query images share the same file stem; map files would overwrite each other")
root = os.path.dirname(os.path.abspath(__file__)); os.chdir(root); sys.path.insert(0, root)

import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
from PIL import Image
from dataset import get_data_transforms
from models import vit_encoder
from models.uad import INP_Former
from models.vision_transformer import Aggregation_Block, Mlp, Prototype_Block
from utils import cal_anomaly_maps, get_gaussian_kernel, setup_seed

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

if a.device.startswith("cuda"):
    torch.cuda.set_device(torch.device(a.device))
setup_seed(a.seed)
device, dim, heads, crop = torch.device(a.device), 768, 12, 392
norm = partial(nn.LayerNorm, eps=1e-8)
layers = [[0, 1, 2, 3], [4, 5, 6, 7]]
model = INP_Former(encoder=vit_encoder.load("dinov2reg_vit_base_14"), bottleneck=nn.ModuleList([Mlp(dim, dim * 4, dim, drop=0.)]),
                   aggregation=nn.ModuleList([Aggregation_Block(dim=dim, num_heads=heads, mlp_ratio=4., qkv_bias=True, norm_layer=norm)]),
                   decoder=nn.ModuleList([Prototype_Block(dim=dim, num_heads=heads, mlp_ratio=4., qkv_bias=True, norm_layer=norm) for _ in range(8)]),
                   target_layers=[2, 3, 4, 5, 6, 7, 8, 9], remove_class_token=True, fuse_layer_encoder=layers, fuse_layer_decoder=layers,
                   prototype_token=nn.ParameterList([nn.Parameter(torch.randn(6, dim))]))  # as built in INP_Former_Few_Shot.py
ds = {"mvtec": "MVTec-AD", "visa": "VisA"}[weights]
ckpt = f"saved_results/INP-Former-Few-Shot-{a.shots}_dataset={ds}_Encoder=dinov2reg_vit_base_14_Resize=448_Crop=392_INP_num=6/model.pth"
backbone = "backbones/weights/dinov2_vitb14_reg4_pretrain.pth"
model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
model.to(device).eval()
tf, _ = get_data_transforms(a.img_size, crop)
gauss = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)
os.makedirs(os.path.join(out_dir, "maps"), exist_ok=True)
rows, pad = [], (a.img_size - crop) // 2
with torch.no_grad():
    for n in names:
        x = tf(Image.open(os.path.join(query_dir, n)).convert("RGB")).unsqueeze(0).to(device)
        en, de = model(x)[:2]
        amap = cal_anomaly_maps(en, de, crop)[0]
        amap = gauss(F.interpolate(amap, size=256, mode="bilinear", align_corners=False))  # evaluation_batch of the authors' utils.py
        flat = amap.flatten()
        rows.append((n, float(torch.sort(flat, descending=True)[0][:int(flat.numel() * 0.01)].mean())))
        full = F.interpolate(amap, size=crop, mode="bilinear", align_corners=False)
        full = F.pad(full, (pad,) * 4, value=float(full.min()))[0, 0]
        np.save(os.path.join(out_dir, "maps", os.path.splitext(n)[0] + ".npy"), full.cpu().numpy().astype(np.float16))
with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows(rows)
json.dump({"method": "INP-Former (CVPR 2025)", "official_repo": "https://github.com/luow23/INP-Former", "official_commit": "650eb5125edab87a692067585836794aebbefb83",
           "checkpoints": {ckpt.split("/")[1] + "/model.pth": sha(ckpt), os.path.basename(backbone): sha(backbone)}, "category": a.category, "weights": weights,
           "img_size": a.img_size, "center_crop": crop, "shots": a.shots, "ref_dir_used": False, "seed": a.seed, "n_queries": len(names), "device": a.device,
           "torch": torch.__version__, "cuda": torch.version.cuda, "pixel_maps": True, "wall_clock_seconds": round(time.time() - t0, 1)},
          open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(rows)} scores and maps to {out_dir}")
