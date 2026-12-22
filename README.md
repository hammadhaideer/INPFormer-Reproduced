# INPFormer-Reproduced: Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection

**Reproduction** of the paper [Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2025/html/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.html) (INP-Former, CVPR 2025, pp. 9974-9983). This is **not** the official implementation. It is a fork of the authors' code ([luow23/INP-Former](https://github.com/luow23/INP-Former), MIT, commit `650eb5125edab87a692067585836794aebbefb83`) plus a `reproduction/` folder that re-runs the paper's few-shot protocol. The authors' original README is kept as [README_original.md](README_original.md).

## Introduction
INP-Former extracts a small set of intrinsic normal prototypes (INPs) from the test image itself by cross-attention between learnable tokens and DINOv2-R ViT-B/14 patch features. A decoder reconstructs the features using only these prototypes, so anomalous regions are reconstructed badly and the reconstruction error is the anomaly map. In the few-shot setting one model is trained for all classes of a dataset on K augmented normal images per class.

In this reproduction only the few-shot evaluation (1, 2 and 4 shots) is re-run: the authors' released weights are evaluated, nothing is re-trained. Status: **reproduced; the lower pixel AP and F1-max are explained by a later correction in the authors' code**. All image-level values are within 0.05 points of the paper; pixel AP is 3 points (MVTec AD) to 5 points (VisA) lower. The authors corrected their mask handling after the paper; with the old rule the same evaluation gives the paper's pixel AP and F1-max to within 0.04 points in all six settings. Details: [reproduction/REPRODUCTION.md](reproduction/REPRODUCTION.md).

## Results
Few-shot anomaly detection with the authors' released weights, one evaluation per setting. Paper values: Table 3 (4-shot) and supplementary Tables S6 and S7 (1- and 2-shot). All values in %.

| Dataset | Metric | Shots | Paper | Reproduced | Diff |
|---|---|---|---|---|---|
| MVTec AD | I-AUROC | 1 | 96.6 | 96.58 | -0.02 |
| MVTec AD | I-AP | 1 | 98.2 | 98.16 | -0.04 |
| MVTec AD | I-F1max | 1 | 96.4 | 96.41 | +0.01 |
| MVTec AD | P-AUROC | 1 | 97.0 | 96.98 | -0.02 |
| MVTec AD | P-AP | 1 | 64.2 | 61.26 | -2.94 |
| MVTec AD | P-F1max | 1 | 64.0 | 62.36 | -1.64 |
| MVTec AD | PRO | 1 | 92.6 | 92.70 | +0.10 |
| MVTec AD | I-AUROC | 2 | 97.0 | 96.96 | -0.04 |
| MVTec AD | I-AP | 2 | 98.2 | 98.23 | +0.03 |
| MVTec AD | I-F1max | 2 | 96.7 | 96.71 | +0.01 |
| MVTec AD | P-AUROC | 2 | 97.2 | 97.22 | +0.02 |
| MVTec AD | P-AP | 2 | 66.0 | 62.97 | -3.03 |
| MVTec AD | P-F1max | 2 | 65.6 | 63.89 | -1.71 |
| MVTec AD | PRO | 2 | 93.1 | 93.15 | +0.05 |
| MVTec AD | I-AUROC | 4 | 97.6 | 97.59 | -0.01 |
| MVTec AD | I-AP | 4 | 98.6 | 98.64 | +0.04 |
| MVTec AD | I-F1max | 4 | 97.0 | 96.96 | -0.04 |
| MVTec AD | P-AUROC | 4 | 97.0 | 96.99 | -0.01 |
| MVTec AD | P-AP | 4 | 65.9 | 62.85 | -3.05 |
| MVTec AD | P-F1max | 4 | 65.6 | 63.78 | -1.82 |
| MVTec AD | PRO | 4 | 92.9 | 92.90 | +0.00 |
| VisA | I-AUROC | 1 | 91.4 | 91.41 | +0.01 |
| VisA | I-AP | 1 | 92.2 | 92.21 | +0.01 |
| VisA | I-F1max | 1 | 88.6 | 88.57 | -0.03 |
| VisA | P-AUROC | 1 | 96.3 | 96.49 | +0.19 |
| VisA | P-AP | 1 | 42.5 | 38.34 | -4.16 |
| VisA | P-F1max | 1 | 47.3 | 44.38 | -2.92 |
| VisA | PRO | 1 | 89.5 | 90.28 | +0.78 |
| VisA | I-AUROC | 2 | 94.6 | 94.57 | -0.03 |
| VisA | I-AP | 2 | 94.9 | 94.88 | -0.02 |
| VisA | I-F1max | 2 | 90.8 | 90.79 | -0.01 |
| VisA | P-AUROC | 2 | 97.2 | 97.26 | +0.06 |
| VisA | P-AP | 2 | 45.0 | 40.34 | -4.66 |
| VisA | P-F1max | 2 | 50.4 | 47.24 | -3.16 |
| VisA | PRO | 2 | 91.8 | 93.00 | +1.20 |
| VisA | I-AUROC | 4 | 96.4 | 96.35 | -0.05 |
| VisA | I-AP | 4 | 96.0 | 95.96 | -0.04 |
| VisA | I-F1max | 4 | 93.0 | 92.95 | -0.05 |
| VisA | P-AUROC | 4 | 97.7 | 97.79 | +0.09 |
| VisA | P-AP | 4 | 49.3 | 44.20 | -5.10 |
| VisA | P-F1max | 4 | 54.3 | 50.68 | -3.62 |
| VisA | PRO | 4 | 93.1 | 94.51 | +1.41 |

![Paper vs reproduced](figures/results.png)

## Running INP-Former (reproduced)

### Environment Installation
```
git clone https://github.com/hammadhaideer/INPFormer-Reproduced.git
cd INPFormer-Reproduced
pip install -r reproduction/requirements.txt
```
The authors' own `requirements.txt` (Python 3.8 era versions) is kept unchanged; `reproduction/requirements.txt` lists the versions used here.

### Prepare pretrained checkpoints
```
bash reproduction/scripts/fetch_checkpoints.sh
```
fetches the authors' few-shot weights and the DINOv2-R ViT-B/14 backbone (SHA-256 in [reproduction/provenance/checkpoints.sha256](reproduction/provenance/checkpoints.sha256)).

### Prepare data
#### MVTec AD
Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and keep its original layout.
#### VisA
Download [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar), then
```
python reproduction/scripts/prepare_visa.py --visa /path/VisA --out data/VisA_pytorch/1cls
```

### Run the test script
```
MVTEC=/path/MVTec-AD bash test.sh
```
Afterwards
```
python reproduction/scripts/parse_logs.py
python reproduction/scripts/make_figure.py
```
write `reproduction/tables/summary.csv` and `figures/results.png`.

## Common evaluation interface
`eval_protocol.py` scores any folder of query images with the frozen released INP-Former few-shot weights:
```
python eval_protocol.py --ref_dir <ref folder> --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 1 --seed 1 --device cuda:0 --img_size 448
```
- `--ref_dir` is accepted but **ignored**: the few-shot model is trained on its K normal images, and the released weights already contain the authors' own K images. The method cannot take other reference images without re-training.
- `--shots` selects the released weights and can be 1, 2 or 4.
- `--category` selects the MVTec AD or VisA weights by class name; for any other name pass `--weights mvtec` or `--weights visa`.
- The model sees the central 392x392 crop of the 448x448 image. The border outside the crop is filled with the lowest value of the map.
- Queries are scored independently; labels and masks are never read.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, 448x448, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, shots, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python tests/smoke_test.py --mvtec <MVTec AD root>` (1 category, 2 reference images, 10 queries, finite scores, anomalous > normal on average, same seed twice gives identical scores); the committed log is [logs/smoke_test.log](logs/smoke_test.log).

## Citation:
If you found INP-Former useful, please cite the original paper (this repository only reproduces it):
```
@InProceedings{luo2025INP-Former,
    author    = {Luo, Wei and Cao, Yunkang and Yao, Haiming and Zhang, Xiaotian and Lou, Jianan and Cheng, Yuqi and Shen, Weiming and Yu, Wenyong},
    title     = {Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {9974-9983}
}
```

## Acknowledgement
All credit for the method, code and weights goes to the authors of INP-Former ([luow23/INP-Former](https://github.com/luow23/INP-Former)). The README structure follows [UniVAD](https://github.com/FantasticGNU/UniVAD).
