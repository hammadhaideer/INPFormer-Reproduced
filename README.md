# INPFormer-Reproduced: Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection

**Reproduction** of the paper [Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2025/html/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.html) (INP-Former, CVPR 2025, pp. 9974-9983). This is **not** the official implementation. It is a fork of the authors' code ([luow23/INP-Former](https://github.com/luow23/INP-Former), MIT, commit `650eb5125edab87a692067585836794aebbefb83`) plus a `reproduction/` folder that re-runs the paper's few-shot protocol. The authors' original README is kept as [README_original.md](README_original.md).

## Introduction
INP-Former extracts a small set of intrinsic normal prototypes (INPs) from the test image itself by cross-attention between learnable tokens and DINOv2-R ViT-B/14 patch features. A decoder reconstructs the features using only these prototypes, so anomalous regions are reconstructed badly and the reconstruction error is the anomaly map. In the few-shot setting one model is trained for all classes of a dataset on K augmented normal images per class.

In this reproduction only the few-shot evaluation (1, 2 and 4 shots) is re-run: the authors' released weights are evaluated, nothing is re-trained. Status: **in progress** - results are added when the runs finish; no number is shown until it comes from a run.

## Running INP-Former (reproduced)

### Environment Installation
```
git clone https://github.com/hammadhaideer/INPFormer-Reproduced.git
cd INPFormer-Reproduced
```

### Prepare pretrained checkpoints
```
bash reproduction/scripts/fetch_checkpoints.sh
```
fetches the authors' few-shot weights and the DINOv2-R ViT-B/14 backbone.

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
