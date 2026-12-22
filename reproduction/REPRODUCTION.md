# INP-Former (CVPR 2025) - reproduction report

Independent reproduction. Paper: Luo, Cao, Yao, Zhang, Lou, Cheng, Shen, Yu, *Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection*, CVPR 2025, pp. 9974-9983 ([proceedings page](https://openaccess.thecvf.com/content/CVPR2025/html/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.html)). Official code: [luow23/INP-Former](https://github.com/luow23/INP-Former), MIT licence, commit `650eb5125edab87a692067585836794aebbefb83`.

## What was run
The authors' unmodified `INP_Former_Few_Shot.py` in test mode with their six released few-shot weights: MVTec AD and VisA, 1, 2 and 4 shots. Nothing was re-trained. One evaluation per setting; the weights are fixed, so there is no spread to report. Commands in `results/commands.txt`, logs with per-class values in `results/logs/`, parsed values in `results/metrics.json`, hashes in `provenance/checkpoints.sha256`.

## Results (4-shot: paper Table 3; 1- and 2-shot: supplementary Tables S6 and S7; all values in %)
The table is in the README and in [tables/summary.csv](tables/summary.csv).
- **Image level: reproduced.** All 18 values are within 0.05 points of the paper.
- **MVTec AD pixel AUROC and PRO: reproduced.** All 6 values are within 0.10 points.
- **VisA pixel AUROC and PRO: equal or higher.** Pixel AUROC is 0.06 to 0.19 higher, PRO 0.78 to 1.41 higher.
- **Pixel AP and F1-max: lower everywhere.** Pixel AP is 2.94 to 3.05 lower on MVTec AD and 4.16 to 5.10 lower on VisA; pixel F1-max is 1.64 to 1.82 and 2.92 to 3.62 lower.

![](../figures/results.png)

## Gaps
The image-level values match, so the weights, the data and the image scores are the same as in the paper. The differences are limited to metrics that use the ground-truth masks. The authors' README says that their mask handling was corrected after the paper and that pixel AP and F1-max of the current code "may be slightly lower" than in the paper ([issue](https://github.com/guojiajeremy/Dinomaly/issues/14) about counting every resized mask pixel > 0 as anomalous instead of > 0.5).

This fits the direction of the gap, but whether it explains its **size** is **not confirmed yet**. A diagnostic run with the old rule (`INP_OLD_GT=1`, see `run_inpformer.py`) is in progress; its outcome will be added here. It is a diagnostic only: the table always shows the authors' current code.

## Deviations from the paper's setup (all listed)
1. **NumPy 2.** The metric package `adeval` calls `np.trapz`, which NumPy 2.4 removed. `run_inpformer.py` maps it to `np.trapezoid`, the same function under its new name.
2. **Weight files.** The released files also contain the frozen DINOv2 backbone. Only the trained part was copied to the evaluation machine and the file was rebuilt there with the public backbone weights. The hash of every one of the 315 tensors was compared with the released file: no difference. The rebuilt files therefore have other SHA-256 values than the released ones, which are the ones listed.
3. **Data preparation.** `scripts/prepare_visa.py` arranges VisA with its official 1-class split; images are links, masks are binarised to 0/255.
4. **Environment.** torch 2.5.1, NumPy 2.4.4 on an NVIDIA A40 (`provenance/pip_freeze.txt`), not the authors' versions.
5. **Not reproduced:** training, the multi-class, single-class and zero-shot settings, Real-IAD, and the ablations.

Nothing was tuned, and no test label was used to choose a setting.

## What I learned
- More shots help most where one shot is weakest: from 1 to 4 shots, image AUROC rises from 80.9 to 99.6 on VisA `pcb4`, from 64.5 to 83.9 on `macaroni2` and from 74.4 to 87.5 on MVTec AD `screw`.
- More shots do not help everywhere: MVTec AD `transistor` falls from 94.1 (1 shot) to 90.6 (4 shots). Each setting has one released model, so this may be training variation.
- Pixel AP is sensitive to how masks are resized and binarised, so values from different code bases should not be compared without checking that step.

## Limitations I observed
- **References cannot be exchanged.** The "few-shot" model is trained on its K images per class (`INP_Former_Few_Shot.py`, lines 36-60), so new reference images need a new training run. The released weights are bound to the images the authors sampled.
- **One draw of the K images.** The script fixes a single seed (line 30) and the paper reports no spread, so the influence of the chosen images is unknown.
- **The image border is not scored.** Images are resized to 448 and centre-cropped to 392; a defect in the outer 28 pixels on each side is neither seen nor counted. Metrics are computed on maps resized to 256x256.
- **Weak classes.** At 4 shots: VisA `macaroni2` has image AUROC 83.9 and pixel AP 10.3; MVTec AD `transistor` has PRO 62.3 and pixel AP 30.7.
