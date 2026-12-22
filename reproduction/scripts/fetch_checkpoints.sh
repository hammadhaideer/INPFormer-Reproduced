#!/usr/bin/env bash
# Download the authors' few-shot weights (Google Drive links of their README) into the folders their script expects, and the DINOv2 backbone from Meta.
# usage: bash reproduction/scripts/fetch_checkpoints.sh   (run from the repository root)
set -euo pipefail
get(){ mkdir -p "$(dirname "$2")"; [ -s "$2" ] || { curl -L --fail --retry 5 -o "$2.part" "$1"; mv "$2.part" "$2"; }; }
S="_Encoder=dinov2reg_vit_base_14_Resize=448_Crop=392_INP_num=6/model.pth"
few(){ get "https://drive.usercontent.google.com/download?id=$3&export=download&confirm=t" "saved_results/INP-Former-Few-Shot-$1_dataset=$2$S"; }
few 1 MVTec-AD 1ymAywov3JFFVzwDpcdt9Tj_iFv-mk32c
few 2 MVTec-AD 1K9X8-v1bSy_mgrbVSK0w6Fx525clSTtz
few 4 MVTec-AD 15UtpeFveG2azUQmhogoET2HifEyIKSvX
few 1 VisA 1mwpzXjLmjYLWFDx4dUF1yuErzL37K21p
few 2 VisA 1_vlO4OSQSze095ddhkkyRWCOA2IRVLia
few 4 VisA 1MFZcRNwALdPPv1Wemk5_1WLq76BINdky
get https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth backbones/weights/dinov2_vitb14_reg4_pretrain.pth
