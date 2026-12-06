#!/usr/bin/env python3
"""
Tile diagnostic WSIs and embed tissue patches with a frozen encoder (run on a GPU machine).

  python scripts/extract_patch_features.py --slides-dir /data/tcga_dx --out-dir data/patch_features \
      --encoder uni            # UNI (MahmoodLab/UNI on Hugging Face; accept the licence and `huggingface-cli login`)
      --encoder vit_imagenet   # fallback: timm vit_base_patch16_224.augreg_in21k (f = 768; set --patch-dim 768 in train.py)

Per slide: tissue mask on a thumbnail (Otsu on HSV saturation) -> grid of 448x448 patches at 20x
(read from the closest pyramid level and resized) -> keep patches with >= 50% tissue -> optional Macenko
normalisation (torchstain) -> resize to 224 -> encoder -> <out-dir>/<patient>.h5 with
  features (n_p, f) float16, coords (n_p, 2) level-0 pixel coordinates, attrs: slide, mpp, encoder.
If a patient has several DX slides, their patches are concatenated into one bag.

Parallel extraction on a multi-GPU node (e.g. the 8 GPUs of a DGX H200): start one process per GPU, each
with its own shard; patients are assigned to shards deterministically, and finished patients are skipped,
so an interrupted run can simply be restarted.
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g python scripts/extract_patch_features.py --slides-dir gdc_slides \
        --out-dir data/patch_features --encoder uni --macenko --shard $g --num-shards 8 &
  done; wait

Requires: openslide-python, h5py, torch, timm, Pillow, scikit-image; optional torchstain.
"""
import argparse
import glob
import os

import numpy as np

PATCH_UM = 448 * 0.5        # 448 px at 0.5 um/px (20x) = 224 um field of view


def tissue_mask(thumb_rgb: np.ndarray) -> np.ndarray:
    """Boolean tissue mask from an RGB thumbnail: Otsu threshold on HSV saturation, ignoring near-white."""
    from skimage.color import rgb2hsv
    from skimage.filters import threshold_otsu
    from skimage.morphology import binary_closing, disk, remove_small_objects
    sat = rgb2hsv(thumb_rgb)[..., 1]
    t = threshold_otsu(sat) if sat.max() > sat.min() else 1.0
    m = (sat > max(t, 0.05)) & (thumb_rgb.mean(-1) < 235)
    m = binary_closing(m, disk(2))
    return remove_small_objects(m, max(16, m.size // 20000))


def patch_grid(mask: np.ndarray, scale: float, patch_px0: int, min_tissue: float = 0.5):
    """Level-0 top-left coordinates of non-overlapping patches with >= min_tissue tissue fraction.

    mask: thumbnail tissue mask; scale: level-0 pixels per thumbnail pixel; patch_px0: patch size at level 0.
    """
    H, W = mask.shape
    step = patch_px0 / scale
    coords = []
    y = 0.0
    while y + step <= H:
        x = 0.0
        while x + step <= W:
            win = mask[int(y):int(y + step) or int(y) + 1, int(x):int(x + step) or int(x) + 1]
            if win.size and win.mean() >= min_tissue:
                coords.append((int(round(x * scale)), int(round(y * scale))))
            x += step
        y += step
    return np.array(coords, dtype=np.int64).reshape(-1, 2)


def slide_mpp(slide) -> float:
    p = slide.properties
    for k in ("openslide.mpp-x", "aperio.MPP"):
        if k in p:
            return float(p[k])
    obj = float(p.get("openslide.objective-power", p.get("aperio.AppMag", 40)))
    return 10.0 / obj          # 40x ~ 0.25 um/px, 20x ~ 0.5 um/px


def load_encoder(name: str, device):
    import timm
    import torch
    if name == "uni":
        model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
    else:
        model = timm.create_model("vit_base_patch16_224.augreg_in21k", pretrained=True, num_classes=0)
    model.eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = timm.data.create_transform(**cfg)
    return model, tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides-dir", required=True, help="folder (searched recursively) with *.svs DX slides")
    ap.add_argument("--out-dir", default="data/patch_features")
    ap.add_argument("--encoder", default="uni", choices=["uni", "vit_imagenet"])
    ap.add_argument("--macenko", action="store_true")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--patients", help="optional CSV with a patient/patient_barcode column to restrict slides")
    ap.add_argument("--shard", type=int, default=0, help="index of this process (0 .. num-shards-1)")
    ap.add_argument("--num-shards", type=int, default=1, help="number of parallel processes, e.g. one per GPU")
    a = ap.parse_args()

    import h5py
    import openslide
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tf = load_encoder(a.encoder, device)
    normaliser = None
    if a.macenko:
        import torchstain
        normaliser = torchstain.normalizers.MacenkoNormalizer(backend="numpy")
    os.makedirs(a.out_dir, exist_ok=True)

    slides = sorted(glob.glob(os.path.join(a.slides_dir, "**", "*DX*.svs"), recursive=True))
    by_patient = {}
    for s in slides:
        by_patient.setdefault(os.path.basename(s)[:12], []).append(s)
    if a.patients:
        import pandas as pd
        df = pd.read_csv(a.patients)
        col = "patient" if "patient" in df.columns else "patient_barcode"
        keep = set(df[col])
        by_patient = {k: v for k, v in by_patient.items() if k in keep}
    if a.num_shards > 1:
        keys = sorted(by_patient)
        by_patient = {k: by_patient[k] for k in keys[a.shard::a.num_shards]}
    print(f"shard {a.shard}/{a.num_shards}: patients with DX slides: {len(by_patient)} on {device}")

    for pid, paths in by_patient.items():
        out = os.path.join(a.out_dir, f"{pid}.h5")
        if os.path.exists(out):
            continue
        feats, coords = [], []
        for path in paths:
            sl = openslide.OpenSlide(path)
            mpp = slide_mpp(sl)
            patch_px0 = int(round(PATCH_UM / mpp))
            thumb = np.array(sl.get_thumbnail((2048, 2048)).convert("RGB"))
            scale = sl.dimensions[0] / thumb.shape[1]
            xy = patch_grid(tissue_mask(thumb), scale, patch_px0)
            level = sl.get_best_level_for_downsample(patch_px0 / 448)
            ds = sl.level_downsamples[level]
            size_l = int(round(patch_px0 / ds))
            for i in range(0, len(xy), a.batch):
                imgs = []
                for x, y in xy[i:i + a.batch]:
                    im = sl.read_region((int(x), int(y)), level, (size_l, size_l)).convert("RGB").resize((448, 448))
                    if normaliser is not None:
                        try:
                            im = Image.fromarray(normaliser.normalize(np.array(im))[0].astype(np.uint8))
                        except Exception:
                            pass   # Macenko fails on near-empty patches; keep the original
                    imgs.append(tf(im.resize((224, 224))))
                with torch.inference_mode():
                    f = model(torch.stack(imgs).to(device)).float().cpu().numpy()
                feats.append(f.astype(np.float16)); coords.append(xy[i:i + a.batch])
        if not feats:
            print(f"{pid}: no tissue patches - check the slide"); continue
        with h5py.File(out, "w") as h:
            h.create_dataset("features", data=np.concatenate(feats))
            h.create_dataset("coords", data=np.concatenate(coords))
            h.attrs["slides"] = ";".join(os.path.basename(p) for p in paths)
            h.attrs["encoder"] = a.encoder
        print(f"{pid}: {sum(len(c) for c in coords)} patches")


if __name__ == "__main__":
    main()
