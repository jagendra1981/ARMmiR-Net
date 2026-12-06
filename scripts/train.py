#!/usr/bin/env python3
"""
Train ARMmiR-Net on one CV fold (validation = that fold) or as the final model (train/val -> test).

  # cross-validation fold 0
  python scripts/train.py --splits results/splits/splits.csv --mirna data/mirna_features.npz \
      --patch-dir data/patch_features --survival data/survival.csv --fold 0 --out runs/fold0
  # final model: trains on folds != --val-fold, early-stops on --val-fold, then predicts the held-out test set ONCE
  python scripts/train.py ... --final --val-fold 0 --out runs/final
  # unimodal baselines / ablations with the same code and splits
  python scripts/train.py ... --modality mirna     (or histo)
  # published approaches on the same splits and features (see armmirnet/baselines.py)
  python scripts/train.py ... --final --val-fold 0 --model kronecker --out runs/pathomic_fusion
  (--model: armmirnet | mirna_mlp | abmil | transmil | late_fusion | kronecker | guided_coattn)

survival.csv: patient,time,event (e.g. OS.time, OS from TCGA-CDR). Patients without survival get CE loss only.
Writes: best.pt, history.csv, predictions_<split>.csv (patient, y_true, y_pred, logit_<class>..., risk), config.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from armmirnet.losses import total_loss  # noqa: E402
from armmirnet.baselines import KINDS, NEEDS, Baseline  # noqa: E402
from armmirnet.model import ARMmiRNet, count_parameters  # noqa: E402


class PatientDataset(Dataset):
    def __init__(self, patients, labels, mirna, patch_dir, surv, max_patches=None, train=False, seed=0):
        self.p, self.y, self.mirna, self.patch_dir, self.surv = patients, labels, mirna, patch_dir, surv
        self.max_patches, self.train = max_patches, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.p)

    def _patches(self, pid):
        import h5py
        with h5py.File(os.path.join(self.patch_dir, f"{pid}.h5"), "r") as h:
            n = h["features"].shape[0]
            if self.train and self.max_patches and n > self.max_patches:
                idx = np.sort(self.rng.choice(n, self.max_patches, replace=False))
                return torch.from_numpy(h["features"][idx].astype(np.float32))
            return torch.from_numpy(h["features"][:].astype(np.float32))

    def __getitem__(self, i):
        pid = self.p[i]
        m = torch.from_numpy(self.mirna[pid]) if self.mirna is not None else None
        h = self._patches(pid) if self.patch_dir else None
        t, e, s = self.surv.get(pid, (0.0, 0, False))
        return pid, m, h, self.y[i], t, e, s


def collate(batch):
    pids, ms, hs, ys, ts, es, ss = zip(*batch)
    out = {"pid": list(pids), "y": torch.tensor(ys), "time": torch.tensor(ts, dtype=torch.float32),
           "event": torch.tensor(es), "has_surv": torch.tensor(ss)}
    out["mirna"] = torch.stack(ms) if ms[0] is not None else None
    if hs[0] is not None:
        n = max(h.shape[0] for h in hs)
        P = torch.zeros(len(hs), n, hs[0].shape[1]); mask = torch.ones(len(hs), n, dtype=torch.bool)
        for i, h in enumerate(hs):
            P[i, :h.shape[0]] = h; mask[i, :h.shape[0]] = False
        out["patches"], out["mask"] = P, mask
    else:
        out["patches"] = out["mask"] = None
    return out


def run_epoch(model, loader, device, opt=None, sched=None, lam=0.1, cw=None):
    train = opt is not None
    model.train(train)
    rows, tot, n = [], 0.0, 0
    for b in loader:
        mir = b["mirna"].to(device) if b["mirna"] is not None else None
        pat = b["patches"].to(device) if b["patches"] is not None else None
        msk = b["mask"].to(device) if b["mask"] is not None else None
        y = b["y"].to(device)
        with torch.set_grad_enabled(train):
            out = model(mir, pat, msk)
            loss = total_loss(out, y, b["time"].to(device), b["event"].to(device), b["has_surv"].to(device),
                              lam=lam, class_weight=cw)
        if train:
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        tot += loss.item() * len(y); n += len(y)
        lg = out["logits"].detach().float().cpu().numpy()
        rk = out["risk"].detach().float().cpu().numpy() if "risk" in out else np.zeros(len(y))
        for i, pid in enumerate(b["pid"]):
            rows.append((pid, int(b["y"][i]), lg[i], float(rk[i])))
    return tot / max(n, 1), rows


@torch.no_grad()
def export_attention(model, loader, device, a, classes):
    """Test-set attention for the interpretability figure:
    attention_mirna.csv  (patient, class, one column per pre-miRNA: gated-attention weight of its token)
    attention_patches.h5 (one dataset per patient: pooled patch-attention weights, same order as the patch file)"""
    import h5py
    model.eval()
    hp = list(np.load(a.mirna, allow_pickle=False)["hairpins"])
    rows = []
    with h5py.File(os.path.join(a.out, "attention_patches.h5"), "w") as hf:
        for b in loader:
            mir = b["mirna"].to(device); pat = b["patches"].to(device); msk = b["mask"].to(device)
            out = model(mir, pat, msk, return_attention=True)
            am = out["mirna_attention"].float().cpu().numpy(); ah = out["patch_attention"].float().cpu().numpy()
            for i, pid in enumerate(b["pid"]):
                rows.append([pid, classes[int(b["y"][i])]] + am[i].tolist())
                hf.create_dataset(pid, data=ah[i][~b["mask"][i].numpy()])
    pd.DataFrame(rows, columns=["patient", "class"] + hp).to_csv(os.path.join(a.out, "attention_mirna.csv"), index=False)
    print("wrote attention_mirna.csv and attention_patches.h5")


def to_frame(rows, classes):
    df = pd.DataFrame({"patient": [r[0] for r in rows], "y_true": [classes[r[1]] for r in rows]})
    L = np.stack([r[2] for r in rows])
    df["y_pred"] = [classes[i] for i in L.argmax(1)]
    for j, c in enumerate(classes):
        df[f"logit_{c}"] = L[:, j]
    df["risk"] = [r[3] for r in rows]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--mirna", help="npz from extract_mirna_features.py")
    ap.add_argument("--patch-dir", help="folder of <patient>.h5 from extract_patch_features.py")
    ap.add_argument("--survival", help="CSV patient,time,event")
    ap.add_argument("--modality", default="both", choices=["both", "mirna", "histo"])
    ap.add_argument("--model", default="armmirnet", choices=("armmirnet",) + KINDS)
    ap.add_argument("--mirna-feats", default="all", choices=["all", "no_ratio", "ratio_only"],
                    help="ablation: no_ratio removes Ratio_5p (abundance + flag only); ratio_only keeps only Ratio_5p")
    ap.add_argument("--modality-dropout", type=float, default=0.15)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--max-patches", type=int, default=4096)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sp = pd.read_csv(a.splits)
    use_m, use_h = a.modality in ("both", "mirna"), a.modality in ("both", "histo")
    if a.model != "armmirnet":
        use_m, use_h = NEEDS[a.model]
    mir = None
    if use_m:
        z = np.load(a.mirna, allow_pickle=False)
        mir = {p: x for p, x in zip(z["patients"], z["X"].astype(np.float32))}
        sp = sp[sp.patient.isin(mir)]
    if use_h:
        sp = sp[sp.patient.apply(lambda p: os.path.exists(os.path.join(a.patch_dir, f"{p}.h5")))]
    classes = sorted(sp.project.unique())
    cidx = {c: i for i, c in enumerate(classes)}

    vf = a.val_fold if a.final else a.fold
    tr = sp[(sp.set == "trainval") & (sp.fold != vf)]
    va = sp[(sp.set == "trainval") & (sp.fold == vf)]
    te = sp[sp.set == "test"] if a.final else None

    if mir is not None:   # standardise log-abundance with TRAINING statistics only
        L = np.stack([mir[p][:, 1] for p in tr.patient]); mu, sd = L.mean(0), L.std(0) + 1e-6
        mir = {p: np.concatenate([x[:, :1], ((x[:, 1] - mu) / sd)[:, None], x[:, 2:]], 1).astype(np.float32) for p, x in mir.items()}
        if a.mirna_feats != "all":   # feature ablation: zero the removed columns (same input size)
            keep = np.array([0.0, 1.0, 1.0] if a.mirna_feats == "no_ratio" else [1.0, 0.0, 0.0], dtype=np.float32)
            mir = {p: x * keep for p, x in mir.items()}
    surv = {}
    if a.survival:
        s = pd.read_csv(a.survival).dropna(subset=["time", "event"])
        s = s[s.time > 0]
        surv = {r.patient: (float(r.time), int(r.event), True) for r in s.itertuples()}

    mk = lambda df, train: PatientDataset(df.patient.tolist(), [cidx[c] for c in df.project], mir,
                                          a.patch_dir if use_h else None, surv, a.max_patches, train, a.seed)
    dl = lambda ds, sh: DataLoader(ds, batch_size=a.batch_size, shuffle=sh, collate_fn=collate, num_workers=a.workers)
    tr_dl, va_dl = dl(mk(tr, True), True), dl(mk(va, False), False)

    n_m = next(iter(mir.values())).shape[0] if mir is not None else 932
    f = 1024
    if use_h:
        import h5py
        with h5py.File(os.path.join(a.patch_dir, f"{tr.patient.iloc[0]}.h5"), "r") as h:
            f = h["features"].shape[1]
    if a.model == "armmirnet":
        model = ARMmiRNet(n_mirna=n_m, patch_dim=f, n_classes=len(classes), d=a.d, heads=a.heads, layers=a.layers,
                          modality_dropout=a.modality_dropout if a.modality == "both" else 0.0).to(device)
    else:
        model = Baseline(a.model, n_mirna=n_m, patch_dim=f, n_classes=len(classes), d=a.d, heads=a.heads,
                         layers=a.layers).to(device)
    freq = tr.project.value_counts().reindex(classes).values.astype(float)
    cw = torch.tensor(freq.sum() / (len(classes) * freq), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
    total = a.epochs * len(tr_dl); warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    cfg = vars(a) | {"classes": classes, "n_train": len(tr), "n_val": len(va), "n_test": 0 if te is None else len(te),
                     "trainable_params": count_parameters(model), "device": device, "patch_dim": f}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(json.dumps({k: cfg[k] for k in ["n_train", "n_val", "n_test", "trainable_params", "device"]}))

    best, bad, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tl, _ = run_epoch(model, tr_dl, device, opt, sched, a.lam, cw)
        vl, rows = run_epoch(model, va_dl, device, lam=a.lam, cw=cw)
        vdf = to_frame(rows, classes)
        mf1 = f1_score(vdf.y_true, vdf.y_pred, average="macro")
        hist.append({"epoch": ep, "train_loss": tl, "val_loss": vl, "val_macro_f1": mf1,
                     "val_acc": (vdf.y_true == vdf.y_pred).mean(), "sec": time.time() - t0})
        print(hist[-1])
        if mf1 > best:
            best, bad = mf1, 0
            torch.save({"model": model.state_dict(), "config": cfg}, os.path.join(a.out, "best.pt"))
            vdf.to_csv(os.path.join(a.out, "predictions_val.csv"), index=False)
        else:
            bad += 1
            if bad >= a.patience:
                break
    pd.DataFrame(hist).to_csv(os.path.join(a.out, "history.csv"), index=False)

    if te is not None:   # the held-out test set is evaluated once, with the early-stopped model
        model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=device)["model"])
        _, rows = run_epoch(model, dl(mk(te, False), False), device, lam=a.lam, cw=cw)
        to_frame(rows, classes).to_csv(os.path.join(a.out, "predictions_test.csv"), index=False)
        print("wrote predictions_test.csv")
        if a.model == "armmirnet" and use_m and use_h:   # robustness: same model, one modality removed at test time
            for drop in ("mirna", "histo"):
                ds = mk(te, False)
                if drop == "mirna":
                    ds.mirna = None
                else:
                    ds.patch_dir = None
                _, rows = run_epoch(model, dl(ds, False), device, lam=a.lam, cw=cw)
                to_frame(rows, classes).to_csv(os.path.join(a.out, f"predictions_test_no_{drop}.csv"), index=False)
            print("wrote predictions_test_no_mirna.csv and predictions_test_no_histo.csv")
            export_attention(model, dl(mk(te, False), False), device, a, classes)


if __name__ == "__main__":
    main()
