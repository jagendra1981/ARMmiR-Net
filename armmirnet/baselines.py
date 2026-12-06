"""
Re-implementations of published approaches, trained on exactly the same patients, splits and frozen
UNI patch features as ARMmiR-Net, so that every comparison in the paper is head-to-head.

  kind              modality         follows
  ---------------   --------------   ---------------------------------------------------------------
  mirna_mlp         miRNA only       arm tokens + gated-attention pooling (ARMmiR-Net miRNA branch)
  abmil             slide only       gated attention MIL (Ilse et al., ICML 2018)
  transmil          slide only       transformer MIL with a class token (TransMIL-style; Shao et al.,
                                     NeurIPS 2021; without the PPEG positional module)
  late_fusion       miRNA + slide    independent encoders, concatenation (PORPOISE-style late fusion;
                                     Chen et al., Cancer Cell 2022)
  kronecker         miRNA + slide    Kronecker-product fusion (Pathomic Fusion; Chen et al., IEEE TMI 2022)
  guided_coattn     miRNA + slide    molecular tokens as queries over patch tokens, one direction
                                     (MCAT-style genomics-guided co-attention; Chen et al., ICCV 2021)

The SVM on arm ratios (Chen et al., EBioMedicine 2018) is in scripts/baseline_svm.py.
All models return the same dictionary as ARMmiRNet: logits, risk, embedding.
"""
import torch
import torch.nn as nn

from .model import GatedAttentionPool, MiRNATokenizer, PatchProjector

KINDS = ("mirna_mlp", "abmil", "transmil", "late_fusion", "kronecker", "guided_coattn")
NEEDS = {"mirna_mlp": (True, False), "abmil": (False, True), "transmil": (False, True),
         "late_fusion": (True, True), "kronecker": (True, True), "guided_coattn": (True, True)}


class Baseline(nn.Module):
    def __init__(self, kind, n_mirna=932, patch_dim=1024, n_classes=32, d=256, heads=4, layers=2,
                 dropout=0.1, kron_dim=32, survival_head=True):
        super().__init__()
        assert kind in KINDS, kind
        self.kind = kind
        use_m, use_h = NEEDS[kind]
        if use_m:
            self.mirna_tok = MiRNATokenizer(n_mirna, d, dropout=dropout)
            self.pool_m = GatedAttentionPool(d)
        if use_h:
            self.patch_proj = PatchProjector(patch_dim, d, dropout=dropout)
            self.pool_h = GatedAttentionPool(d)
        if kind == "transmil":
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
        if kind == "kronecker":
            self.red_m = nn.Sequential(nn.Linear(d, kron_dim), nn.ReLU())
            self.red_h = nn.Sequential(nn.Linear(d, kron_dim), nn.ReLU())
        if kind == "guided_coattn":
            self.coattn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.ln = nn.LayerNorm(d)
            self.pool_co = GatedAttentionPool(d)
        zdim = {"mirna_mlp": d, "abmil": d, "transmil": d, "late_fusion": 2 * d,
                "kronecker": (kron_dim + 1) ** 2, "guided_coattn": 2 * d}[kind]
        self.classifier = nn.Sequential(nn.Linear(zdim, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))
        self.risk = nn.Linear(zdim, 1) if survival_head else None

    def forward(self, mirna=None, patches=None, patch_mask=None, return_attention=False):
        k = self.kind
        if k in ("mirna_mlp", "late_fusion", "kronecker", "guided_coattn"):
            assert mirna is not None, f"{k} needs miRNA input"
            M = self.mirna_tok(mirna)
        if k in ("abmil", "transmil", "late_fusion", "kronecker", "guided_coattn"):
            assert patches is not None, f"{k} needs slide input"
            H = self.patch_proj(patches)

        if k == "mirna_mlp":
            z, _ = self.pool_m(M)
        elif k == "abmil":
            z, _ = self.pool_h(H, patch_mask)
        elif k == "transmil":
            X = torch.cat([self.cls.expand(H.shape[0], -1, -1), H], 1)
            mask = None
            if patch_mask is not None:
                mask = torch.cat([torch.zeros_like(patch_mask[:, :1]), patch_mask], 1)
            z = self.norm(self.encoder(X, src_key_padding_mask=mask)[:, 0])
        elif k == "late_fusion":
            z = torch.cat([self.pool_m(M)[0], self.pool_h(H, patch_mask)[0]], -1)
        elif k == "kronecker":
            vm, vh = self.red_m(self.pool_m(M)[0]), self.red_h(self.pool_h(H, patch_mask)[0])
            one = torch.ones_like(vm[:, :1])
            vm, vh = torch.cat([vm, one], 1), torch.cat([vh, one], 1)
            z = torch.bmm(vm.unsqueeze(2), vh.unsqueeze(1)).flatten(1)
        else:   # guided_coattn: miRNA tokens query the patch tokens (one direction only)
            co, _ = self.coattn(M, H, H, key_padding_mask=patch_mask)
            co = self.ln(co + M)
            z = torch.cat([self.pool_m(M)[0], self.pool_co(co)[0]], -1)

        out = {"logits": self.classifier(z), "embedding": z}
        if self.risk is not None:
            out["risk"] = self.risk(z).squeeze(-1)
        return out
