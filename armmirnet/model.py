"""
ARMmiR-Net reference implementation (revised architecture).

Design decisions that answer the main methodological criticisms:
  * Tumour-only inference: the miRNA input is the per-sample arm-ratio profile of the
    tumour itself. Matched normal tissue is NOT needed at inference.
  * Slide-level multiple-instance learning (MIL): a whole-slide image is a bag of patch
    embeddings from a frozen patch encoder; gated attention pooling (Ilse et al., 2018)
    produces the slide representation.
  * Token-level cross-attention: miRNA tokens (one per pre-miRNA) attend to patch tokens
    and vice versa. With single-vector inputs, cross-attention degenerates to the identity
    (softmax over one key = 1), so token sets are required.
  * Missing modality: learned "missing" tokens + modality dropout during training, so the
    same model runs on histopathology only or miRNA only.

Shapes
  mirna : (B, n_m, 3)   per pre-miRNA [Ratio_5p, log2(RPM_5p + RPM_3p + 1), expressed flag]
  patches: (B, n_p, f)  frozen patch-encoder features, padded
  patch_mask: (B, n_p)  True for padding positions
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiRNATokenizer(nn.Module):
    """Embeds each pre-miRNA as value-embedding + learned identity embedding."""

    def __init__(self, n_mirna: int, d: int, n_values: int = 3, dropout: float = 0.1):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(n_values, d), nn.GELU(), nn.Linear(d, d))
        self.ident = nn.Embedding(n_mirna, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("idx", torch.arange(n_mirna), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, n_m, 3) -> (B, n_m, d)
        return self.drop(self.norm(self.value(x) + self.ident(self.idx)[None]))


class PatchProjector(nn.Module):
    def __init__(self, f: int, d: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, n_p, f) -> (B, n_p, d)
        return self.proj(x)


class BiCrossBlock(nn.Module):
    """Bidirectional cross-attention with residuals, LayerNorm and feed-forward layers.

    M' = LN(M + MHA(Q=M, K=H, V=H));   H' = LN(H + MHA(Q=H, K=M, V=M))
    M'' = LN(M' + FFN(M'));            H'' = LN(H' + FFN(H'))
    """

    def __init__(self, d: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.m2h = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.h2m = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln_m1, self.ln_h1 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ln_m2, self.ln_h2 = nn.LayerNorm(d), nn.LayerNorm(d)
        ffn = lambda: nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.ff_m, self.ff_h = ffn(), ffn()

    def forward(self, M, H, patch_mask=None, need_weights=False):
        m_att, w_mh = self.m2h(M, H, H, key_padding_mask=patch_mask, need_weights=need_weights)
        h_att, w_hm = self.h2m(H, M, M, need_weights=need_weights)
        M = self.ln_m1(M + m_att)
        H = self.ln_h1(H + h_att)
        M = self.ln_m2(M + self.ff_m(M))
        H = self.ln_h2(H + self.ff_h(H))
        return M, H, (w_mh, w_hm)


class GatedAttentionPool(nn.Module):
    """Gated attention MIL pooling (Ilse et al., ICML 2018)."""

    def __init__(self, d: int, hidden: int = 128):
        super().__init__()
        self.V = nn.Linear(d, hidden)
        self.U = nn.Linear(d, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, X, mask=None):                             # (B, n, d) -> (B, d), (B, n)
        a = self.w(torch.tanh(self.V(X)) * torch.sigmoid(self.U(X))).squeeze(-1)
        if mask is not None:
            a = a.masked_fill(mask, float("-inf"))
        a = torch.softmax(a, dim=-1)
        return torch.bmm(a.unsqueeze(1), X).squeeze(1), a


class ARMmiRNet(nn.Module):
    def __init__(self, n_mirna: int = 932, patch_dim: int = 1024, n_classes: int = 32,
                 d: int = 256, heads: int = 4, layers: int = 2, dropout: float = 0.1,
                 modality_dropout: float = 0.15, survival_head: bool = True):
        super().__init__()
        self.mirna_tok = MiRNATokenizer(n_mirna, d, dropout=dropout)
        self.patch_proj = PatchProjector(patch_dim, d, dropout=dropout)
        self.missing_m = nn.Parameter(torch.zeros(1, 1, d))
        self.missing_h = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([BiCrossBlock(d, heads, dropout) for _ in range(layers)])
        self.pool_m = GatedAttentionPool(d)
        self.pool_h = GatedAttentionPool(d)
        self.classifier = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))
        self.risk = nn.Linear(2 * d, 1) if survival_head else None
        self.modality_dropout = modality_dropout

    def forward(self, mirna=None, patches=None, patch_mask=None, return_attention=False):
        assert mirna is not None or patches is not None, "need at least one modality"
        B = (mirna if mirna is not None else patches).shape[0]
        drop_m = mirna is None
        drop_h = patches is None
        if self.training and not (drop_m or drop_h) and self.modality_dropout > 0:
            r = torch.rand(B, device=(mirna if mirna is not None else patches).device)
            dm = r < self.modality_dropout / 2
            dh = (r >= self.modality_dropout / 2) & (r < self.modality_dropout)
        else:
            dm = dh = None

        M = self.mirna_tok(mirna) if not drop_m else self.missing_m.expand(B, 1, -1)
        H = self.patch_proj(patches) if not drop_h else self.missing_h.expand(B, 1, -1)
        if drop_h:
            patch_mask = None
        if dm is not None:   # per-sample modality dropout: replace with the learned missing token
            M = torch.where(dm[:, None, None], self.missing_m.expand_as(M), M)
            H = torch.where(dh[:, None, None], self.missing_h.expand_as(H), H)

        attn = []
        for blk in self.blocks:
            M, H, w = blk(M, H, patch_mask, need_weights=return_attention)
            attn.append(w)
        m_vec, a_m = self.pool_m(M)
        h_vec, a_h = self.pool_h(H, patch_mask)
        z = torch.cat([m_vec, h_vec], dim=-1)
        out = {"logits": self.classifier(z), "embedding": z}
        if self.risk is not None:
            out["risk"] = self.risk(z).squeeze(-1)
        if return_attention:
            out.update(mirna_attention=a_m, patch_attention=a_h, cross_attention=attn)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
