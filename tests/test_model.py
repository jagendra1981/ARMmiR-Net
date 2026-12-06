import time, torch
from armmirnet.model import ARMmiRNet, count_parameters
from armmirnet.losses import total_loss, cox_ph_loss

def test_forward_backward():
    torch.manual_seed(0)
    m = ARMmiRNet(n_mirna=932, patch_dim=1024, n_classes=32)
    B, n_p = 3, 500
    mir = torch.rand(B, 932, 3)
    pat = torch.randn(B, n_p, 1024)
    mask = torch.zeros(B, n_p, dtype=torch.bool); mask[1, 300:] = True
    out = m(mir, pat, mask, return_attention=True)
    assert out["logits"].shape == (B, 32) and out["risk"].shape == (B,)
    assert torch.allclose(out["patch_attention"][1, 300:], torch.zeros(200))
    y = torch.tensor([0, 5, 31]); t = torch.tensor([100., 50., 300.]); e = torch.tensor([1, 0, 1])
    total_loss(out, y, t, e).backward()
    m.eval()
    with torch.no_grad():
        assert m(patches=pat, patch_mask=mask)["logits"].shape == (B, 32)   # histopathology only
        assert m(mirna=mir)["logits"].shape == (B, 32)                      # miRNA only

def test_cox_censoring():
    r = torch.tensor([0.5, 0.1, -0.2]); t = torch.tensor([1., 2., 3.])
    assert cox_ph_loss(r, t, torch.zeros(3)).item() == 0.0
    assert cox_ph_loss(r, t, torch.tensor([1, 0, 0])).item() > 0

def test_crossattention_not_degenerate():
    # with >1 patch token the attention weights over patches are not all 1
    m = ARMmiRNet().eval()
    out = m(torch.rand(1, 932, 3), torch.randn(1, 64, 1024), return_attention=True)
    w = out["cross_attention"][0][0]           # (1, n_m, n_p)
    assert w.shape[-1] == 64 and w.max() < 1.0

def test_baselines():
    from armmirnet.baselines import KINDS, NEEDS, Baseline
    B, n_p = 3, 40
    mir, pat = torch.rand(B, 932, 3), torch.randn(B, n_p, 1024)
    mask = torch.zeros(B, n_p, dtype=torch.bool); mask[0, 30:] = True
    y = torch.tensor([0, 1, 2]); t = torch.tensor([10., 20., 30.]); e = torch.tensor([1, 1, 0])
    for k in KINDS:
        um, uh = NEEDS[k]
        m = Baseline(k, n_classes=32)
        out = m(mir if um else None, pat if uh else None, mask if uh else None)
        assert out["logits"].shape == (B, 32) and out["risk"].shape == (B,), k
        total_loss(out, y, t, e).backward()

if __name__ == "__main__":
    test_baselines()
    test_forward_backward(); test_cox_censoring(); test_crossattention_not_degenerate()
    m = ARMmiRNet()
    parts = {n: count_parameters(getattr(m, n)) for n in ["mirna_tok", "patch_proj", "blocks", "pool_m", "pool_h", "classifier", "risk"]}
    print("trainable params total:", count_parameters(m)); print(parts)
    print("all tests passed")
