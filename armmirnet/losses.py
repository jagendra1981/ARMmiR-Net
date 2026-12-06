"""Losses: class-weighted cross-entropy + Cox partial likelihood with censoring."""
import torch
import torch.nn.functional as F


def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Negative Cox partial log-likelihood (Breslow ties), averaged over events.

    L = -(1 / sum_i delta_i) * sum_i delta_i * [ r_i - log sum_{j: T_j >= T_i} exp(r_j) ]
    risk: (B,) predicted log-hazard; time: (B,) follow-up; event: (B,) 1 = event, 0 = censored.
    Samples without survival data should be removed before calling (or given event=0).
    """
    event = event.float()
    if event.sum() == 0:
        return risk.sum() * 0.0
    order = torch.argsort(time, descending=True)
    r, e = risk[order], event[order]
    log_cum = torch.logcumsumexp(r, dim=0)          # risk set: all samples with T_j >= T_i
    return -((r - log_cum) * e).sum() / e.sum()


def total_loss(out, y, time=None, event=None, has_surv=None, lam=0.1, class_weight=None, label_smoothing=0.0):
    loss = F.cross_entropy(out["logits"], y, weight=class_weight, label_smoothing=label_smoothing)
    if lam > 0 and "risk" in out and time is not None:
        m = has_surv if has_surv is not None else torch.ones_like(time, dtype=torch.bool)
        if m.sum() > 1:
            loss = loss + lam * cox_ph_loss(out["risk"][m], time[m], event[m])
    return loss
