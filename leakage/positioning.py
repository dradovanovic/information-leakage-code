"""Building blocks of the positioning pilot (jobs/16_positioning.sh): who distils, the recipient or the owner?

suppress_attribute  the owner removes the attribute from a trained teacher before distilling (B2)
noisy_start         shared start mixed with an independent start in steps (optional defence)
holdout_groups      inputs + stopping-rule split for a second transfer set (B1, owner's own households)
"""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from leakage.training import EVAL_BATCH, _batches


def _known(t):
    return ~torch.isnan(t).any(dim=1)


def _losses(model, x, t, b, n_classes):
    """(uniform-target cross-entropy per week, squared forecast error per week with a known target)."""
    real, aux = model(x[b])
    ce = -F.log_softmax(real, dim=-1).sum(dim=-1) / n_classes
    known = _known(t[b])
    se = ((aux[known] - t[b][known]) ** 2).mean(dim=1)
    return ce, se


def suppress_attribute(model, x, t, x_val, t_val, epochs, batch_size, lr, patience, task_weight=1.0,
                       freeze_head=True):
    """Continue training a teacher in place so that its attribute output becomes uninformative.

    Loss = CE(uniform distribution, attribute output) + task_weight * MSE(forecast), on the owner's
    training households. This is maximum-entropy suppression and needs no attribute labels.
    With freeze_head=True the trained attribute head is kept fixed. Otherwise the loss could be met by
    shrinking the head alone, with the attribute still present in the body.
    Same optimiser and stopping rule as the teacher: Adam, early stopping on the same loss of the
    validation households (`patience`), at most `epochs` epochs, best weights restored.

    Returns a dict: suppress_epochs, suppress_hit_cap, and suppress_excess before and after
    (validation cross-entropy above its minimum log K; 0 = every output exactly uniform).
    """
    n_classes = model.real_logits.out_features
    grad_flags = {n: p.requires_grad for n, p in model.named_parameters()}
    if freeze_head:
        for p in model.real_logits.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    @torch.no_grad()
    def validate():
        model.eval()
        ce_sum, se_sum, n_known = 0.0, 0.0, 0
        for b in _batches(len(x_val), EVAL_BATCH, x.device, shuffle=False):
            ce, se = _losses(model, x_val, t_val, b, n_classes)
            ce_sum, se_sum, n_known = ce_sum + ce.sum().item(), se_sum + se.sum().item(), n_known + len(se)
        ce = ce_sum / len(x_val)
        return ce + task_weight * se_sum / max(n_known, 1), ce - math.log(n_classes)

    _, excess_before = validate()
    best, best_state, best_excess, bad, trained = float("inf"), None, float("nan"), 0, 0
    for _ in range(epochs):
        model.train()
        for b in _batches(len(x), batch_size, x.device):
            ce, se = _losses(model, x, t, b, n_classes)
            loss = ce.mean() + (task_weight * se.mean() if len(se) else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        trained += 1
        val, excess = validate()
        if val < best - 1e-6:
            best, best_excess, best_state, bad = val, excess, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    for n, p in model.named_parameters():
        p.requires_grad_(grad_flags[n])
    model.eval()
    return {"suppress_epochs": trained, "suppress_hit_cap": float(bad < patience),
            "suppress_excess_before": excess_before, "suppress_excess": best_excess, "suppress_val_loss": best}


@torch.no_grad()
def noisy_start(model, other, share):
    """Mix an independent start into `model` in place: sqrt(1 - share) * model + sqrt(share) * other.

    `share` is the part of the weight variance that comes from the independent start: 0 = shared start,
    1 = different start. The square roots keep the scale of the weights the same at every step (a plain
    linear mix would shrink them by up to 30 % in the middle).
    """
    for p, q in zip(model.parameters(), other.parameters()):
        p.copy_(math.sqrt(1 - share) * p + math.sqrt(share) * q)
    return model


def holdout_groups(x, groups, val_share, rng):
    """(inputs, held-out inputs): whole households are held out for the student's stopping rule."""
    ug = rng.permutation(np.unique(groups))
    held = np.isin(groups, ug[:max(1, int(round(val_share * len(ug))))])
    return x[torch.as_tensor(~held, device=x.device)], x[torch.as_tensor(held, device=x.device)]
