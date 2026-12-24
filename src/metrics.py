"""Distribution and factual preference metrics."""
import torch


def measure(logits, baseline, correct, foil):
    log_p = logits.float().log_softmax(-1)
    log_q = baseline.float().log_softmax(-1)
    p, q = log_p.exp(), log_q.exp()
    return dict(delta_score=float((log_p[correct]-log_p[foil])-(log_q[correct]-log_q[foil])),
                delta_probability=float(p[correct]-q[correct]),
                correct_probability=float(p[correct]), baseline_probability=float(q[correct]),
                rank=int((logits > logits[correct]).sum())+1,
                baseline_rank=int((baseline > baseline[correct]).sum())+1,
                kl=float((q*(log_q-log_p)).sum().clamp_min(0)),
                correct_top1=int(logits.argmax()) == correct,
                baseline_top1=int(baseline.argmax()) == correct)
