"""Exploratory Stage 3 gates; not an unbiased estimate after OOF selection."""
from __future__ import annotations


def correction_gate(candidate: dict, baseline: dict) -> dict:
    """Apply the documented ranking/episode/safety criteria to summary metrics."""
    win_delta = candidate['window_pr_auc'] - baseline['window_pr_auc']
    patient_delta = candidate['patient_pr_auc'] - baseline['patient_pr_auc']
    ranking = ((win_delta > .0015 or patient_delta > .003)
               and win_delta >= -.002 and patient_delta >= -.002)
    ep_delta = candidate['episode_f1'] - baseline['episode_f1']
    baseline_fa = baseline['false_alarm_per_hour']
    fa_reduction = ((baseline_fa - candidate['false_alarm_per_hour']) / baseline_fa
                    if baseline_fa > 0 else 0.0)
    clinical = ep_delta > 0 or (fa_reduction >= .10 and ep_delta >= -.005)
    safety = candidate['fog_free_specificity'] >= .985
    return {'ranking': ranking, 'clinical': clinical, 'safety': safety,
            'keep': ranking and clinical and safety,
            'window_pr_delta': win_delta, 'patient_pr_delta': patient_delta,
            'episode_f1_delta': ep_delta, 'fa_reduction_fraction': fa_reduction}


def select_correction(rows: dict[str, dict]) -> tuple[str, dict]:
    """Select components on OOF metrics for exploration; evaluate selection independently later."""
    baseline = rows['C_base']
    gates = {key: correction_gate(value, baseline) for key, value in rows.items()
             if key in ('C1a', 'C1b', 'C2', 'C3', 'C4')}
    accepted = [key for key, gate in gates.items() if gate['keep']]
    euro = [key for key in accepted if key in ('C1a', 'C1b')]
    if len(euro) == 2:
        winner = max(euro, key=lambda key: (rows[key]['window_pr_auc'], rows[key]['patient_pr_auc']))
        accepted = [key for key in accepted if key not in euro or key == winner]
    return ('+'.join(accepted) if accepted else 'C_base'), gates
