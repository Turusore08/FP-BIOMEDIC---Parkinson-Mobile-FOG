from src.stage3_selection import correction_gate, select_correction


def metrics(win=.8, patient=.6, episode=.5, fa=50., specificity=.99):
    return dict(window_pr_auc=win, patient_pr_auc=patient, episode_f1=episode,
                false_alarm_per_hour=fa, fog_free_specificity=specificity)


def test_gate_requires_all_three_conditions_and_accepts_fa_reduction():
    base = metrics()
    assert correction_gate(metrics(win=.81, episode=.50, fa=44.), base)['keep']
    assert not correction_gate(metrics(win=.81, episode=.50, fa=46.), base)['keep']
    assert not correction_gate(metrics(win=.81, episode=.51, specificity=.98), base)['keep']
    assert not correction_gate(metrics(win=.81, patient=.59, episode=.51), base)['keep']


def test_selection_uses_at_most_one_one_euro_preset():
    chosen, gates = select_correction({'C_base': metrics(),
        'C1a': metrics(win=.81, episode=.51), 'C1b': metrics(win=.82, episode=.51),
        'C2': metrics(win=.81, episode=.51), 'C3': metrics()})
    assert chosen == 'C1b+C2'
    assert not gates['C3']['keep']
