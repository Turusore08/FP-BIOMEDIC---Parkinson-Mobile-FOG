from collections import Counter
from src.data_loader import split_inner_subjects
from src.stage3_nested import inner_oof_groups


def test_four_inner_oof_folds_exclude_outer_and_never_share_patients():
    ids = list(range(1, 34))
    labels = {sid: int(sid <= 23) for sid in ids}
    outer = 1
    groups = inner_oof_groups(ids, labels, outer, seed=42)
    held_counts = Counter()
    for number, (training, held) in enumerate(groups):
        assert outer not in training and outer not in held
        assert not set(training) & set(held)
        fit, val = split_inner_subjects(training, labels, test_subject_id=outer, seed=number)
        assert not set(fit) & set(val)
        assert not set(held) & (set(fit) | set(val))
        held_counts.update(held)
    assert held_counts == Counter({sid: 1 for sid in ids if sid != outer})
