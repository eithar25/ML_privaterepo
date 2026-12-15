import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.common import load_config
from src.features.builders import assert_no_forbidden
from src.leakage.investigation import CREATION, LIFETIME, OUTCOME, _group_importance, add_diagnostics
from src.data.loader import SOURCE_COLUMNS
from src.preprocessing.pipelines import make_preprocessor


def test_every_source_has_exactly_one_lifecycle_stage():
    assert CREATION | LIFETIME | OUTCOME == set(SOURCE_COLUMNS)
    assert len(CREATION) + len(LIFETIME) + len(OUTCOME) == len(SOURCE_COLUMNS)


@pytest.mark.parametrize('task', ['classification', 'regression', 'clustering'])
@pytest.mark.parametrize('column', ['StatusDaysFromArrival', 'RoomMismatch', 'LifeDays', 'PreviousCancellations',
                                   'PreviousCancellationsAdj', 'is_duplicate'])
def test_guard_blocks_nested_diagnostic_dependencies(task, column):
    cfg = copy.deepcopy(load_config())
    cfg['derived_features'].update(intermediate=[column], alias=['intermediate'])
    with pytest.raises(ValueError, match='Leakage guard'):
        assert_no_forbidden(cfg, task, ['alias'], allow_unverified=True)
    with pytest.raises(ValueError, match='Leakage guard'):
        assert_no_forbidden(cfg, task, ['PreviousCancellationsAdj'])


def test_audit_helpers_do_not_mutate_input_and_follow_life_formula():
    dates = pd.to_datetime(['2017-01-03', '2017-01-03'])
    d = pd.DataFrame(dict(ReservedRoomType=['A','A'], AssignedRoomType=['B','A'],
                          ArrivalDate=dates, StatusDate=pd.to_datetime(['2017-01-04','2017-01-01']),
                          IsCanceled=[0, 1], LeadTime=[5, 5]))
    diag = add_diagnostics(d)
    assert diag.LifeDays.tolist() == [5, 3]
    assert diag.RoomMismatch.tolist() == [1, 0]
    assert 'LifeDays' not in d


def test_rf_importance_pooling_preserves_total_and_feature_names():
    cfg = load_config()
    cfg['preprocessing']['min_category_frequency'] = 5
    X = pd.DataFrame({'one_hot': list('A' * 30 + 'B' * 30 + 'XYZ'),
                      'other': ['yes', 'no', 'yes'] * 21, 'number': np.arange(63)})
    num, cat = ['number'], ['one_hot', 'other']
    pre = make_preprocessor(num, cat, cfg, False).fit(X)
    rf = RandomForestClassifier(n_estimators=15, random_state=42).fit(pre.transform(X), [0, 1, 1] * 21)
    scores = _group_importance(pre, rf, num, cat)
    assert set(scores.index) == set(num + cat)
    assert scores.sum() == pytest.approx(rf.feature_importances_.sum())
    assert (scores >= 0).all()
