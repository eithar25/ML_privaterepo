"""Booking-lifetime evidence and diagnostic-only removal studies for H2."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             mean_absolute_error, r2_score, roc_auc_score, silhouette_score)
from sklearn.pipeline import Pipeline

from src.common import save_fig, save_table
from src.features.builders import feature_lists, source_lineage
from src.preprocessing.pipelines import make_preprocessor

TASKS = ('classification', 'regression', 'clustering')
CREATION = {
    'LeadTime', 'ArrivalDateYear', 'ArrivalDateMonth', 'ArrivalDateWeekNumber',
    'ArrivalDateDayOfMonth', 'StaysInWeekendNights', 'StaysInWeekNights', 'Adults',
    'Children', 'Babies', 'Meal', 'Country', 'MarketSegment', 'DistributionChannel',
    'IsRepeatedGuest', 'PreviousCancellations', 'PreviousBookingsNotCanceled',
    'ReservedRoomType', 'DepositType', 'Agent', 'Company', 'CustomerType',
}
LIFETIME = {'BookingChanges', 'DaysInWaitingList', 'TotalOfSpecialRequests', 'ADR',
            'RequiredCarParkingSpaces'}
OUTCOME = {'IsCanceled', 'AssignedRoomType', 'ReservationStatus', 'ReservationStatusDate'}
WATCH = {
    'DepositType': 'Strong booking-policy signal; verify the stored code predates cancellation or any later payment decision.',
    'PreviousCancellations': 'Raw counter is inconsistent for some non-repeat guests; even repaired history needs point-in-time verification.',
    'PreviousBookingsNotCanceled': 'Historical aggregate; verify it uses only earlier bookings and outcomes known then.',
    'IsRepeatedGuest': 'May be known at booking from prior history, but verify snapshot semantics.',
    'ADR': 'Stored revenue per night can change after quote. Use only a verified quote snapshot as a booking-time feature.',
    'DaysInWaitingList': 'Final wait duration is available at confirmation, not necessarily when the request is created or priced.',
    'StaysInWeekendNights': 'Planned stay can be known at booking, but recorded last value can reflect amendments.',
    'StaysInWeekNights': 'Planned stay can be known at booking, but recorded last value can reflect amendments.',
    'RequiredCarParkingSpaces': 'Request can exist early; the supplied values look outcome-dependent. Timing not verified.',
    'AssignedRoomType': 'Final assigned room, not the originally reserved room; not guaranteed before quote/creation.',
    'ReservationStatus': 'Final outcome; Check-Out versus Canceled/No-Show reveals IsCanceled.',
    'ReservationStatusDate': 'Final status timestamp; unavailable before the outcome.',
    'IsCanceled': 'Final label for classification; unavailable for quote-time regression and booking-time clustering.',
}
# Quarantined probes, compared on fixed rows. A task's own target is always removed before fitting.
PROBES = ('ReservationStatus', 'StatusDaysFromArrival', 'AssignedRoomType', 'RoomMismatch',
          'RequiredCarParkingSpaces', 'BookingChanges', 'TotalOfSpecialRequests',
          'PreviousCancellations', 'IsCanceled', 'ADR', 'DaysInWaitingList', 'DepositType')


def add_diagnostics(frame):
    """Returns a separate evidence frame, never passed to project feature construction."""
    out = frame.copy()
    out['RoomMismatch'] = out.ReservedRoomType.ne(out.AssignedRoomType).astype(int)
    out['StatusDaysFromArrival'] = (out.StatusDate - out.ArrivalDate).dt.days
    out['LifeDays'] = np.where(out.IsCanceled.eq(1), out.LeadTime + out.StatusDaysFromArrival, out.LeadTime)
    return out


def lifecycle(ctx, cfg):
    groups = {'Creation/quote (intended)': CREATION, 'During booking / snapshot uncertain': LIFETIME,
              'Outcome / final snapshot': OUTCOME}
    assert set.union(*groups.values()) == set(ctx.source_cols)
    assert sum(map(len, groups.values())) == len(ctx.source_cols)
    graph = cfg['derived_features']
    rows = []
    for col in ctx.source_cols:
        # This table is a map of the booking lifetime plus where the column currently sits in each task.
        # It states no verdict: the verdicts are re-derived in src/leakage/independent.py.
        row = {'column': col, 'lifecycle': next(stage for stage, cols in groups.items() if col in cols),
               'evidence_table': 'outputs/tables/evidence_verdict_summary.csv',
               'explanation': WATCH.get(col, 'Expected booking-time value; H2 does not provide version histories.')}
        for task in TASKS:
            defaults = sum(feature_lists(cfg, task), [])
            via = [c for c in defaults if c != col and col in source_lineage(graph, c)]
            target = cfg['tasks'][task]['target']
            row[task] = ('target only' if col == target else 'feature' if col in defaults else
                         f'derived only: {", ".join(via)}' if via else 'not selected')
        rows.append(row)
    save_table(pd.DataFrame(rows), cfg, 'investigation_lifecycle', index=False)


def _plot_bars(frame, col, ax):
    vals = frame[col].astype(str)
    ct = pd.crosstab(vals, frame.IsCanceled).reindex(columns=[0, 1], fill_value=0)
    ct = ct.loc[ct.sum(axis=1).nlargest(7).index]
    ct[1].div(ct.sum(axis=1)).plot.bar(ax=ax, color='#256f8f', rot=22)
    ax.set(xlabel='', ylabel='Cancellation rate', title=col, ylim=(0, 1.16))
    for i, n in enumerate(ct.sum(axis=1)):
        ax.text(i, ct[1].iloc[i] / n + .025, f'n={n:,}', ha='center', fontsize=8)


def evidence(ctx, cfg):
    """Outcome-stratified visuals only; diagnostic variables are not real-time inputs."""
    sp = ctx.splits['classification']
    d = add_diagnostics(pd.concat([sp.train.assign(split='Train'), sp.val.assign(split='Validation')]))
    d['life_band'] = pd.cut(d.LifeDays, [-1, 0, 7, 30, 90, 180, np.inf],
                            labels=['0', '1-7', '8-30', '31-90', '91-180', '181+'])
    d['half_year'] = d.ArrivalDate.dt.year.astype(str) + ' H' + (1 + d.ArrivalDate.dt.month.gt(6).astype(int)).astype(str)
    tab = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8), layout='constrained')
    for col, ax in zip(('BookingChanges', 'TotalOfSpecialRequests', 'DaysInWaitingList',
                        'RequiredCarParkingSpaces', 'PreviousCancellations', 'RoomMismatch'), axes.flat):
        t = (d.assign(positive=d[col].gt(0)).groupby(['life_band', 'IsCanceled'], observed=True)
             .positive.agg(n='size', share_positive='mean').reset_index())
        tab.append(t.assign(feature=col))
        for label, color in [(0, '#256f8f'), (1, '#bf552f')]:
            g = t[t.IsCanceled.eq(label)].set_index('life_band').reindex(d['life_band'].cat.categories)
            ax.plot(g.index, g.share_positive, 'o-', color=color,
                    label='Canceled' if label else 'Not canceled')
        ax.set(title=col, xlabel='Estimated days since creation', ylabel='Share > 0', ylim=(-.025, 1.025))
    axes[0, 0].legend(loc='best', fontsize=8)
    fig.suptitle('Booking-age profiles | train + validation | age uses post-outcome data, for audit only')
    save_fig(fig, cfg, 'investigation_booking_age')
    save_table(pd.concat(tab), cfg, 'investigation_booking_age', index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), layout='constrained')
    d['ParkingRequested'] = d.RequiredCarParkingSpaces.gt(0).map({True: 'Positive', False: 'Zero'})
    d['RoomChanged'] = d.RoomMismatch.map({1: 'Different', 0: 'Same'})
    for col, ax in zip(('ReservationStatus', 'DepositType', 'ParkingRequested', 'RoomChanged'), axes.flat):
        _plot_bars(d, col, ax)
    fig.suptitle('Outcome and proxy checks | train + validation')
    save_fig(fig, cfg, 'investigation_outcome_proxies')
    tabs = []
    for col in ('ReservationStatus', 'DepositType', 'ParkingRequested', 'RoomChanged'):
        tabs.append(d.groupby(['split', col], dropna=False).IsCanceled.agg(rows='size', cancel_rate='mean')
                    .reset_index().rename(columns={col: 'value'}).assign(feature=col))
    save_table(pd.concat(tabs), cfg, 'investigation_outcome_proxies', index=False)

    d['RawHistory'] = np.select([d.PreviousCancellations.eq(0), d.IsRepeatedGuest.eq(1)],
                               ['No prior cancels', 'Positive, repeat'], default='Positive, not repeat')
    stability = []
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), layout='constrained')
    for col, ax in zip(('RawHistory', 'DepositType'), axes):
        t = d.groupby(['half_year', col]).IsCanceled.agg(rows='size', cancel_rate='mean').reset_index()
        stability.append(t.rename(columns={col: 'value'}).assign(feature=col))
        p = t.pivot(index='half_year', columns=col, values='cancel_rate')
        sizes = t.pivot(index='half_year', columns=col, values='rows')
        p.where(sizes >= 20).plot(marker='o', ax=ax, title=col, ylim=(-.025, 1.025))
        ax.set(xlabel='Arrival half year', ylabel='Cancellation rate'); ax.legend(fontsize=8)
    fig.suptitle('Proxy stability over time | groups with fewer than 20 rows omitted from chart')
    save_fig(fig, cfg, 'investigation_proxy_stability')
    save_table(pd.concat(stability), cfg, 'investigation_proxy_stability', index=False)

    comp = ['ADR', 'TotalNights', 'TotalOfSpecialRequests', 'DaysInWaitingList']
    amended = pd.concat([d.assign(cohort='All'), d[d.BookingChanges.eq(0)].assign(cohort='No recorded amendments')])
    t = amended.groupby(['cohort', 'IsCanceled'])[comp].agg(['mean', 'size'])
    t.columns = [f'{a}_{b}' for a, b in t.columns]
    save_table(t.reset_index(), cfg, 'investigation_no_amendments', index=False)
    # ADR is a different supervised target. The unchanged cohort is a selected subset, not proof of timing.
    sp = ctx.splits['regression']
    r = add_diagnostics(pd.concat([sp.train, sp.val]))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8), layout='constrained')
    comp = ['IsCanceled', 'ReservationStatus', 'RoomMismatch', 'BookingChanges', 'TotalOfSpecialRequests', 'DepositType']
    tabs = []
    for col, ax in zip(comp, axes.flat):
        group = r[col].clip(upper=3) if col in ('BookingChanges', 'TotalOfSpecialRequests') else r[col]
        t = r.groupby(group).ADR.agg(rows='size', mean='mean', median='median',
                                     p25=lambda x: x.quantile(.25), p75=lambda x: x.quantile(.75)).reset_index()
        tabs.append(t.rename(columns={col: 'value'}).assign(feature=col))
        draw = t[t.rows >= 20]
        ax.errorbar(np.arange(len(draw)), draw['median'],
                    yerr=[draw['median'] - draw.p25, draw.p75 - draw['median']], fmt='o', capsize=4)
        ax.set_xticks(np.arange(len(draw)), [f'{i}+\nn={n:,}' if i == 3 and col in ('BookingChanges', 'TotalOfSpecialRequests')
                                            else f'{i}\nn={n:,}' for i, n in zip(draw[col], draw.rows)], fontsize=8)
        ax.set(title=col, ylabel='ADR median and interquartile range')
    fig.suptitle('ADR target by candidate feature | regression train + validation | minimum 20 rows per group')
    save_fig(fig, cfg, 'investigation_adr_proxies')
    save_table(pd.concat(tabs), cfg, 'investigation_adr_proxies', index=False)
    save_table(d.groupby('split').LifeDays.agg(rows='size', min_days='min', negative_days=lambda x: x.lt(0).sum()).reset_index(),
               cfg, 'investigation_age_quality', index=False)


def _split_sample(frame, cap, seed):
    return frame if len(frame) <= cap else frame.sample(cap, random_state=seed).sort_index()


def _safe_reference(cfg, task):
    """Sensitivity reference = the task's evidence-based feature list (config), with nothing hand-picked on top."""
    return feature_lists(cfg, task)


def _group_importance(pre, model, num, cat):
    """Sum impurity decreases over all one-hot columns belonging to each input."""
    imp = model.feature_importances_
    groups = {}
    if num:
        names = pre.named_transformers_['num'].get_feature_names_out(num)
        groups.update(dict(zip(names, imp[pre.output_indices_['num']])))
    if cat:
        enc = pre.named_transformers_['cat']
        scores = imp[pre.output_indices_['cat']]
        pos = 0
        for c, cats, rare in zip(cat, enc.categories_, enc.infrequent_categories_):
            width = len(cats) - (len(rare) - 1 if rare is not None else 0)
            groups[c] = scores[pos:pos + width].sum()
            pos += width
        if pos != len(scores):
            raise ValueError('One-hot importance width did not match fitted encoder')
    return pd.Series({c: groups.get(c, 0.) for c in num + cat}, dtype=float).sort_values(ascending=False, kind='stable')


def forest_audit(ctx, cfg, task, quick, rounds, threshold):
    sp = ctx.splits[task]
    seed = cfg['project']['seed']
    tr = add_diagnostics(_split_sample(sp.train, 4500 if quick else len(sp.train), seed))
    va = add_diagnostics(_split_sample(sp.val, 2000 if quick else len(sp.val), seed))
    tgt = cfg['tasks'][task]['target']
    is_cls = task == 'classification'
    y_tr, y_va = tr[tgt], va[tgt]
    rng = np.random.default_rng(seed)
    perm_frame = _split_sample(va, 2200, seed + 1)
    permutations = [rng.permutation(len(perm_frame)) for _ in range(2 if quick else 3)]
    trees = 30 if quick else 64
    kw = dict(n_estimators=trees, max_depth=11, min_samples_leaf=8, max_features=.65, random_state=seed, n_jobs=2)
    observed = []
    ranks = []

    def fit(label, n, c, iteration=None):
        cols = n + c
        if tgt in cols:
            raise ValueError('The task target is not allowed as an input, even in diagnostic RF runs')
        # No task target encoding. Some excluded variables intentionally enter only this local diagnostic.
        pipe = Pipeline([('pre', make_preprocessor(n, c, cfg, scale=False)),
                         ('forest', RandomForestClassifier(**kw) if is_cls else RandomForestRegressor(**kw))])
        pipe.fit(tr[cols], y_tr)
        X = va[cols]

        def score(features, y):
            if is_cls:
                p = pipe.predict_proba(features)[:, 1]
                return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p))
            p = pipe.predict(features)
            return dict(r2=r2_score(y, p), mae=mean_absolute_error(y, p))

        base = score(X, y_va)
        held = perm_frame[cols]
        held_y = perm_frame[tgt]
        held_score = score(held, held_y)
        primary = 'roc_auc' if is_cls else 'r2'
        im = _group_importance(pipe['pre'], pipe['forest'], n, c)
        for i, (col, importance) in enumerate(im.items(), start=1):
            drop = np.nan
            if i <= 8:
                perm = held.copy()
                diffs = []
                for perm_idx in permutations:
                    perm[col] = held[col].to_numpy()[perm_idx]
                    diffs.append(held_score[primary] - score(perm, held_y)[primary])
                drop = float(np.mean(diffs))
            ranks.append(dict(run=label, rank=i, feature=col, impurity_share=importance,
                              validation_permutation_metric=primary, validation_permutation_rows=len(held),
                              validation_permutation_drop=drop))
        first = im.index[0]
        next_drop = first if iteration is not None and iteration < rounds and len(cols) > 1 and im.iloc[0] >= threshold else ''
        observed.append(dict(run=label, n_train=len(tr), n_validation=len(va), n_features=len(cols),
                             top_feature=first, top_impurity_share=im.iloc[0], drop_before_next=next_drop,
                             **base))
        return next_drop

    default = feature_lists(cfg, task)
    safe = _safe_reference(cfg, task)
    fit('project_default', *default)
    fit('conservative_reference', *safe)
    probes = [c for c in ctx.source_cols if c != tgt and c not in sum(safe, [])]
    is_numeric = lambda c: pd.api.types.is_numeric_dtype(tr[c]) and c not in ('IsCanceled',)
    num, cat = [*safe[0], *(c for c in probes if is_numeric(c))], [*safe[1], *(c for c in probes if not is_numeric(c))]
    for i in range(rounds + 1):
        col = fit(f'quarantine_round_{i}', num, cat, i)
        if not col:
            break
        num, cat = [c for c in num if c != col], [c for c in cat if c != col]
    results = pd.DataFrame(observed)
    ranking = pd.DataFrame(ranks)
    save_table(results, cfg, f'investigation_rf_scores_{task}', index=False)
    save_table(ranking, cfg, f'investigation_rf_ranks_{task}', index=False)
    draw = ranking[ranking['run'].str.startswith('quarantine') & (ranking['rank'] <= 4)].copy()
    fig, axes = plt.subplots(1, draw['run'].nunique(), figsize=(3.35 * draw['run'].nunique(), 4.2),
                             squeeze=False, layout='constrained')
    for ax, (label, part) in zip(axes.flat, draw.groupby('run', sort=False)):
        ax.barh(np.arange(len(part)), part.impurity_share, color='#276e87')
        ax.set_yticks(np.arange(len(part)), part.feature, fontsize=8)
        ax.invert_yaxis(); ax.set(xlim=(0, 1), title=label.replace('quarantine_round_', 'Round '), xlabel='Impurity share')
        ax.axvline(threshold, ls='--', lw=1, color='#bf552f')
    fig.suptitle(f'Random Forest drop and refit | {task} | audit only')
    save_fig(fig, cfg, f'investigation_rf_peeling_{task}')
    print(f'  [investigation] {task}: {len(observed)} RF models; top diagnostic feature = {observed[2]["top_feature"]}', flush=True)


def cluster_audit(ctx, cfg, quick):
    """Compare fixed-k cluster assignments without a supervised target."""
    seed = cfg['project']['seed']
    d = add_diagnostics(ctx.d[ctx.d.ArrivalDate < pd.Timestamp(cfg['split']['test_start'])])
    d = _split_sample(d, 2500 if quick else 8000, seed)
    default = feature_lists(cfg, 'clustering')
    safe = _safe_reference(cfg, 'clustering')
    k = cfg['tasks']['clustering']['baseline_k']
    settings = [('conservative_reference', *safe), ('project_default', *default)]
    for col in ctx.source_cols:
        if col in sum(safe, []) or col in ('IsCanceled',):
            continue
        numeric = pd.api.types.is_numeric_dtype(d[col])
        settings.append((col, safe[0] + ([col] if numeric else []), safe[1] + ([] if numeric else [col])))
    baseline = None
    out = []
    for label, n, c in settings:
        # No label is ever passed as y. The outcome-bearing columns in the named
        # stress case are deliberate contaminated inputs, never production features.
        X = make_preprocessor(n, c, cfg, scale=True).fit_transform(d[n + c])
        m = KMeans(n_clusters=k, n_init=8, random_state=seed).fit(X)
        counts = np.bincount(m.labels_)
        if baseline is None:
            baseline = m.labels_.copy()
        out.append(dict(run=label, rows=len(d), k=k, min_cluster_share=counts.min() / len(d),
                        silhouette=silhouette_score(X, m.labels_, sample_size=min(1800, len(d)), random_state=seed),
                        adjusted_rand_vs_reference=adjusted_rand_score(baseline, m.labels_)))
    t = pd.DataFrame(out)
    save_table(t, cfg, 'investigation_cluster_sensitivity', index=False)
    fig, ax = plt.subplots(figsize=(12, 5), layout='constrained')
    labels = t.run.tolist()
    ax.barh(labels, t.adjusted_rand_vs_reference, color='#276e87'); ax.invert_yaxis()
    ax.set(title='Clustering sensitivity | same pre-test rows, fixed k, no supervised target',
           xlabel='Adjusted Rand index vs. conservative reference (1 = same assignment)', xlim=(-.1, 1.05))
    save_fig(fig, cfg, 'investigation_cluster_sensitivity')


def run_investigation(ctx, cfg, quick=False, rounds=4, threshold=.20):
    if rounds < 0 or not 0 < threshold <= 1:
        raise ValueError('RF rounds must be nonnegative and RF threshold must be in (0, 1]')
    from src.leakage.independent import run_independent
    run_independent(ctx, cfg, quick=quick)     # independent verdict for every column, before any config claim
    lifecycle(ctx, cfg)
    evidence(ctx, cfg)
    for task in ('classification', 'regression'):
        forest_audit(ctx, cfg, task, quick, rounds, threshold)
    cluster_audit(ctx, cfg, quick)
