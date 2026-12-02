import sys
import os
import json
import argparse
import numpy as np
from scipy import signal, stats
from fractions import Fraction
from joblib import Parallel, delayed
from os.path import join
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score
from helpers.get_data import load_data
from helpers.config import get_data_dir
from helpers.get_electrode import get_electrodes_in_region

WINDOW = 20
STEP = 10
RANDOM_STATE = 0

TRAIN_CONDITIONS = ['hit', 'fm']
TEST_CONDITIONS = ['nmb', 'nma']

PARAM_GRID = [
    {
        'pca__n_components': [0.90, 0.95, 0.99],
        'clf': [LogisticRegression(
            solver='saga',
            max_iter=1000,
            class_weight='balanced',
            random_state=RANDOM_STATE
        )],
        'clf__penalty': ['l1', 'l2', 'elasticnet'],
        'clf__C': [0.01, 0.1, 1, 10],
        'clf__l1_ratio': [0.1, 0.5, 0.9],
    },

    {
        'pca__n_components': [0.90, 0.95, 0.99],
        'clf': [LinearDiscriminantAnalysis(solver='lsqr')],
        'clf__shrinkage': ['auto', 0.1, 0.5, 0.9],
    }
]

def get_target_num_samples(band):
    return 1001 if band in ['tfr'] else 5001

def resample_data(data, axis, target_samples):
    orig = data.shape[axis]
    if orig == target_samples:
        return data
    frac = Fraction(target_samples, orig).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    res = signal.resample_poly(data, up, down, axis=axis)
    if res.shape[axis] > target_samples:
        idx = [slice(None)] * res.ndim
        idx[axis] = slice(-target_samples, None)
        res = res[tuple(idx)]
    elif res.shape[axis] < target_samples:
        res = signal.resample(data, target_samples, axis=axis)
    return res

def build_pipe():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA()),
        ('clf', None),
    ])

def save_metadata(out_dir, band, centers):
    simple_grid = []
    for entry in PARAM_GRID:
        simple_entry = {k: v for k, v in entry.items() if k != 'clf'}
        simple_grid.append(simple_entry)

    meta = {
        'band': band,
        'cv': 'LeaveOneOut',
        'param_grid': simple_grid,
        'window': WINDOW,
        'step': STEP,
        'times': centers.tolist(),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(join(out_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

def get_electrode_list(pid, data_dir, regions):
    valid = []
    if regions is None:
        return valid
    for region in regions:
        sel = get_electrodes_in_region(
            region, laterality='both', ids=[pid], root=data_dir, loc_level='b'
        )
        els = sel.get(pid, [])
        valid += [e.lower() for e in els]
    return list(set(valid))

def load_and_balance(pid, band, conditions, data_dir, regions,
                     ts_start, ts_end, target_samples):
    mask = None
    load_band = band

    data, ch_names, _ = load_data(
        load_band, pid, conditions=conditions,
        data_dir=data_dir, get_times=True, baseline_correct=True
    )

    if regions is not None:
        valid_ch = get_electrode_list(pid, data_dir, regions)
        if not valid_ch:
            return None, None, None
        idxs = [i for i, ch in enumerate(ch_names) if ch.lower() in valid_ch]
        ch_names = [ch_names[i] for i in idxs]
        for cond in conditions:
            arr = data[cond][:, idxs, ...]
            if mask is not None:
                arr = arr[:, :, mask, :]
            data[cond] = arr

    arrs = []
    feat_names = None
    for cond in conditions:
        raw = data[cond]
        if 'tfr' in band:
            n_ep, n_ch, n_fq, _ = raw.shape
            X = raw.reshape(n_ep, n_ch * n_fq, -1)
            feat_names = [f'{ch}:{i}' for ch in ch_names for i in range(n_fq)]
        else:
            X = raw
            if feat_names is None:
                feat_names = ch_names

        X = resample_data(X, axis=2, target_samples=target_samples)
        X = X[:, :, ts_start:ts_end]
        arrs.append(X)

    n_min = min(a.shape[0] for a in arrs)
    rng = np.random.RandomState(RANDOM_STATE)
    X_all, y_all = [], []
    for cond, A in zip(conditions, arrs):
        if A.shape[0] > n_min:
            sel = rng.choice(A.shape[0], n_min, replace=False)
            A = A[sel]
        X_all.append(A)
        y_all += [cond] * A.shape[0]

    X3d = np.vstack(X_all)
    y = np.array(y_all)

    for e in range(X3d.shape[0]):
        X3d[e] = stats.zscore(X3d[e], axis=1)

    return X3d, y, feat_names

def define_windows(n_times, times_array):
    starts = np.arange(0, n_times - WINDOW + 1, STEP)
    centers = [times_array[s + WINDOW//2] for s in starts]
    return starts, centers

def decode_subject(pid, band, regions, TIMES,
                   TS_START, TS_END, OUT_DIR):
    X3d_test_cats, y_test_cats, _ = load_and_balance(
        pid, band, TEST_CONDITIONS, DATA_DIR, regions,
        TS_START, TS_END, TARGET_SAMPLES
    )
    if X3d_test_cats is None:
        return

    X3d, y, feature_names = load_and_balance(
        pid, band, TRAIN_CONDITIONS, DATA_DIR, regions,
        TS_START, TS_END, TARGET_SAMPLES
    )
    n_times = X3d.shape[2]
    starts, centers = define_windows(n_times, TIMES)

    splits = list(LeaveOneOut().split(X3d, y))
    subj_dir = join(OUT_DIR, f'subject_{pid}')
    os.makedirs(subj_dir, exist_ok=True)
    np.save(join(subj_dir, 'times.npy'), np.array(centers))

    def one_fold(fold_idx, train_idx, test_idx):
        inner_cv = StratifiedKFold(n_splits=3,
                                   shuffle=True,
                                   random_state=RANDOM_STATE + fold_idx)

        best = {'score': -np.inf}
        Xtr = X3d[train_idx]
        ytr = y[train_idx]
        for s in starts:
            Xwin = Xtr[:, :, s:s+WINDOW].mean(axis=2)
            gs = GridSearchCV(build_pipe(), PARAM_GRID,
                              cv=inner_cv, scoring='accuracy',
                              n_jobs=1, refit=True)
            gs.fit(Xwin, ytr)
            if gs.best_score_ > best['score']:
                best = {
                    'score': gs.best_score_,
                    'estimator': gs.best_estimator_,
                    'start': s
                }

        base_pipe = best['estimator']
        n_tps = len(starts)
        M_real = np.zeros((n_tps, n_tps))
        M_perm = np.zeros((n_tps, n_tps))
        M_cond_real = {c: np.zeros((n_tps, n_tps)) for c in TEST_CONDITIONS}
        M_cond_perm = {c: np.zeros((n_tps, n_tps)) for c in TEST_CONDITIONS}
        wts = []

        for i, s in enumerate(starts):
            X_tr = Xtr[:, :, s:s+WINDOW].mean(axis=2)
            clf_real = clone(base_pipe).fit(X_tr, ytr)
            clf_perm = clone(base_pipe).fit(
                X_tr,
                np.random.RandomState(RANDOM_STATE+fold_idx).permutation(ytr)
            )

            wts.append(clf_real.named_steps['clf'].coef_.squeeze())

            for j, s_test in enumerate(starts):
                X_te = X3d[test_idx, :, s_test:s_test+WINDOW].mean(axis=2)
                M_real[i, j] = accuracy_score(y[test_idx], clf_real.predict(X_te))
                M_perm[i, j] = accuracy_score(y[test_idx], clf_perm.predict(X_te))
                for cond in TEST_CONDITIONS:
                    idxs = np.where(y_test_cats == cond)[0]
                    X_cat = X3d_test_cats[idxs, :, s_test:s_test+WINDOW].mean(axis=2)
                    M_cond_real[cond][i, j] = accuracy_score(
                        [TRAIN_CONDITIONS[0]] * len(idxs),
                        clf_real.predict(X_cat)
                    )
                    M_cond_perm[cond][i, j] = accuracy_score(
                        [TRAIN_CONDITIONS[0]] * len(idxs),
                        clf_perm.predict(X_cat)
                    )

        np.save(join(subj_dir, f'acc_real_fold{fold_idx}.npy'), M_real)
        np.save(join(subj_dir, f'acc_perm_fold{fold_idx}.npy'), M_perm)
        for cond in TEST_CONDITIONS:
            np.save(join(subj_dir, f'acc_real_{cond}_fold{fold_idx}.npy'), M_cond_real[cond])
            np.save(join(subj_dir, f'acc_perm_{cond}_fold{fold_idx}.npy'), M_cond_perm[cond])
        return M_real, M_perm, wts, M_cond_real, M_cond_perm

    outs = Parallel(n_jobs=4)(
        delayed(one_fold)(i, tr, te)
        for i, (tr, te) in enumerate(splits)
    )

    acc_real = np.stack([o[0] for o in outs]).mean(0)
    acc_perm = np.stack([o[1] for o in outs]).mean(0)
    np.save(join(subj_dir, 'acc_real.npy'), acc_real)
    np.save(join(subj_dir, 'acc_perm.npy'), acc_perm)

    for cond in TEST_CONDITIONS:
        real_c = np.stack([o[3][cond] for o in outs]).mean(0)
        perm_c = np.stack([o[4][cond] for o in outs]).mean(0)
        np.save(join(subj_dir, f'acc_real_{cond}.npy'), real_c)
        np.save(join(subj_dir, f'acc_perm_{cond}.npy'), perm_c)

    np.save(join(subj_dir, 'feature_names.npy'), np.array(feature_names))

def parse_args():
    p = argparse.ArgumentParser(description='temproal generalization decoding')
    p.add_argument('--band', choices=['delta','hfa','tfr'], required=True)
    p.add_argument('--pid', required=True)
    p.add_argument('--region', required=True)
    return p.parse_args()

if __name__ == '__main__':
    args = parse_args()

    region_str = args.region.replace('_', ' ')
    regions = [region_str]

    DATA_DIR = get_data_dir()
    TARGET_SAMPLES = get_target_num_samples(args.band)
    FULL_TIMES = np.linspace(-8, 2, TARGET_SAMPLES)
    TIME_WINDOW = (-3, 1.5)
    TS_START = np.argmin(np.abs(FULL_TIMES - TIME_WINDOW[0]))
    TS_END = np.argmin(np.abs(FULL_TIMES - TIME_WINDOW[1])) + 1
    TIMES = FULL_TIMES[TS_START:TS_END]

    BASE_OUT = 'results/decoding'
    OUT_DIR = join(BASE_OUT, args.band, 'single_subject', region_str)

    starts  = np.arange(0, len(TIMES) - WINDOW + 1, STEP)
    centers = np.array([TIMES[s + WINDOW//2] for s in starts])
    save_metadata(OUT_DIR, args.band, centers)

    try:
        decode_subject(
            args.pid, args.band, regions,
            TIMES, TS_START, TS_END, OUT_DIR
        )
    except Exception:
        sys.exit(1)