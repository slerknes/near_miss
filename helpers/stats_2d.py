import numpy as np
from scipy import stats
from mne.stats import permutation_cluster_test, f_mway_rm, combine_adjacency, spatio_temporal_cluster_1samp_test
from mne.stats.parametric import f_mway_rm
from collections import defaultdict
from scipy.sparse import csr_matrix
from mne.stats import permutation_cluster_test, f_mway_rm, f_threshold_mway_rm

np.random.seed(42)

def _get_sig_clusters(clu, alpha):
    F_obs, clusters, cluster_p_values, H0 = clu
    sig_clusters = []
    for ci, pval in enumerate(cluster_p_values):
        sig_clusters.append({'index': ci, 'mask': clusters[ci], 'p_value': float(pval)})
    return sig_clusters

def get_sig_clusters(clu, alpha):
    F_obs, clusters, cluster_p_values, H0 = clu
    sig_cluster_inds = np.where(cluster_p_values < alpha)[0]
    sig_clusters = [cluster for ci, cluster in enumerate(clusters)
                    if ci in sig_cluster_inds]
    return sig_clusters

def _grid_adjacency(n_rows, n_cols):
    N = n_rows * n_cols
    indptr, indices, data = [0], [], []

    def lin(r, c): return r * n_cols + c

    for r in range(n_rows):
        for c in range(n_cols):
            nbrs = []
            if r > 0:         nbrs.append(lin(r - 1, c))
            if r < n_rows-1:  nbrs.append(lin(r + 1, c))
            if c > 0:         nbrs.append(lin(r, c - 1))
            if c < n_cols-1:  nbrs.append(lin(r, c + 1))
            indices.extend(nbrs)
            data.extend([1] * len(nbrs))
            indptr.append(len(indices))
    return csr_matrix((data, indices, indptr), shape=(N, N))

def cluster_perm_condition_main_effect(
    data_list,
    ids,
    alpha,
    min_tp,
    max_tp,
    n_permutations,
    n_jobs=1,
):
    shapes = [np.asarray(d).shape for d in data_list]
    n_obs, n_f, n_t = shapes[0]

    K = len(data_list)

    data_win = [np.asarray(d, dtype=float)[:, :, min_tp:max_tp] for d in data_list]
    n_obs, n_f, n_t_win = data_win[0].shape

    by_subj = defaultdict(list)
    for i, pid in enumerate(ids):
        by_subj[pid].append(i)
    subjects = list(by_subj.keys())
    n_subj = len(subjects)

    subj_maps = np.empty((n_subj, K, n_f, n_t_win), dtype=float)
    for s, pid in enumerate(subjects):
        rows = by_subj[pid]
        for k in range(K):
            subj_maps[s, k] = np.nanmean(data_win[k][rows], axis=0)
    subj_maps = np.nan_to_num(subj_maps, copy=False)

    adjacency = _grid_adjacency(n_f, n_t_win)

    arrays = [subj_maps[:, k].reshape(n_subj, -1) for k in range(K)]
    factor_levels = [K]

    f_thresh = f_threshold_mway_rm(
        n_subjects=n_subj,
        factor_levels=factor_levels,
        effects='A',
        pvalue=alpha,
    )

    def stat_fun(*arrs):
        X = np.stack(arrs, axis=1)
        res = f_mway_rm(X, factor_levels=factor_levels, effects='A', return_pvals=False)
        if isinstance(res, (list, tuple)):
            res = res[0]
        return np.asarray(res, float).ravel()

    T_obs, clusters, cluster_p_values, H0 = permutation_cluster_test(
        arrays,
        stat_fun=stat_fun,
        adjacency=adjacency,
        tail=1,
        threshold=f_thresh,
        n_permutations=n_permutations,
        verbose=True,
        n_jobs=n_jobs,
    )

    F_obs = T_obs.reshape(n_f, n_t_win)
    sig_clusters = _get_sig_clusters((F_obs, clusters, cluster_p_values, H0), alpha)

    return F_obs, sig_clusters, cluster_p_values, H0, f_thresh

def equalize_epochs(data_list, random_state=42):
    rng = np.random.RandomState(random_state)
    n_min = min(data.shape[0] for data in data_list)
    equalized_data = []
    for data in data_list:
        if data.shape[0] > n_min:
            indices = rng.choice(data.shape[0], n_min, replace=False)
            equalized_data.append(data[indices])
        else:
            equalized_data.append(data)
    return equalized_data

def get_sig_clusters(clu, alpha):
    F_obs, clusters, cluster_p_values, H0 = clu
    sig_cluster_inds = np.where(cluster_p_values < alpha)[0]
    sig_clusters = [cluster for ci, cluster in enumerate(clusters)
                    if ci in sig_cluster_inds]
    return sig_clusters

def cluster_test(data, factor_levels, effect, alpha, n_permutations, min_tp_tfr, max_tp_tfr, n_jobs=8, dim_adjust=False):
    def stat_fun(*args):
        X = np.stack(args, axis=1)
        return f_mway_rm(
            X,
            factor_levels=factor_levels,
            effects=effect,
            return_pvals=False,
        )[0]
    
    n_epo = data[0].shape[0]
    
    k = factor_levels[0]
    dfn = k - 1
    dfd = (n_epo - 1) * (k - 1)
    f_thresh = stats.f.ppf(1 - alpha, dfn, dfd)
    f_thresh = stats.f.ppf(0.95, dfn, dfd)
    
    if dim_adjust:
        exclude_mask = np.ones((data[0].shape[0], data[0].shape[1]), dtype=bool)
    else:
        exclude_mask = np.ones((data[0].shape[1], data[0].shape[2]), dtype=bool)
        exclude_mask[:, min_tp_tfr:max_tp_tfr] = False
    
    if dim_adjust:
        F_obs, clusters, cluster_p_values, H0 = permutation_cluster_test(
            data,
            n_jobs=n_jobs,
            threshold=f_thresh,
            tail=0,
            stat_fun=stat_fun,
            n_permutations=n_permutations,
            buffer_size=None,
            seed=42,
            verbose=10,
        )
    else:
        F_obs, clusters, cluster_p_values, H0 = permutation_cluster_test(
            data,
            n_jobs=n_jobs,
            threshold=f_thresh,
            tail=0,
            stat_fun=stat_fun,
            n_permutations=n_permutations,
            buffer_size=None,
            seed=42,
            exclude=exclude_mask,
            verbose=10,
        )

    sig_clusters = get_sig_clusters((F_obs, clusters, cluster_p_values, H0), alpha)
    
    return F_obs, clusters, cluster_p_values, H0, f_thresh

def cluster_based_comparison_2d(data_list, alpha, min_tp, max_tp, n_permutations, n_jobs=8, dim_adjust=False, ids=[]):
    if dim_adjust:
        equalized_data = data_list
    else:
        equalized_data = equalize_epochs(data_list, random_state=42)
    n_conditions = len(equalized_data)
    factor_levels = [n_conditions]
    
    F_obs, sig_clusters, cluster_p_values, H0, f_thresh = cluster_test(
        equalized_data,
        factor_levels=factor_levels,
        effect='A',
        alpha=alpha,
        n_permutations=n_permutations,
        min_tp_tfr=min_tp,
        max_tp_tfr=max_tp,
        n_jobs=n_jobs,
        dim_adjust=dim_adjust
    )
    
    return F_obs, sig_clusters, cluster_p_values, H0, f_thresh

def cluster_baseline_comparison_2d(
    data,
    times,
    alpha=0.05,
    baseline_window=(-8.0, -7.0),
    test_window=(-3.0, 1.5),
    n_permutations=1000,
    n_jobs=1,
    adjacency=None
):
    baseline_idx = np.where((times >= baseline_window[0]) &
                            (times <= baseline_window[1]))[0]
    test_idx     = np.where((times >= test_window[0]) &
                            (times <= test_window[1]))[0]

    baseline_mean = data[:, :, baseline_idx].mean(axis=2)

    data_tc = data[:, :, test_idx] - baseline_mean[:, :, np.newaxis]

    if adjacency is None:
        n_freqs  = data.shape[1]
        n_times  = data_tc.shape[2]
        adjacency = combine_adjacency(n_freqs, n_times)

    df       = data_tc.shape[0] - 1
    t_thresh = stats.distributions.t.ppf(1.0 - alpha/2.0, df)

    T_obs, clusters, cluster_p_values, H0 = spatio_temporal_cluster_1samp_test(
        data_tc,
        threshold=t_thresh,
        n_permutations=n_permutations,
        tail=0,
        adjacency=adjacency,
        n_jobs=n_jobs
    )

    return T_obs, clusters, cluster_p_values, H0, t_thresh, times[test_idx]