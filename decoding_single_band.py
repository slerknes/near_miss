import os
import csv
import argparse

import numpy as np
import matplotlib.pyplot as plt

from os.path import join, exists, isdir
from scipy.stats import ttest_rel
from scipy.ndimage import gaussian_filter

import decoding

from helpers.config import get_data_dir, get_participant_ids
from helpers.get_electrode import get_electrodes_in_region
from helpers.stats_2d import cluster_based_comparison_2d

BANDS = ['delta', 'hfa']
REGION = 'ofc'

BASE_OUT = 'results/decoding_single_band'
GROUP_DIR = join(BASE_OUT, 'group_results')

TARGET_SAMPLES = 1001
WINDOW = 20
STEP = 10
TIME_WINDOW = (-3, 1.5)

ALPHA = 0.05
N_PERMUTATIONS = 1000
POST_WINDOW = (0.0, 1.4 + 1e-6)

BAND_NAMES = {'delta': 'Delta', 'hfa': 'HFA'}

def get_eligible_pids():
    data_dir = get_data_dir()
    all_pids = get_participant_ids()
    elec_map = get_electrodes_in_region(REGION, ids=all_pids, root=data_dir, loc_level='b')
    return [pid for pid, eles in elec_map.items()]

def get_subject_dir(band, pid):
    return join(BASE_OUT, band, 'single_subject', REGION, f'subject_{pid}')

def setup_decoder():
    decoding.WINDOW = WINDOW
    decoding.STEP = STEP
    decoding.TARGET_SAMPLES = TARGET_SAMPLES
    decoding.DATA_DIR = get_data_dir()
    full_times = np.linspace(-8, 2, TARGET_SAMPLES)
    ts_start = int(np.argmin(np.abs(full_times - TIME_WINDOW[0])))
    ts_end = int(np.argmin(np.abs(full_times - TIME_WINDOW[1]))) + 1
    return full_times[ts_start:ts_end], ts_start, ts_end

def decode_participant(pid, band):
    if exists(join(get_subject_dir(band, pid), 'acc_real.npy')):
        return
    times, ts_start, ts_end = setup_decoder()
    out_dir = join(BASE_OUT, band, 'single_subject', REGION)
    decoding.decode_subject(pid, band, [REGION], times, ts_start, ts_end, out_dir)

def get_decoded_pids(band):
    band_dir = join(BASE_OUT, band, 'single_subject', REGION)
    if not isdir(band_dir):
        return []
    pids = [d[len('subject_'):] for d in sorted(os.listdir(band_dir)) if d.startswith('subject_')]
    return [pid for pid in pids if exists(join(get_subject_dir(band, pid), 'acc_real.npy'))]

def load_band(band, pids, sigma):
    acc_list_real, acc_list_perm = [], []
    for pid in pids:
        subj_dir = get_subject_dir(band, pid)
        acc_real = np.load(join(subj_dir, 'acc_real.npy'))
        acc_perm = np.load(join(subj_dir, 'acc_perm.npy'))
        if sigma:
            acc_real = gaussian_filter(acc_real, sigma=(sigma, sigma))
            acc_perm = gaussian_filter(acc_perm, sigma=(sigma, sigma))
        acc_list_real.append(acc_real)
        acc_list_perm.append(acc_perm)
    times = np.load(join(get_subject_dir(band, pids[0]), 'times.npy'))
    return np.array(acc_list_real), np.array(acc_list_perm), times

def get_sig_clusters(clusters, p_values, shape):
    sig_mask = np.zeros(shape, bool)
    sig_clusters = []
    for cluster, p in zip(clusters, np.asarray(p_values).ravel()):
        if p < ALPHA:
            cluster_mask = np.zeros(shape, bool)
            cluster_mask[cluster] = True
            sig_mask |= cluster_mask
            sig_clusters.append((float(p), cluster_mask))
    return sig_mask, sig_clusters

def save_csv(records, out_fp):
    with open(out_fp, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

def plot_bands(data, sig_masks, times, n_subj, sigma):
    fig, axs = plt.subplots(1, len(BANDS), figsize=(5 * len(BANDS), 5.2), squeeze=False)
    extent = [times[0], times[-1], times[0], times[-1]]
    for ax, band in zip(axs[0], BANDS):
        acc_real = data[band][0]
        im = ax.imshow(acc_real.mean(0), origin='lower', extent=extent, aspect='equal',
                       cmap='RdBu_r', vmin=0.4, vmax=0.6, interpolation='nearest')
        if sig_masks[band].any():
            ax.contour(sig_masks[band].astype(float), levels=[0.5], colors='k',
                       linewidths=1.6, extent=extent, origin='lower')
        ax.axvline(0, color='0.3', lw=0.9)
        ax.axhline(0, color='0.3', lw=0.9)
        ax.set_xlabel('Test time (s)')
        ax.set_ylabel('Train time (s)')
        ax.set_title(f'{BAND_NAMES[band]} | n={n_subj} subjects')
    cbar = fig.colorbar(im, ax=axs[0], fraction=0.025, pad=0.02)
    cbar.set_label('Accuracy')
    fig.savefig(join(GROUP_DIR, f'single_band_decoding_sigma{sigma:g}.png'), dpi=200, bbox_inches='tight', facecolor='white')
    fig.savefig(join(GROUP_DIR, f'single_band_decoding_sigma{sigma:g}.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)

def group_level(sigma):
    os.makedirs(GROUP_DIR, exist_ok=True)

    pids = [pid for pid in get_decoded_pids(BANDS[0]) if all(pid in get_decoded_pids(band) for band in BANDS)]
    data = {band: load_band(band, pids, sigma) for band in BANDS}
    times = data[BANDS[0]][2]
    post = (times >= POST_WINDOW[0]) & (times <= POST_WINDOW[1])

    sig_masks, excess = {}, {}
    summary_records, cluster_records = [], []

    for band in BANDS:
        acc_real, acc_perm, _ = data[band]

        F_obs, clusters, cluster_p_values, H0, f_thresh = cluster_based_comparison_2d(
            data_list=[acc_real, acc_perm],
            alpha=ALPHA,
            min_tp=None,
            max_tp=None,
            n_permutations=N_PERMUTATIONS,
            n_jobs=1,
            dim_adjust=True
        )
        sig_mask, sig_clusters = get_sig_clusters(clusters, cluster_p_values, acc_real.shape[1:])
        sig_masks[band] = sig_mask

        diag_real = np.array([np.diag(acc)[post].mean() for acc in acc_real])
        diag_perm = np.array([np.diag(acc)[post].mean() for acc in acc_perm])
        excess[band] = diag_real - diag_perm
        t_val, p_val = ttest_rel(diag_real, diag_perm)

        summary_records.append({
            'band': band,
            'n': len(pids),
            'real_post': round(float(diag_real.mean()), 4),
            'null_post': round(float(diag_perm.mean()), 4),
            'excess': round(float(excess[band].mean()), 4),
            't_diag': round(float(t_val), 4),
            'p_diag': round(float(p_val), 4),
            'n_sig': len(sig_clusters)
        })

        for p, cluster_mask in sig_clusters:
            rows, cols = np.where(cluster_mask)
            cluster_records.append({
                'band': band,
                'train_time_min': round(float(times[rows.min()]), 2),
                'train_time_max': round(float(times[rows.max()]), 2),
                'test_time_min': round(float(times[cols.min()]), 2),
                'test_time_max': round(float(times[cols.max()]), 2),
                'n_points': int(cluster_mask.sum()),
                'p_val': p,
                'f_threshold': f_thresh
            })

    t_val, p_val = ttest_rel(excess['delta'], excess['hfa'])
    summary_records.append({
        'band': 'delta - hfa',
        'n': len(pids),
        'real_post': '',
        'null_post': '',
        'excess': round(float((excess['delta'] - excess['hfa']).mean()), 4),
        't_diag': round(float(t_val), 4),
        'p_diag': round(float(p_val), 4),
        'n_sig': ''
    })

    save_csv(summary_records, join(GROUP_DIR, f'single_band_summary_sigma{sigma:g}.csv'))
    if cluster_records:
        save_csv(cluster_records, join(GROUP_DIR, f'single_band_cluster_summary_sigma{sigma:g}.csv'))

    plot_bands(data, sig_masks, times, len(pids), sigma)

def parse_args():
    p = argparse.ArgumentParser(description='Temporal generalization decoder on single bands')
    p.add_argument('--group-only', action='store_true', help='skip the per-participant decoding')
    p.add_argument('--sigma', type=float, default=0, help='Gaussian smoothing of accuracy matrices')
    return p.parse_args()

def main():
    args = parse_args()

    if not args.group_only:
        for pid in get_eligible_pids():
            for band in BANDS:
                decode_participant(pid, band)

    group_level(args.sigma)

if __name__ == '__main__':
    main()
