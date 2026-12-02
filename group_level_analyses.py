import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal, stats
from os.path import join
from fractions import Fraction
from scipy.ndimage import gaussian_filter
from mne.stats import fdr_correction
from rpy2.robjects import r, globalenv
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr
from helpers.get_data import load_data_ave
from helpers.get_electrode import get_electrodes_in_region
from helpers.config import get_data_dir, get_participant_ids
from helpers.stats_2d import cluster_perm_condition_main_effect

PLOT_DIR = 'results/group_level/plots'
STATS_DIR = 'results/group_level/stats'

def resample_data(data, axis, target_samples):
    orig_samples = data.shape[axis]
    if target_samples == orig_samples:
        return data
    frac = Fraction(target_samples, orig_samples).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    resampled = signal.resample_poly(data, up, down, axis=axis)
    new_samples = resampled.shape[axis]
    if new_samples > target_samples:
        indexer = [slice(None)] * resampled.ndim
        indexer[axis] = slice(new_samples - target_samples, new_samples)
        resampled = resampled[tuple(indexer)]
    elif new_samples < target_samples:
        resampled = signal.resample(data, target_samples, axis=axis)
    return resampled

def resample_value(orig_fs, target_fs, value):
    if orig_fs == target_fs:
        return value
    new_value = value * (target_fs / orig_fs)
    return int(round(new_value))

def get_contrast_conditions():
    return {
        'all_cond': ['hit', 'nmb', 'nma', 'fm'],
        'fm_nma': ['fm', 'nma'],
        'fm_nmb': ['fm', 'nmb'],
        'hit_nma': ['hit', 'nma'],
        'hit_nmb': ['hit', 'nmb'],
        'hit_fm': ['hit', 'fm'],
        'nma_nmb': ['nma', 'nmb'],
    }

def get_contrast_condition_names():
    return {
        'all_cond': 'All conditions',
        'fm_nma': 'Full miss versus near miss after',
        'fm_nmb': 'Full miss near miss before',
        'hit_nma': 'Hit versus near miss after',
        'hit_nmb': 'Hit versus near miss before',
        'hit_fm': 'Hit versus full miss',
        'nma_nmb': 'Near miss after versus near miss before',
    }

def get_sfreq(id):
    return 512 if id in ['DA7', 'LL010'] else 500 if id in ['IR99', 'IR100'] else 1000

def get_resp_determine_band(band):
    return 'lfc' if band in ['tfr', 'lfc_anova'] else band

def get_resamp_dimension(band):
    return 1 if band == 'tfr' else 1

def get_target_num_samples(band):
    return 1001 if band in ['tfr'] else 5001

def get_plot_dir(band, loc_level):
    return join(PLOT_DIR, band)

def get_conditions():
    return ['all', 'hit', 'nmb', 'nma', 'fm']

def lowercase_keys(d):
    return {k.lower(): v for k, v in d.items()}

def get_max_f(stats, band, contrast_conditions, need_f=False, mean=False, sum=False, period=None):
    max_val = -np.inf
    for contrast_condition in contrast_conditions:

        if need_f:
            data = stats[contrast_condition]['F']
        else:
            if mean:
                data = np.mean(stats[contrast_condition], axis=0)
            else:
                data = stats[contrast_condition]

        if band == 'tfr':
            data = data if period is None else data[:, period[0]:period[1]]
        else:
            data = data if period is None else data[period[0]:period[1]]

        condition_max = np.max(data)
        max_val = condition_max if condition_max > max_val else max_val
    return max_val

def get_clusters_and_fs(data_list, ids, begin_tp, end_tp, band, n_permutations, alpha):
    F_obs, clusters, cluster_p_values, _, f_thresh = cluster_perm_condition_main_effect(
        data_list=data_list,
        ids=ids,
        alpha=alpha,
        min_tp=begin_tp,
        max_tp=end_tp,
        n_permutations=n_permutations,
        n_jobs=1
    )

    return {
        'F': F_obs,
        'clusters': clusters,
        'p_values': cluster_p_values,
        'f_thresh': f_thresh,
        'parameters': {
            'alpha': alpha,
            'min_tp': begin_tp,
            'max_tp': end_tp,
            'n_permutations': n_permutations
        }
    }

def compute_region_stats(
    contrast_conditions,
    times,
    band,
    group_response_data,
    group_response_ids,
    n_permutations,
    alpha
):
    begin_idx = np.argmin(np.abs(times + 8))
    end_idx   = np.argmin(np.abs(times - 2))

    stats = {}
    for name, trial_sets in contrast_conditions.items():
        data = [np.array(group_response_data[ts]) for ts in trial_sets]
        stats[name] = get_clusters_and_fs(
            data_list=data,
            ids=group_response_ids,
            begin_tp=begin_idx,
            end_tp=end_idx,
            band=band,
            n_permutations=n_permutations,
            alpha=alpha
        )

    return stats

def lme(df):
    globalenv['df'] = pandas2ri.py2rpy(df)

    r_snippet = """
    library(lme4)
    library(lmerTest)

    df$patient   <- factor(df$patient)
    df$channel   <- factor(df$channel)
    df$condition <- factor(df$condition)

    m <- lmer(power ~ condition + (1 | patient/channel), data = df)
    anova_tab <- anova(m, type = 3)
    anova_df <- as.data.frame(anova_tab)
    anova_df$Effect <- rownames(anova_tab)
    rownames(anova_df) <- NULL

    df$fitted  <- fitted(m)
    df$resid   <- resid(m)
    """

    r(r_snippet)

    df_out = pandas2ri.rpy2py(globalenv['df'])

    summary_txt = '\n'.join(list(r('capture.output(summary(m))')))
    anova_df = pandas2ri.rpy2py(globalenv['anova_df'])
    cond_row = anova_df.loc[anova_df['Effect'] == 'condition']

    if cond_row.empty:
        F_condition = float('nan')
        p_condition = float('nan')
    else:
        F_condition = float(cond_row['F value'].iloc[0])
        p_condition = float(cond_row['Pr(>F)'].iloc[0])
        SS = float(cond_row['Sum Sq'].iloc[0])
        MS = float(cond_row['Mean Sq'].iloc[0])
        NumDF = float(cond_row['NumDF'].iloc[0])
        DenDF = float(cond_row['DenDF'].iloc[0])

    return df_out, summary_txt, anova_df, F_condition, p_condition, SS, MS, NumDF, DenDF

def write_stats_report(
    main_df_data,
    name,
    band,
    alpha,
    sig_starts_ends,
    out_txt_path
):
    with open(out_txt_path, 'w') as f:
        f.write(f'region: {name}\n')
        f.write(f'band: {band}\n')
        f.write(f'alpha: {alpha}\n')
        f.write('\n')

        f.write('Sig. clusters\n')
        if len(sig_starts_ends) == 0:
            f.write('none\n')
        else:
            for ci, (start_tp, end_tp) in enumerate(sig_starts_ends, 1):
                f.write(f'cluster {ci}: start_tp={start_tp}, end_tp={end_tp}\n')
        f.write('\n')

        if 'sec_start' in main_df_data and 'sec_end' in main_df_data:
            f.write('sig clusters\n')
            if len(sig_starts_ends) == 0:
                f.write('None\n')
            else:
                tp_to_sec_start = {
                    main_df_data['tp_idx'][i]: main_df_data['sec_start'][i]
                    for i in range(len(main_df_data['tp_idx']))
                }
                tp_to_sec_end = {
                    main_df_data['tp_idx'][i]: main_df_data['sec_end'][i]
                    for i in range(len(main_df_data['tp_idx']))
                }
                for ci, (start_tp, end_tp) in enumerate(sig_starts_ends, 1):
                    sec_start = tp_to_sec_start.get(start_tp, None)
                    sec_end = tp_to_sec_end.get(end_tp, None)
                    f.write(
                        f'Cluster {ci}: '
                        f'start_tp={start_tp}, end_tp={end_tp}, '
                        f'start_sec={sec_start}, end_sec={sec_end}, '
                        f'dur_sec={sec_end-sec_start}\n'
                    )

def plot_stats(main_df_data, name, band, alpha, sig_periods, sig_starts_ends):
    times_adj = np.linspace(-3, 1.5, len(main_df_data['F_condition']))

    fig, ax = plt.subplots(1, 1, figsize=(15, 5))
    ax.plot(times_adj, main_df_data['F_condition'], color='b')
    ax.set_title(f'{name} | {band}')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('F')
    ax.axvline(0, color='black')
    ax.tick_params(axis='y', colors='b')
    p_ax = ax.twinx()
    p_ax.plot(times_adj, main_df_data['fdr_p'], color='r')
    p_ax.set_ylabel('p')
    p_ax.set_ylim(0, 1)
    p_ax.tick_params(axis='y', colors='r')
    p_ax.axhline(y=alpha, color='r', linestyle='--')

    ax.set_xlim(-3, 1.5)
    p_ax.set_xlim(-3, 1.5)

    for start, end in sig_starts_ends:
        ax.axvspan(times_adj[start], times_adj[end], color='g', alpha=0.1)

    plt.tight_layout()
    plt.savefig(join(STATS_DIR, f'{band}_{name}_ofc.png'))
    plt.savefig(join(STATS_DIR, f'{band}_{name}_ofc.svg'))
    plt.close()

def determine_sig_periods(main_df_data, alpha, min_consecutive_tps):
    sig_periods = np.full(len(main_df_data['fdr_p']), np.nan)
    is_sig = main_df_data['fdr_p'] < alpha
    n = len(is_sig)
    run_start = None
    for i in range(n + 1):
        if i < n and is_sig[i]:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                run_length = i - run_start
                if run_length >= min_consecutive_tps:
                    for j in range(run_start, i):
                        sig_periods[j] = main_df_data['tp_idx'][j]
                run_start = None

    sig_starts_ends = []
    in_run = False

    for i in range(len(sig_periods)):
        if not np.isnan(sig_periods[i]):
            if not in_run:
                start_val = int(sig_periods[i])
                in_run = True
            end_val = int(sig_periods[i])
        else:
            if in_run:
                sig_starts_ends.append((start_val, end_val))
                in_run = False

    if in_run:
        sig_starts_ends.append((start_val, end_val))

    sig_starts_ends = np.array(sig_starts_ends) - 1

    return sig_periods, sig_starts_ends

def compute_lme_stats(
    data,
    trial_sets,
    name,
    times,
    band,
    group_response_ids,
    alpha,
    tp_min,
    tp_max,
    tp_step,
    min_consecutive_tps_for_significance
):
    pandas2ri.activate()

    importr('lme4')
    importr('lmerTest')

    main_df_data = {
        'tp_idx': [],
        'tp_start': [],
        'sec_start': [],
        'tp_end': [],
        'sec_end': [],
        'F_condition': [],
        'p_condition': [],
        'SS': [],
        'MS': [],
        'NumDF': [],
        'DenDF': [],
        'fdr_p': []
    }

    idx = 0
    for tp_start in range(tp_min, tp_max - tp_step, tp_step):
        tp_end = tp_start + tp_step
        sec_start = round(times[tp_start - tp_min], 2)
        sec_end = round(times[tp_end - tp_min], 2)

        df_columns = {'power': [], 'condition': [], 'channel': [], 'patient': []}
        for ch_idx in range(data[0].shape[0]):
            for cond_idx, cond_name in enumerate(trial_sets):
                df_columns['power'].append(np.mean(data[cond_idx][ch_idx, tp_start:tp_end]))
                df_columns['condition'].append(cond_name)
                df_columns['channel'].append(str(ch_idx))
                df_columns['patient'].append(group_response_ids[ch_idx])
        idx += 1

        df = pd.DataFrame(df_columns)

        df_out, summary_txt, anova_df, F_condition, p_condition, SS, MS, NumDF, DenDF = lme(df)

        main_df_data['tp_idx'].append(idx)
        main_df_data['tp_start'].append(tp_start)
        main_df_data['tp_end'].append(tp_end)
        main_df_data['sec_start'].append(sec_start)
        main_df_data['sec_end'].append(sec_end)
        main_df_data['F_condition'].append(F_condition)
        main_df_data['p_condition'].append(p_condition)
        main_df_data['SS'].append(SS)
        main_df_data['MS'].append(MS)
        main_df_data['NumDF'].append(NumDF)
        main_df_data['DenDF'].append(DenDF)

    _, fdr_p = fdr_correction(main_df_data['p_condition'], alpha=alpha)
    main_df_data['fdr_p'] = fdr_p

    sig_periods, sig_starts_ends = determine_sig_periods(main_df_data, alpha, min_consecutive_tps_for_significance)

    main_df = pd.DataFrame(main_df_data)

    os.makedirs(STATS_DIR, exist_ok=True)
    out_base = join(STATS_DIR, f'{band}_{name}_ofc')
    main_df.to_csv(out_base + '.csv', index=False)

    write_stats_report(
        main_df_data,
        name,
        band,
        alpha,
        sig_starts_ends,
        out_base + '_summary.txt'
    )

    plot_stats(main_df_data, name, band, alpha, sig_periods, sig_starts_ends)

def compute_region_lme_stats(contrast_conditions, times, band, group_response_data, group_response_ids, alpha):
    tp_min, tp_max, tp_step = 2500, 4751, 5
    min_consecutive_tps_for_significance = 10

    times_cut = times[tp_min:tp_max]

    for name, trial_sets in contrast_conditions.items():
        data = [np.array(group_response_data[ts]) for ts in trial_sets]

        compute_lme_stats(
            data,
            trial_sets,
            name,
            times_cut,
            band,
            group_response_ids,
            alpha,
            tp_min,
            tp_max,
            tp_step,
            min_consecutive_tps_for_significance
        )

def save_figure(region, band, resp_only, plot_dir):
    resp_str = '_responsive' if resp_only else ''
    fig_fname = f'{region}_{band}{resp_str}'
    os.makedirs(plot_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(join(plot_dir, f'PNG_{fig_fname}.png'))
    plt.savefig(join(plot_dir, f'SVG_{fig_fname}.svg'))
    plt.clf()
    plt.close()

def set_suptitle(region, band, n_included, n_all, resp_only, fig):
    resp_str = ' | only responsive electrodes' if resp_only else ''
    title = f'{region:<20} | {band:<10} | {str(n_included).zfill(3)} / {str(n_all).zfill(3)}{resp_str}'
    fig.suptitle(title, x=0.01, ha='left', fontsize=16)

def clean_axis(ax, twinned=False):
    ax.spines['top'].set_visible(False)
    ax.get_xaxis().tick_bottom()
    if not twinned:
        ax.spines['right'].set_visible(False)
        ax.get_yaxis().tick_left()

def hide_axis(ax):
    ax = ax
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

def plot_means_2d(ax,
                  data,
                  cmap='viridis',
                  title='',
                  ylim=None,
                  twinned=False,
                  time_smooth_win=21,
                  freq_smooth_win=5,
                  polyorder=3):
    ave = data.mean(axis=0) if data.ndim > 2 else data
    ave = ave[:, 500:951]
    times = np.linspace(-3, 1.5, ave.shape[1])
    freqs = np.logspace(np.log10(1), np.log10(150), ave.shape[0])

    extent = [times[0], times[-1], freqs[0], freqs[-1]]
    im = ax.imshow(
        ave,
        extent=extent,
        origin='lower',
        aspect='auto',
        cmap=cmap,
        vmin=-0.06, vmax=0.06
    )
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    cbar = ax.figure.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Power (a.u.)', rotation=270, labelpad=12)
    clean_axis(ax, twinned)
    ax.set_title(title, loc='left')
    ax.set_yticks([1, 4, 8, 30, 80, 150])
    ax.set_yticklabels([1, 4, 8, 30, 80, 150])
    return ave, times

def plot_means_1d(ax, data, color, label=None, smooth=True, title='', ylim=None, twinned=False, smooth_factor=51):
    if smooth:
        if len(data.shape) > 1:
            ave = np.mean(data, axis=0)
            sem = stats.sem(data, axis=0)
            ave = signal.savgol_filter(ave, smooth_factor, 3)
            sem = signal.savgol_filter(sem, smooth_factor, 3)
        else:
            ave = signal.savgol_filter(data, smooth_factor, 3)
    else:
        ave = np.mean(data, axis=0) if len(data.shape) > 1 else data
        sem = stats.sem(data, axis=0) if len(data.shape) > 1 else data
    ave = ave[2500:4751]
    times = np.linspace(-3, 1.5, ave.shape[0])
    ax.plot(times, ave, color=color, label=label)

    if len(data.shape) > 1:
        sem = sem[2500:4751]
        ax.fill_between(times, ave-sem, ave+sem, color=color, alpha=0.1)

    ax.set_xlim(-3, 1.5)

    if not ylim is None:
        ax.set_ylim(ylim[0], ylim[1])
    ax.axvline(0, color='black')
    clean_axis(ax, twinned)

    ax.set_title(title, loc='left')

    return ave, times

def plot_means(ax, data, color, band, label=None, smooth=True, title='', ylim=None, twinned=False, smooth_factor=51):
    if band == 'tfr':
        ave, times = plot_means_2d(ax, data, color, title, ylim, twinned)
        return ave, times
    else:
        ave, times = plot_means_1d(ax, data, color, title, ylim=ylim, twinned=twinned, smooth=smooth, smooth_factor=smooth_factor)
        return ave, times

def get_single_electrode_stats_values_1d(ch_stats_data, band, data_type, ch_name, contrast_condition, resample_dimension, target_num_samples, id_sfreq, min_cluster_length_tp):
    f_original_data = ch_stats_data[contrast_condition]['F']
    f_resampled_data = resample_data(f_original_data, resample_dimension, target_num_samples)

    clusters = ch_stats_data[contrast_condition]['clusters']
    f_threshold = ch_stats_data[contrast_condition]['f_thresh']

    cluster_periods = np.zeros((target_num_samples))

    for clu in clusters:
        clu_start, clu_stop = clu[0].start, clu[0].stop
        clu_start_resampled = resample_value(id_sfreq, 500, clu_start)
        clu_stop_resampled = resample_value(id_sfreq, 500, clu_stop)

        clu_duration = clu_stop - clu_start
        if clu_duration >= min_cluster_length_tp:

            min_f_cluster = np.min(f_original_data[clu_start:clu_stop])
            if min_f_cluster > f_threshold:

                cluster_periods[clu_start_resampled:clu_stop_resampled] = 1

    return cluster_periods, f_resampled_data

def get_single_electrode_stats_values_2d(ch_stats_data, band, data_type, ch_name, contrast_condition, resample_dimension, target_num_samples, id_sfreq):
    f_original_data = ch_stats_data[contrast_condition]['F']
    f_resampled_data = resample_data(f_original_data, resample_dimension, target_num_samples)

    clusters = ch_stats_data[contrast_condition]['clusters']
    f_threshold = ch_stats_data[contrast_condition]['f_thresh']

    cluster_periods = np.zeros((80, target_num_samples))

    for clu in clusters:

        clu_freqs = clu[0]
        clu_times = clu[1]
        n_clu_points = len(clu_freqs)

        cluster_values = []

        for i in range(n_clu_points):
            cluster_values.append(f_original_data[clu_freqs[i], clu_times[i]])

        if np.mean(cluster_values) >= f_threshold:

            for i in range(n_clu_points):

                clu_freq_i = clu_freqs[i]
                clu_time_i = resample_value(id_sfreq, 500, clu_times[i])
                cluster_periods[clu_freq_i, clu_time_i] = 1

    return cluster_periods, f_resampled_data

def get_single_electrode_stats_values(ch_stats_data, band, data_type, ch_name, contrast_condition, resample_dimension, target_num_samples, id_sfreq, min_cluster_length_tp):
    if band in ['tfr']:
        return get_single_electrode_stats_values_2d(ch_stats_data, band, data_type, ch_name, contrast_condition, resample_dimension, target_num_samples, id_sfreq)
    else:
        return get_single_electrode_stats_values_1d(ch_stats_data, band, data_type, ch_name, contrast_condition, resample_dimension, target_num_samples, id_sfreq, min_cluster_length_tp)

def get_clusters(ch_stats, min_cluster_len_s=0.05):
    ch_clusters = ch_stats['all_cond']['clusters']
    min_cluster_len_tp = min_cluster_len_s * 512
    cleaned_clusters = []
    for clu_outer in ch_clusters:
        clu = clu_outer[0]
        clu_len_tp = clu.stop - clu.start
        if clu.start > 3001:
            if clu_len_tp >= min_cluster_len_tp:
                cleaned_clusters.append(clu_outer)
    return cleaned_clusters

def get_electrode_stats(regions, band, contrast_conditions, participant_ids, data_dir, resp_only, resp_determine_band, min_cluster_length_tp, loc_level):
    data_type = 'data_bs_corr'
    resample_dimension = get_resamp_dimension(band)
    target_num_samples = get_target_num_samples(band)

    group_f_data = {r: {c: [] for c in contrast_conditions.keys()} for r in regions}
    group_cluster_data = {r: {c: [] for c in contrast_conditions.keys()} for r in regions}

    for region in regions:

        electrodes = get_electrodes_in_region(region,
                                              laterality='both',
                                              ids=participant_ids,
                                              root=data_dir,
                                              loc_level=loc_level)

        for id in participant_ids:

            id_sfreq = get_sfreq(id)

            if not id in electrodes.keys():
                continue

            meta_dir = join(data_dir, id, 'meta')
            id_electrodes = electrodes[id]

            stats_data = np.load(join(meta_dir, f'{id}_{resp_determine_band}_bs_condition_contrast.npy'), allow_pickle=True)[0]
            stats_data = lowercase_keys(stats_data)

            if band == 'tfr':
                stats_data_tfr = np.load(join(meta_dir, f'{id}_{band}_bs_condition_contrast.npy'), allow_pickle=True)[0]
                stats_data_tfr = lowercase_keys(stats_data_tfr)

            for ch_name in id_electrodes:

                if not ch_name.lower() in stats_data.keys():
                    continue

                ch_stats = stats_data[ch_name.lower()]
                ch_resp = ch_stats['response']
                ch_clusters = get_clusters(ch_stats)


                if resp_only and not len(ch_resp):
                    continue

                for contrast_condition in contrast_conditions.keys():

                    if band == 'tfr':
                        cluster_periods, f_resampled_data = get_single_electrode_stats_values(stats_data_tfr[ch_name.lower()], band, data_type, ch_name, contrast_condition, resample_dimension, target_num_samples, id_sfreq, min_cluster_length_tp)
                    else:
                        cluster_periods, f_resampled_data = get_single_electrode_stats_values(stats_data[ch_name.lower()], band, data_type, ch_name, contrast_condition, resample_dimension, target_num_samples, id_sfreq, min_cluster_length_tp)

                    group_f_data[region][contrast_condition].append(f_resampled_data)
                    group_cluster_data[region][contrast_condition].append(cluster_periods)

        for contrast_condition in contrast_conditions.keys():
            group_f_data[region][contrast_condition] = np.array(group_f_data[region][contrast_condition])
            group_cluster_data[region][contrast_condition] = np.sum(group_cluster_data[region][contrast_condition], axis=0)

    return group_f_data, group_cluster_data

def get_electrode_means(regions, band, conditions, participant_ids, data_dir, resp_only, resp_determine_band, loc_level):

    data_type = 'data' if band == 'tfr' else 'data_bs_corr'

    resample_dimension = get_resamp_dimension(band)
    target_num_samples = get_target_num_samples(band)

    group_response_data = {r: {c: [] for c in conditions} for r in regions}
    group_response_subject_data = {r: {c: [] for c in conditions} for r in regions}
    n_electrodes_in_region = {r: 0 for r in regions}

    for region in regions:

        electrodes = get_electrodes_in_region(region,
                                              laterality='both',
                                              ids=participant_ids,
                                              root=data_dir,
                                              loc_level=loc_level)
        for id in participant_ids:

            if not id in electrodes.keys():
                continue

            meta_dir = join(data_dir, id, 'meta')
            id_electrodes = electrodes[id]

            stats_data = np.load(join(meta_dir, f'{id}_{resp_determine_band}_bs_condition_contrast.npy'), allow_pickle=True)[0]
            stats_data = lowercase_keys(stats_data)

            signal_data = load_data_ave(id, data_dir)

            for ch_name in id_electrodes:

                if not ch_name.lower() in stats_data.keys():
                    continue

                ch_stats = stats_data[ch_name.lower()]
                ch_resp = ch_stats['response']
                ch_clusters = get_clusters(ch_stats)

                n_electrodes_in_region[region] += 1

                if resp_only and not len(ch_resp):
                    continue

                for condition in conditions:

                    ch_original_data = lowercase_keys(signal_data[band][condition][data_type])[ch_name.lower()]

                    ch_resampled_data = resample_data(ch_original_data, resample_dimension, target_num_samples)

                    if band == 'tfr':
                        for freq_i in range(ch_resampled_data.shape[0]):
                            base_ave = np.nanmean(ch_resampled_data[freq_i, :100])
                            base_std = np.nanstd(ch_resampled_data[freq_i, :100])
                            ch_resampled_data[freq_i, :] = np.log10(ch_resampled_data[freq_i, :] / base_ave)
                            sigma_freq = 0.1
                            sigma_time = 1
                            ch_resampled_data = gaussian_filter(ch_resampled_data, sigma=(sigma_freq, sigma_time))

                    else:
                        ch_resampled_data = stats.zscore(ch_resampled_data)
                    
                    group_response_data[region][condition].append(ch_resampled_data)
                    group_response_subject_data[region][condition].append(id)

        for condition in conditions:
            group_response_data[region][condition] = np.array(group_response_data[region][condition])

    return group_response_data, group_response_subject_data, n_electrodes_in_region

def main(band, loc_level, region=None, n_permutations=1, alpha=0.05, resp_only=False):
    data_dir = get_data_dir()
    participant_ids = get_participant_ids()
    
    regions = ['ofc']
    plot_dir = get_plot_dir(band, loc_level)
    conditions = get_conditions()
    resp_determine_band = get_resp_determine_band(band)

    condition_colors = {'all': '#000000', 'hit': '#FF0103', 'nmb': '#FDC603', 'nma': '#7331A2', 'fm': '#9AD75C'}
    condition_names = {'all': 'All', 'hit': 'Win', 'nmb': 'Near win before', 'nma': 'Near win after', 'fm': 'Full miss'}
    contrast_conditions = get_contrast_conditions()
    contrast_condition_names = get_contrast_condition_names()

    min_cluster_length_s = 0.1
    min_cluster_length_tp = int(min_cluster_length_s * 500)

    smooth_factor = 251 if band in ['hfa'] else 101

    response_data, response_ids, n_electrodes_total = get_electrode_means(regions, band, conditions, participant_ids, data_dir,
                                                      resp_only=resp_only,
                                                      resp_determine_band=resp_determine_band,
                                                      loc_level=loc_level)

    for region in regions:

        fig, axs = plt.subplots(5, 7, figsize=(40, 20))

        if band == 'tfr':
            region_stats = compute_region_stats(contrast_conditions, np.linspace(-8, 2, 1001), band, response_data[region], response_ids[region]['all'], n_permutations, alpha)
        else:
            compute_region_lme_stats(contrast_conditions, np.linspace(-8, 2, 5001), band, response_data[region], response_ids[region]['all'], alpha)

        for condition_i, condition in enumerate(conditions):

            ax_col_idx = 0 if condition == 'all' else 1
            ax_row_idx = 0
            color = 'RdBu_r' if band == 'tfr' else condition_colors[condition]
            if band == 'tfr':
                vlim_tfr = (-0.5, 0.5)
                if region in ['anterior cingulate']:
                    vlim_tfr = (-0.8, 0.8)
                plot_means(axs[ax_row_idx, condition_i], response_data[region][condition], color, band, condition_names[condition], title=condition_names[condition], ylim=vlim_tfr)

            else:
                plot_means(axs[ax_row_idx, ax_col_idx], response_data[region][condition], color, band, condition_names[condition], smooth=True, smooth_factor=smooth_factor)

        for contrast_condition_i, contrast_condition in enumerate(contrast_conditions.keys()):

            if band != 'tfr':
                for condition in contrast_conditions[contrast_condition]:
                    plot_means(axs[3, contrast_condition_i], response_data[region][condition], condition_colors[condition], band, condition_names[condition])
                continue

            period = [500, 951] if band == 'tfr' else [2500, 4751]

            color = 'Greys' if band == 'tfr' else 'black'

            ax_col_idx = contrast_condition_i

            ax_row_idx = 3
            max_f = get_max_f(region_stats, band, contrast_conditions.keys(), need_f=True, period=period)

            ave, times = plot_means(axs[ax_row_idx, ax_col_idx], region_stats[contrast_condition]['F'], color, band, None, smooth=True, smooth_factor=smooth_factor, title=f'F values: {contrast_condition_names[contrast_condition]}',
                                    ylim=(0, max_f))

        all_data = response_data[region]['all']
        n_electrodes = all_data.shape[0]
        n_electrodes_region = n_electrodes_total[region]

        set_suptitle(region, band, n_electrodes, n_electrodes_region, resp_only, fig)

        save_figure(region, band, resp_only, plot_dir)

def parse_args(argv):
    args, i = {}, 0
    while i < len(argv):
        key = argv[i][2:]
        i += 1
        if i < len(argv) and not argv[i].startswith('--'):
            args[key] = argv[i]
            i += 1
        else:
            args[key] = None
    return args

if __name__ == '__main__':
    arguments = sys.argv[1:]
    parsed_args = parse_args(arguments)
    main(band=parsed_args['band'], loc_level=parsed_args['loc_level'], region=None)