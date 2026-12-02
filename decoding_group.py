import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import sem
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from matplotlib.colors import LinearSegmentedColormap

from helpers.stats_2d import cluster_based_comparison_2d

def save_cluster_summary(clusters, p_vals, f_thresh, times, out_fp):
    records = []
    for (rows, cols), p in zip(clusters, p_vals):
        tr_min = times[rows.min()]
        tr_max = times[rows.max()]
        te_min = times[cols.min()]
        te_max = times[cols.max()]
        records.append({
            'train_time_min': tr_min,
            'train_time_max': tr_max,
            'test_time_min': te_min,
            'test_time_max': te_max,
            'p_val': p,
            'f_threshold': f_thresh
        })

    df = pd.DataFrame.from_records(records,
                                   columns=[
                                       'train_time_min',
                                       'train_time_max',
                                       'test_time_min',
                                       'test_time_max',
                                       'p_val',
                                       'f_threshold'
                                   ])

    df.to_csv(out_fp, index=False)
    return df

def find_bands(base_dir, bands_arg):
    if bands_arg:
        return bands_arg
    return [d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))]

def plot_2d(data, times, band, label, n_subj, group_dir,
            cmap='RdBu_r', vmin=None, vmax=None,
            min_color=None, max_color=None,
            clusters=None, p_vals=None, alpha=0.05,
            outside_alpha=1, border_width=.5,
            power_label=None):

    if min_color and max_color:
        overlay_cmap = LinearSegmentedColormap.from_list(
            'custom_div', [min_color, '#ffffff', max_color]
        )
    else:
        overlay_cmap = plt.get_cmap(cmap)

    if vmin is None: vmin = np.nanmin(data)
    if vmax is None: vmax = np.nanmax(data)

    fig, ax = plt.subplots(figsize=(6,5))
    extent = [times[0], times[-1], times[0], times[-1]]

    if clusters is not None:
        sig_mask = np.zeros(data.shape, bool)
        for (rows, cols), p in zip(clusters, p_vals):
            sig_mask[rows, cols] = True

        ax.imshow(
            data, origin='lower', aspect='auto', extent=extent,
            cmap=overlay_cmap, vmin=vmin, vmax=vmax,
            alpha=outside_alpha
        )

        overlay = np.ma.masked_where(~sig_mask, data)
        fg = ax.imshow(
            overlay, origin='lower', aspect='auto', extent=extent,
            cmap=overlay_cmap, vmin=vmin, vmax=vmax,
            alpha=1.0
        )

        T1, T2 = np.meshgrid(times, times)
        ax.contour(
            T1, T2, sig_mask.astype(float),
            levels=[0.5], colors='k',
            linewidths=border_width
        )

        cbar = fig.colorbar(
            fg, ax=ax,
            label=('Accuracy' if power_label is None else power_label)
        )

    else:
        im = ax.imshow(
            data, origin='lower', aspect='auto', extent=extent,
            cmap=overlay_cmap, vmin=vmin, vmax=vmax
        )
        cbar = fig.colorbar(
            im, ax=ax,
            label=('Accuracy' if power_label is None else power_label)
        )

    ax.set_title(f'{band} | n={n_subj} subjects')
    ax.set_xlabel('Test time (s)')
    ax.set_ylabel('Train time (s)')
    ax.axhline(0, color='black', lw=0.5)
    ax.axvline(0, color='black', lw=0.5)
    plt.tight_layout()

    os.makedirs(group_dir, exist_ok=True)
    out_fp = os.path.join(group_dir, f'{label}.png')
    fig.savefig(out_fp, dpi=150)
    out_fp = os.path.join(group_dir, f'{label}.svg')
    fig.savefig(out_fp, dpi=150)
    plt.close(fig)

def plot_1d(data, times, band, label, n_subj, group_dir):
    fig, ax = plt.subplots(figsize=(6,4))

    trace_data = []
    for tp_idx in range(len(times)):
        trace_data.append(data[:, tp_idx, tp_idx])

    trace_ave = np.mean(trace_data, axis=1)
    trace_sem = sem(trace_data, axis=1)

    trace_ave = savgol_filter(trace_ave, 11, 3)
    trace_sem = savgol_filter(trace_sem, 11, 3)

    ax.plot(times, trace_ave, color='black')
    ax.fill_between(times, trace_ave-trace_sem, trace_ave+trace_sem, color='black', alpha=0.2)

    plt.tight_layout()

    os.makedirs(group_dir, exist_ok=True)
    out_fp = os.path.join(group_dir, f'{label}.png')
    fig.savefig(out_fp, dpi=150)
    out_fp = os.path.join(group_dir, f'{label}.svg')
    fig.savefig(out_fp, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(
        description='plot temporal generalization'
    )
    p.add_argument(
        '--base-dir',
        default='results/decoding',
        help='root dir'
    )
    p.add_argument(
        '--bands', nargs='+',
        help='bands to include'
    )

    args = p.parse_args()

    base_dir = args.base_dir
    bands    = ['tfr']

    TEST_CONDITIONS = ['nmb', 'nma']

    for region in ['ofc']:
        
        for band in bands:

            smooth_stats_sigma = 5
            if band == 'hfa':
                smooth_stats_sigma = 10
            elif band == 'tfr':
                smooth_stats_sigma = 2

            band_dir = os.path.join(base_dir, band)
            if not os.path.isdir(band_dir):
                continue

            if region is None:
                group_dir = os.path.join(band_dir, 'group_results')
                subj_dirs = [
                    os.path.join(band_dir, 'single_subject', d)
                    for d in os.listdir(os.path.join(band_dir, 'single_subject'))
                    if d.startswith('subject_') and
                    os.path.isdir(os.path.join(band_dir, 'single_subject', d))
                ]
            else:
                group_dir = os.path.join(band_dir, 'group_results', region)
                subj_dirs = [
                    os.path.join(band_dir, 'single_subject', region, d)
                    for d in os.listdir(os.path.join(band_dir, 'single_subject', region))
                    if d.startswith('subject_') and
                    os.path.isdir(os.path.join(band_dir, 'single_subject', region, d))
                ]


            acc_list_real, acc_list_perm = [], []
            acc_cond_list_real = {cond: [] for cond in TEST_CONDITIONS}
            acc_cond_list_perm = {cond: [] for cond in TEST_CONDITIONS}

            times    = None

            for subj in subj_dirs:
                
                acc_fp_real   = os.path.join(subj, f'acc_real.npy')
                acc_fp_perm   = os.path.join(subj, f'acc_perm.npy')

                times_fp = os.path.join(subj, 'times.npy')
                    
                if not (os.path.isfile(acc_fp_real) and os.path.isfile(times_fp)):
                    continue

                if times is None:
                    times = np.load(times_fp)


                acc_real = np.load(acc_fp_real)
                acc_perm = np.load(acc_fp_perm)

                sigma_tfr_plot = 2

                if band in ['hfa']:
                    acc_real = gaussian_filter(acc_real, sigma=(5, 5))
                    acc_perm = gaussian_filter(acc_perm, sigma=(5, 5))
                elif band in ['tfr']:
                    acc_real = gaussian_filter(acc_real, sigma=(sigma_tfr_plot, sigma_tfr_plot))
                    acc_perm = gaussian_filter(acc_perm, sigma=(sigma_tfr_plot, sigma_tfr_plot))

                acc_list_real.append(acc_real)
                acc_list_perm.append(acc_perm)

                for cond in TEST_CONDITIONS:

                    acc_cond_fp_real   = os.path.join(subj, f'acc_real_{cond}.npy')
                    acc_cond_fp_perm   = os.path.join(subj, f'acc_perm_{cond}.npy')
                    acc_cond_real = np.load(acc_cond_fp_real)
                    acc_cond_perm = np.load(acc_cond_fp_perm)
                    if np.sum(acc_cond_real) == 0:
                        continue

                    if band in ['hfa']:
                        acc_cond_real = gaussian_filter(acc_cond_real, sigma=(5, 5))
                        acc_cond_perm = gaussian_filter(acc_cond_perm, sigma=(5, 5))
                    elif band in ['tfr']:
                        acc_cond_real = gaussian_filter(acc_cond_real, sigma=(sigma_tfr_plot, sigma_tfr_plot))
                        acc_cond_perm = gaussian_filter(acc_cond_perm, sigma=(sigma_tfr_plot, sigma_tfr_plot))

                    acc_cond_list_real[cond].append(acc_cond_real)
                    acc_cond_list_perm[cond].append(acc_cond_perm)

            n_subj = len(acc_list_real)
            if n_subj == 0:
                continue

            acc_list_real = np.array(acc_list_real)
            acc_list_perm = np.array(acc_list_perm)

            group_mean_real = np.mean(acc_list_real, axis=0)
            group_mean_perm = np.mean(acc_list_perm, axis=0)
            
            plot_1d(acc_list_real, times, band, f'{band}_{region}_real_trace', n_subj, group_dir)
            plot_1d(acc_list_perm, times, band, f'{band}_{region}_perm_trace', n_subj, group_dir)

            F_obs, sig_clusters, cluster_p_values, H0, f_thresh = cluster_based_comparison_2d(
                data_list=[np.array(acc_list_real),
                           np.array(acc_list_perm)],
                alpha=0.05,
                min_tp=None,
                max_tp=None,
                n_permutations=1000,
                n_jobs=1,
                dim_adjust=True
            )
            csv_path = os.path.join(group_dir, f'{band}_{region}_real_cluster_summary.csv')
            save_cluster_summary(sig_clusters, cluster_p_values, f_thresh, times, csv_path)

            diff = np.mean(acc_list_real - acc_list_perm, axis=0)
            plot_2d(F_obs, times, band, f'{band}_{region}_F', n_subj, group_dir, cmap='Greys', vmin=0, vmax=20, clusters=sig_clusters, p_vals=cluster_p_values)
            plot_2d(diff, times, band, f'{band}_{region}_diff', n_subj, group_dir, vmin=-0.1, vmax=0.1, clusters=sig_clusters, p_vals=cluster_p_values)

            plot_2d(group_mean_real, times, band, f'{band}_{region}_real', n_subj, group_dir, clusters=sig_clusters, p_vals=cluster_p_values, vmin=0.4, vmax=0.6)
            plot_2d(group_mean_perm, times, band, f'{band}_{region}_perm', n_subj, group_dir, vmin=0.4, vmax=0.6)

            for cond in TEST_CONDITIONS:
                acc_cond_list_real_cond = np.array(acc_cond_list_real[cond])
                acc_cond_list_perm_cond = np.array(acc_cond_list_perm[cond])

                F_obs, sig_clusters, cluster_p_values, H0, f_thresh = cluster_based_comparison_2d(
                    data_list=[acc_cond_list_real_cond,
                               acc_cond_list_perm_cond],
                    alpha=0.05,
                    min_tp=None,
                    max_tp=None,
                    n_permutations=1000,
                    n_jobs=1,
                    dim_adjust=True
                )
                csv_path = os.path.join(group_dir, f'{band}_{region}_{cond}_cluster_summary.csv')
                save_cluster_summary(sig_clusters, cluster_p_values, f_thresh, times, csv_path)

                group_cond_mean_real = np.mean(acc_cond_list_real_cond, axis=0)
                group_cond_mean_perm = np.mean(acc_cond_list_perm_cond, axis=0)

                plot_2d(group_cond_mean_real, times, band, f'{band}_{region}_{cond}_real', n_subj, group_dir, clusters=sig_clusters, p_vals=cluster_p_values, vmin=0.4, vmax=0.6, min_color='#56B4E9', max_color='#D55E00')
                plot_2d(group_cond_mean_perm, times, band, f'{band}_{region}_{cond}_perm', n_subj, group_dir, vmin=0.4, vmax=0.6, min_color='#56B4E9', max_color='#D55E00')

                diff = np.mean(acc_cond_list_real_cond - acc_cond_list_perm_cond, axis=0)
                plot_2d(diff, times, band, f'{band}_{region}_diff_{cond}', n_subj, group_dir, vmin=-0.1, vmax=0.1, clusters=sig_clusters, p_vals=cluster_p_values)
                plot_2d(F_obs, times, band, f'{band}_{region}_F_{cond}', n_subj, group_dir, cmap='Greys', vmin=0, vmax=20, clusters=sig_clusters, p_vals=cluster_p_values)

            F_obs, sig_clusters, cluster_p_values, H0, f_thresh = cluster_based_comparison_2d(
                data_list=[np.array(acc_cond_list_real['nmb']),
                           np.array(acc_cond_list_real['nma'])],
                alpha=0.05,
                min_tp=None,
                max_tp=None,
                n_permutations=1000,
                n_jobs=1,
                dim_adjust=True
            )
            csv_path = os.path.join(group_dir, f'{band}_{region}_nmb-nma_cluster_summary.csv')
            save_cluster_summary(sig_clusters, cluster_p_values, f_thresh, times, csv_path)
            
            diff = np.mean(np.array(acc_cond_list_real['nmb']) - np.array(acc_cond_list_real['nma']), axis=0)
            plot_2d(F_obs, times, band, f'{band}_{region}_F_nmb-nma', n_subj, group_dir, cmap='Greys', vmin=0, vmax=20, clusters=sig_clusters, p_vals=cluster_p_values)
            plot_2d(diff, times, band, f'{band}_{region}_diff_nmb-nma', n_subj, group_dir, vmin=-0.1, vmax=0.1, clusters=sig_clusters, p_vals=cluster_p_values,
                    min_color='#CC79A7', max_color='#F0E442', power_label='Greatest resemblance to win')

if __name__ == '__main__':
    main()