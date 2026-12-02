import numpy as np
import matplotlib.pyplot as plt
import re
import csv
from os import listdir
from os.path import join, isdir, abspath
from scipy import stats
from scipy.stats import t
from mne.stats import fdr_correction
from helpers.config import get_outcome_dict

DATA_DIR = 'results/behavior_correlation/data'
PLOT_DIR = 'results/behavior_correlation/plots'
STAT_DIR = 'results/behavior_correlation/stats'

def get_corr_files(band, region):
    band_dir = join(DATA_DIR, band)
    matches = []
    for subj in listdir(band_dir):

        subj_dir = join(band_dir, subj)
        if not isdir(subj_dir):
            continue
        desired = f'{subj}_{band}_{region}_corr.npy'
        for fname in listdir(subj_dir):
            if fname == desired:
                matches.append(abspath(join(subj_dir, fname)))
    return matches

def load_data(file_paths, outcome_names):
    data = {
        outcome: {'real': None, 'perm': None, 'trace': None, 'behavior': None, 'ch_coordinates': {
            'mni_x': [],
            'mni_y': [],
            'mni_z': [],
            'acpc_x': [],
            'acpc_y': [],
            'acpc_z': [],
        }}
        for outcome in outcome_names
    }

    for path in file_paths:
        subj_data = np.load(path, allow_pickle=True)[0]

        if not 'ch_coordinates' in subj_data[outcome_names[0]].keys():
            continue

        for outcome in outcome_names:
            for cond in ['real', 'perm']:
                chunk = subj_data[outcome][cond]
                if data[outcome][cond] is None:
                    data[outcome][cond] = chunk
                else:
                    data[outcome][cond] = np.concatenate((data[outcome][cond], chunk), axis=0)
            chunk = subj_data[outcome]['trace']
            if data[outcome]['trace'] is None:
                data[outcome]['trace'] = chunk
            else:
                data[outcome]['trace'] = np.concatenate((data[outcome]['trace'], chunk), axis=0)
            if data[outcome]['behavior'] is None:
                data[outcome]['behavior'] = subj_data[outcome]['behavior']

            for ch_name in subj_data[outcome]['ch_coordinates'].keys():
                data[outcome]['ch_coordinates']['mni_x'].append(subj_data[outcome]['ch_coordinates'][ch_name]['mni_x'])
                data[outcome]['ch_coordinates']['mni_y'].append(subj_data[outcome]['ch_coordinates'][ch_name]['mni_y'])
                data[outcome]['ch_coordinates']['mni_z'].append(subj_data[outcome]['ch_coordinates'][ch_name]['mni_z'])
                data[outcome]['ch_coordinates']['acpc_x'].append(subj_data[outcome]['ch_coordinates'][ch_name]['acpc_x'])
                data[outcome]['ch_coordinates']['acpc_y'].append(subj_data[outcome]['ch_coordinates'][ch_name]['acpc_y'])
                data[outcome]['ch_coordinates']['acpc_z'].append(subj_data[outcome]['ch_coordinates'][ch_name]['acpc_z'])

    return data

def spans(mask, times):
    spans = []
    idx = np.where(mask)[0]
    if idx.size == 0:
        return spans
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    for run in runs:
        spans.append([times[run[0]], times[run[-1]]])
    return spans

def ttest(data, outcome_names, alpha=0.05):
    times = np.linspace(-4, 0, 81)
    stats_out = {}
    example_real = data[outcome_names[0]]['real']
    df = example_real.shape[0] - 1
    
    t_thresh = stats.t.ppf(1 - alpha/2, df)
    f_thresh = stats.f.ppf(1 - alpha, 1, df)
    
    for outcome in outcome_names:
        real = data[outcome]['real']
        perm = data[outcome]['perm']
        
        t_raw, p_raw = stats.ttest_rel(real, perm, axis=0, nan_policy='omit')
        f_raw = t_raw**2
        
        reject, p_fdr = fdr_correction(p_raw, alpha=alpha, method='indep')
        
        all_spans = spans(p_raw < alpha, times)
        spans_fdr = spans(reject, times)
        spans_t = spans(np.abs(t_raw) > t_thresh, times)
        spans_f = spans(f_raw > f_thresh, times)
        
        stats_out[outcome] = {
            't_raw': t_raw,
            'p_raw': p_raw,
            'f_raw': f_raw,
            't_thresh': t_thresh,
            'f_thresh': f_thresh,
            'p_fdr': p_fdr,
            'reject': reject,
            'spans': all_spans,
            'spans_fdr': spans_fdr,
            'spans_t': spans_t,
            'spans_f': spans_f
        }
    
    return stats_out, times

def save_stats(stats_out, band, region, times, data, alpha=0.05):
    safe_region = region.replace(' ', '_')
    for outcome, out in stats_out.items():
        csv_name = f'{band}_{safe_region}_{outcome}_stats.csv'
        with open(join(STAT_DIR, csv_name), 'w', newline='') as f:
            f.write('time,p_raw,p_fdr,reject\n')
            for tval, p, pf, rej in zip(times, out['p_raw'], out['p_fdr'], out['reject']):
                f.write(f'{tval:.3f},{p:.5e},{pf:.5e},{int(rej)}\n')

        n_chan = data[outcome]['real'].shape[0]
        df = n_chan - 1
        limit = t.ppf(1 - alpha/2, df)

        txt_name = f'{band}_{safe_region}_{outcome}_spans.txt'
        with open(join(STAT_DIR, txt_name), 'w') as f:
            f.write(f'f-threshold (df={df}): {out["f_thresh"]:.3f}\n\n')
            f.write(f't-threshold (df={df}): {limit:.3f}\n\n')

            f.write('uncorr sig periods:\n')
            for lo, hi in out['spans']:
                if (hi - lo) >= 0.1:
                    f.write(f'  {lo:.2f} to {hi:.2f} s\n')

            f.write('\nFDR-corr sig periods:\n')
            for lo, hi in out['spans_fdr']:
                if (hi - lo) >= 0.2:
                    f.write(f'  {lo:.2f} to {hi:.2f} s\n')

def plot(data, outcome_names, stats_out, band, region):
    fig, axs = plt.subplots(4, 3, figsize=(24, 16))
    cond_color  = {'real': 'black', 'perm': 'gray'}
    corr_times  = np.linspace(-4, 0, 81)
    trace_times = np.linspace(-3, 0.5, 91)

    for i, outcome in enumerate(outcome_names):
        ax0 = axs[i, 0]
        for cond in ['real', 'perm']:
            m = np.mean(data[outcome][cond], axis=0)
            s = stats.sem(data[outcome][cond], axis=0)
            ax0.plot(corr_times, m, color=cond_color[cond])
            ax0.fill_between(corr_times, m-s, m+s,
                             color=cond_color[cond], alpha=0.2)
        ax0.set_ylabel('Correlation')
        ax0.set_title(f'{outcome} | N channels = {data[outcome]["real"].shape[0]}')

        ax1 = axs[i, 1]
        diff = data[outcome]['real'] - data[outcome]['perm']
        m    = np.mean(diff, axis=0)
        s    = stats.sem(diff, axis=0)
        ax1.plot(corr_times, m, color='black')
        ax1.fill_between(corr_times, m-s, m+s,
                         color='black', alpha=0.2)
        min_y = np.min(m - s)
        for lo, hi in stats_out[outcome]['spans_fdr']:
            if (hi - lo) >= 0.1:
                ax1.plot([lo, hi], [min_y, min_y], 'r-', lw=2)
        ax1.set_ylabel('Difference')

        ax2 = axs[i, 2]
        ta  = np.mean(data[outcome]['trace'], axis=0)
        tsa = stats.sem(data[outcome]['trace'], axis=0)
        ax2.plot(trace_times, ta, color='black')
        ax2.fill_between(trace_times, ta-tsa, ta+tsa,
                         color='black', alpha=0.2)
        ax2.set_ylabel('Trace')
        bx = ax2.twinx()
        bx.plot(trace_times, data[outcome]['behavior'], color='blue')
        bx.set_ylabel('Probability')

    plt.suptitle(f'{band} | {region}')
    plt.savefig(join(PLOT_DIR, f'{band}_{region}_corr.png'), dpi=300)
    plt.savefig(join(PLOT_DIR, f'{band}_{region}_corr.svg'))
    plt.close(fig)

def aggregate_spans(outcome_names):
    summary = {}
    pattern = re.compile(r'^(.+?)_(.+?)_(' + '|'.join(outcome_names) + r')_spans\.txt$')
    for fname in listdir(STAT_DIR):
        if not fname.endswith('_spans.txt'):
            continue
        m = pattern.match(fname)
        if not m:
            continue
        band, region_safe, outcome = m.groups()
        region = region_safe.replace('_', ' ')
        key = (band, region)
        if key not in summary:
            summary[key] = {o: '' for o in outcome_names}

        spans_list = []
        in_fdr = False
        with open(join(STAT_DIR, fname), 'r') as f:
            for line in f:
                line = line.strip()
                if not in_fdr:
                    if line.lower().startswith('fdr-corrected'):
                        in_fdr = True
                    continue
                if line == '':
                    break
                m2 = re.match(r'([-\d\.]+)\s+to\s+([-\d\.]+)\s+s', line)
                if m2:
                    lo, hi = m2.groups()
                    spans_list.append(f'{lo},{hi}')

        summary[key][outcome] = '; '.join(spans_list)

    out_csv = join(STAT_DIR, 'band_region_spans_summary.csv')
    with open(out_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        header = ['band', 'region'] + outcome_names
        writer.writerow(header)
        for (band, region), row in sorted(summary.items()):
            writer.writerow([band, region] + [row[o] for o in outcome_names])

def plot_correlation_against_coordinates(data, outcome_names, band, region):
    fig, axs = plt.subplots(4, 3, figsize=(24, 16))
    cond_color  = {'real': 'black', 'perm': 'gray'}

    for coord_idx, coord in enumerate(['mni_x', 'mni_y', 'mni_z']):
        for outcome_idx, outcome in enumerate(outcome_names):
            ax = axs[outcome_idx, coord_idx]
            for cond_idx, cond in enumerate(['real']):
                for ch_idx in range(data[outcome][cond].shape[0]):
                    ax.scatter(np.abs(data[outcome]['ch_coordinates'][coord][ch_idx]),
                    np.mean(data[outcome][cond][ch_idx]), color=cond_color[cond])
            ax.set_title(f'{outcome} | {coord} | N = {data[outcome]["real"].shape[0]}')
            ax.set_xlabel('MNI')
            ax.set_ylabel('corr')
    plt.tight_layout()
    plt.savefig(join(PLOT_DIR, f'{band}_{region}_scatter_corr.png'), dpi=300)
    plt.savefig(join(PLOT_DIR, f'{band}_{region}_scatter_corr.svg'))
    plt.close(fig)

def main(band, region):
    corr_files = get_corr_files(band, region)
    if not corr_files:
        return

    outcome_names = list(get_outcome_dict().keys())
    data = load_data(corr_files, outcome_names)
    if data['WIN']['real'].shape[0] < 3:
        return

    plot_correlation_against_coordinates(data, outcome_names, band, region)

    stats_out, times = ttest(data, outcome_names)
    save_stats(stats_out, band, region, times, data, alpha=0.05)
    plot(data, outcome_names, stats_out, band, region)

if __name__ == '__main__':
    regions = ['ofc']
    bands   = ['delta', 'hfa']
    outcome_names = list(get_outcome_dict().keys())

    for region in regions:
        for band in bands:
            main(band, region)

    aggregate_spans(outcome_names)