import argparse
from os.path import join
from os import makedirs
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal, stats
from fractions import Fraction
from helpers.get_data import load_epochs
from helpers.config import get_data_dir, get_outcome_dict
from helpers.get_electrode import get_electrodes_in_region, get_electrode_coordinates

def resample_data(data, axis, target_samples):
    orig = data.shape[axis]
    if orig == target_samples:
        return data
    frac = Fraction(target_samples, orig).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    res = signal.resample_poly(data, up, down, axis=axis)
    if res.shape[axis] > target_samples:
        idx = [slice(None)]*res.ndim
        idx[axis] = slice(res.shape[axis]-target_samples, None)
        return res[tuple(idx)]
    elif res.shape[axis] < target_samples:
        return signal.resample(data, target_samples, axis=axis)
    else:
        return res
    
def get_electrode_list(pid, regions, data_dir):
    valid = []
    for region in regions:
        sel = get_electrodes_in_region(region,
                                       laterality='both',
                                       ids=[pid],
                                       root=data_dir,
                                       loc_level='b')
        valid += sel.get(pid, [])
    return list({e.lower() for e in valid})

def filter_channel_indices(ch_names, valid_list):
    return [i for i, ch in enumerate(ch_names) if ch.lower() in valid_list]

def define_directories(pid, band, region):
    out_dir = join('results/behavior_correlation/data', band, pid)
    plot_dir = join('results/behavior_correlation/data_plots', band, region)
    makedirs(out_dir, exist_ok=True)
    makedirs(plot_dir, exist_ok=True)
    return out_dir, plot_dir

def load_formatted_epochs(pid, data_dir, band, regions, target_samples, outcome_dict=None, outcome=None):

    if outcome is None:
        epochs, all_ch_full, all_times_s, _ = load_epochs(
            id=pid, root=data_dir, band=band,
            get_times=True, get_sfreq=True
        )
    else:
        epochs, all_ch_full, all_times_s, _ = load_epochs(
            id=pid, root=data_dir, band=band,
            outcome=outcome_dict[outcome],
            get_times=True, get_sfreq=True
        )

    epochs = resample_data(epochs, axis=2, target_samples=target_samples)

    for epo_idx in range(epochs.shape[0]):
        for ch_idx in range(epochs.shape[1]):
            epochs[epo_idx, ch_idx, :] = stats.zscore(epochs[epo_idx, ch_idx, :])

    all_times_s = np.linspace(-8, 2, epochs.shape[2])
    mask_all = (all_times_s >= -4) & (all_times_s <= 0.5)
    epochs = epochs[:, :, mask_all]

    ch_coordinates = {}

    if regions:
        valid = get_electrode_list(pid, regions, data_dir)

        for ch_name in valid:
            ch_coords = get_electrode_coordinates(pid, ch_name, data_dir)
            ch_coordinates[ch_name] = ch_coords

        idxs = filter_channel_indices(all_ch_full, valid)
        if not idxs:
            return
        epochs = epochs[:, idxs, :]
    else:
        epochs = epochs

    return epochs, ch_coordinates

def compute_correlation(outcome_df, epochs):

    ch_mean_epochs = np.mean(epochs, axis=0)
    
    outcome_df_times = outcome_df['t'].values
    outcome_df_times.sort()
    outcome_df_times = np.array(outcome_df_times)
    outcome_df_times = outcome_df_times[outcome_df_times <= 0]

    n_correlations = len(outcome_df_times)
    
    r_values = np.zeros((ch_mean_epochs.shape[0], n_correlations))

    for ch_idx in range(ch_mean_epochs.shape[0]):
        
        for start_time_idx, start_time in enumerate(outcome_df_times):
    
            outcome_df_cut = outcome_df[outcome_df['t'] >= start_time]
            outcome_df_cut_values = outcome_df_cut['raw'].values

            epochs_cut_values = ch_mean_epochs[ch_idx, start_time_idx:]
            
            r, _ = stats.pearsonr(epochs_cut_values, outcome_df_cut_values)
            r = r**2

            r_values[ch_idx, start_time_idx] = r

    return r_values

def compute_permuted_correlation(all_epochs, outcome_df, n_epochs_outcome, n_epochs_total, n_permutations, outcome_i):
    n_observations = len(outcome_df)
    downsampled_all_epochs = resample_data(all_epochs, axis=2, target_samples=n_observations)

    permuted_values = []

    for perm_i in range(n_permutations):
        np.random.seed(42 + (outcome_i * perm_i))
        random_epoch_idxs = np.random.choice(np.arange(n_epochs_total), size=n_epochs_outcome, replace=False)
        downsampled_random_epochs = downsampled_all_epochs[random_epoch_idxs, :, :]

        r_values_outcome_perm = compute_correlation(outcome_df, downsampled_random_epochs)
        permuted_values.append(r_values_outcome_perm)

    permuted_values = np.mean(permuted_values, axis=0)
    return permuted_values

def main(pid, band, regions, n_permutations=100):

    out_dir, plot_dir = define_directories(pid, band, regions[0])
    
    target_samples = 5001

    data_dir = get_data_dir()

    df = pd.read_csv(join(data_dir, 'online_cohort_choice_curves.csv'))
    df = df[(df['t'] >= -4000) & (df['t'] <= 500)]
    df = df.sort_values(by='t')

    outcome_dict = get_outcome_dict()
    outcome_names = list(outcome_dict)

    all_data = load_formatted_epochs(pid, data_dir, band, regions, target_samples)
    if all_data is None:
        return
    all_epochs, ch_coordinates = all_data
    n_epochs_total = all_epochs.shape[0]

    data = {}

    all_n_epochs = []
    for outcome in outcome_names:                                                                                                           
        outcome_epochs_tmp, _ = load_formatted_epochs(pid, data_dir, band, regions, target_samples,
                                                        outcome_dict=outcome_dict, outcome=outcome)                                          
        all_n_epochs.append(outcome_epochs_tmp.shape[0])                                                                                    
    min_n_epochs = min(all_n_epochs)

    for outcome_i, outcome in enumerate(outcome_names):

        outcome_df = df[df['OUTCOME_NAMES'] == outcome]

        outcome_epochs, ch_coordinates = load_formatted_epochs(pid, data_dir, band, regions, target_samples,
                                               outcome_dict=outcome_dict, outcome=outcome)

        if outcome_epochs.shape[0] > min_n_epochs:                                                                                          
            idx = np.random.default_rng(42 + outcome_i).choice(outcome_epochs.shape[0], size=min_n_epochs, replace=False)                   
            outcome_epochs = outcome_epochs[idx]                                                                                            

        
        n_observations = len(outcome_df)
        downsampled_outcome_epochs = resample_data(outcome_epochs, axis=2, target_samples=n_observations)

        r_values_outcome = compute_correlation(outcome_df, downsampled_outcome_epochs)
        r_values_outcome_permuted = compute_permuted_correlation(all_epochs, outcome_df, min_n_epochs, n_epochs_total, n_permutations, outcome_i)

        data[outcome] = {
            'real': r_values_outcome,
            'perm': r_values_outcome_permuted,
            'trace': np.mean(downsampled_outcome_epochs, axis=0),
            'behavior': outcome_df['raw'].values,
            'ch_coordinates': ch_coordinates,
        }

    np.save(join(out_dir, f'{pid}_{band}_{regions[0]}_corr.npy'), [data])

    fig, axs = plt.subplots(4, 2, figsize=(16, 16))
    cond_color = {'real': 'black', 'perm': 'gray'}
    corr_times = np.linspace(-4, 0, 81)
    trace_times = np.linspace(-4, 0.5, 91)
    for outcome_i, outcome in enumerate(outcome_names):

        corr_ax = axs[outcome_i, 0]
        for cond in ['real', 'perm']:
            ave = np.mean(data[outcome][cond], axis=0)
            sem = stats.sem(data[outcome][cond], axis=0)
            corr_ax.plot(corr_times, ave, color=cond_color[cond])
            corr_ax.fill_between(corr_times, ave-sem, ave+sem, color=cond_color[cond], alpha=0.2)
        corr_ax.set_ylabel('corr')
        corr_ax.set_title(f'{outcome} | N epochs = {data[outcome]["real"].shape[0]}')
        
        signal_ax = axs[outcome_i, 1]
        trace_ave = np.mean(data[outcome]['trace'], axis=0)
        trace_sem = stats.sem(data[outcome]['trace'], axis=0)
        signal_ax.plot(trace_times, trace_ave, color='black')
        signal_ax.fill_between(trace_times, trace_ave-trace_sem, trace_ave+trace_sem, color='black', alpha=0.2)
        signal_ax.set_ylabel('Trace')
        signal_ax_behavior = signal_ax.twinx()
        signal_ax_behavior.plot(trace_times, data[outcome]['behavior'], color='blue')
        signal_ax_behavior.set_ylabel('Probability of choosing slot machine')

    plt.suptitle(f'{pid} | {band} | {regions[0]} | N channels = {data[outcome]["real"].shape[1]} | N permutations = {n_permutations}')
    plt.savefig(join(plot_dir, f'{pid}_{band}_{regions[0]}_corr.png'), dpi=300)
    plt.clf()
    plt.close()

def parse_args():
    p = argparse.ArgumentParser(
        description='behavioral correlations'
    )
    p.add_argument('--id', required=True)
    p.add_argument('--band', required=True)
    p.add_argument('--region', required=True)
    p.add_argument('--n-permutations', type=int, default=100)
    return p.parse_args()

if __name__ == '__main__':
    args = parse_args()
    main(pid=args.id,
         band=args.band,
         regions=[args.region],
         n_permutations=args.n_permutations)