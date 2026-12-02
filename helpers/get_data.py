import mne
import numpy as np
from os.path import join
from os.path import join, exists
from scipy.io import loadmat

def get_behavior(id, dir):
    behavior_path = join(dir, id, f'{id}_behavior.mat')
    if not exists(behavior_path):
        raise FileNotFoundError(f'Behavior file not found: {behavior_path}')
    behavior_dict = loadmat(behavior_path, simplify_cells=True)
    return behavior_dict['dataBehav']

def get_start_spin_times(id, root, outcome, times, max_n_trials=0, return_all_trials=False):
    trials = get_behavior(id, root)
    start_spin_ms = trials[:, 9]
    times_ms = times * 1000
    spin_onset_tp = np.array([np.argmin(np.abs(times_ms - start_spin)) for start_spin in start_spin_ms])
    if return_all_trials:
        return spin_onset_tp
    select_trial_idxs = get_selected_trials(id, outcome, root, max_n_trials=max_n_trials)
    return spin_onset_tp[select_trial_idxs]

def get_start_decel_times(id, root, outcome, times, max_n_trials=0, return_all_trials=False):
    trials = get_behavior(id, root)
    start_decel_ms = trials[:, 10]
    times_ms = times * 1000
    spin_decel_tp = np.array([np.argmin(np.abs(times_ms - start_spin)) for start_spin in start_decel_ms])
    if return_all_trials:
        return spin_decel_tp
    select_trial_idxs = get_selected_trials(id, outcome, root, max_n_trials=max_n_trials)
    return spin_decel_tp[select_trial_idxs]


def get_outcome_trial_idxs(id, outcome=None, root=None, max_n_trials=0):
    trials = get_behavior(id, root)

    outcome_map = {
        'hit': [1],
        'nma': [3],
        'nmb': [2],
        'fm': [4],
        'nm': [2, 3],
        'miss': [2, 3, 4],
        'all': [1, 2, 3, 4]
    }

    if outcome in outcome_map:
        indices = np.concatenate([np.argwhere(trials[:, 3] == val)[:, 0] for val in outcome_map[outcome]])
        return np.sort(indices)
    else:
        return np.arange(0, len(trials))

def get_good_trials_idxs(id, root):
    good_trials_path = join(root, id, f'{id}_data_goodTrials.mat')
    good_trials_dict = loadmat(good_trials_path, simplify_cells=True)
    good_trials_idxs = good_trials_dict['idxGoodTrials'] - 1
    return good_trials_idxs

def get_selected_trials(id, outcome=None, root=None, max_n_trials=0):
    outcome_trial_idxs = get_outcome_trial_idxs(id, outcome, root, max_n_trials)
    good_trial_idxs = get_good_trials_idxs(id, root)
    select_trial_idxs = np.intersect1d(outcome_trial_idxs, good_trial_idxs)
    return select_trial_idxs

def load_start_spin_tps(dir, id, drop_bad_trials=False):
    behavior = get_behavior(id, dir)
    start_spin_times_ms = behavior[:, 9]
    
    if id in ['ANONYMIZED']:
        start_spin_times_tps = (start_spin_times_ms / 1000) * 500
        start_spin_times_tps = np.abs(np.array(start_spin_times_tps, dtype=int))
    elif id in ['ANONYMIZED']:
        start_spin_times_tps = (start_spin_times_ms / 1000) * 512
        start_spin_times_tps = np.abs(np.array(start_spin_times_tps, dtype=int))
    else:
        start_spin_times_tps = np.abs(np.array(start_spin_times_ms, dtype=int))

    if drop_bad_trials:
        select_trial_idxs = get_selected_trials(id, None, dir, max_n_trials=len(start_spin_times_tps))
        return start_spin_times_tps[select_trial_idxs]

    return start_spin_times_tps

def load_start_spin_tps_ch_subset(dir, id, condition, drop_bad_trials=False):
    all_start_spin_tps = load_start_spin_tps(dir, id, drop_bad_trials=drop_bad_trials)
    selected_idxs = get_selected_trials(id, outcome=condition, root=dir)
    return all_start_spin_tps[selected_idxs]

def apply_baseline_correction(band, id, root, data, sfreq):
    bs_tps = load_start_spin_tps(root, id)
    bs_len = int(0.2 * sfreq)

    for ch_idx in range(data.shape[1]):
        for epo_i in range(data.shape[0]):
            if band in ['tfr']:
                bs_tp = int(bs_tps[epo_i] * 0.2)
                bs_beg, bs_end = bs_tp - bs_len, bs_tp
                bs = np.mean(data[epo_i, ch_idx, :, bs_beg:bs_end], axis=1)
                for freq_i in range(bs.shape[0]):
                    data[epo_i, ch_idx, freq_i] = np.log10(data[epo_i, ch_idx, freq_i] / bs[freq_i])
            else:
                bs_tp = int(bs_tps[epo_i])
                bs_len = int(0.2 * sfreq)
                bs_beg, bs_end = bs_tps[epo_i] - bs_len, bs_tps[epo_i]
                bs = np.mean(data[epo_i, ch_idx, bs_beg:bs_end])
                data[epo_i, ch_idx] -= bs

    return data


def load_epochs(id, electrodes=[], root=None, band='', outcome=None, dtw_run=False, get_times=False, get_sfreq=False, baseline_correct=False):
    epochs_path = join(root, id, f'{id}_dtw-bs_{band}-epo.fif') if dtw_run else join(root, id, f'{id}_{band}-epo.fif')
    epochs = mne.read_epochs(epochs_path, verbose=40)
    if len(electrodes):
        chs_to_drop = [ch for ch in epochs.info['ch_names'] if not ch in electrodes]
        epochs = epochs.drop_channels(chs_to_drop)

    epochs.load_data()

    if baseline_correct:
        epochs._data = apply_baseline_correction(band, id, root, epochs._data, epochs.info['sfreq'])
    select_trial_idxs = get_selected_trials(id, outcome, root, max_n_trials=epochs._data.shape[0])

    if get_times:
        if get_sfreq:
            return epochs._data[select_trial_idxs], epochs.info['ch_names'], epochs.times, epochs.info['sfreq']
        else:
            return epochs._data[select_trial_idxs], epochs.info['ch_names'], epochs.times
    else:
        if get_sfreq:
            return epochs._data[select_trial_idxs], epochs.info['ch_names'], epochs.info['sfreq']
        else:
            return epochs._data[select_trial_idxs], epochs.info['ch_names']


def load_tfr(id, electrodes=[], root=None, outcome='', dtw_run=False, get_times=False, get_sfreq=False, baseline_correct=False):
    tfr_path = join(root, id, f'{id}_dtw-bs-tfr.h5') if dtw_run else join(root, id, f'{id}-tfr.h5')

    tfr = mne.time_frequency.read_tfrs(tfr_path, verbose=40)[0]

    if len(electrodes):
        chs_to_drop = [ch for ch in tfr.info['ch_names'] if not ch in electrodes]
        tfr = tfr.drop_channels(chs_to_drop)

    if baseline_correct:
        tfr._data = apply_baseline_correction('tfr', id, root, tfr._data, tfr.info['sfreq'])

    select_trial_idxs = get_selected_trials(id, outcome, root, max_n_trials=tfr._data.shape[0])

    if get_times:
        if get_sfreq:
            return tfr._data[select_trial_idxs], tfr.info['ch_names'], tfr.times, None
        else:
            return tfr._data[select_trial_idxs], tfr.info['ch_names'], tfr.times
    else:
        if get_sfreq:
            return tfr._data[select_trial_idxs], tfr.info['ch_names'], None
        else:
            return tfr._data[select_trial_idxs], tfr.info['ch_names']

def load_data(band, id, conditions, data_dir, dtw_run=False, get_times=False, get_sfreq=False, baseline_correct=False):
    if band == 'tfr':
        results = {o: load_tfr(id, root=data_dir, get_times=get_times, get_sfreq=get_sfreq, dtw_run=dtw_run, outcome=o, baseline_correct=baseline_correct) for o in conditions}
    else:
        results = {o: load_epochs(id, root=data_dir, band=band, get_times=get_times, get_sfreq=get_sfreq, dtw_run=dtw_run, outcome=o, baseline_correct=baseline_correct) for o in conditions}
    epoch_data = {o: res[0] for o, res in results.items()}
    ch_names = results[conditions[0]][1]
    
    if get_times:
        times = results[conditions[0]][2]
        if get_sfreq:
            sfreq = results[conditions[0]][3]
            return epoch_data, ch_names, times, sfreq
        else:
            return epoch_data, ch_names, times
    else:
        if get_sfreq:
            sfreq = results[conditions[0]][2]
            return epoch_data, ch_names, sfreq
        else:
            return epoch_data, ch_names

def load_data_ave(id, data_dir, dtw=False):
    file_name = f'{id}_dtw-bs_averages.npy' if dtw else f'{id}_averages.npy'
    data = np.load(join(data_dir, id, file_name), allow_pickle=True)[0]
    return data