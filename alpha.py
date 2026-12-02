import os
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from os.path import join, exists, isdir
from scipy import signal
from scipy.stats import chi2
from fractions import Fraction
from mne.stats import fdr_correction
from helpers.config import get_data_dir, get_participant_ids
from helpers.get_data import get_behavior, get_good_trials_idxs
from helpers.get_electrode import get_electrodes_in_region

OUT_DIR = 'results/alpha'
DATA_OUT = join(OUT_DIR, 'data')

SAMPLES = 5001
WINDOW = 50
STEP = 10
TMIN = -3.0
TMAX = 1.5
BASELINE = 0.5

TFR_RANGE = np.logspace(np.log10(1), np.log10(150), 80)
ALPHA_RANGE = TFR_RANGE[(TFR_RANGE >= 8) & (TFR_RANGE <= 12)]

OUTCOME_CODES = {1: 'hit', 2: 'nmb', 3: 'nma', 4: 'fm'}
MIN_DUR = 0.1

COLORS = {'hit': 'red', 'nmb': '#E6B800', 'nma': 'purple', 'fm': 'green'}

def get_pids():
    data_dir = get_data_dir()
    all_pids = get_participant_ids()
    elec_map = get_electrodes_in_region('ofc', ids=all_pids, root=data_dir, loc_level='b')
    return [pid for pid, eles in elec_map.items()]

def resample(data, axis, SAMPLES):
    orig = data.shape[axis]
    if SAMPLES == orig:
        return data
    fraction = Fraction(SAMPLES, orig).limit_denominator(1000)
    up, down = fraction.numerator, fraction.denominator
    res = signal.resample_poly(data, up, down, axis=axis)
    new_n = res.shape[axis]
    if new_n > SAMPLES:
        idx = [slice(None)] * res.ndim
        idx[axis] = slice(new_n - SAMPLES, new_n)
        res = res[tuple(idx)]
    elif new_n < SAMPLES:
        res = signal.resample(res, SAMPLES, axis=axis)
    return res

def alpha_power(epochs_data, sfreq):
    n_cycles = ALPHA_RANGE / 2.0
    power = mne.time_frequency.tfr_array_morlet(
        epochs_data.astype(np.float64), sfreq=sfreq, freqs=ALPHA_RANGE,
        n_cycles=n_cycles, output='power', decim=1, n_jobs=4, verbose=False
    )
    return power.mean(axis=2)

def run_pid(pid):
    pid_out = join(DATA_OUT, pid)
    if isdir(pid_out):
        return

    data_dir = get_data_dir()

    behavior = get_behavior(pid, data_dir)
    good_idxs = get_good_trials_idxs(pid, data_dir)
    beh_rows = []
    for ci in good_idxs:
        trial = behavior[ci]
        outcome = OUTCOME_CODES.get(int(trial[3]), 'unknown')
        spin_start = float(trial[9]) / 1000.0
        beh_rows.append({'ID': pid, 'trial': len(beh_rows) + 1, 'outcome': outcome, 'spin_start': spin_start})
    beh_df = pd.DataFrame(beh_rows)

    chs = get_electrodes_in_region('ofc', laterality='both', ids=[pid], root=data_dir, loc_level='b').get(pid, [])
    chs = set(ch.lower() for ch in chs)
    if not chs:
        return

    raw_epo = join(data_dir, pid, f'{pid}_raw-epo.fif')
    if not exists(raw_epo):
        raise FileNotFoundError(f'epochs not found: {raw_epo}')
    epochs = mne.read_epochs(raw_epo, verbose=False)
    all_ch_names = epochs.info['ch_names']
    sfreq = epochs.info['sfreq']
    times = epochs.times

    ofc_idxs = [i for i, ch in enumerate(all_ch_names) if ch.lower() in chs]
    ch_names = [all_ch_names[i] for i in ofc_idxs]

    trials_orig = epochs.get_data(picks=ofc_idxs)
    trials_orig = trials_orig[np.array(good_idxs)]

    power = alpha_power(trials_orig, sfreq)

    resampled_times = np.linspace(times[0], times[-1], SAMPLES)
    masked_times = (resampled_times >= TMIN) & (resampled_times <= TMAX)
    trimmed_times = resampled_times[masked_times]
    window_starts = np.arange(0, len(trimmed_times) - WINDOW + 1, STEP, dtype=int)

    resampled_power = resample(power, axis=2, SAMPLES=SAMPLES)
    n_trials = resampled_power.shape[0]

    all_rows = []
    for ti in range(n_trials):
        beh = beh_df.iloc[ti]
        bs_end = beh.spin_start
        bs_beg = bs_end - BASELINE
        baseline_mask = (resampled_times >= bs_beg) & (resampled_times < bs_end)
        for ch_idx, ch_name in enumerate(ch_names):
            trace = resampled_power[ti, ch_idx, :]
            baseline = np.nanmean(trace[baseline_mask]) if baseline_mask.any() else np.nan
            difference = trace - baseline
            mu = np.nanmean(difference)
            sigma = np.nanstd(difference, ddof=1)
            trace_z = (difference - mu) / sigma if sigma > 0 else np.zeros_like(difference)
            trace_trim = trace_z[masked_times]

            for w_idx, start in enumerate(window_starts):
                seg = trace_trim[start:start + WINDOW]
                mean_w = float(np.nanmean(seg)) if seg.size == WINDOW else np.nan
                center = float(trimmed_times[start:start + WINDOW].mean())
                all_rows.append({
                    'ID': pid, 'trial': ti + 1, 'outcome': beh.outcome,
                    'channel': ch_name, 'window_index': w_idx,
                    'time': center, 'power': mean_w,
                })

    os.makedirs(pid_out, exist_ok=True)
    df_band = pd.DataFrame(all_rows)
    for ch_name, ch_df in df_band.groupby('channel'):
        ch_df.to_csv(join(pid_out, f'{pid}_{ch_name}.csv'), index=False)

def load_tables():
    trials, contacts = [], []
    for pid in sorted(os.listdir(DATA_OUT)):
        pid_dir = join(DATA_OUT, pid)
        if not isdir(pid_dir):
            continue
        per_channel = []
        for fname in sorted(os.listdir(pid_dir)):
            if not fname.endswith('.csv'):
                continue
            df = pd.read_csv(join(pid_dir, fname))
            df = df[df['outcome'].isin(['hit', 'nmb', 'nma', 'fm'])]
            if df.empty:
                continue
            df = df[['trial', 'window_index', 'time', 'power', 'outcome']].copy()
            per_channel.append(df)

            contact_df = df.groupby(['outcome', 'time'])['power'].mean().reset_index()
            contact_df['contact'] = fname[:-4]
            contacts.append(contact_df)
        if not per_channel:
            continue
        all_ch = pd.concat(per_channel, ignore_index=True)
        trial_avg = all_ch.groupby(['trial', 'window_index', 'time', 'outcome'])['power'].mean().reset_index()
        trial_avg['ID'] = pid
        trials.append(trial_avg)

    trial_df = pd.concat(trials, ignore_index=True)
    contact_df = pd.concat(contacts, ignore_index=True)
    return trial_df, contact_df

def fit(df_t):
    try:
        full = smf.mixedlm('power ~ C(outcome)', data=df_t, groups=df_t['ID']).fit(reml=False)
        null = smf.mixedlm('power ~ 1', data=df_t, groups=df_t['ID']).fit(reml=False)
    except Exception:
        return np.nan
    return 2 * (full.llf - null.llf)

def compute_stats(trial_df):
    trial_level = trial_df[['ID', 'trial', 'outcome']].drop_duplicates()
    n_trials = trial_level['outcome'].value_counts().to_dict()
    n_participants = trial_level.groupby('outcome')['ID'].nunique().to_dict()

    times = np.sort(trial_df['time'].unique())
    lr_stats = np.full(len(times), np.nan)
    for i, t in enumerate(times):
        lr_stats[i] = fit(trial_df[trial_df['time'] == t])

    df_diff = 3
    p_vals = chi2.sf(lr_stats, df=df_diff)
    valid = ~np.isnan(p_vals)
    reject = np.zeros(len(times), dtype=bool)
    p_fdr = np.full(len(times), np.nan)
    reject[valid], p_fdr[valid] = fdr_correction(p_vals[valid], alpha=0.05, method='indep')

    dt = np.median(np.diff(times))
    min_consecutive = max(1, int(round(MIN_DUR / dt)))
    idx = np.where(reject)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if idx.size else []
    spans = [(times[r[0]], times[r[-1]]) for r in runs if len(r) >= min_consecutive]

    stats_df = pd.DataFrame({'time': times, 'lr_stat': lr_stats, 'p_raw': p_vals, 'p_fdr': p_fdr, 'reject_fdr': reject})
    stats_df.to_csv(join(OUT_DIR, 'alpha_stats.csv'), index=False)

    with open(join(OUT_DIR, 'alpha_summary.txt'), 'w') as f:
        f.write(f'trials: {n_trials}\n')
        f.write(f'participants: {n_participants}\n')
        f.write(f'DFs: {df_diff}\n')
        f.write(f'min duration: {MIN_DUR} s ({min_consecutive} tp)\n\n')
        f.write('sig periods:\n')
        if spans:
            for lo, hi in spans:
                f.write(f'  {lo:.3f} to {hi:.3f} s\n')
        else:
            f.write('  None\n')

    return spans

def plot_traces(contact_df, spans):
    fig, ax = plt.subplots(1, 1, figsize=(15, 5))
    for lvl in ['hit', 'nmb', 'nma', 'fm']:
        sub = contact_df[contact_df['outcome'] == lvl]
        piv = sub.pivot(index='contact', columns='time', values='power')
        times = piv.columns.values
        mean = piv.mean(axis=0).values
        sem = piv.std(axis=0, ddof=1).values / np.sqrt(piv.shape[0])
        ax.plot(times, mean, color=COLORS[lvl], lw=2, label=f'{lvl} (n contacts={piv.shape[0]})')
        ax.fill_between(times, mean - sem, mean + sem, color=COLORS[lvl], alpha=0.2)

    ymin, ymax = ax.get_ylim()
    bar_y = ymin - 0.04 * (ymax - ymin)
    for lo, hi in spans:
        ax.plot([lo, hi], [bar_y, bar_y], color='black', lw=4, solid_capstyle='butt')
    ax.axvline(0, color='black', lw=1, linestyle='--')
    ax.set_xlim(-3, 1.5)
    ax.set_xlabel('Time')
    ax.set_ylabel('Power')
    ax.set_title('Alpha by outcome')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(join(OUT_DIR, 'alpha_traces.png'), dpi=300)
    fig.savefig(join(OUT_DIR, 'alpha_traces.svg'))
    plt.close(fig)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    for pid in get_pids():
        run_pid(pid)

    trial_df, contact_df = load_tables()
    spans = compute_stats(trial_df)
    plot_traces(contact_df, spans)

if __name__ == '__main__':
    main()