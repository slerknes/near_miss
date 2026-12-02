import os
import csv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rpy2.robjects as ro

from os.path import join
from rpy2.robjects import pandas2ri, globalenv

from helpers.config import get_data_dir, get_participant_ids
from helpers.get_data import get_behavior
from helpers.get_electrode import get_electrodes_in_region

pandas2ri.activate()

DATA_DIR = get_data_dir()
PARTICIPANT_IDS = get_participant_ids()
OUT_DIR = 'results/behavior'

OUTCOME_MAP = {1: 'hit', 2: 'nmb', 3: 'nma', 4: 'fm'}
RATING_DVS = ['decision_duration_s', 'willingness', 'happiness']
DURATION_DVS = ['spin_duration_ms', 'decel_duration_ms', 'total_duration_ms']

def to_pandas(r_df):
    if isinstance(r_df, pd.DataFrame):
        return r_df
    return pandas2ri.rpy2py_dataframe(r_df)

def write_lines(lines, out_fp):
    with open(out_fp, 'w') as f:
        f.write('\n'.join(lines) + '\n')

def make_file(output_file):
    header = ['ID', 'trial_number', 'outcome', 'willingness', 'happiness', 'decision_duration_s']
    with open(output_file, mode='w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        for pid in PARTICIPANT_IDS:
            try:
                behavior = get_behavior(pid, DATA_DIR)
            except FileNotFoundError:
                continue

            for trial_index, trial in enumerate(behavior):

                outcome_str = OUTCOME_MAP.get(trial[3], 'unknown')
                happiness = trial[5]
                willingness = trial[6]

                if trial_index < len(behavior) - 1:
                    next_trial = behavior[trial_index + 1]
                    decision_duration = next_trial[8] - next_trial[7]
                else:
                    decision_duration = ''

                happiness_val = '' if happiness == -1 else happiness
                willingness_val = '' if willingness == -1 else willingness

                writer.writerow([pid, trial_index + 1, outcome_str, willingness_val, happiness_val, decision_duration])

def main_model(df, dv):
    globalenv['df'] = pandas2ri.py2rpy(df)
    ro.r(r'''
        outcome_effect_single_dv <- function(df, dvar) {
            library(lme4)
            library(lmerTest)

            df$ID           <- factor(df$ID)
            df$outcome      <- factor(df$outcome)
            df$trial_number <- as.numeric(df$trial_number)

            form <- as.formula(paste0(dvar, " ~ trial_number * outcome + (1 + trial_number | ID)"))

            fit  <- lmer(form, data = df, REML = TRUE,
                         control = lmerControl(optimizer = "bobyqa",
                                               optCtrl = list(maxfun = 100000)))

            anova_table <- anova(fit, type = 3)

            return(list(model = fit, anova = anova_table))
        }
    ''')
    ro.r(f'res <- outcome_effect_single_dv(df, "{dv}")')
    anova_df = to_pandas(ro.r('as.data.frame(res$anova)'))
    anova_df.columns = [c.strip().replace(' ', '_').replace('/', '') for c in anova_df.columns]
    anova_df.index = list(ro.r('rownames(res$anova)'))
    return anova_df

def posthoc_model(df, dv, correction='fdr'):
    globalenv['df'] = pandas2ri.py2rpy(df)
    ro.r(r'''
        outcome_posthoc_single_dv <- function(df, dvar, corr_method) {
            library(lme4)
            library(lmerTest)
            library(emmeans)

            df$ID           <- factor(df$ID)
            df$outcome      <- factor(df$outcome)
            df$trial_number <- as.numeric(df$trial_number)

            form <- as.formula(paste0(dvar, " ~ trial_number + outcome + (1 + trial_number | ID)"))
            fit  <- lmer(form, data = df, REML = TRUE,
                         control = lmerControl(optimizer = "bobyqa",
                                               optCtrl = list(maxfun = 100000)))

            emm <- emmeans(fit, ~ outcome)

            ph <- contrast(emm, method = "pairwise", adjust = corr_method)

            ph_df <- as.data.frame(ph)
            return(ph_df)
        }
    ''')
    ro.r(f'res_ph <- outcome_posthoc_single_dv(df, "{dv}", "{correction}")')
    ph_df = to_pandas(ro.r('res_ph'))
    ph_df.columns = [c.strip().replace(' ', '_').replace('/', '') for c in ph_df.columns]
    return ph_df

def outcome_effect(df, dv):
    df = df.dropna(subset=[dv])

    descriptives = []
    for outcome in ['fm', 'hit', 'nma', 'nmb']:
        dv_vals = df[df['outcome'] == outcome][dv].values
        descriptives.append({'outcome': outcome, 'mean': np.mean(dv_vals), 'std': np.std(dv_vals)})
    pd.DataFrame(descriptives).to_csv(join(OUT_DIR, f'{dv}_descriptives.csv'), index=False)

    main_model(df, dv).to_csv(join(OUT_DIR, f'{dv}_anova.csv'))
    posthoc_model(df, dv).to_csv(join(OUT_DIR, f'{dv}_posthoc.csv'), index=False)

def test_dv(output_fn, dv):
    df = pd.read_csv(output_fn)

    pids = df['ID'].unique()
    n_total = [len(df[df['ID'] == pid]) for pid in pids]

    df['trial_number'] = pd.to_numeric(df['trial_number'], errors='coerce')

    if dv == 'decision_duration_s':
        df = df[df[['willingness', 'happiness']].isna().all(axis=1)]

    df = df.dropna(subset=[dv])

    n_reports = [len(df[df['ID'] == pid]) for pid in pids]

    n_reports_df = pd.DataFrame({'ID': pids, 'n_reports': n_reports, 'n_total': n_total})
    n_reports_df['proportion'] = n_reports_df['n_reports'] / n_reports_df['n_total']
    n_reports_df.to_csv(join(OUT_DIR, f'{dv}_n_reports.csv'), index=False)

    outcome_effect(df, dv)

def plot_dv(output_fn, dv):
    df = pd.read_csv(output_fn)

    if dv == 'decision_duration_s':
        df = df[df[['willingness', 'happiness']].isna().all(axis=1)]
    df = df.dropna(subset=[dv])

    pids = df['ID'].unique()

    outcomes = ['hit', 'nmb', 'nma', 'fm']
    n_outcomes = len(outcomes)

    all_ave_reports = []

    for outcome in outcomes:
        ave_reports = [
            np.mean(df[(df['ID'] == pid) & (df['outcome'] == outcome)][dv].values)
            for pid in pids
        ]
        all_ave_reports.append(ave_reports)

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    positions = np.arange(n_outcomes)

    parts = ax.violinplot(
        dataset=all_ave_reports,
        positions=positions,
        showextrema=False,
        showmeans=False,
        showmedians=False
    )

    for pc in parts['bodies']:
        pc.set_facecolor('#D43F3A')
        pc.set_edgecolor('black')
        pc.set_alpha(0.6)

    ax.boxplot(
        all_ave_reports,
        positions=positions,
        widths=0.15,
        notch=True,
        patch_artist=True,
        showcaps=True,
        boxprops=dict(facecolor='white', edgecolor='black', linewidth=1),
        whiskerprops=dict(color='black', linewidth=1),
        capprops=dict(color='black', linewidth=1),
        medianprops=dict(color='black', linewidth=2),
        flierprops=dict(marker='o', color='gray', alpha=0.4, markersize=4)
    )

    for idx, ave_reports in enumerate(all_ave_reports):
        jitter = (np.random.rand(len(ave_reports)) - 0.5) * 0.1
        ax.scatter(np.full(len(ave_reports), idx) + jitter,
                   ave_reports,
                   color='black',
                   alpha=0.6,
                   s=20)

    ax.set_xticks(positions)
    ax.set_xticklabels(outcomes)
    ax.set_xlim(-0.5, n_outcomes - 0.5)
    ax.set_ylabel(f'Average {dv}')
    ax.set_title('subject averages')

    plt.tight_layout()

    plt.savefig(join(OUT_DIR, f'{dv}.png'), dpi=300)
    plt.savefig(join(OUT_DIR, f'{dv}.svg'))
    plt.close()

def get_eligible_pids(region='ofc', loc_level='b', min_contacts=5):
    elec_map = get_electrodes_in_region(region, ids=PARTICIPANT_IDS, root=DATA_DIR, loc_level=loc_level)
    return [pid for pid, eles in elec_map.items() if len(eles) >= min_contacts]

def build_timing_df():
    rows = []
    for pid in get_eligible_pids():
        try:
            behavior = get_behavior(pid, DATA_DIR)
        except FileNotFoundError:
            continue

        for i, trial in enumerate(behavior):
            start_spin = trial[9]
            start_decel = trial[10]
            outcome_time = trial[11]

            rows.append({
                'ID': pid,
                'trial_number': i + 1,
                'outcome': OUTCOME_MAP.get(trial[3], 'unknown'),
                'spin_duration_ms': start_decel - start_spin,
                'decel_duration_ms': outcome_time - start_decel,
                'total_duration_ms': outcome_time - start_spin,
            })

    return pd.DataFrame(rows)

def duration_descriptives(df):
    records = []
    for dv in DURATION_DVS:
        records.append({'dv': dv, 'outcome': 'overall', 'mean': df[dv].mean(), 'std': df[dv].std()})
        for outcome in ['hit', 'nma', 'nmb', 'fm']:
            subset = df[df['outcome'] == outcome][dv]
            records.append({'dv': dv, 'outcome': outcome, 'mean': subset.mean(), 'std': subset.std()})
    pd.DataFrame(records).to_csv(join(OUT_DIR, 'duration_descriptives.csv'), index=False)

def duration_binary_glmm(df):
    df = df.copy()
    df['win'] = (df['outcome'] == 'hit').astype(int)

    globalenv['df'] = pandas2ri.py2rpy(df)

    ro.r(r'''
        library(lme4)

        df$ID <- factor(df$ID)
        df$spin_duration_ms <- as.numeric(df$spin_duration_ms)
        df$win <- as.integer(df$win)

        fit <- glmer(win ~ spin_duration_ms + (1 | ID),
                     data = df, family = binomial,
                     control = glmerControl(optimizer = "bobyqa",
                                            optCtrl = list(maxfun = 100000)))

        out <- capture.output(print(summary(fit)))
    ''')
    write_lines(list(ro.r('out')), join(OUT_DIR, 'spin_duration_binary_glmm.txt'))

def duration_multinomial_glmm(df):
    globalenv['df'] = pandas2ri.py2rpy(df)

    ro.r(r'''
        library(nnet)

        df$ID      <- factor(df$ID)
        df$outcome <- relevel(factor(df$outcome), ref = "fm")
        df$spin_duration_ms <- as.numeric(df$spin_duration_ms)

        fit <- multinom(outcome ~ spin_duration_ms + ID, data = df, trace = FALSE)

        z <- summary(fit)$coefficients[, "spin_duration_ms"] /
             summary(fit)$standard.errors[, "spin_duration_ms"]
        p <- 2 * pnorm(abs(z), lower.tail = FALSE)

        out <- c("Coefficients:", capture.output(print(summary(fit)$coefficients)),
                 "", "Std. Errors:", capture.output(print(summary(fit)$standard.errors)),
                 "", "Wald test for spin_duration_ms:", capture.output(print(data.frame(z = z, p = p))))
    ''')
    write_lines(list(ro.r('out')), join(OUT_DIR, 'spin_duration_multinomial.txt'))

def duration_lmm(df):
    globalenv['df'] = pandas2ri.py2rpy(df)

    for dv in DURATION_DVS:
        ro.r(f'''
            library(lme4)
            library(lmerTest)

            df$ID      <- factor(df$ID)
            df$outcome <- factor(df$outcome)

            fit <- lmer({dv} ~ outcome + (1 | ID), data = df, REML = TRUE,
                        control = lmerControl(optimizer = "bobyqa",
                                              optCtrl = list(maxfun = 100000)))

            out <- c("ANOVA (Type III):", capture.output(print(anova(fit, type = 3))),
                     "", "Fixed effects:", capture.output(print(summary(fit)$coefficients)))
        ''')
        write_lines(list(ro.r('out')), join(OUT_DIR, f'{dv}_lmm.txt'))

def plot_durations(df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    titles = ['Spin Duration', 'Deceleration Duration', 'Total Duration']
    order = ['hit', 'nma', 'nmb', 'fm']

    for ax, dv, title in zip(axes, DURATION_DVS, titles):
        data = [df[df['outcome'] == o][dv].values for o in order]
        ax.violinplot(data, positions=range(len(order)), showmeans=True, showmedians=True)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_ylabel('ms')
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(join(OUT_DIR, 'durations.png'), dpi=150)
    plt.savefig(join(OUT_DIR, 'durations.svg'))
    plt.close()

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    output_fn = join(OUT_DIR, 'behavior_events.csv')
    make_file(output_fn)

    for dv in RATING_DVS:
        plot_dv(output_fn, dv)
        test_dv(output_fn, dv)

    timing_df = build_timing_df()
    timing_df.to_csv(join(OUT_DIR, 'duration_events.csv'), index=False)

    duration_descriptives(timing_df)
    duration_binary_glmm(timing_df)
    duration_multinomial_glmm(timing_df)
    duration_lmm(timing_df)
    plot_durations(timing_df)

if __name__ == '__main__':
    main()
