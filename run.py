import argparse
import subprocess
from os import chmod
from pathlib import Path
from helpers.config import get_participant_ids

REGION = 'ofc'
JOB_DIR = Path('jobs')

ANALYSES = {
    'decoding': {'bands': ['tfr'], 'n_cores': 4, 'mem': 32},
    'behavior_correlation': {'bands': ['delta', 'hfa'], 'n_cores': 1, 'mem': 4},
}

def get_command(analysis, band, pid):
    if analysis == 'decoding':
        return f'python decoding.py --band {band} --pid {pid} --region {REGION}'
    return f'python behavior_correlation.py --id {pid} --band {band} --n-permutations 1000 --region {REGION}'

def create_shell_script(path, content):
    with open(path, 'w') as f:
        f.write(content)
    chmod(path, 0o755)

def main(analysis):
    participants = get_participant_ids()
    settings = ANALYSES[analysis]

    exec_dir = JOB_DIR / 'exec'
    error_dir = JOB_DIR / 'error'
    out_dir = JOB_DIR / 'out'
    for d in (exec_dir, error_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    for band in settings['bands']:

        for pid in participants:

            name = f'{analysis}_{band}_{pid}'
            script_path = exec_dir / f'{name}.sh'
            content = f'#!/bin/sh\n{get_command(analysis, band, pid)}\n'
            create_shell_script(str(script_path), content)

            cmd = [
                'qsub',
                '-cwd',
                '-N', name,
                '-l', f'mem_free={settings["mem"]}G',
                '-m', 'beas',
                '-e', str(error_dir),
                '-o', str(out_dir),
                '-p', '0',
                '-pe', 'threaded', f'{settings["n_cores"]}',
                str(script_path)
            ]

            subprocess.run(cmd, capture_output=True, text=True)

def parse_args():
    p = argparse.ArgumentParser(description='Submit per-participant jobs to the cluster')
    p.add_argument('--analysis', choices=list(ANALYSES), required=True)
    return p.parse_args()

if __name__ == '__main__':
    args = parse_args()
    main(args.analysis)
