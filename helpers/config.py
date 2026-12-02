import pandas as pd
from os.path import join

def get_data_dir():
    return 'DATA'

def get_regions(loc_level):
    df = pd.read_csv(join(get_data_dir(), 'nm_electrodes.csv'))
    df = df[df['exclude'] == False]
    if loc_level == 'b':
        return ['ofc']
    
    region_counts = {}
    for idx, row in df.iterrows():

        locs = [row[f'loc_{loc_level}_{num}'] for num in range(1, 4)]
        locs = [loc.lower() for loc in locs if pd.notna(loc)]

        for loc in locs:
            region_counts[loc] = region_counts.get(loc, 0) + 1
    return [region for region, count in region_counts.items() if count > 10]

def get_participant_ids():
    # ANONYMYZED
    return [
        ''
    ]

def get_outcome_dict():
    return {
        'WIN': 'hit',
        'NMB': 'nmb',
        'NMA': 'nma',
        'FM': 'fm'
    }