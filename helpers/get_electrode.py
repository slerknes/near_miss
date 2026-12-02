import pandas as pd
from os.path import join, exists
from scipy.io import loadmat

def get_electrodes_in_region_old(region, laterality='both', ids=[], root=None):    
    data = {}
    for id in ids:
        id_eles = []
        electrodes_path = join(root, id, f'{id}_elecCoordAndLabels_2.mat')

        if not exists(electrodes_path):
            continue

        electrodes_dict = loadmat(electrodes_path, simplify_cells=True)

        anatomical_data = electrodes_dict['anat_labels_clean']

        for ele in anatomical_data:
            
            if isinstance(ele[3], str):
                if ele[3] == region:
                    id_eles.append(ele[0])
            else:
                for e in ele[3]: 
                    if e == region:
                        id_eles.append(ele[0])

        if len(id_eles):
            data[id] = id_eles
            
    return data

def get_all_regions(ids, root):
    regions = []
    for id in ids:
        electrodes_path = join(root, id, f'{id}_elecCoordAndLabels_2.mat')
        if not exists(electrodes_path):
            continue
        electrodes_dict = loadmat(electrodes_path, simplify_cells=True)
        anatomical_data = electrodes_dict['anat_labels_clean']
        for ele in anatomical_data:
            if isinstance(ele[3], str):
                e = ele[3]
                if not e in regions:
                    regions.append(e)
            else:
                for e in ele[3]:
                    if not e in regions:
                        regions.append(e)
    return regions


def get_electrode(id, root, loc_level):
    electrodes_path = join(root, 'nm_electrodes.csv')
    electrodes_df = pd.read_csv(electrodes_path)
    electrodes_df = electrodes_df[electrodes_df['id'] == id]
    electrodes_df = electrodes_df[electrodes_df['exclude'] == False]
    
    electrodes_info = {}

    for _, row in electrodes_df.iterrows():
        bip_ele_name = row['ch_name']
        mni = [row['mni_x'], row['mni_y'], row['mni_z']]

        locs = [row[f'loc_{loc_level}_{num}'] for num in range(1, 4)]
        locs = [loc.lower() for loc in locs if pd.notna(loc)]

        for loc in locs:
            electrodes_info[bip_ele_name] = {
                'mni': mni,
                'loc': loc
            }

    return electrodes_info

def get_all_electrodes(ids=[], root=None):
    
    data = {}

    for id in ids:

        electrodes_path = join(root, 'nm_electrodes.csv')
        electrodes_df = pd.read_csv(electrodes_path)
        electrodes_df = electrodes_df[electrodes_df['id'] == id]
        electrodes_df = electrodes_df[electrodes_df['exclude'] == False]

        id_eles = []

        for _, row in electrodes_df.iterrows():
            bip_ele_name = row['ch_name']

            id_eles.append(bip_ele_name)

        if len(id_eles):
            data[id] = id_eles

    return data

def get_electrode_coordinates(pid, ch_name, root=None):
    electrodes_path = join(root, 'nm_electrodes.csv')
    electrodes_df = pd.read_csv(electrodes_path)
    electrodes_df = electrodes_df[electrodes_df['id'] == pid]
    electrodes_df = electrodes_df[electrodes_df['exclude'] == False]

    electrode_df = electrodes_df[electrodes_df['ch_name'].str.lower() == ch_name.lower()]

    return {
        'mni_x': electrode_df['mni_x'].values[0],
        'mni_y': electrode_df['mni_y'].values[0],
        'mni_z': electrode_df['mni_z'].values[0],
        'acpc_x': electrode_df['acpc_x'].values[0],
        'acpc_y': electrode_df['acpc_y'].values[0],
        'acpc_z': electrode_df['acpc_z'].values[0],
    }

def get_electrodes_in_region(region, laterality='both', ids=[], root=None, loc_level=None):
    data = {}

    for id in ids:

        electrodes_path = join(root, 'nm_electrodes.csv')
        electrodes_df = pd.read_csv(electrodes_path)
        electrodes_df = electrodes_df[electrodes_df['id'] == id]
        electrodes_df = electrodes_df[electrodes_df['exclude'] == False]

        id_eles = []

        for _, row in electrodes_df.iterrows():
            bip_ele_name = row['ch_name']

            locs = [row[f'loc_{loc_level}_{num}'] for num in range(1, 4)]
            locs = [loc.lower() for loc in locs if pd.notna(loc)]

            if region.lower() in locs:
                id_eles.append(bip_ele_name)

        if len(id_eles):
            data[id] = id_eles
            
    return data