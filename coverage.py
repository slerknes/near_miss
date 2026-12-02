import os

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from nilearn import plotting
from nilearn.datasets import fetch_icbm152_2009
from nilearn.masking import compute_brain_mask
from skimage.measure import marching_cubes
from matplotlib import cm, colors as mcolors

from helpers.config import get_data_dir, get_participant_ids
from helpers.get_electrode import get_electrodes_in_region, get_electrode

OUT_DIR = 'results/coverage'

BRAIN_COLOR = 'lightgray'
BRAIN_OPACITY = 0.3

CONTACT_COLOR = 'red'
CONTACT_OPACITY = 1.0
CONTACT_RADIUS = 5.0
CONTACT_RESOLUTION = 20

BORDER_SCALE = 1.2
BORDER_COLOR = 'black'
BORDER_OPACITY = 0.3

VIEWS = {
    'top': dict(eye=dict(x=0, y=0, z=2.5)),
    'bottom': dict(eye=dict(x=0, y=0, z=-2.5)),
    'left': dict(eye=dict(x=-2.5, y=0, z=0)),
    'right': dict(eye=dict(x=2.5, y=0, z=0)),
}

def lowercase_keys(d):
    return {k.lower(): v for k, v in d.items()}

def assign_region_colors(regions, max_colors=30):
    base = list(cm.tab20.colors)
    extra = list(cm.tab20b.colors)
    palette = base + extra[: max_colors - len(base)]
    if len(regions) > len(palette):
        raise ValueError(f'more regions than colors!')
    return {region: mcolors.to_hex(palette[i]) for i, region in enumerate(regions)}

def plot_contacts(coords, colors, fname):
    if coords.shape[0] <= 1:
        return

    conn = np.zeros((len(coords), len(coords)))
    fig, ax = plt.subplots(figsize=(8, 4))
    plotting.plot_connectome(
        conn, coords,
        node_color=colors,
        node_size=5,
        display_mode='lzr',
        edge_threshold=0,
        axes=ax,
        annotate=False
    )
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)

def collect_coords(pid, ch_list, region, data_dir, only_resp, resp_band, color_map, loc_level):
    elec_info = get_electrode(pid, data_dir, loc_level)

    if only_resp:
        if resp_band is None:
            raise ValueError('no band set')
        stats_path = os.path.join(
            data_dir, pid, 'meta', f'{pid}_{resp_band}_bs_condition_contrast.npy'
        )
        try:
            stats = lowercase_keys(np.load(stats_path, allow_pickle=True)[0])
        except Exception:
            return np.empty((0, 3)), []

        ch_list = [ch for ch in ch_list
                   if len(stats[ch.lower()]['response'])]

    coords = []
    for ch in ch_list:
        mni = elec_info.get(ch, {}).get('mni')
        if mni is not None:
            coords.append(mni)
    coords = np.array(coords)
    colors = [color_map.get(region, '#000000')] * len(coords)
    return coords, colors

def process_plots(loc_level, regions, color_map,
                  only_resp, resp_band, out_root, by_subject):
    data_dir = get_data_dir()

    pids = get_participant_ids()

    resp_str = '_resp' if only_resp else '_resp-all'
    band_str = f'_{resp_band}' if only_resp else ''

    electrode_data = {
        pid: {region: 0 for region in regions} for pid in pids
    }
    for region in regions:
        elec_map = get_electrodes_in_region(
            region, laterality='both',
            ids=pids, root=data_dir, loc_level=loc_level
        )
        for pid, ch_list in elec_map.items():
            electrode_data[pid][region] = len(ch_list)
    
    electrode_data_final = {col_name: [] for col_name in ['pid'] + regions}
    for pid in pids:
        electrode_data_final['pid'].append(pid)
        for region in regions:
            electrode_data_final[region].append(electrode_data[pid][region])
    electrode_data_df = pd.DataFrame(electrode_data_final)

    electrode_data_df.to_csv(f'{out_root}/coverage_by_pid.csv')

    for region in regions:
        elec_map = get_electrodes_in_region(
            region, laterality='both',
            ids=pids, root=data_dir, loc_level=loc_level
        )

        if by_subject:
            for pid, ch_list in elec_map.items():
                coords, colors = collect_coords(
                    pid, ch_list, region, data_dir,
                    only_resp, resp_band, color_map, loc_level
                )
                if coords.size:
                    fname = os.path.join(
                        out_root, 'mni_plots', 'by_subject',
                        f'{loc_level}_{region}_{pid}{resp_str}{band_str}.png'
                    )
                    plot_contacts(coords, colors, fname)
                    fname = os.path.join(
                        out_root, 'mni_plots', 'by_subject',
                        f'{loc_level}_{region}_{pid}{resp_str}{band_str}.svg'
                    )
                    plot_contacts(coords, colors, fname)
        else:
            all_coords = []
            for pid, ch_list in elec_map.items():
                coords, _ = collect_coords(
                    pid, ch_list, region, data_dir,
                    only_resp, resp_band, color_map, loc_level
                )
                if coords.size:
                    all_coords.append(coords)
            if not all_coords:
                continue
            coords = np.vstack(all_coords)
            
            coords_df = pd.DataFrame(coords, columns=['x', 'y', 'z'])
            coords_df.to_csv(os.path.join(out_root, f'{loc_level}_{region}.csv'), index=False)

            colors = [color_map.get(region, '#000000')] * len(coords)
            fname = os.path.join(
                out_root, 'mni_plots', f'{loc_level}_{region}{resp_str}{band_str}.png'
            )
            plot_contacts(coords, colors, fname)
            fname = os.path.join(
                out_root, 'mni_plots', f'{loc_level}_{region}{resp_str}{band_str}.svg'
            )
            plot_contacts(coords, colors, fname)

def make_sphere(center, radius, resolution):
    u = np.linspace(0, 2*np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    u, v = np.meshgrid(u, v)
    x = radius * np.cos(u) * np.sin(v) + center[0]
    y = radius * np.sin(u) * np.sin(v) + center[1]
    z = radius * np.cos(v) + center[2]
    verts = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)

    nu, nv = u.shape
    faces = []
    for i in range(nv - 1):
        for j in range(nu - 1):
            idx = i * nu + j
            faces.append([idx,        idx + nu,        idx + 1])
            faces.append([idx + 1,    idx + nu,        idx + nu + 1])
    return verts, np.array(faces)

def plot_on_brain(csv_path, out_dir):
    df = pd.read_csv(csv_path)
    coords = df[['x', 'y', 'z']].values

    icbm = fetch_icbm152_2009()
    t1_img = nib.load(icbm['t1'])
    mask = compute_brain_mask(t1_img).get_fdata().astype(np.uint8)
    affine = t1_img.affine

    verts, faces, *_ = marching_cubes(volume=mask, level=0.5)
    verts_mni = nib.affines.apply_affine(affine, verts)

    data = []

    data.append(
        go.Mesh3d(
            x=verts_mni[:,0], y=verts_mni[:,1], z=verts_mni[:,2],
            i=faces[:,0], j=faces[:,1], k=faces[:,2],
            color=BRAIN_COLOR, opacity=BRAIN_OPACITY,
            flatshading=True, showscale=False
        )
    )

    for (x0, y0, z0) in coords:
        bv, bf = make_sphere((x0, y0, z0), CONTACT_RADIUS * BORDER_SCALE, CONTACT_RESOLUTION)
        data.append(
            go.Mesh3d(
                x=bv[:,0], y=bv[:,1], z=bv[:,2],
                i=bf[:,0], j=bf[:,1], k=bf[:,2],
                color=BORDER_COLOR, opacity=BORDER_OPACITY,
                flatshading=True, showscale=False
            )
        )
        sv, sf = make_sphere((x0, y0, z0), CONTACT_RADIUS, CONTACT_RESOLUTION)
        data.append(
            go.Mesh3d(
                x=sv[:,0], y=sv[:,1], z=sv[:,2],
                i=sf[:,0], j=sf[:,1], k=sf[:,2],
                color=CONTACT_COLOR, opacity=CONTACT_OPACITY,
                flatshading=True, showscale=False
            )
        )

    for name, cam in VIEWS.items():
        fig = go.Figure(data=data)
        fig.update_layout(
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                aspectmode='data',
                camera=cam
            ),
            margin=dict(l=0, r=0, t=0, b=0)
        )
        fig.write_image(os.path.join(out_dir, f'contacts_fullbrain_{name}.png'), width=800, height=800)
        fig.write_image(os.path.join(out_dir, f'contacts_fullbrain_{name}.svg'), width=800, height=800)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    loc_level = 'b'
    regions = ['ofc']
    color_map = assign_region_colors(regions)

    for by_subject in (False, True):
        process_plots(
            loc_level, regions, color_map,
            only_resp=False, resp_band=None,
            out_root=OUT_DIR, by_subject=by_subject
        )

    for region in regions:
        plot_on_brain(os.path.join(OUT_DIR, f'{loc_level}_{region}.csv'), OUT_DIR)

if __name__ == '__main__':
    main()
