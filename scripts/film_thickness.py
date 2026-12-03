"""Liquid-like film thickness per trajectory frame, following the paper's SM section V.1.

Usage: film_thickness.py <frames.lammpstrj> <nequil_steps> [timestep_fs, default 2]

Each water oxygen is classed ice-like if polyhedral template matching finds
cubic or hexagonal diamond with 0.01 < RMSD < 0.25. A tanh step is fitted to
the z-histogram of ice-like oxygens (ice surface) and to the silica atoms
(glass surface). Thickness h = z_silica - z_ice.
"""
import sys
import numpy as np
from scipy.optimize import curve_fit
from ovito.io import import_file
from ovito.modifiers import (DeleteSelectedModifier, ExpressionSelectionModifier,
                             PolyhedralTemplateMatchingModifier)

path, nequil = sys.argv[1], int(sys.argv[2])
dt_fs = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
PTM = PolyhedralTemplateMatchingModifier


def falling(z, a, z0, k):
    return a / 2 * (1 - np.tanh((z - z0) / k))


def rising(z, a, z0, k):
    return a / 2 * (1 + np.tanh((z - z0) / k))


def step_fit(func, z, lo, hi, guess):
    hist, edges = np.histogram(z, bins=np.arange(lo, hi, 1.0))
    mid = 0.5 * (edges[1:] + edges[:-1])
    p, _ = curve_fit(func, mid, hist, p0=[hist.max(), guess, 2.0], maxfev=20000)
    return p[1]


# silica: every non-water atom; water oxygens: type 1
raw = import_file(path, multiple_frames=True)
water = import_file(path, multiple_frames=True)
water.modifiers.append(ExpressionSelectionModifier(expression='ParticleType != 1'))
water.modifiers.append(DeleteSelectedModifier())
ptm = PTM(output_rmsd=True)
for t in (PTM.Type.FCC, PTM.Type.HCP, PTM.Type.BCC, PTM.Type.ICO, PTM.Type.SC):
    ptm.structures[t].enabled = False
ptm.structures[PTM.Type.CUBIC_DIAMOND].enabled = True
ptm.structures[PTM.Type.HEX_DIAMOND].enabled = True
water.modifiers.append(ptm)

print('step  t_slide_ns  z_ice_A  z_silica_A  h_A')
for f in range(water.source.num_frames):
    d = water.compute(f)
    step = d.attributes['Timestep']
    z = np.asarray(d.particles.positions)[:, 2]
    st = np.asarray(d.particles['Structure Type'])
    rmsd = np.asarray(d.particles['RMSD'])
    ice = ((st == PTM.Type.CUBIC_DIAMOND) | (st == PTM.Type.HEX_DIAMOND)) & (rmsd > 0.01) & (rmsd < 0.25)
    r = raw.compute(f)
    types = np.asarray(r.particles.particle_types)
    zs = np.asarray(r.particles.positions)[:, 2][types >= 3]
    ztop_ice = np.percentile(z[ice], 99)
    z_ice = step_fit(falling, z[ice], z[ice].min() + 15, zs.min() + 25, ztop_ice)
    z_sil = step_fit(rising, zs, z[ice].max() - 25, zs.min() + 30, zs.min() + 3)
    print(f'{step:7d}  {(step - nequil) * dt_fs * 1e-6:7.3f}  {z_ice:8.2f}  {z_sil:8.2f}  {z_sil - z_ice:6.2f}', flush=True)
