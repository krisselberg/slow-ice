"""Friction stress from a local rerun of the authors' TIP4P/Ice + ClayFF input.

Usage: analyze_run.py <run_dir> <nequil_steps> [published_MPa]

Two independent measures, both in MPa:
  1. Global shear pressure, the authors' formula (bundle/authoring/
     bin_sm_width_friction_time_nird.py): -(pxz - offset) * 0.1, where offset
     is the mean over the no-sliding stage. Here the vacuum-corrected column
     pxz_slab is used, as the ClayFF input defines it.
  2. Force on the moving wall (fix setforce total, my added print):
     -(Fx / area), no offset needed.
Times are measured from the start of sliding. Timestep is 2 fs.
"""
import sys
import numpy as np

run_dir, nequil = sys.argv[1], int(sys.argv[2])
published = float(sys.argv[3]) if len(sys.argv) > 3 else None
DT_NS = 2e-6  # ns per step


def load(path):
    with open(path) as f:
        header = f.readline().lstrip('#').split()
    data = np.loadtxt(path, skiprows=1)
    return header, np.atleast_2d(data)


h, th = load(f'{run_dir}/000.thermo.out')
step = th[:, h.index('step')]
pxz_slab = th[:, h.index('pxz_slab')]
_, wf = load(f'{run_dir}/000.wallforce_setforce.out')
wstep, wsig = wf[:, 0], wf[:, 1]

eq = step <= nequil
offset = pxz_slab[eq].mean() if eq.any() else 0.0
sigma_p = -(pxz_slab - offset) * 0.1
sigma_w = -wsig * 0.1
t = (step - nequil) * DT_NS
tw = (wstep - nequil) * DT_NS

print(f'steps read: {int(step.max())}  sliding time so far: {t.max():.3f} ns'
      f'  distance slid at 10 m/s: {max(t.max(), 0) * 10:.1f} nm')
print(f'no-sliding stage: pxz_slab offset {offset * 0.1:.2f} MPa, '
      f'wall-force stress {sigma_w[tw <= 0].mean():.2f} MPa (should be ~0)')
print(f'{"window after sliding starts":>30}  {"from pxz":>9}  {"from wall":>9}')
edges = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5]
for a, b in zip(edges[:-1], edges[1:]):
    m, mw = (t > a) & (t <= b), (tw > a) & (tw <= b)
    if m.sum() < 5:
        continue
    print(f'{a:>14.2f} to {b:<5.2f} ns      {sigma_p[m].mean():9.1f}  {sigma_w[mw].mean():9.1f}')

# steady window: last 0.5 ns, block-averaged error bar
if t.max() >= 1.0:
    a = t.max() - 0.5
    for name, tt, ss in (('from pxz', t, sigma_p), ('from wall', tw, sigma_w)):
        x = ss[tt > a]
        nb = 5
        blocks = np.array([c.mean() for c in np.array_split(x, nb)])
        print(f'last 0.5 ns {name}: {x.mean():.1f} +/- {blocks.std(ddof=1) / np.sqrt(nb):.1f} MPa'
              f' (5 blocks)' + (f'   published steady value: {published} MPa' if published else ''))
