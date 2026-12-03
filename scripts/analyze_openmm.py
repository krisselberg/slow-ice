"""Friction stress from an OpenMM sliding run (openmm_ice.py slide).

Usage: analyze_openmm.py <friction.csv> [published_MPa]

Two readings, both in MPa and both averaged over every step of each 1 ps row:
  wall: minus the x force on the rigid top wall per area
  base: the x force on the frozen ice base per area (must agree with the wall once steady)
The mean over the rest stage is printed but not subtracted.
"""
import sys
import numpy as np

path = sys.argv[1]
published = float(sys.argv[2]) if len(sys.argv) > 2 else None
d = np.loadtxt(path, delimiter=',', skiprows=1)
t, wall, base, normal, dz, temp = d[:, 1], d[:, 2], d[:, 3], d[:, 4], d[:, 5], d[:, 6]
rest = t <= 0
rows_per_ns = 1.0 / np.median(np.diff(t))
print(f'rows {len(d)}  sliding time {t.max():.3f} ns')
print(f'rest stage ({-t.min():.2f} ns): wall {wall[rest].mean():.1f}  base {base[rest].mean():.1f} MPa (both should be near 0); '
      f'normal {normal[rest].mean():.1f} MPa (load is 10.0)')
print(f'{"window (ns of sliding)":>24}  {"wall":>7}  {"base":>7}  {"normal":>7}  {"wall dz A":>9}  {"T K":>6}')
edges = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 25, 30]
for a, b in zip(edges[:-1], edges[1:]):
    m = (t > a) & (t <= b + 1e-9)
    if m.sum() < 0.9 * (b - a) * rows_per_ns:
        continue
    print(f'{a:>11.2f} to {b:<6.2f}     {wall[m].mean():7.1f}  {base[m].mean():7.1f}  {normal[m].mean():7.1f}  {dz[m].mean():9.2f}  {temp[m].mean():6.1f}')


def block(x, nb=10):
    b = np.array([c.mean() for c in np.array_split(x, nb)])
    return x.mean(), b.std(ddof=1) / np.sqrt(nb)


for frac, label in ((0.5, 'second half'), (1 / 3, 'last third')):
    m = t > t.max() * (1 - frac)
    if t.max() < 1 or m.sum() < 100:
        continue
    (w, we), (b, be) = block(wall[m]), block(base[m])
    line = f'{label} of sliding ({t[m].min():.2f} to {t.max():.2f} ns): wall {w:.1f} +/- {we:.1f}   base {b:.1f} +/- {be:.1f} MPa (10 blocks)'
    print(line + (f'   published steady value {published}' if published else ''))
