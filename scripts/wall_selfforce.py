"""How big is the spurious net force of the rigid wall on itself from the PME mesh?

Usage: wall_selfforce.py <start.data> <platform> [precision]
All charges and LJ outside the wall are switched off, so the true net force on the wall is zero.
The wall is shifted in x across one mesh spacing; the residual is printed as a stress in MPa.
"""
import sys
import numpy as np
import openmm as mm
import openmm.unit as u
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import openmm_ice as oi

path, platform = sys.argv[1], sys.argv[2]
precision = sys.argv[3] if len(sys.argv) > 3 else 'single'
for tol in (1e-4, 1e-5):
    system, positions, info = oi.build(path, pme_tol=tol, wall_mobile=True)
    wall, n = info['wall'], info['n_atoms']
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    for i in range(nb.getNumParticles()):
        if i >= n or not wall[i]:
            nb.setParticleParameters(i, 0.0, 0.1, 0.0)
    props = {'Precision': precision} if platform in ('CUDA', 'OpenCL') else {}
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), props)
    area = info['box_A'][0] * info['box_A'][1] / 100
    grid = nb.getPMEParametersInContext(mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName('Reference')))  if False else None
    out = []
    for k in range(9):
        shift = k * 0.0125                      # nm; mesh spacing is about 0.07 to 0.11 nm
        p = positions.copy()
        p[:n][wall, 0] += shift
        ctx.setPositions(p)
        ctx.computeVirtualSites()
        f = ctx.getState(getForces=True, groups={1}).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        fw = f[:n][wall].sum(axis=0)
        out.append(fw / area * 1.66053907)
    out = np.array(out)
    print(f'tol {tol}: PME {nb.getPMEParametersInContext(ctx)[1:]}')
    print('  shift_A  self-stress x, y, z (MPa)')
    for k, o in enumerate(out):
        print(f'  {k * 0.125:6.3f}   {o[0]:8.3f} {o[1]:8.3f} {o[2]:8.3f}')
    print(f'  mean x {out[:, 0].mean():.3f}  spread x {out[:, 0].std():.3f} MPa')
