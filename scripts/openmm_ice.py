"""TIP4P/Ice + ClayFF ice-glass slab in OpenMM, built from the authors' LAMMPS data file.

Usage:
  openmm_ice.py energy <start.data> [platform]            single-point energy, to compare with LAMMPS
  openmm_ice.py bench  <start.data> <platform> <precision> <dt_fs> <steps> [pme_tol]
  openmm_ice.py slide  <start.data> <platform> <precision> <outdir> <nequil_steps> <nslide_steps> [key=value ...]
      keys: vel (A/ps, default 0.1), tol (PME, 1e-4), dt (fs, 2), cut (A of ice removed from the bottom, 0),
            lth (A of thermostatted ice, 37), hmass (water hydrogen mass, off), nve (1 = no thermostat, no sliding)

Force field as in the authors' input: lj/cut/tip4p/long (OM 0.1577 A, LJ cut 9.0 A, arithmetic
mixing, no tail correction), harmonic silanol O-H bond, rigid water. One cutoff of 9.0 A is used
for both LJ and real-space Coulomb (LAMMPS used 8.5 A for Coulomb; the total is the same up to
the Ewald accuracy).

energy and bench modes: the bottom ice layer and the top glass layer are held fixed (mass 0), no wall.

slide mode follows the authors' input (000.inp):
  - bottom 3 A of ice frozen (here: whole molecules by oxygen position);
  - top 3 A of glass is a rigid wall: x velocity fixed (0 at rest, then vel), y velocity 0, free in z
    under a 100 bar load (here it only translates; LAMMPS fix rigid would also let it tilt);
  - Langevin thermostats (damping 100 fs) on 37 A of ice above the frozen layer and on 17 A of glass
    below the wall, the glass one acting on velocity relative to the wall; during the rest stage all
    mobile atoms are thermostatted;
  - timestep 2 fs, 251 K.
Speed-up options, both departures from the authors' setup: dt above 2.5 fs makes the glass surface O-H bonds rigid
(water masses are left alone unless hmass is given); cut removes ice from the bottom and freezes a new base there.
A temperature profile (tprofile.csv) is written per ns: water from molecule centre-of-mass velocity in y and z,
glass from atom velocity in y and z, in 5 A bins, heights in the uncut coordinates.
Friction stress is the mean x force on the wall atoms per area, averaged over every step.
"""
import sys
import time
import numpy as np
import openmm as mm
import openmm.unit as u

KCAL = 4.184
LJ = {1: (0.21084, 3.1668), 2: (0.0, 1.0), 3: (0.1554, 3.1655), 4: (0.1554, 3.1655),
      5: (0.0, 1.0), 6: (1.8405e-06, 3.302)}  # eps kcal/mol, sigma A
MASS = {1: 15.9994, 2: 1.008, 3: 15.9994, 4: 15.9994, 5: 1.008, 6: 28.0855}
R_OH, THETA, D_OM = 0.9572, np.deg2rad(104.52), 0.1577
SLAB_ZLO, SLAB_ZHI, LZ_FREEZE = -0.3035030640067444, 230.0701299836128, 3.0


def read_data(path):
    box, atoms, bonds = {}, [], []
    section = None
    for line in open(path):
        s = line.split('#')[0].split()
        if not s:
            continue
        if len(s) == 4 and s[2] in ('xlo', 'ylo', 'zlo'):
            box[s[2][0]] = (float(s[0]), float(s[1]))
        elif s[0] in ('Atoms', 'Bonds', 'Angles', 'Velocities', 'Masses'):
            section = s[0]
        elif section == 'Atoms' and len(s) >= 7:
            atoms.append((int(s[0]), int(s[1]), int(s[2]), float(s[3]), float(s[4]), float(s[5]), float(s[6])))
        elif section == 'Bonds' and len(s) == 4:
            bonds.append((int(s[1]), int(s[2]), int(s[3])))
    atoms.sort()
    return box, atoms, bonds


def build(path, pme_tol=1e-4, freeze=True, hmass=None, wall_mobile=False, cut_A=0.0, rigid_silanol=False):
    box, atoms, bonds = read_data(path)
    slab_zhi = SLAB_ZHI - cut_A
    if cut_A:   # thinner slab: drop whole waters whose oxygen is in the bottom cut_A of ice, shift everything down
        zmap, tmap, drop = {a[0]: a[6] for a in atoms}, {a[0]: a[2] for a in atoms}, set()
        for bt, a, b in bonds:
            if bt == 1:
                o, h = (a, b) if tmap[a] == 1 else (b, a)
                if zmap[o] < SLAB_ZLO + cut_A:
                    drop.update((o, h))
        atoms = [(i, m, t, q, x, y, z - cut_A) for (i, m, t, q, x, y, z) in atoms if i not in drop]
        bonds = [b for b in bonds if b[1] not in drop and b[2] not in drop]
        box['z'] = (box['z'][0], box['z'][1] - cut_A)
    n = len(atoms)
    idx = {a[0]: i for i, a in enumerate(atoms)}
    types = np.array([a[2] for a in atoms])
    q = np.array([a[3] for a in atoms])
    pos = np.array([a[4:7] for a in atoms])
    lo = np.array([box[k][0] for k in 'xyz'])
    L = np.array([box[k][1] - box[k][0] for k in 'xyz'])

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(L[0] / 10, 0, 0), mm.Vec3(0, L[1] / 10, 0), mm.Vec3(0, 0, L[2] / 10))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9)
    nb.setUseSwitchingFunction(False)
    nb.setUseDispersionCorrection(False)
    nb.setEwaldErrorTolerance(pme_tol)
    bond_f = mm.HarmonicBondForce()
    bond_f.setUsesPeriodicBoundaryConditions(True)

    for i in range(n):
        system.addParticle(MASS[types[i]])
        eps, sig = LJ[types[i]]
        nb.addParticle(0.0 if types[i] == 1 else q[i], sig / 10, eps * KCAL)

    # waters: O with its two H (bond type 1); silanols: bond type 2
    hs = {}
    for btype, a, b in bonds:
        i, j = idx[a], idx[b]
        if btype == 1:
            o, h = (i, j) if types[i] == 1 else (j, i)
            hs.setdefault(o, []).append(h)
        else:
            bond_f.addBond(i, j, 0.1, 2 * 554.1349 * KCAL * 100)
            nb.addException(i, j, 0.0, 0.1, 0.0)

    for btype, a_, b_ in bonds:
        i, j = idx[a_], idx[b_]
        heavy, h = (i, j) if types[j] in (2, 5) else (j, i)
        d = pos[h] - pos[heavy]
        pos[h] = pos[heavy] + d - L * np.round(d / L)

    frozen = np.zeros(n, bool)
    if freeze:
        frozen |= pos[:, 2] > slab_zhi - LZ_FREEZE          # top glass layer
        for o, (h1, h2) in hs.items():                      # bottom ice layer, whole molecules
            if pos[o, 2] < SLAB_ZLO + LZ_FREEZE:
                frozen[[o, h1, h2]] = True
    z0 = pos[:, 2].copy()                                   # groups are fixed by starting height, as in LAMMPS
    wall = z0 > slab_zhi - LZ_FREEZE
    if wall_mobile:   # slide mode: wall and frozen base keep their mass; the integrator moves the wall and pins the base
        frozen &= ~wall
    else:
        for i in np.where(frozen)[0]:
            system.setParticleMass(int(i), 0.0)

    if hmass or rigid_silanol:  # for a 4 fs step the fast silanol O-H stretch must not be integrated
        for btype, a_, b_ in bonds:
            if btype == 1:
                continue
            i, j = idx[a_], idx[b_]
            if wall_mobile:
                if wall[i] or wall[j]:
                    wall[[i, j]] = True                     # a silanol touching the wall moves with it
                else:
                    system.addConstraint(i, j, 0.1)
            elif frozen[i] or frozen[j]:
                frozen[[i, j]] = True
                system.setParticleMass(i, 0.0)
                system.setParticleMass(j, 0.0)
            else:
                system.addConstraint(i, j, 0.1)

    a = D_OM / (R_OH * np.cos(THETA / 2))
    r_hh = 2 * R_OH * np.sin(THETA / 2)
    allpos = [pos]
    mpos = []
    for o, (h1, h2) in hs.items():
        m = system.addParticle(0.0)
        system.setVirtualSite(m, mm.ThreeParticleAverageSite(o, h1, h2, 1 - a, a / 2, a / 2))
        nb.addParticle(q[o], 0.1, 0.0)
        for i, j in ((o, h1), (o, h2), (h1, h2), (m, o), (m, h1), (m, h2)):
            nb.addException(i, j, 0.0, 0.1, 0.0)
        if not frozen[o]:
            system.addConstraint(o, h1, R_OH / 10)
            system.addConstraint(o, h2, R_OH / 10)
            system.addConstraint(h1, h2, r_hh / 10)
            if hmass:  # hydrogen mass repartitioning for a larger timestep
                system.setParticleMass(h1, hmass)
                system.setParticleMass(h2, hmass)
                system.setParticleMass(o, MASS[1] - 2 * (hmass - MASS[2]))
        mpos.append(pos[o] + (a / 2) * (pos[h1] - pos[o] + pos[h2] - pos[o]))
    nb.setForceGroup(1)
    bond_f.setForceGroup(2)
    system.addForce(nb)
    system.addForce(bond_f)
    positions = (np.vstack([pos, np.array(mpos)]) - lo) / 10  # nm, box origin at 0
    info = dict(n_atoms=n, n_water=len(hs), n_frozen=int(frozen.sum()), n_particles=system.getNumParticles(), box_A=L,
                frozen=frozen, wall=wall, z0=z0, types=types, lo=lo, slab_zhi=slab_zhi,
                waters=np.array([(o, h1, h2) for o, (h1, h2) in hs.items()]),
                masses=np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(n)]))
    return system, positions, info


def make_context(system, positions, platform, precision, dt_fs, temperature=251.0):
    integ = mm.LangevinMiddleIntegrator(temperature * u.kelvin, 1.0 / u.picosecond, dt_fs * u.femtosecond)
    plat = mm.Platform.getPlatformByName(platform)
    props = {}
    if platform in ('CUDA', 'OpenCL') and precision:
        props['Precision'] = precision
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPositions(positions)
    return ctx, integ


def vecs(arr, ntot):
    """(n,3) array -> list of Vec3 padded with zeros for the virtual sites."""
    out = [mm.Vec3(float(a), float(b), float(c)) for a, b, c in arr]
    return out + [mm.Vec3(0, 0, 0)] * (ntot - len(out))


def slide(path, platform, precision, outdir, nequil, nslide, vel_aps=0.1, tol=1e-4, T=251.0, P_bar=100.0,
          dt_fs=2.0, damp_fs=100.0, nve=False, cut_A=0.0, lth_ice=37.0, hmass=None):
    import os
    os.makedirs(outdir, exist_ok=True)
    log_every = int(round(1000 / dt_fs))                        # 1 ps
    frame_every, ckpt_every, prof_every = 100 * log_every, 500 * log_every, 5 * log_every
    system, positions, info = build(path, pme_tol=tol, wall_mobile=True, cut_A=cut_A, hmass=hmass,
                                    rigid_silanol=dt_fs > 2.5)
    slab_zhi = info['slab_zhi']
    n, ntot = info['n_atoms'], info['n_particles']
    frozen, wall, z0, types, masses = info['frozen'], info['wall'], info['z0'], info['types'], info['masses']
    mobile = ~frozen & ~wall
    th1 = mobile & (z0 >= SLAB_ZLO + LZ_FREEZE) & (z0 <= SLAB_ZLO + LZ_FREEZE + lth_ice)
    th2 = mobile & (z0 >= slab_zhi - LZ_FREEZE - 17.0) & (z0 <= slab_zhi - LZ_FREEZE)
    area = info['box_A'][0] * info['box_A'][1] / 100.0          # nm^2
    Mw = float(masses[wall].sum())
    Fload = P_bar * 0.0602214076 * area                         # kJ/mol/nm (1 bar nm^3 = 0.0602214 kJ/mol)
    kT = 0.0083144626 * T
    dt = dt_fs * 1e-3
    a_th = float(np.exp(-dt_fs / damp_fs))
    vwall = vel_aps / 10.0                                      # nm/ps
    print(dict(n_atoms=n, wall=int(wall.sum()), frozen=int(frozen.sum()), thermostat_ice=int(th1.sum()),
               thermostat_glass=int(th2.sum()), mobile=int(mobile.sum()), area_nm2=round(area, 4),
               wall_mass=round(Mw, 1), load_kJ_mol_nm=round(Fload, 2), constraints=system.getNumConstraints(),
               dt_fs=dt_fs, cut_A=cut_A, lth_ice=lth_ice, hmass=hmass, box_A=[round(float(x), 2) for x in info['box_A']]), flush=True)

    it = mm.CustomIntegrator(dt)
    for g, v in (('kT', kT), ('vwall', 0.0), ('vzw', 0.0), ('zw', 0.0), ('Fxw', 0.0), ('Fzw', 0.0), ('Fxb', 0.0),
                 ('accFx', 0.0), ('accFz', 0.0), ('accFb', 0.0), ('nacc', 0.0), ('Fload', Fload), ('Mw', Mw)):
        it.addGlobalVariable(g, v)
    for d in ('free', 'wvx', 'wvz', 'bvx', 'vd', 'a', 'b', 'x1'):
        it.addPerDofVariable(d, 0.0)
    it.addUpdateContextState()
    it.addComputeSum('Fxw', 'f*wvx')                            # x force on the wall from everything else
    it.addComputeSum('Fzw', 'f*wvz')
    it.addComputeSum('Fxb', 'f*bvx')                            # x force on the frozen base
    it.addComputeGlobal('vzw', 'vzw + dt*(Fzw - Fload)/Mw')     # wall is free in z under the load
    it.addComputeGlobal('zw', 'zw + dt*vzw')
    it.addComputeGlobal('accFx', 'accFx + Fxw')
    it.addComputeGlobal('accFz', 'accFz + Fzw')
    it.addComputeGlobal('accFb', 'accFb + Fxb')
    it.addComputeGlobal('nacc', 'nacc + 1')
    it.addComputePerDof('v', 'free*(v + dt*f/m) + wvx*vwall + wvz*vzw')
    it.addConstrainVelocities()
    it.addComputePerDof('x', 'x + 0.5*dt*v')
    it.addComputePerDof('v', 'vd*vwall + a*(v - vd*vwall) + b*sqrt(kT/m)*gaussian')
    it.addComputePerDof('x', 'x + 0.5*dt*v')
    it.addComputePerDof('x1', 'x')
    it.addConstrainPositions()
    it.addComputePerDof('v', 'v + (x-x1)/dt')

    plat = mm.Platform.getPlatformByName(platform)
    props = {'Precision': precision} if platform in ('CUDA', 'OpenCL') else {}
    ctx = mm.Context(system, it, plat, props)
    ctx.setPositions(positions)
    ctx.computeVirtualSites()
    ctx.setVelocitiesToTemperature(T * u.kelvin, 19945)
    ctx.applyConstraints(1e-6)
    v0 = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    v0[:n][~mobile] = 0.0
    ctx.setVelocities(v0)
    ctx.applyVelocityConstraints(1e-6)

    one, ex, ez = np.ones(3), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    it.setPerDofVariableByName('free', vecs(mobile[:, None] * one, ntot))
    it.setPerDofVariableByName('wvx', vecs(wall[:, None] * ex, ntot))
    it.setPerDofVariableByName('wvz', vecs(wall[:, None] * ez, ntot))
    it.setPerDofVariableByName('bvx', vecs(frozen[:, None] * ex, ntot))

    def set_thermostat(which):
        a = np.where(which & (not nve), a_th, 1.0)              # nve: no thermostat at all, to check energy drift
        it.setPerDofVariableByName('a', vecs(a[:, None] * one, ntot))
        it.setPerDofVariableByName('b', vecs(np.sqrt(1 - a ** 2)[:, None] * one, ntot))

    dof = 3 * int(mobile.sum()) - system.getNumConstraints()
    STRESS = 1.66053907                                         # kJ/mol/nm^3 -> MPa
    log = open(f'{outdir}/friction.csv', 'w')
    log.write('step,t_slide_ns,friction_wall_MPa,friction_base_MPa,normal_MPa,wall_dz_A,T_mobile_K,pe_kcal\n')

    def write_frame(step, fh):
        x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)[:n] + info['lo']
        keep = types != 2                                       # water hydrogens are not needed for the film analysis
        L = info['box_A']
        fh.write(f'ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{int(keep.sum())}\nITEM: BOX BOUNDS pp pp pp\n')
        for k in range(3):
            fh.write(f'{info["lo"][k]:.6f} {info["lo"][k] + L[k]:.6f}\n')
        fh.write('ITEM: ATOMS id type xu yu zu\n')
        for i in np.where(keep)[0]:
            fh.write(f'{i + 1} {types[i]} {x[i, 0]:.3f} {x[i, 1]:.3f} {x[i, 2]:.3f}\n')
        fh.flush()

    # temperature profile: 5 A bins in the uncut height coordinate
    waters = info['waters']
    wmob = waters[mobile[waters[:, 0]]]
    wm = masses[wmob]                                           # (nw, 3)
    sil = np.where(mobile & (types >= 3))[0]
    edges_z = np.arange(-5.0, 240.0, 5.0)
    nbin = len(edges_z) - 1
    acc = np.zeros((4, nbin))                                   # water sum M v^2, water count, glass sum m v^2, glass count
    prof = open(f'{outdir}/tprofile.csv', 'w')
    prof.write('t_slide_ns,z_lo_A,T_water_K,n_water,T_glass_K,n_glass\n')

    def sample_profile():
        st = ctx.getState(getPositions=True, getVelocities=True)
        x = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)[:n]
        v = st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)[:n]
        zc = (x[wmob, 2] * wm).sum(1) / wm.sum(1) + info['lo'][2] + cut_A
        vc = (v[wmob][:, :, 1:] * wm[:, :, None]).sum(1) / wm.sum(1)[:, None]
        b = np.clip(np.digitize(zc, edges_z) - 1, 0, nbin - 1)
        acc[0] += np.bincount(b, weights=wm.sum(1) * (vc ** 2).sum(1), minlength=nbin)
        acc[1] += np.bincount(b, minlength=nbin)
        b = np.clip(np.digitize(x[sil, 2] + info['lo'][2] + cut_A, edges_z) - 1, 0, nbin - 1)
        acc[2] += np.bincount(b, weights=masses[sil] * (v[sil, 1:] ** 2).sum(1), minlength=nbin)
        acc[3] += np.bincount(b, minlength=nbin)

    def write_profile(t_ns):
        for k in range(nbin):
            if acc[1, k] + acc[3, k] == 0:
                continue
            tw = acc[0, k] / (2 * acc[1, k] * 0.0083144626) if acc[1, k] else float('nan')
            tg = acc[2, k] / (2 * acc[3, k] * 0.0083144626) if acc[3, k] else float('nan')
            prof.write(f'{t_ns:.3f},{edges_z[k]:.1f},{tw:.2f},{int(acc[1, k])},{tg:.2f},{int(acc[3, k])}\n')
        prof.flush()
        acc[:] = 0

    frames = open(f'{outdir}/frames.lammpstrj', 'w')
    set_thermostat(mobile)                                      # rest stage: everything mobile is thermostatted
    step, t0 = 0, time.time()
    total = nequil + nslide
    write_frame(0, frames)
    while step < total:
        if step == nequil:                                      # start sliding
            set_thermostat(th1 | th2)
            it.setPerDofVariableByName('vd', vecs(th2[:, None] * ex, ntot))
            it.setGlobalVariableByName('vwall', 0.0 if nve else vwall)
        nxt = min(total, (step // log_every + 1) * log_every)
        if step < nequil:
            nxt = min(nxt, nequil)
        it.step(nxt - step)
        step = nxt
        nacc = it.getGlobalVariableByName('nacc')
        fx, fz, fb = (it.getGlobalVariableByName(k) / nacc for k in ('accFx', 'accFz', 'accFb'))
        for k in ('accFx', 'accFz', 'accFb', 'nacc'):
            it.setGlobalVariableByName(k, 0.0)
        st = ctx.getState(getEnergy=True)
        vz = it.getGlobalVariableByName('vzw')
        vx = it.getGlobalVariableByName('vwall')
        ke = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole) - 0.5 * Mw * (vx * vx + vz * vz)
        log.write(f'{step},{(step - nequil) * dt_fs * 1e-6:.6f},{-fx / area * STRESS:.4f},{fb / area * STRESS:.4f},'
                  f'{fz / area * STRESS:.4f},{it.getGlobalVariableByName("zw") * 10:.4f},{2 * ke / (dof * 0.0083144626):.2f},'
                  f'{st.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole):.1f}\n')
        if step % (log_every * 20) == 0:
            log.flush()
        if step % frame_every == 0:
            write_frame(step, frames)
        if step % prof_every == 0:
            sample_profile()
        if (step - nequil) % (1000 * log_every) == 0 or step == total:
            write_profile((step - nequil) * dt_fs * 1e-6)
        if step % ckpt_every == 0 or step == total:
            with open(f'{outdir}/checkpoint.tmp', 'wb') as fh:
                fh.write(ctx.createCheckpoint())
            os.replace(f'{outdir}/checkpoint.tmp', f'{outdir}/checkpoint.chk')
            wall_s = time.time() - t0
            with open(f'{outdir}/progress.txt', 'w') as fh:
                fh.write(f'step {step} of {total}  {step * dt_fs * 1e-6 / wall_s * 86400:.1f} ns/day  elapsed {wall_s / 60:.1f} min\n')
    log.close()
    frames.close()
    prof.close()
    print(f'done: {total} steps in {(time.time() - t0) / 60:.1f} min, {total * dt_fs * 1e-6 / (time.time() - t0) * 86400:.1f} ns/day', flush=True)


def main():
    mode, path = sys.argv[1], sys.argv[2]
    if mode == 'energy':
        platform = sys.argv[3] if len(sys.argv) > 3 else 'CPU'
        system, positions, info = build(path, pme_tol=1e-5, freeze=False)
        print(info)
        ctx, _ = make_context(system, positions, platform, 'double' if platform != 'CPU' else None, 2.0)
        ctx.computeVirtualSites()
        for g, name in ((1, 'nonbonded (LJ + Coulomb)'), (2, 'silanol bonds')):
            e = ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
            print(f'{name}: {e:.2f} kcal/mol')
        # LJ only: zero all charges
        nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
        for i in range(nb.getNumParticles()):
            _, s, e = nb.getParticleParameters(i)
            nb.setParticleParameters(i, 0.0, s, e)
        nb.updateParametersInContext(ctx)
        e = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
        print(f'LJ only: {e:.2f} kcal/mol')
    elif mode == 'slide':
        a = sys.argv
        kw = dict(x.split('=') for x in a[8:])
        slide(path, a[3], a[4], a[5], int(a[6]), int(a[7]), vel_aps=float(kw.get('vel', 0.1)), tol=float(kw.get('tol', 1e-4)),
              dt_fs=float(kw.get('dt', 2.0)), cut_A=float(kw.get('cut', 0.0)), lth_ice=float(kw.get('lth', 37.0)),
              hmass=float(kw['hmass']) if 'hmass' in kw else None, nve=kw.get('nve') == '1')
    else:
        platform, precision, dt_fs, steps = sys.argv[3], sys.argv[4], float(sys.argv[5]), int(sys.argv[6])
        tol = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-4
        system, positions, info = build(path, pme_tol=tol, hmass=3.024 if dt_fs > 2.5 else None)
        ctx, integ = make_context(system, positions, platform, precision, dt_fs)
        ctx.computeVirtualSites()
        ctx.setVelocitiesToTemperature(251.0 * u.kelvin, 1)
        ctx.applyConstraints(1e-6)
        integ.step(2000)
        s0 = ctx.getState(getEnergy=True)
        t0 = time.time()
        integ.step(steps)
        s1 = ctx.getState(getEnergy=True)  # forces the queue to finish
        wall = time.time() - t0
        nsday = steps * dt_fs * 1e-6 / wall * 86400
        dof = 3 * (info['n_atoms'] - info['n_frozen']) - 3 * (info['n_water'] - 0)  # approx: 3 constraints per mobile water
        T = 2 * s1.getKineticEnergy().value_in_unit(u.kilojoule_per_mole) / (dof * 0.0083144626)
        grid = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0].getPMEParametersInContext(ctx)
        print(f'{platform} {precision} dt={dt_fs} fs tol={tol}: {nsday:.1f} ns/day  ({steps / wall:.0f} steps/s)  '
              f'T~{T:.0f} K  PE {s0.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole):.0f} -> '
              f'{s1.getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole):.0f} kcal/mol  PME grid {grid[1:]}', flush=True)


if __name__ == '__main__':
    main()
