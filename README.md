# Slow sliding on ice, atom by atom, on one graphics card

Why ice is slippery is still argued. Recent papers work on it by simulating a slider on ice atom by
atom, but the slowest published simulation I can find slides at 0.1 m/s, while experiments go down
to micrometres per second. Slower simulations have been too expensive.

This repository moves one published ice-on-glass sliding setup from LAMMPS on a supercomputer to
OpenMM on a single consumer graphics card, checks it against the published run, and tests two
speed-ups. It does not contain a slow-sliding result yet. That is the next step.

The setup is from Bore, Persson and Sveinsson, "Why ice is so slippery", Physical Review Letters
2026 ([doi:10.1103/9wv5-ypdm](https://doi.org/10.1103/9wv5-ypdm),
[arXiv:2603.11539](https://arxiv.org/abs/2603.11539)), using their classical model: TIP4P/Ice water
on ClayFF silica glass, 60,576 atoms, 100 bar load. Their main results use a machine-learned model,
which is not run here.

Status: 3 December 2026.

## What has been checked

One published condition was rerun: 251 K, sliding at 10 m/s.

| Check | This work | Reference |
|---|---|---|
| Energy of the start structure (kcal/mol) | -2,189,754 (OpenMM) | -2,189,759 (LAMMPS, same force field) |
| Friction at 0.5 to 1.5 ns, read at the wall | 114 MPa (OpenMM) | 115 ± 5 MPa (my LAMMPS rerun) |
| Friction once settled, read at the wall | 84.6 ± 1.3 MPa | 78.2 ± 0.4 MPa (published) |
| Friction once settled, read at the ice base | 86.1 ± 0.9 MPa | |
| Growth of the liquid-like film, rest to steady sliding | 10.3 Å | 10.3 Å (published: 6.0 to 16.3 Å) |

The settled friction is 8% above the published value. The published number is read from the shear
pressure of the whole box; here it is the force on the moving wall. In my LAMMPS rerun, where both
readings exist for the same run, the whole-box reading is 11 to 13% below the wall reading. Applying
that to 85 MPa gives 74 to 76 MPa, so the published value falls between the two. I have not found
why the two readings differ, and the OpenMM version cannot compute the whole-box reading yet.

My film-thickness measure reads about 3.7 Å higher than the paper's, at rest and while sliding, so
only the growth is compared.

Friction took about 7 ns (70 nm of sliding) to settle at this speed, because the film thickens one
molecular layer at a time.

## Speed-ups

Two changes were tested on the same 10 m/s case, 12 ns each:

- a 4 fs time step, with the glass surface O-H bonds made rigid and water masses unchanged;
- a thinner ice slab: 70 Å of ice kept, 25,791 atoms.

The last layer of the film melts at a different moment in each run (5.4 to 9.8 ns), so runs are
compared from the moment the film reaches full thickness.

| Run | Film at the end | Film full at | Friction, next 2 ns | Friction, 2 ns after that |
|---|---|---|---|---|
| Full slab, 2 fs (reference) | 20.0 Å | 5.4 ns | 89.6 ± 1.6 MPa | 85.9 ± 2.1 MPa |
| Full slab, 4 fs | 20.0 Å | 9.8 ns | 92.8 ± 1.5 MPa | run ended |
| Thin slab, 2 fs | 20.2 Å | 7.9 ns | 90.1 ± 3.4 MPa | 87.0 ± 2.0 MPa |
| Thin slab, 4 fs | 20.2 Å | 6.8 ns | 89.5 ± 0.9 MPa | 89.1 ± 1.7 MPa |

Both changes give the same film and the same friction within about 3 MPa. A smaller effect than
that would not show in this test.

## Speed and cost

Measured on rented machines (vast.ai, December 2026 prices):

| Setup | Hardware | Speed | Cost per simulated ns |
|---|---|---|---|
| LAMMPS, full slab, 2 fs | 48 processor cores, $0.30 an hour | 5.9 ns a day | $1.20 |
| OpenMM, full slab, 2 fs | one RTX 5090, $0.54 an hour | 152 ns a day | $0.085 |
| OpenMM, thin slab, 2 fs | one RTX 5090, $0.66 an hour | 381 ns a day | $0.042 |

The thin slab at 4 fs was only timed while sharing a card with another run. My estimate is about
630 ns a day, which would put a 20 nm run at 0.001 m/s (20 µs) at roughly $500 and a month on one
card.

## What is not shown

- No run slower than 10 m/s has been done here.
- One condition only. Other temperatures and speeds are untested.
- How far a slow run has to slide before its friction is steady is not known. The paper's own slow
  runs were 40 to 100 ns long, which is at most 10 nm at 0.1 m/s.
- The wall here only moves sideways and up and down. In the LAMMPS input it is a free rigid body and
  could also tilt.
- Whole-molecule freezing of the ice base, a single 9 Å cutoff and OpenMM's water constraint method
  differ in detail from the LAMMPS input. The energy and friction checks above are the evidence that
  these do not matter.
- Mixed precision is required. Single precision drifts in energy (184 kcal/mol in 80 ps, against 18
  for mixed) and cannot represent the wall's motion at slow speeds.

## Run it

Needs Python 3.10 or later and an NVIDIA card.

```bash
pip install "openmm[cuda12]" numpy scipy ovito
```

Energy check against LAMMPS (reference values are in `lammps/energy.log`):

```bash
python scripts/openmm_ice.py energy data/start.data CUDA
```

The reference run: 0.2 ns at rest, then 15 ns of sliding at 10 m/s, 2 fs step, full slab.

```bash
python scripts/openmm_ice.py slide data/start.data CUDA mixed out_full 100000 7500000
```

The fast version: thin slab, 4 fs step, 0.2 ns at rest, then 12 ns of sliding.

```bash
python scripts/openmm_ice.py slide data/start.data CUDA mixed out_thin4 50000 3000000 dt=4 cut=127 lth=17
```

Sliding speed is set with `vel=` in Å/ps (0.1 Å/ps is 10 m/s). Then:

```bash
python scripts/analyze_openmm.py out_thin4/friction.csv 78.22
```

```bash
python scripts/film_thickness.py out_thin4/frames.lammpstrj 50000 4
```

## Files

- `scripts/openmm_ice.py`: builds the system from the LAMMPS data file and runs it. The docstring
  lists what follows the paper's input and what departs from it.
- `scripts/analyze_openmm.py`, `scripts/film_thickness.py`: friction windows and film thickness.
- `scripts/wall_selfforce.py`: checks that the long-range mesh puts no false force on the wall
  (0.02 MPa).
- `scripts/analyze_run.py`: the same friction analysis for LAMMPS output.
- `lammps/in.sliding`: the authors' input with run lengths made adjustable and one added print of
  the wall force. `lammps/in.energy`: single-point energy.
- `data/start.data`: the authors' start structure.
- `results/`: friction logs, film thickness and analysis for every run above. `results/comparison.txt`
  is the speed-up table. Trajectory frames and checkpoints are left out for size.
- `rental/`: helper scripts for a rented machine, including a hard time limit so it cannot run on
  unattended.

## Credit and licence

The force field, protocol, LAMMPS input and start structure are from the reproduction bundle of
Bore, Persson and Sveinsson ([doi:10.5281/zenodo.20407640](https://doi.org/10.5281/zenodo.20407640),
version used: 10.5281/zenodo.23205825), code under MIT and data under CC-BY-4.0. See
`THIRD_PARTY.md`. Everything else here is under the MIT licence in `LICENSE`.
