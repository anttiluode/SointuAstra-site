# SointuAstra

[Experiment gallery](https://anttiluode.github.io/SointuAstra-site/) · [Companion project Sointu](https://github.com/anttiluode/Sointu)

SointuAstra explores how localized waves form, persist and interact in classical field simulations. This repository includes the scripts, raw numerical snapshots, figures and controls. The models use dimensionless units.

## Start here

Use Python 3.11 or newer. From the repository root run

```sh
python -m pip install -r requirements.txt
python gemini_frame.py
```

The example writes `gemini_flow.png` and `gemini_frame.csv`. The sections below explain how to reproduce each experiment. Running scripts can overwrite saved results.

- [Oscillon lifetimes and pressure](family/family.png)
- [Two interacting clocks](clocks/pair.png)
- [Particle discovery survey](discovery/main.csv)
- [Inverse search validation](inverse/validation.csv)

## A breathing complex field

![Charge flow](gemini_flow.png)

Run `python gemini_frame.py` for a headless reproduction of the supplied
Gemini PhiWorld2 complex preset. The initial Gaussian carries U(1)
charge. A periodic grid preserves the total to numerical precision
over 6,000 steps. At t=93.2 the 29 maxima belong to one region above
the amplitude threshold 0.5. This is a classical charged lump candidate.
No electric charge, permanent stability or particle identity is inferred.
[Charge data](gemini_frame.csv)

## Prime rings

Can a crowd of ring resonators tuned to log primes reproduce the zeta zeros?
This first reduced model fails the direct test. Between 5000 and 5400 it
produces 3314 levels for 428 zeros. Even allowing every zero to choose its
closest level, 141 of 199 circular shifts do at least as well.

![Ring geometry and spectral amplitudes](comparison.png)

## Reproduce

From this directory with Python 3.11 or newer run

    python -m pip install -r requirements.txt
    python astra.py
    python verify.py

The second command regenerates all tables, model spectra and figure.
The third checks outer times, ordering, every saved resonance against
the unitary map and every nearest match. zeros.npy comes from Antti
Luode's Sointu results (zeros.py, MIT, see LICENSE). Only the first
400 units of that dataset are used. No zeros enter the tuning.

## What is an atom here?

Nine sites each have three prescribed concentric one-way channels.
A central bias and normalized radial ground mode determine a trial
index sqrt(1+5*(bias squared + mode intensity)). Iterate the ground
mode of a three-site Hamiltonian with inverse index on the diagonal
and hopping -0.18 until intensity converges. Multiply the resulting
index profile by one constant per atom to set the outer travel time.
rings.csv lists equivalent fields and all three times. This scaling
leaves the radial mode fixed. All atoms thus share one radial shape.
The middle time happens to be within 0.1% of the outer time.

This is a stationary feedback approximation inspired by TADS.
Rings and chirality are imposed. There is no time-dependent nonlinear
field or demonstration of self-assembly. Coupling between adjacent
rings uses mode products, and between outer rings a Gaussian function
of edge separation. A 0.1 turn phase is added per circulation.
Resonances occur when S diag(exp(i k T)) has eigenvalue one.
Positive delays make eigenphases advance. Counting wraps of their
sum and bisecting each rank avoids losing close pairs to sign tests.

## Reading the outputs

- prime.txt, integer.txt and random.txt give raw frequencies for
  log primes through 23, log integers 2 through 10 and one seeded
  uniform sample in log time. The integer set includes primes.
- summary.csv gives counts, number variance in windows of ten mean
  spacings, and mean nearest distance in model spacings. Lower is
  closer. Shift controls wrap zeros within the test interval.
  nearest.csv allows reuse and skips surplus levels. A one-to-one
  match is already ruled out by the counts.
- peaks.csv gives absolute mean exp(i k log q) at selected prime
  powers. This ignores signs and phases. Imprinted periods alone
  cannot establish a match.

The prime variance is 4.31 versus 0.316 for the zeros. This single
geometry and random draw cannot isolate the effect of primality.
A useful next test would match total delays across controls and
vary the radial profile to separate the two nearly equal periods.

## 3D environment pilot

Run python medium.py to regenerate medium.csv and holdout.csv.
This independent experiment uses the core MiniWoW update from
Antti Luode's phi-world-theory/best.py with periodic boundaries,
no agents, no seeded atoms, no prime input and no twist.
Initial field is independent Gaussian noise (SD 0.1) at rest.
400 steps of 0.1 with linear coefficient 1 and cubic 0.2.
Each of 8 tension/damping settings uses four shared seeds on
10 and 12 site cubes (unit spacing, different volumes, not a
continuum convergence test).

At time 40 freeze the speed and solve the passive scalar wave
problem using the symmetric matrix c (-Laplacian) c. This omits
potential curvature and live field feedback during measurement.
Compare ordered gap ratios of modes 81 through 480 with the first
400 saved zeros. Rank 1 means highest correlation over cyclic
shifts of 398 ratios. This arbitrary alignment is exploratory.
Neither this test nor the mean ratio identifies prime powers.

Mean ratios per setting and size ranged from 0.464 to 0.544
against 0.614. Default tension 5 and damping 0.001 had mean
correlations +0.033 and +0.035. With eight new seeds on the
12 cube and the next 400 zeros this fell to -0.026 (mean ratio
0.530). No reproducible alignment here. The real symmetric probe
is reciprocal even when damping changes the background.

## Can a core persist without returning waves?

Run python core.py. See core.txt and core.png. First replay the 2D
phiworld2.py Gaussian with fixed width and periodic boundaries at two
box sizes. Compare a 50-sample ray at step 147. This tests early rings only.

The separate 3D radial model uses f = phi / sqrt(5), y = f - 1.
Acceleration is Laplacian(f)/(1+T*y^2) + f - f^3 minus sponge drag.
The linear control replaces the potential force with -2y at T=0.
Use u=r*y with zero endpoints and a quadratic damping layer in
the last 15 units. Initial y=-2 exp(-(r/w)^2), zero discrete velocity.
No biharmonic term, uniform damping, agents or imposed shells.
T measures displacement from the chosen vacuum, so it differs from
the old tension. Width 2.8 is motivated by Honda's oscillon studies
https://bh0.phas.ubc.ca/Theses/Phd/honda.pdf

SD and dominant angular frequency use times 300 to 500. The far
sponge starts at 305, beyond a continuum round trip by time 500
for waves launched near the core. Numerical leakage is possible.
Spherical symmetry excludes angular instabilities. This is a finite
lifetime test, with no claim of an atom or a prime spectrum.

## Unrestricted Cartesian 3D test

Run python volume.py then python shape.py. The same modified core
equation at T=0.1 and width 2.8 now evolves on a full cube. Add an
off-axis Gaussian displacement of height 0.15. A sponge fills the
last five radial units before the nearest face. Boundary returns
are possible. Compare the larger cube. Time step is 0.4 times spacing.
volume.txt columns are grid half-count, spacing, displacement, linear
flag, late central SD, angular frequency estimate, midplane SD at
radius 8, and off-center SD peaks. Late window is 100 to 160.
CSV names encode the first four columns. See volume.png and shape.png.

For a scale-free first screen compare the number of peaks in
r squared times squared ring-averaged midplane SD (a spherical
proxy only) with hydrogen 2s radial probability. Use 5% prominence.
The field is classical and no electron probability is implied.
No tuning to atomic data. The hydrogen maxima are 3 +/- sqrt(5)
in Bohr radii. See https://courses.physics.ucsd.edu/2016/Winter/physics2d/hw/hw10.pdf
A single peak cannot reproduce their ratio. This tests the initial
pulse, not all possible excited modes or spontaneous formation.
## Drive and release

Run python radial_drive.py, python excite.py and python drive_report.py
in order. The first two generate local NPZ time series. The last builds
drive_results.csv and drive.png. All times and angular frequencies are
dimensionless. No atomic distances or primes enter the drive.

![Release test](drive.png)

The initial volume.py core has no kick. Let it evolve until t=60.
Apply a cosine drive with a sine-squared envelope through t=100.
Measure RMS over radial bins through radius 5, equally weighted,
in two windows (100 to 140 and 160 to 200). These are field amplitudes,
not energies. Empty controls start at the stable vacuum.

Radial 3D scan (spherical symmetry): compare opposite drives with an
undriven reference. Take half the difference, then project away the
reference time derivative in 10-unit blocks over radii through 20.
This first-order timing correction can remove genuine overlapping
motion and leave nonlinear phase errors. At 1.3 the late RMS drops
from 0.255 to 0.0235. Halving the drive reduces the residual to about
0.005. No two peaks above 5% prominence in r squared times temporal
variance in the primary sweep. This proxy is not electron probability.

Cartesian 3D scan: drive the x squared minus y squared angular pattern
and project onto that pattern per spherical bin. The undriven projection
vanishes by symmetry. A quadrupole is imposed here, so only persistence
after release is informative. At 1.5 the late amplitude exceeds empty
by 8.1 times on 65 cubed and 3.3 times on 85 cubed. Both core responses
decline. For a frequency check use a Hann window on the last 400
samples, FFT length 4096 along time, and maximize the norm over the
first ten radius bins. Core/empty maxima are 1.55/1.54 and 1.58/1.57.
Padding interpolates, with actual resolution about 0.079. The peaks
are unresolved within each pair. The sponge can reflect waves.
No evidence here establishes a separate bound mode or atomic spacing.

## Do frequencies predict shell distances?

Run python ruler_run.py, python ruler_predict.py, python ruler_score.py,
then python ruler_flux.py. The five 3D runs use the volume model with
a baseline, off-center kick, wider pulse, larger box and finer spacing.
NPZ files contain time, mean radius, shell-averaged speed and signed
field displacement. The average suppresses angular structure.

Prediction uses only 40 <= t < 100. forecast.json lists Hann spectral
maxima above 2% of the strongest central amplitude and forecasts for
its first three multiples. phase.csv reports mean local speeds and
integrated radial phase. For a regular standing wave assume vacuum
restoring coefficient 2 and integrate sqrt(w^2-2)/mean(c) from zero.
Below cutoff no propagating peaks are forecast. This approximation
ignores nonlinear potential curvature, frequency drift and lattice
dispersion. Phase (j+1/2) pi predicts maxima of r times amplitude.

![Test](ruler/test.png)

In scores.csv persistence requires 15% relative prominence in both
100-150 and 150-200 within 1.05 grid cells. Match tolerance is 0.7
cells. The synthetic standing wave recovers six peaks (the seventh
is at the edge), the outgoing control zero. The real runs show one
persistent maximum per frequency, so no intershell ratios exist.
The third harmonic is poorly resolved at about four cells per wave.

After scoring, propagation.csv checks the second harmonic phase
slope over radii 5 to 9.9. With exp(-i omega t) analysis a negative
slope indicates outward travel. The ten fitted outward wavenumbers
are 2.01 to 2.12 versus 1.95 to 1.97 in the vacuum approximation.
This is a phase diagnostic, not a direct energy flux calculation.
No atomic length calibration or prime relationship follows.

## Scalar, complex and spinor comparison

Run with Python 3.11+ in this order

    python spin.py
    python spin_report.py
    python spin_check.py

Local NPZ snapshots are regenerated by the first command. The Git
repository includes the measurements and figure.

![Late density](spin/comparison.png)

This branch uses a new common model. The shifted double well in
volume.py singles out a real direction. To avoid selecting an internal
orientation, use q with 1, 2 or 4 real components. Pair adjacent
components into complex numbers. In the last case the pair of complex
numbers transforms as an SU(2) doublet. With s = q dot q the Lagrangian is

    L = (1 + 0.1 s) |q_t|^2 / 2 - |grad q|^2 / 2 - s (1 - s + s^2 / 3)

This keeps the TADS speed and vacuum cutoff, introduces a saturating
attraction and includes the velocity terms from varying the inertia.
It is an exploratory classical model with global O(n) symmetry.
The doublet has no spin-orbit interaction, local gauge field or
fermionic statistics. Its rotations are a representation choice.
A common internal rotation leaves density unchanged. The sign
flip at 360 degrees is built into the rotation test.

Each initial density is the same Gaussian squared. Ten smooth random
velocity bumps use shared positions and nested random component vectors,
normalized to kinetic energy 0.30. Equal energy does not equalize
initial momentum, internal charge or drift. Runs use dx 0.6, dt 0.2
and a 4.2-unit damping layer. Names encode real component count,
half grid width and seed. Seeds 11 and 29 use 49 cubed, and 11 repeats
at 61 cubed. Sponge loss and numerical error both affect final energy.
No claim of continuum convergence.

spin/results.csv summarizes the central 21 cubed crop in two windows.
The radial average follows the window's density center. The sampled
radius is limited by the nearest crop edge. Peaks require 5 percent
prominence. The axis ratio is the square root of the smallest to
largest second-moment eigenvalue. L is the density-normalized moment
of the mean phase current Im(sum conjugate(z) grad z), not quantum spin.
The real field has no such current. All runs show the same strongest
late quadrupole frequency bin near 0.314. A short density record sampled
once per unit is susceptible to aliasing and drift. No distinct angular
eigenmode or atomic orbital is identified.

spin/loops.csv checks radius 2 and 3 grid cells in three coordinate
planes centered on the window density maximum. Ignore loops whose
minimum density falls below 2 percent of the window peak. Sum phase
increments of neighboring complex overlaps, in turns. For a doublet
this need not be integer. No large circulation in 2460 eligible loop
samples. Samples overlap and do not rule out tilted or remote vortices.
A synthetic one-turn loop and SU(2) covariance tests are in spin_check.py.

## Oscillon families and external confinement

![Survey and pressure](family/family.png)

Run family.py, family_long.py, family_kick.py, family_bath.py,
family_pressure.py and family_plot.py with Python in that order.
These use the radial 3D core.py model, not the later spinor model.
There is no angular motion in spherical symmetry. No prime input.

Initial displacement is -A exp(-(r/W)^2). The survey uses h=0.2,
dt=0.08 and a 15 unit sponge ending at 60. For t=400 to 600 the
screen requires central SD above 0.3, SD at radius 8 below 10%
of central and dominant angular frequency below sqrt(2). 61 pass,
each with one peak in r squared times temporal variance at 5%
prominence. The RMS radius uses this same weight within radius 8.
A 200-unit window resolves about 0.031 in angular frequency.
FFT interpolation is not evidence for quantized levels.

Six deliberately selected cases cover the observed frequency range.
The same three remain strong at 4000 with h halved and separately
with the domain doubled. This is not a population survival rate.
kick and kickfine store time x kick x probe (center,12,22) at
interval 0.16. A velocity kick at 800 acts at different phases
on different grids. The -0.1 case fades only on the coarse grid.
Both unforced reference cores remain active at 10000.

Two different interventions run from t=200 through 800.
Bath drives the radial variable r*y from a Gaussian source at 35.
This sends coherent radiation both ways. It is not static pressure.
Controls include the same drive on vacuum and the undriven core.
Pressure adds the negative derivative of P*y^4/(1+y^4) to the
field acceleration, a chosen local volume penalty with unchanged
linear vacuum cutoff. It ramps up and down over 100 time units.
This is an effective potential, not a dynamical external fluid.
The core remains strong through P=0.070 and disperses from 0.080
on both grids. P=0.075 changes outcome with resolution. The final
window is 1050 to 1200. RMS radii in pressure tables use radius 12.
Ignore radii of dispersed fields. No claim about QCD or atomic orbits.

## Two clocks

Run clocks_single.py, clocks_pair.py and clocks_report.py in order.
See clocks/single.csv and clocks/summary.csv. The single-core test
uses N? = n?/(1+0.1 y?), multiplying either the Laplacian alone
or the entire acceleration including the potential. External n is
constant. The sponge damping rate also scales with n. Core rates are
upward crossing estimates in matched intervals 120 <= n t < 280.
The homogeneous column is analytic. The full equation rescales time
exactly in the continuum for uniform external n. This checks the
implementation and does not establish a spacetime metric.

![Paired fields](clocks/pair.png)

The three panels show absolute displacement on the innermost axial
line versus time. Pair file labels encode starting distance, initial
fractional period offset, second width, mesh step, full flag and box
half length. Each core is prepared separately near time 100. Offset
uses a fraction of its measured trough interval, rounded to steps.
Evolution uses the 3D cylindrical Laplacian with axial symmetry,
an outer sponge and n=1. Symmetry excludes nonaxial orbits.
A 20-unit block requires two distinct SD peaks of height 0.3 and
prominence 0.15 separated by at least 3. Phase in turns wraps at
half a turn and uses the complex Fourier projection near 1.25.
Equal initial phases preserve reflection symmetry by construction.
Shell screening counts extra peaks of distance squared times variance
on the outward axial rays, within 8 units at 5 percent prominence.
This cannot test all angular modes. The in-phase collision remnant
depends on resolution. For quarter turns the two longer runs (box 36)
pass near the same distance at t=230 but subsequently diverge.
No direct force measurement or proof of a preferred separation.

## Inverse search for the Montgomery-Dyson pair curve

Run inverse.py, inverse_test.py and inverse_report.py in order.
See inverse/train.csv, frozen.json, validation.csv and test*.npz.

![Fresh tests](inverse/comparison.png)

Target for positive separation s is 1 - sinc(s)^2 with sinc(s) =
sin(pi s)/(pi s). This is the unitary bulk pair density and
Montgomery's conjectured limiting zero statistic. See
https://dlmf.nist.gov/25.2 and https://public.websites.umich.edu/~hlm/paircor1.pdf .
GOE is the separate orthogonal comparison. Level repulsion is a
statistical property of frequencies, not a measured force in space.

Periodic 3D real clocks start at rest from Gaussian noise of SD A.
Evolve the full lapse model for 120 steps with dt=0.1 and light
damping. Freeze speed N and clock coordinates y,v. Probe the passive
positive matrix N (2 - covariant Laplacian) N. On each forward link
the optional phase is g times y_i v_j - v_i y_j. Reverse links are
conjugates. This coupling is an added hypothesis. It is not the
linearization or measured spectrum of the live nonlinear medium.
A pure gradient gauge leaves eigenvalues unchanged. Reversing all
phases conjugates the matrix and also preserves its eigenvalues.
Both checks are asserted during validation.

Search T x A x g on 45 settings using six common 7-cube seeds.
Rank by RMS pair density error over 20 bins from 0 to 3, independent
of gap ratio. Central 60 percent of frequencies, Gaussian smoothed
count with bandwidth 12 median gaps, discard 20 ends on each side.
Only use anchors with room for all three spacings. Gap ratios use
raw retained levels. The original polynomial unfolding was rejected
before ranking because it was not monotone. Freeze overall and best
zero coupling settings before 40 fresh 7 and 24 fresh 9 cube tests.
Different volumes at unit spacing are not continuum convergence.
Shuffle all oriented forward phases while keeping the speed map fixed.
Compare to independent random matrices of the same size.

Exploratory longer-range check uses separate cubic count unfolding,
30 levels trimmed at each end. Ten sequential blocks of saved Sointu
zeros are shown for context. They are not independent simulations.
No zero data enter selection. Count variance is sensitive to unfolding.
The phase-coupled local spacing is generic under shuffling. No unique
parameters, individual zero match or derivation of the coupling follows.

## 307 Magic Box

Run magic.py, magic_radial.py, magic_contrast.py, magic_cube.py and
magic_plot.py in order. All results are under magic/. No UI required.

![Threshold and speed controls](magic/comparison.png)

The first test reproduces the field update and three seeds from
307 best.py without agents or nested feedback. Component counts
apply opening and a minimum of ten cells before agent matching.
The display fraction uses 64/N. Runs are illustrative, not dated
screenshot reconstructions. The original boundary mode varies
with seed and N changes domain size at fixed unit spacing.

The other tests start in the positive vacuum at sqrt(5), with
phi/sqrt(5) = 1 - 2 exp(-r^2/w^2), damping .001 and a sponge.
The lens uses c?=1/(1+T phi?) at T=5, matched uses 1/26 and fast
uses 1. pulse.csv covers unconstrained cubes. radial.csv checks
smaller steps with spherical symmetry. Strong lensing at width
2.8 gives growing, unresolved signals with refinement. Exclude
this branch from particle claims. The narrow w=0.6 lens signal
also fails to persist on fine radial meshes.

For contrast.csv and cube.csv use distance in units of vacuum
speed so c?=(1+5T)/(1+T phi?), width 0.6 sqrt(26) in those units.
This varies lens contrast at fixed width in wave travel time.
The 3D cube includes a weak off-center bump and two resolutions.
Central SD is amplitude, not binding energy. No seeded pulse proves
spontaneous formation. The simulation tests only one pulse family.
An early contrast trial exceeded the wave stability limit and an
early cube sponge overdamped corners. Recomputed with dt=h/10 for
contrast and a capped sponge for cube. All reported runs are finite.

## Discovery survey 1: lifetime and phase

Run discovery.py, discovery_report.py and discovery_wave.py in this
order. The raw main/fine/far NPZ files regenerate locally. CSV files,
blocks and plots are tracked. Index in phase and propagation tables
is the zero-based data row of main.csv. No physical unit calibration.

![Census](discovery/census.png)

Use the vacuum-normalized 307 contrast model with spherical symmetry
and a sponge. Start 256 random two-scale pulses with a velocity kick
at four tensions. Keep the seed fixed across tensions. Measure signed
displacement at the center and radii 2, 4, 8 and 14 every 0.2 units.
The grid spacing is 0.25, dt=0.1. Repeat the first 32 seeds at 0.125
and separately increase radius from 40 to 64. Final classification
agrees in both checks. This is a seeded survival experiment. The
symmetry precludes separated particles, angular modes and vortices.

Twenty-unit blocks pass if central SD exceeds 0.25 and four times
the SD at radius 8. First and last are block boundaries. Ongoing
requires the last three blocks. These durations are censored. Of
600 ended runs, 507 pass only the first block. The remaining 93
have longer transients. None reappears after dropping out.
This screen cannot identify distinct species or sub-block lifetimes.

Over the last eight blocks take the phase of the outer signal at
twice the strongest central frequency minus twice the central phase.
Report the magnitude of the mean unit phasor. Compare with 100 cyclic
reassignments of outer signals within tension. No amplitude gate.
The short-window resolution is about 0.31 rad/time despite FFT padding.
Do not infer quantized levels from repeated frequency bins.

Replay the first 12 persistent runs per tension. Fit unwrapped phase
at twice the late core frequency from radius 4 to 14 over t=120 to 240.
All slopes indicate outward motion, 32 have RMS phase residual below
0.3 rad. This tests a traveling-wave interpretation, not energy flux.
No internal gauge variables or particle identities are assumed.

## PhiWorld2 angle and transport check

Run flow_angles.py followed by flow_budget.py. These reproduce the
2D default pulse, periodic Laplacian and eight-neighbor strict maximum
detector. The GUI reads title, image and counter separately. Step 147
(t=11.76) yields 96 dots. Step 148 yields 108. Each set is unchanged
pixel for pixel after replacing the field by its circular average.
This result applies to these frames only. angles.csv also varies grid
spacing, center and stencil. cos4 and cos8 are angular moments.

![Angular control and flux](flow/flow.png)

Reference energy per cell is v?/2 + (phi?-5)?/20 + one quarter of
the sum of four squared neighbor differences + 0.01 (L phi)?.
L is the unit grid Laplacian. Discrete summation by parts gives
change = -outward transport + local work - damping. Work is
(c?-1) v L phi. This reference energy is not conserved by the
variable-speed law. The local work term is bookkeeping, not a
measured reservoir. CSV columns give instantaneous rates except E.
Halving dt reduces the radius-20 integrated residual from about
0.975 to 0.244 through the last sample before t=24.
No isolated source and receiver are identified by this test.

