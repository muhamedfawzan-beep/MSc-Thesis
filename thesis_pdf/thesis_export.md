# Observability Limits and Physics-Constrained Bayesian Estimation of Flow Rate in Multi-Path Ultrasonic Flow Meters

Dec 3, 2026 · @Muhammed Fawzan

Thesis Project Report. Muhammed Fawzan, Roll No. PH20B008. Reformulated version, December 2026. The previous version is kept in the second tab.

## Abstract

A multi-path ultrasonic flow meter infers the flow rate in a pipe from the average velocity along four to eight acoustic paths. Downstream of bends the flow is distorted and the meter's error grows, so standards demand long straight pipe runs that many sites lack. This thesis asks how much of the flow field must be known, from the paths plus physics, to bound the flow-rate error, and which meter configurations make the unseen part that affects the flow rate small.

The error of any meter is split into three parts: an unavoidable part set by what its paths cannot see, a noise part, and a processing part. The unavoidable part is the flow carried by the most probable harmful null field, a flow pattern that every path reads as zero. It is computed exactly with a Bayesian model in which disturbances fade downstream according to a linear eddy-viscosity model of the time-averaged flow. Every result is also checked on test flows from a rougher, finer family than the model assumes.

Five diameters after a disturbance, a four-path meter has an unavoidable error of 0.20 per cent, and the best possible processing improves on the standard Gauss–Chebyshev rule by only a tenth. Eight paths in one plane reduce the unavoidable error to 0.0006 per cent, whereas two crossed four-path planes reach only 0.14 per cent, because harmful patterns hide between paths at the same distances from the centre. Placing four paths to minimise the flow-rate uncertainty, rather than to reconstruct the field, gives an asymmetric layout with 39 per cent lower uncertainty, and up to four times lower on test flows at low noise.

Meters in series should be combined, not averaged. Combining them properly reduces the error by a factor of 1.4 to 5, though most of the gain comes from trusting the downstream meter. A second meter adds new information mainly when it is close to the first. A Bayesian physics-informed neural network, after Molnar and Grauer (2022), reproduces the exact flow-rate estimate to within 0.02 percentage points, with an uncertainty about 20 per cent too narrow. Unlike in flow tomography, fitting the raw path readings directly gives no advantage over correcting the meters' own outputs, since each output already holds almost all the information about the flow rate.

Tested against real data, namely velocity profiles measured just after a 90° bend and published flow-lab tests of ultrasonic meters, the structure of these results holds: the slow, ring-shaped centre a bend leaves causes most of a four-path meter's error. The numbers do not. Real disturbances fade about 2.3 times more slowly than assumed, so a four-path meter at 5D has an unavoidable error of about 0.8 per cent rather than 0.2, and placing paths for the flow rate gains 55 per cent rather than 39.

The thesis explains why a double bend leaves an error that no processing removes, and how turbulence enters through noise, mixing and the Reynolds number. It closes with applications ranging from installations with short straight runs to meters that report their own uncertainty.

## 1. Introduction

### 1.1 Why flow meters go wrong after bends

A multi-path ultrasonic flow meter measures the volume of liquid or gas passing through a pipe each second by timing sound pulses across it. It is the standard instrument wherever flow must be known to a fraction of a per cent: billing for natural gas and crude oil (custody transfer), the efficiency tests of hydropower turbines, and the feedwater flow that sets the licensed power of a nuclear plant (Lynnworth and Liu, 2006). A four-path meter installed in a long straight pipe is accurate to about 0.1 to 0.2 per cent.

That accuracy rests on one assumption: that the flow reaching the meter has the smooth, symmetric shape of fully developed pipe flow. Bends, valves and pumps upset this shape. A meter placed a few diameters after a bend can be wrong by one per cent or more, which for a large gas pipeline is worth millions per year. Standards therefore require long straight runs before the meter, often 10 to 50 diameters, and many sites cannot provide them. Recent work corrects the error with a neural network trained on simulated disturbed flows (Wilms et al., 2025), but any correction can only use what the paths measure.

The previous version of this thesis asked whether a physics-informed neural network (PINN) could reconstruct the flow at the meter from its few readings and so correct this error. It found that a PINN using only the meter's readings reproduces the meter's own estimate, and that the meter's error comes from patterns of flow that its paths cannot see. This version takes that finding as its starting point.

### 1.2 The question

The meter needs one number, the flow rate, but sees the flow only along four to eight lines. Whether the unseen part of the flow matters depends on two things: whether the paths see a pattern, and whether that pattern changes the flow rate. Table 1.1 sorts every flow pattern into one of four kinds.

|  | Changes the flow rate | Does not change the flow rate |
| --- | --- | --- |
| **Seen by the paths** | Measured: the meter's job | Seen but irrelevant: processing must ignore it |
| **Not seen by the paths** | Harmful: causes the unavoidable error | Harmless: invisible and irrelevant |

Table 1.1. The four kinds of flow pattern. Only the bottom-left kind limits the accuracy of a meter whatever its processing.

The thesis asks how much of the flow field must be known, from the paths plus physics, to bound the flow-rate error to a target, and which meter configurations make the harmful, unseen part small. It answers with exact calculations for a linear model of flow recovery, checked against out-of-family test flows, and with a Bayesian PINN that solves the same problem without assuming linearity.

### 1.3 Contributions

- **A definition of the unavoidable error.** It is the flow rate carried by the most probable harmful null field, a flow pattern that every path reads as zero. It is computed and drawn for common layouts, distances and noise levels (Sections 5.2 and 5.3).
- **Where the error comes from.** For a four-path meter five diameters after a disturbance, most of the error is unavoidable: the best processing removes only about a tenth of it. Eight paths in one plane remove it almost entirely; two crossed four-path planes do not.
- **Placing paths for the flow rate.** Following Attia et al. (2018), path positions chosen for flow rate cut the uncertainty of a four-path meter by 39 per cent. Positions chosen to reconstruct the field do worse than the standard ones (Section 5.4).
- **Meters in series.** Combining two meters well, rather than averaging them, cuts the error by a factor of 1.4 to 5, most when the path noise is low. Most of that gain comes from weighting the downstream meter, which sees a more recovered flow. A second meter adds genuinely new information only when it is close to the first or noise dominates (Section 5.5).
- **A Bayesian PINN for meters in series.** After Molnar and Grauer (2022), it matches the exact flow-rate estimate and gives an uncertainty of the right size. Its direct use of the readings brings no advantage for the flow rate over post-processing the meter outputs (Section 5.6).
- **A test against real data.** Velocity profiles measured after a 90° bend and published tests of real meters confirm that the slow, ring-shaped centre causes most of a four-path meter's error. They also show disturbances fading 2.3 times more slowly than modelled; the main results are recomputed under the refitted prior (Section 5.8).
- **Answers to two practical questions.** Why a double bend leaves an error no processing can remove, and how turbulence enters the problem (Chapter 6). The chapter ends with the uses these results open up.

### 1.4 Organisation

Chapter 2 explains how the meter works, what disturbs the flow, and the ideas the thesis borrows from tomography and from the mathematics of estimation. Chapter 3 defines harmful null fields and the unavoidable error, and states the objectives. Chapter 4 describes the flow-recovery model, the exact Bayesian estimator and the Bayesian PINN. Chapter 5 gives the results and tests them against real data, Chapter 6 discusses them and lists potential uses, and Chapter 7 concludes.

## 2. Background

This chapter explains, without assuming prior knowledge, how the meter works, what disturbs the flow it measures, and the two ideas the thesis builds on: reconstructing a field from line measurements, and estimating a single number from limited data.

### 2.1 How a transit-time meter measures velocity

A transit-time ultrasonic meter fires short sound pulses diagonally across the pipe, once with the flow and once against it. The pulse travelling with the flow arrives slightly sooner. The difference between the two travel times is proportional to the velocity along the path of the pulse, averaged over the whole path. Each pair of transducers therefore defines one acoustic path and returns one number:

```latex
\bar v_i = \frac{1}{L_i}\int_{\text{path } i} \mathbf{u}\cdot\hat{\mathbf{e}}_i \, d\ell
```

Here u is the fluid velocity, ê is the unit vector along the path and L is the path length. Seen along the pipe axis, each path traces a straight line across the circular cross-section, called a chord. After dividing out the inclination of the path, the reading is the average axial velocity along that chord.

Three facts about this reading govern everything that follows. It is an average along a line, not a value at a point. A path inclined to the axis also picks up any velocity across the pipe, such as swirl, unless it is paired with a second path crossing it at the opposite angle. And a meter with n paths produces exactly n numbers, however complicated the flow.

### 2.2 How the readings become a flow rate

The flow rate Q is the volume passing per second: the axial velocity w integrated over the cross-section. Slicing the circle into horizontal strips, the strip at height y has length 2R√(1−ŷ²), where R is the pipe radius and ŷ = y/R:

```latex
Q = \iint_A w \, dA = 2R^2 \int_{-1}^{1} \sqrt{1-\hat y^2}\; \bar w(\hat y)\, d\hat y
```

The factor √(1−ŷ²) is the chord length, and it is exactly the weight function of Gauss–Chebyshev quadrature of the second kind (Gautschi, 2004). That rule says where to place n chords and how much weight to give each reading so that the integral is exact whenever the chord-average profile is a polynomial of degree up to 2n−1:

```latex
\hat y_i = \cos\frac{i\pi}{n+1}, \qquad w_i = \frac{\pi}{n+1}\sin^2\frac{i\pi}{n+1}, \qquad Q \approx 2R^2 \sum_i w_i \bar v_i
```

For four paths this puts the chords at ±0.309R and ±0.809R, the positions used by commercial four-path meters. Real profiles are not polynomials: near the wall a turbulent profile behaves like (1−r/R) raised to a small power, so the rule is not exact. For a fully developed turbulent profile the four-path rule reads 0.118 per cent high and the eight-path rule 0.015 per cent high. These are the meter's built-in errors in an ideal installation.

### 2.3 What upstream fittings and turbulence do to the flow

**Developed flow.** Far downstream of any fitting, the time-averaged velocity profile is symmetric, fastest at the centre and zero at the wall. It is well described by w ∝ (1−r/R)^(1/n), where n grows slowly with Reynolds number from about 6 to about 10; n = 7 is typical. The meter is calibrated for this shape.

**Bends.** In a bend the faster fluid at the centre is thrown towards the outer wall. The velocity peak moves off-centre and two counter-rotating cells of cross-flow appear, known as Dean vortices (Dean, 1928). Two bends in different planes, an out-of-plane double bend, add a net swirl that slowly rotates the lopsided pattern as it travels downstream.

**Recovery.** Turbulent mixing smooths the distortion out with distance. Each shape fades at its own rate: fine-scale features in a few diameters, the large lopsided shape over tens of diameters, and swirl slowest of all. Standards therefore ask for long straight runs of pipe upstream of a meter, which many sites cannot provide.

**Turbulence.** In turbulent flow the velocity fluctuates rapidly. A meter averages many pulses, so its reading is the time-averaged velocity plus a residual random error. The fluctuations also mix momentum across the pipe. Turbulence models represent this mixing by an eddy viscosity, a viscosity far larger than the fluid's own that acts on the time-averaged flow. Two-equation models such as k–ε compute it from the flow; Gafoor CTP et al. (2025) built such a model into a physics-informed neural network for wind-turbine wakes.

### 2.4 Measurements along lines, and tomography

A meter's chord reading is one example of a line measurement, the same kind of data a medical CT scanner collects. A CT scanner records many lines at many angles and reconstructs the whole interior from them. Background-oriented schlieren (BOS) does the same optically: a camera looks through a transparent flow at a speckled background, and each pixel records how much the light was bent along its line of sight. Cai et al. (2021) combined several such cameras with a physics-informed neural network (PINN; Raissi et al., 2019), a neural network trained to satisfy the flow equations as well as the data. From density alone, they inferred the three-dimensional velocity and pressure fields.

Molnar and Grauer (2022) made this approach Bayesian. Their network was fitted directly to the line integrals and to the flow equations, and Hamiltonian Monte Carlo sampling gave a spread of plausible fields rather than one answer. Two of their findings matter here. First, using the line measurements directly gave errors about a hundred times smaller than first reconstructing the field by a conventional method and then asking the PINN to correct it. Second, the spread of plausible fields was largest exactly where no line passed, which is how the uncertainty reveals what the data cannot see.

Two differences separate a flow meter from tomography. A meter has four to eight lines, not hundreds. And it needs one number, the flow rate, not the field. Velocity is also a vector, and line integrals of a vector field reveal only part of it (Norton, 1988; Braun and Hauck, 1991). For a meter this means swirl is seen only through crossed paths, which Section 5.7 uses.

### 2.5 Estimating one number from limited data

The mathematics of estimating one quantity from a few measurements of an unknown function is called optimal recovery (Golomb and Weinberger, 1959; Micchelli and Rivlin, 1977). The setting matches a flow meter exactly. The unknown is the velocity field, the measurements are the chord readings, and the quantity wanted is the flow rate. The central result is simple to state. Among all the fields that are physically plausible, take those that give zero on every reading. The largest flow rate any of them carries is the best worst-case error that any method could achieve. No method can do better, because the meter cannot tell such a field from no flow at all.

The Bayesian version replaces "plausible" with a probability distribution over fields, called the prior. Combining the prior with the readings gives the posterior, a narrower distribution of fields consistent with both. Its mean is the best estimate and its spread is an honest uncertainty. When the prior is Gaussian and the measurements are linear, as chord averages are, the posterior can be written down exactly (Kaipio and Somersalo, 2005). Bayesian quadrature (Diaconis, 1988) adds that the best estimate of an integral is then a weighted sum of the readings: a quadrature rule whose weights come from the prior. The Gauss–Chebyshev rule is one such rule. The previous version of this thesis found an instance of this: a reconstruction constrained by the laminar flow equations reproduced the meter's own estimate exactly.

Attia, Alexanderian and Saibaba (2018) turned this into a design method. Since the posterior uncertainty of a linear quantity can be computed before any measurement is taken, sensor positions can be chosen to minimise the uncertainty of the quantity of interest rather than of the whole field. They showed that the goal changes where the sensors go. Section 5.4 applies this to the placement of acoustic paths.

## 3. Problem Formulation and Objectives

The flow-rate error of a meter splits into a part that better processing of its readings can remove and a part that no processing can remove. This chapter defines both, and states the questions the thesis answers.

### 3.1 The meter as a measurement of a field

Let w(x, y) be the time-averaged axial velocity over the cross-section at the meter. Path i returns the chord average Aᵢ\[w\]. The map from field to readings is linear: adding two flows adds their readings, and doubling a flow doubles them. A field h for which every reading is zero, Aᵢ\[h\] = 0 for all paths, is called a null field. The meter cannot see it. Null fields form an infinite family, since any pattern whose average along each chord is zero qualifies, however large it is elsewhere.

### 3.2 Harmful and harmless null fields

The flow rate Q\[w\] is also a linear quantity of the field. A null field is harmless if it carries no net flow, Q\[h\] = 0, and harmful if it does. A harmful null field causes an error that cannot be removed: the meter returns identical readings for w and for w + h, yet their flow rates differ by Q\[h\]. This is the optimal-recovery statement of Section 2.5, and it gives the definition used throughout:

> The unavoidable error of a meter layout is the flow rate carried by the largest physically plausible harmful null field.

To make "plausible" precise, the field is written as a developed profile carrying all the flow plus a disturbance carrying none: w = a₀ w\_dev + d, so Q = πR²a₀. If the disturbance d has a Gaussian prior with covariance Γ, and F is the matrix of chord averages of the disturbance shapes, the readings are y = a₀ b + F d + ε. Here b holds the readings of the developed profile and ε is measurement noise of variance σ² per path. The best estimate of a₀ and its variance follow in closed form, as generalised least squares:

```latex
\hat a_0 = \frac{b^{\mathsf T}\Sigma^{-1} y}{b^{\mathsf T}\Sigma^{-1} b}, \qquad \operatorname{var}(\hat a_0) = \frac{1}{b^{\mathsf T}\Sigma^{-1} b}, \qquad \Sigma = F\Gamma F^{\mathsf T} + \sigma^2 I
```

Setting σ = 0 gives the unavoidable error. The same algebra gives the most probable harmful null field explicitly. The disturbance d\* = ΓFᵀ(FΓFᵀ)⁻¹b produces exactly the readings of the developed profile, so the field h\* = w\_dev − d\* reads zero on every path while carrying the full flow of w\_dev. Scaled to one standard deviation of the prior, h\* is the pattern a layout is most likely to miss, and the flow it carries is the unavoidable error. Chapter 5 draws it for several layouts.

The total error of any meter can then be read in three parts. The unavoidable part is fixed by the layout and the disturbance. The noise part is fixed by the transducers and the averaging time. The processing loss is whatever a particular way of combining the readings adds on top. Better processing, whether Bayesian or a PINN, can only remove the processing loss. The unavoidable part shrinks only if the meter measures differently, with more paths, different positions, more planes or more stations, or if physics narrows what counts as plausible.

### 3.3 Research question and objectives

The question this thesis answers is:

> How much of the flow field must be known, from the paths plus physics, to bound the flow-rate error to a target, and which meter configurations make the unseen part that affects the flow rate small?

**Objective 1.** Compute the harmful null field and the unavoidable error for common layouts, distances from the disturbance and noise levels.

**Objective 2.** Measure how much better processing can gain over the standard Gauss–Chebyshev weights for a single plane of paths.

**Objective 3.** Place paths to minimise the flow-rate uncertainty (goal-oriented design) and compare with paths placed to reconstruct the field.

**Objective 4.** Quantify what meters in series gain when the physics of flow recovery links them. Determine whether that gain needs every raw path reading (direct use) or only each meter's own flow-rate output (post-processing).

**Objective 5.** Implement a Bayesian PINN after Molnar and Grauer (2022) for meters in series, and check its estimate and its uncertainty against the exact answer.

### 3.4 Scope and assumptions

The analysis concerns the time-averaged axial velocity. Each path is assumed to be one of a crossed pair, so that the transverse velocity of swirl cancels from the reading; Section 5.7 shows this cancellation is exact. Recovery of the flow downstream of a disturbance is modelled by a linear equation with a constant eddy viscosity (Section 4.1). This is the simplest model that captures the main physics, namely that each shape fades at its own rate while the flow rate stays fixed. It also allows the exact Bayesian answer to be computed and the neural network to be checked against it. The disturbance prior is synthetic, set to a 25 per cent root-mean-square distortion where the disturbance starts; Section 5.8 tests and refits it against a measured bend flow and published meter tests. Pulsating flow and steady streaming, treated in the previous version, are left out (Section 6.5). Errors are given in per cent of flow rate at one standard deviation unless stated.

## 4. Method

The method has three parts. A linear model describes how a disturbed flow recovers along the pipe. An exact Bayesian calculation uses that model to give the best possible flow-rate estimate and its unavoidable error. A Bayesian PINN solves the same problem without assuming linearity, and is checked against the exact answer. All code is in the breakdown folder: bayes\_ufm.py (model and exact estimator), test\_null\_field.py, test\_series.py and bpinn\_series.py.

### 4.1 A model of the flow downstream of a disturbance

At a distance z downstream of a bend or other fitting, the time-averaged axial velocity is written as

```latex
w(r,\theta,z) = a_0\left[w_7(r) + \eta\, s(r)\right] + \sum_k c_k(z)\,\varphi_k(r,\theta)
```

- **Developed profile.** w₇ is the 1/7 power-law profile scaled to unit mean velocity, so the flow rate is exactly πR²a₀ and depends on a₀ alone.
- **Reynolds-number uncertainty.** s is the change in the developed profile when the exponent n changes by one. Its amplitude η is unknown, with prior standard deviation 1 (n between 6 and 8). Without this term, a model that trusts n = 7 exactly picked up a 0.23 per cent bias at eight paths when the true profile had n = 8.
- **Disturbance shapes.** Each φₖ carries zero net flow and is zero at the wall. They are the natural shapes of the recovery equation below: J₀(kr) − J₀(k) for axisymmetric shapes, with k a root of J₂ (the zero-flow condition); and Jₘ(kr)cos mθ and Jₘ(kr)sin mθ for m = 1, 2, …, with k a root of Jₘ. Here m counts how many times the pattern repeats around the pipe: m = 1 is a lopsided profile, m = 2 a two-lobed one. The estimator uses 102 shapes (m up to 8, six radial shapes each).

Recovery is modelled by the time-averaged axial momentum equation, simplified by assuming that the disturbance w′ is carried downstream at the mean velocity U and mixed by a constant eddy viscosity ν\_t:

```latex
U\frac{\partial w'}{\partial z} + \Omega\frac{\partial w'}{\partial \theta} = \nu_t \nabla_\perp^2 w' - \frac{1}{\rho}\frac{dp'}{dz}, \qquad w' = 0 \text{ at the wall}, \qquad \iint w'\,dA = 0
```

The second term is swirl, which rotates the pattern at a rate Ω. The pressure term adjusts so that the flow rate stays fixed. Each shape φₖ is an exact solution: its amplitude decays as exp(−ν̂k²z/R), and swirl turns it by m times the swirl angle. The decay constant ν̂ = ν\_t/(UR) = 0.0028 follows from a mean eddy viscosity of about 0.07u\_τR and a friction velocity u\_τ of about 0.04U. With it, a lopsided profile (m = 1) falls by a factor e every 12 diameters, two-lobed and axisymmetric shapes every 7 diameters, and fine-scale shapes within 2 diameters. Because the flow rate is the same at every station, meters in series share one value of a₀. That is the physical link Section 5.5 exploits. To test robustness, the eddy viscosity is also halved and doubled.

### 4.2 The prior: what a disturbance looks like

Where the disturbance starts, the shape amplitudes are independent Gaussians with standard deviation proportional to k⁻¹·⁵, scaled so the distortion has a root-mean-square size of 25 per cent of the mean velocity. Larger k means finer structure, so fine structure is less likely. After 5 diameters of recovery the distortion has fallen to about 8.5 per cent. Sensitivity is checked for sizes of 15 to 40 per cent and spectra from k⁻¹ to k⁻².

To avoid testing the estimator only on flows drawn from its own assumptions, every result is also evaluated on out-of-family flows. These have a rougher spectrum (k⁻¹), a 30 per cent distortion, finer structure (290 shapes, m up to 14), a developed profile with n = 8 instead of 7, and, in separate cases, an eddy viscosity half or twice the assumed value. A named test flow, resembling the exit of a double bend, combines a peak displaced by 0.3R towards 30 degrees with a two-lobed Dean-type distortion.

### 4.3 Measurement model

A path is defined by its chord offset from the centre and its direction across the section. A meter is one or more planes of paths at one axial station; meters in series sit at different stations. Readings are y = a₀(b + η d) + F E(z) c₀ + ε. Here F holds the chord averages of the shapes, E(z) applies the decay and swirl rotation between the disturbance and the station, c₀ are the shape amplitudes at the disturbance, and ε is the per-path noise. Two noise levels are used, 0.3 per cent of the mean velocity for short averaging and 0.05 per cent for averaging over about a minute.

### 4.4 Estimators compared

| Estimator | What it uses | What it represents |
| --- | --- | --- |
| Conventional | Gauss–Chebyshev weights; meters in series averaged | Today's meters |
| Direct + physics | Every raw path reading, with the recovery model linking stations | The best possible; what the Bayesian PINN approximates |
| Summaries + physics | Only each meter's own flow-rate output, with the recovery model | Correcting meter outputs after the fact (post-processing) |
| Direct, no physics | Every raw reading, stations treated as unrelated | Bayesian processing without the recovery physics |

The three model-based estimators are generalised least squares (Section 3.2) with different data and covariances. Each estimator is linear in the readings. Its bias and standard deviation over the whole distribution of flows can therefore be computed exactly, with no random sampling error, for both in-family and out-of-family flows. Errors are reported as the root-mean-square of bias and standard deviation.

### 4.5 The Bayesian PINN

The network follows Molnar and Grauer (2022). It is applied to two four-path meters in series, at 5 and 10 diameters, with the second rotated by 45 degrees.

- **Field.** A fully connected network with three hidden layers of 20 tanh units maps (x, y, z) to an output v (943 weights). The disturbance is w′ = (1 − r²)(v − c(z)), where c(z) is computed at each cross-section so that w′ carries no net flow. No-slip at the wall and fixed flow rate therefore hold exactly, and the flow rate is πR²a₀ with a₀ a trainable number. The Reynolds-number amplitude η is a second trainable number.
- **Physics.** The residual of the recovery equation of Section 4.1 is evaluated at 128 points on each of 11 cross-sections between the meters. The pressure term is eliminated by requiring zero net flow.
- **Data, used directly.** Each path reading is predicted as the chord average of the network's field, using 24 Gauss–Legendre points per chord, and compared with the measured reading. No intermediate reconstruction is made.
- **Posterior.** The negative log-posterior is ½Σ(reading misfit)²/σₙ² + ½Σ(residual)²/σ\_phys² + ½|weights|² + ½η², with σₙ = 0.003 and σ\_phys = 2 × 10⁻⁴. Treating the physics residual as a Gaussian likelihood is the device Molnar and Grauer use.
- **Variants.** Direct (as above). Direct with an energy prior, which adds a Gaussian penalty keeping the disturbance at the first meter near 10 per cent root-mean-square, the size the physics of Section 4.2 predicts. Summaries, fitted only to each meter's flow-rate output, as a post-processing comparison.
- **Sampling.** The most probable solution is found with Adam (6000 steps) followed by L-BFGS, from three random starts. Hamiltonian Monte Carlo then starts from the best of these. It uses 12 leapfrog steps per proposal, with the step size tuned for 65 per cent acceptance during 500 burn-in iterations, then 1500 samples. Everything runs in double precision.

### 4.6 Verification

Several checks are built in. Every disturbance shape carries zero net flow to within 10⁻¹³. The computed harmful null fields read zero on every path to within 10⁻⁷ and carry exactly the flow of the developed profile. The developed-flow errors of Section 2.2 (0.118 and 0.015 per cent) are reproduced. The most probable PINN solution is compared with the exact generalised-least-squares estimate on the same noisy readings. The swirl results of Section 5.7 use reference flows that respect the pipe wall; the earlier reference flow leaked through the wall and inflated the swirl error.

## 5. Results

Unless stated otherwise, errors are in per cent of the flow rate at one standard deviation, distances are in pipe diameters (5D means five diameters downstream of the disturbance), and each path reading carries random noise of 0.3 per cent of the mean velocity. Three numbers are given for each layout. The unavoidable error is the part no processing can remove. The best processing is the exact Bayesian estimate, which adds the effect of noise to the unavoidable part. The conventional error is that of the standard Gauss–Chebyshev weights.

### 5.1 Baseline: developed flow

In fully developed flow the Gauss–Chebyshev rule reads 0.118 per cent high with four paths and 0.015 per cent high with eight. These errors are fixed by the shape of the developed profile, not by any disturbance. The Bayesian weights for four paths are almost the same as the Gauss–Chebyshev weights (0.139 and 0.361 against 0.138 and 0.362, as fractions of the total). The small shift is exactly enough to remove the developed-flow error. Bayesian processing therefore rediscovers the standard rule and adds a correction for the profile shape. Commercial meters make the same correction with a Reynolds-number-dependent factor, so this part of the gain is not new.

### 5.2 The null field: what each layout cannot see

The model has 104 unknowns: 102 disturbance shapes, the flow rate and the Reynolds-number shape. A meter with n paths gives n readings, so 104 − n combinations of the unknowns are invisible. Table 5.1 shows that this count says little about accuracy. The eight-path meter and the two crossed four-path planes both have 96 invisible combinations, yet the unavoidable error of the first is 240 times smaller. What matters is whether the invisible combinations carry flow and are likely to occur.

| Layout at 5D | Invisible combinations | Unavoidable | Best processing | Conventional |
| --- | --- | --- | --- | --- |
| 2 paths, 1 plane | 102 | 2.17 | 2.18 | +0.72 ± 2.19 |
| 4 paths, 1 plane | 100 | 0.200 | 0.258 | +0.118 ± 0.259 |
| 4 + 4 paths, planes 90° apart | 96 | 0.143 | 0.184 | +0.118 ± 0.185 |
| 4 + 4 paths, planes 45° apart | 96 | 0.127 | 0.172 | +0.118 ± 0.173 |
| 8 paths, 1 plane | 96 | 0.0006 | 0.122 | +0.015 ± 0.122 |
| 16 paths, 1 plane | 88 | below 0.0001 | 0.089 | +0.002 ± 0.089 |

Table 5.1. Flow-rate error (per cent) for single-station layouts 5 diameters after the disturbance. Conventional errors are given as bias ± standard deviation.

Figure 5.1 draws the most probable harmful null field for four layouts. Each of these fields reads zero on every path to within 10⁻⁷ and carries exactly the stated share of the flow. The figure explains the table.

- **Four paths.** The hidden flow is a band of fast fluid along the centre, between the two inner paths, balanced by slow bands between the inner and outer paths. Each path crosses fast and slow parts in proportions that cancel. The flow hides in the gaps between paths, which is where Molnar and Grauer (2022) also found the largest uncertainty.
- **Two crossed four-path planes.** The band becomes a round bump of fast fluid at the centre. Both planes have their paths at the same distances from the centre, so a pattern that is the same in every direction looks identical to both, and a second plane cannot rule it out. Crossing planes adds viewing angles, but the harmful pattern depends mainly on distance from the centre.
- **Eight paths.** Eight different distances from the centre leave only fine stripes that change sign between neighbouring paths. A disturbance that fine is unlikely to start with and fades within about two diameters, so the hidden flow is negligible.

The lesson for layout design is to add paths at new distances from the centre rather than new planes at the same distances.

&#91;image: Harmful null fields at 5 diameters for 2, 4, 4+4 and 8 paths\]

Figure 5.1. The most probable harmful null field 5 diameters after the disturbance, scaled to one standard deviation of the prior. Paths are drawn in amber. Red is faster and blue slower than the developed profile.

### 5.3 Distance from the disturbance, and noise

The unavoidable error falls quickly with distance because the disturbance fades (Table 5.2 and Figure 5.2, left). For a four-path meter it halves about every two diameters at first and drops below 0.04 per cent beyond 10 diameters. The conventional error stops falling at about 0.20 per cent, set by noise and by the developed-flow error of Section 5.1.

| Distance | 2D | 3D | 5D | 7D | 10D | 15D |
| --- | --- | --- | --- | --- | --- | --- |
| 4 paths: unavoidable | 0.78 | 0.47 | 0.20 | 0.093 | 0.035 | 0.012 |
| 4 paths: conventional | 0.83 | 0.52 | 0.28 | 0.22 | 0.21 | 0.20 |
| 4 + 4 paths, 90°: unavoidable | 0.52 | 0.32 | 0.14 | 0.071 | 0.028 | 0.008 |
| 8 paths: unavoidable | 0.024 | 0.006 | 0.0006 | 0.0001 | below 0.0001 | below 0.0001 |
| 8 paths: conventional | 0.13 | 0.12 | 0.12 | 0.12 | 0.12 | 0.12 |

Table 5.2. Unavoidable and conventional flow-rate error (per cent) against distance from the disturbance.

The noise test separates two regimes.

- **Layout-limited.** A four-path meter at 2D has an unavoidable error of 0.776 per cent. Its best error is 0.793 per cent at 0.3 per cent noise and 0.777 per cent at 0.05 per cent noise. Averaging for six times longer changes nothing, because almost all the error is unavoidable.
- **Noise-limited.** An eight-path meter at 5D has an unavoidable error of 0.001 per cent. Its best error is 0.122 per cent at 0.3 per cent noise and 0.020 per cent at 0.05 per cent noise. Here almost all the error is noise, and longer averaging helps directly.

For a four-path meter at 0.3 per cent noise the two parts are equal at about 5 to 6 diameters. Closer than that, the layout limits the accuracy; further away, the noise does.

The unavoidable error depends on the assumed size of the disturbance. For a four-path meter at 5D it is 0.12, 0.20 and 0.32 per cent for disturbances of 15, 25 and 40 per cent root-mean-square, and it varies by about 30 per cent with the assumed roughness (k⁻¹ to k⁻² spectra). Roughly, halving the disturbance halves the unavoidable error. The prior must therefore be calibrated against real bend flows before these numbers are used for a specific installation. Section 5.8 does this against real data and finds the errors beyond 5D several times larger.

### 5.4 Placing paths for the flow rate

Following Attia et al. (2018), the four path positions were optimised twice at 5D, from 24 random starting layouts each time: once to minimise the flow-rate uncertainty, and once to minimise the error of reconstructing the whole field. Table 5.3 and Figure 5.2 (right) give the results.

| Layout | Path offsets (y/R) | Flow-rate uncertainty | Field error |
| --- | --- | --- | --- |
| Gauss–Chebyshev | ±0.809, ±0.309 | 0.258 | 8.61 |
| Chosen for flow rate | −0.858, −0.373, +0.117, +0.598 | 0.158 | 8.56 |
| Chosen for the field | ±0.604, ±0.198 | 0.306 | 8.48 |

Table 5.3. Four-path layouts at 5D with Bayesian processing. Flow-rate uncertainty is in per cent of flow rate; field error is the root-mean-square error of the reconstructed velocity, in per cent of the mean velocity.

Three results stand out.

- **The goal changes the design.** Paths placed for the flow rate cut its uncertainty by 39 per cent. Paths placed for the field make the flow rate 19 per cent worse than the standard layout.
- **The flow-rate layout is lopsided.** It has four different distances from the centre instead of two pairs. In a symmetric layout the second path of each pair adds nothing about patterns that are the same on both sides. Spreading the paths samples four distances, the lesson of Section 5.2 again.
- **Four paths cannot reconstruct the field.** Every layout leaves a field error of about 8.5 per cent, almost the full size of the disturbance at 5D. Four lines can estimate an integral well but cannot describe a field. A meter should not be judged by how well it reconstructs the flow.

The gain holds on the out-of-family test flows. With 0.3 per cent noise, the flow-rate layout gives 0.161 per cent against 0.279 per cent for Gauss–Chebyshev positions. With 0.05 per cent noise it gives 0.055 per cent against 0.227 per cent, four times better. At 3D the figures are 0.26 against 0.58 per cent. The field layout, by contrast, picks up a bias of −0.23 per cent on those flows because its paths avoid the outer part of the pipe. The lopsided layout needs Bayesian weights; with Gauss–Chebyshev weights it would be wrong.

&#91;image: Unavoidable error against distance, and four-path layouts chosen for different goals\]

Figure 5.2. Left: unavoidable error (dashed) and conventional error (solid) against distance from the disturbance. Right: four-path layouts chosen for the flow rate and for the field, compared with Gauss–Chebyshev positions.

### 5.5 Meters in series

Two or three four-path meters were placed in series after the disturbance, and each layout was evaluated on the out-of-family test flows of Section 4.2. Table 5.4 compares the conventional approach, which averages the meters' outputs, with the best processing, which combines all readings using the recovery model.

| Layout (out-of-family flows) | Noise 0.3%: conventional | Noise 0.3%: best | Noise 0.05%: conventional | Noise 0.05%: best | Unavoidable |
| --- | --- | --- | --- | --- | --- |
| One 4-path meter at 5D | 0.302 | 0.279 | 0.255 | 0.227 | 0.200 |
| One 4-path meter at 10D | 0.204 | 0.168 | 0.123 | 0.046 | 0.035 |
| One 8-path meter at 5D | 0.123 | 0.122 | 0.026 | 0.020 | 0.001 |
| 5D + 10D, aligned | 0.208 | 0.154 | 0.174 | 0.037 | 0.015 |
| 5D + 10D, 45° apart | 0.197 | 0.142 | 0.160 | 0.043 | 0.032 |
| 5D + 6D, 45° apart | 0.205 | 0.166 | 0.170 | 0.116 | 0.100 |
| 5D + 10D + 15D | 0.166 | 0.107 | 0.137 | 0.024 | 0.010 |

Table 5.4. Root-mean-square flow-rate error (per cent) for meters in series, swirl off. “Best” is the exact Bayesian estimate from every raw reading with the recovery model.

To see what the second meter itself contributes, each pair was also compared with its downstream meter on its own (Table 5.5).

| Pair | Pair, best | Downstream meter alone, best | Upstream meter alone, best | Pair, conventional |
| --- | --- | --- | --- | --- |
| 2D + 7D | 0.103 | 0.106 | 0.934 | 0.497 |
| 3D + 8D | 0.073 | 0.076 | 0.554 | 0.305 |
| 5D + 6D | 0.116 | 0.153 | 0.227 | 0.169 |
| 5D + 10D | 0.043 | 0.045 | 0.227 | 0.160 |
| 10D + 15D | 0.024 | 0.029 | 0.045 | 0.117 |

Table 5.5. What a second meter adds, at 0.05 per cent noise (second meter rotated 45 degrees). At 0.3 per cent noise the pattern is the same, except that 10D + 15D gives 0.117 against 0.164 for the 15D meter alone, because two meters average the noise.

Five findings follow.

- **Averaging meters is the wrong way to combine them.** Averaging gives the upstream meter, which sees the larger disturbance, the same weight as the downstream one. A 2D + 7D pair averaged has an error of 0.50 per cent, five times worse than the 7D meter alone used well. Combining the readings properly cuts the error by a factor of 1.4 to 2.7 at high noise and up to 5 at low noise.
- **Most of the gain comes from the downstream meter.** When the first meter is within 5 diameters of the disturbance and the second 5 diameters further on, the pair is only 3 to 5 per cent better than its downstream meter alone. Adding a meter mainly helps because the new one sits further from the disturbance, and the combination knows to trust it more.
- **A second meter adds new information when it is close or noise dominates.** At 5D + 6D the disturbance has not yet faded between the meters, and the rotated second meter sees it from a new angle: the pair is 24 per cent better than the 6D meter alone. At 0.3 per cent noise, two meters also average the noise.
- **The recovery physics matters mainly for aligned meters.** An estimator that treats the stations as unrelated, while still knowing the expected size of the disturbance at each, does as well as the full model in nearly every case. The exception is aligned meters at low noise (0.052 against 0.037 per cent). There the same paths see the same pattern twice, and the different fading rates of different shapes are what separates them.
- **More paths beat more meters.** A single eight-path meter at 2D has an error of 0.050 per cent at low noise, half that of four-path meters at 2D and 7D. At 5D it is at its noise floor.

Figure 5.4 shows where to put a second meter when the first is at 5D. Rotating it by 45 or 90 degrees helps most when it is close, and beyond about 12 diameters the angle no longer matters. Swirl changes the results by less than 0.01 percentage points, except for aligned meters at low noise, where swirl turns the pattern between them and makes them behave like rotated meters.

The results depend on the recovery rate. If the true eddy viscosity is half the assumed value, the flow recovers more slowly, and all errors grow: the 5D + 10D pair at 0.05 per cent noise gives 0.21 per cent instead of 0.043, while averaging gives 0.39. The model still beats averaging, but the uncertainty it reports, 0.043 per cent, is then five times too small. If the eddy viscosity is twice the assumed value, every error shrinks. The recovery rate must therefore be calibrated, or treated as uncertain, before the reported uncertainty can be trusted. Real data put it at about 0.43 times the assumed value (Section 5.8).

For the named double-bend flow (Section 4.2) at 5D, without noise, the conventional four-path meter reads 0.119 per cent high and the Bayesian estimate 0.004 per cent high. Almost all of the conventional error is the developed-flow error of Section 5.1. The displaced peak itself is nearly harmless to a symmetric layout, because a pattern that is lopsided in one direction raises the paths on one side as much as it lowers those on the other.

&#91;image: Flow-rate error for meters in series at two noise levels\]

Figure 5.3. Root-mean-square flow-rate error for meters in series at two noise levels, out-of-family flows, swirl off.

&#91;image: Flow-rate error against the position of a second meter\]

Figure 5.4. Flow-rate error against the position of a second four-path meter when the first is at 5D, for three rotations, with and without swirl.

### 5.6 The Bayesian PINN

The Bayesian PINN of Section 4.5 was applied to one out-of-family flow, drawn at random and measured by four-path meters at 5D and 10D, the second rotated by 45 degrees, with 0.3 per cent noise. The true flow rate is known, so every estimate can be scored. Table 5.6 lists the estimates from the same eight noisy readings.

| Estimate | Flow-rate error (%) | Standard deviation (%) |
| --- | --- | --- |
| Conventional (average of the two meters) | +0.067 | not given |
| Exact, direct + physics | −0.063 | 0.139 |
| Exact, summaries + physics | −0.059 | 0.139 |
| PINN, most probable, summaries (3 starts) | −0.050 to −0.052 | not given |
| PINN, most probable, direct (3 starts) | −0.042 to −0.050 | not given |
| PINN, most probable, direct + energy prior (3 starts) | −0.040 to −0.050 | not given |
| Bayesian PINN, Hamiltonian Monte Carlo, direct | −0.086 | 0.113 |
| Bayesian PINN, Hamiltonian Monte Carlo, direct + energy prior | −0.103 | 0.109 |

Table 5.6. Flow-rate estimates for one test flow with known flow rate. The 95 per cent intervals from sampling are −0.32 to +0.13 per cent (direct) and −0.30 to +0.11 per cent (with energy prior); both contain the true value.

- **The PINN finds the right answer.** Its most probable flow rate agrees with the exact estimate to within 0.02 percentage points, a sixth of the uncertainty, from every starting point. The fitted fields satisfy the recovery equation to a mean residual of about 8 × 10⁻⁶ and match each path reading to within 0.006, about twice the noise. As in the laminar case of the previous version, the PINN reproduces the best possible estimate; it does not beat it.
- **Its uncertainty is about right.** The sampled spread, 0.11 per cent, is about 20 per cent narrower than the exact 0.14 per cent. The sampler ran well: 66 to 69 per cent of proposals were accepted, the chains gave roughly 360 to 800 independent samples, and the sampling error of the mean is about 0.005 per cent. The narrower spread comes from the network's own prior on its weights, which differs from the prior on flow shapes. The exact calculation is what shows the B-PINN's interval needs widening by about a fifth.
- **Using the readings directly gives no advantage for the flow rate.** Fitting only the two meters' outputs gives the same estimate and the same uncertainty as fitting all eight readings, in the exact calculation and in the PINN. Molnar and Grauer found a hundredfold advantage for the direct approach because they reconstructed a field from 20 to 160 beams, and post-processing loses field information. For the flow rate, each meter's own output already holds almost all the information its paths carry, because the best weights are nearly the Gauss–Chebyshev weights. The only exception found is a single four-path meter very close to the disturbance, where direct use is 4 per cent better at 2D and 3 per cent better at 3D.
- **The energy prior changes little.** Keeping the disturbance near its expected size shifts the estimate by 0.02 points and narrows the spread slightly.

In this linear test the PINN costs minutes where the exact calculation costs milliseconds, and it adds nothing. Its value is that it does not need the recovery equation to be linear, so it can carry a nonlinear turbulence model and real pipe geometry, where no exact answer exists. This test shows that the pipeline gives the right estimate and an uncertainty of about the right size where the answer is known.

&#91;image: Bayesian PINN samples against the exact posterior, and estimates from the same readings\]

Figure 5.5. Left: flow-rate samples from the Bayesian PINN compared with the exact posterior. Right: estimates from the same eight readings, with 95 per cent intervals where available.

### 5.7 Swirl

Swirl enters a single-direction path through the beam: an inclined beam picks up any cross-flow along its direction. For a flow that respects the pipe wall, the cross-flow integrates to zero over the cross-section, so its effect on the flow rate is a quadrature error that depends on the layout. The previous version's reference flow leaked through the wall and inflated this error; corrected results are summarised here.

- **Crossed paths remove swirl exactly.** Pairs of paths at plus and minus the beam angle reverse the sign of the cross-flow contribution, and averaging each pair cancels it at every swirl intensity and orientation tested. A 2 per cent offset between paired paths leaves at most 0.095 percentage points at a swirl angle of 17 degrees.
- **Single-direction paths remove it as a quadrature error.** At a swirl angle of 17 degrees, the worst bend orientation gives up to 1.24 percentage points with four paths, 0.12 with six and less than 0.02 with eight, at every orientation.
- **The swirl number can mislead.** A counter-rotating Dean pair has a conventional swirl number of nearly zero, since its two cells carry no net angular momentum, yet it produces an error. The swirl angle should be reported instead.
- **Swirl cannot be reconstructed from single-direction paths.** Each path returns one number that mixes the axial and cross-flow fields, so the cross-flow is not identifiable. Crossed pairs at several orientations, as in vector tomography (Norton, 1988; Braun and Hauck, 1991), would be needed to recover it.

In the series tests, swirl that turns the pattern by a few degrees between meters changes the flow-rate error by less than 0.01 percentage points. Swirl is therefore removed by the geometry of the meter, not by processing.

&#91;image: Swirl contribution against number of paths and bend orientation\]

Figure 5.6. Swirl contribution to the four-path flow-rate error against bend orientation, and its reduction with more paths.

### 5.8 Test against real data

Real data support the structure of the results but not their size. The disturbance size assumed in Section 4.2 is about right, but real disturbances fade about 2.3 times more slowly than the constant-eddy-viscosity model predicts. The unavoidable errors beyond 5D are therefore 4 to 10 times larger than Sections 5.2 to 5.5 report.

Two public data sets were used. Neither was used to build the model.

- **Measured velocity profiles.** Kalpakli, Örlü and Alfredsson (2012) and Kalpakli and Örlü (2013) measured the axial velocity 0.67D after a 90° bend, at Reynolds numbers of 14,000 to 34,000, by hot-wire and particle image velocimetry (PIV). The pipe diameter is 60.3 mm and the bend radius 1.58D; the station is given by Kalpakli Vester et al. (2016). At Re = 34,000 the data give full profiles along the horizontal (bend-plane) and vertical diameters. From these, the ring-shaped (m = 0), lopsided (m = 1) and two-lobed (m = 2, cos 2θ) parts of the cross-section can be rebuilt, and meters simulated on the result.
- **Flow-lab tests of real meters.** Vulovic et al. (1995) tested a five-path meter (DN300) 2, 5 and 10D after a single 90° bend. Grimley (1997) tested four 8-inch meters, a four-path, a three-path and two single-path designs, 10 to 42D after one elbow and after two elbows in and out of plane. In the model, the five-path and four-path meters are represented by the four-path Gauss–Chebyshev layout, and the single-path meters by one path along a diameter.

The test is in real\_data\_test.py and the recalculation in recalibrate.py.

**Test 1: meters on the measured flow.** On the flow measured 0.67D after the bend, every simulated meter's error lies within two standard deviations of the thesis prior (Table 5.7). The ring-shaped part of the flow causes most of the four-path error.

| Meter | Error on the measured flow (%) | Thesis prior, 1σ (%) |
| --- | --- | --- |
| 1 path (diameter) | −15.8 to −2.8 | 8.2 |
| 2 paths | +2.7 to +4.6 | 4.9 |
| 4 paths | +0.7 to +1.1 | 1.7 |
| 8 paths | −0.02 to +0.05 | 0.22 |
| 4 paths, Bayesian estimate | +1.1 to +2.0 | 1.7 (its stated uncertainty) |

Table 5.7. Flow-rate error of meters simulated on the flow measured 0.67D after a 90° bend at Re = 34,000, against the spread the thesis prior predicts at that distance. Ranges cover chords at 0°, 45°, 90° and 135° to the bend plane (Bayesian row: 0° and 90°). The reference is the rebuilt field's own flow rate. No noise is added.

- **Size.** The measured flow departs from a developed 1/7-power profile carrying the same flow by 28 per cent root-mean-square. The thesis prior predicts 21 per cent at 0.67D.
- **Ring-shaped share.** 26 per cent of the disturbance energy is ring-shaped: a slow centre at 0.80 of the mean velocity, with a fast ring around it. The prior gives this part 10 per cent. The lopsided part holds 66 per cent (prior 50) and the two-lobed part 8 per cent (prior 20).
- **What drives the four-path error.** The ring-shaped part alone gives +0.91 per cent and the two-lobed part −0.20 per cent; the lopsided part cancels by symmetry. For a single path the split is −9.3 and −6.5 per cent. This is measured support for the claim of Sections 5.2 and 6.1 that the harmful direction for a four-path meter is a radial reshaping.
- **Single path against the rig's flow rate.** A single path along the bend-plane diameter reads 18 to 19 per cent low by hot-wire and 22 to 26 per cent low by PIV, at all three Reynolds numbers. That is 2 to 3 standard deviations of the thesis prior. The two instruments differ by 5 to 8 points, which shows how hard this region is to measure.
- **Bayesian estimate.** Its errors lie inside its stated uncertainty but are no smaller than the conventional meter's. A zero-mean prior cannot use the fact that the slow centre a bend leaves always has the same sign.
- **Limit of the rebuild.** Four radii cannot separate m = 0 from m = 4, and the parts with m ≥ 3 are missing. The rebuilt field carries only 89 per cent of the rig's flow rate. The missing fine patterns flatter the four- and eight-path meters, which are most exposed to them.

**Test 2: published meter tests.** Against real meters the thesis prior predicts shifts 2.5 to 3 times too small for four- and five-path meters at 2 to 10D, and 4 to 10 times too small for single paths beyond 10D (Table 5.8). It matches the single-path shifts at 10D.

| Test | Distance (D) | Observed shift (%) | Thesis prior, 1σ (%) | Refitted prior, 1σ (%) |
| --- | --- | --- | --- | --- |
| Vulovic et al. (1995), five-path, one bend | 2 | 2.0 | 0.82 | 1.68 |
| Vulovic et al. (1995), five-path, one bend | 5 | 0.7 | 0.25 | 0.82 |
| Vulovic et al. (1995), five-path, one bend | 10 | < 0.3 | 0.15 | 0.33 |
| Grimley (1997), four-path, two elbows in plane | 10 and 19 | < 0.25 | 0.15 | 0.33 and 0.17 |
| Grimley (1997), four-path, two elbows out of plane | 10 | 0.4 | 0.15 | 0.33 |
| Grimley (1997), two single-path meters, one elbow | 10 | 1.75 to 2.1 | 1.90 | 4.89 |
| Grimley (1997), two single-path meters, one elbow | 19 | 1.75 to 2.1; 3.4 rotated 90° | 0.52 | 2.73 |
| Grimley (1997), two single-path meters, two elbows out of plane | 10 | 2.0 to 3.0 | 1.90 | 4.89 |
| Grimley (1997), single path, two elbows out of plane | 19 | 2.0 | 0.52 | 2.73 |
| Grimley (1997), single path, two elbows out of plane | 28 | 2.0 | 0.20 | 1.54 |
| Grimley (1997), two single-path meters, two elbows out of plane | 42 | 1.0 and < 0.25 | 0.15 | 0.65 |

Table 5.8. Shift of real meters from their undisturbed calibration, against the spread each prior predicts. Predicted values include a test-rig repeatability of 0.15 per cent. Shifts were read from the reports' text and are approximate; “<” marks a reported upper bound.

**Refitting the prior.** The prior has two settings the data can test: the size of the disturbance where it starts, and the rate at which it fades. Both were fitted to Tables 5.7 and 5.8 together, with a Gaussian likelihood for each shift, upper bounds treated as censored values, and the measured 28 per cent size at 0.67D as a log-normal term. The best fit has a size of 27 per cent (plausible range 19 to 38) and a fading rate 0.43 times the model's (0.32 to 0.59), so disturbances last 2.3 times longer (1.7 to 3.2). The log-likelihood rises from −121 for the thesis prior to −17.

Under the refitted prior every test lies within 1.5 standard deviations. One pattern is still missed: single-path shifts stay near 2 per cent from 10 to 28D, which no single fading rate produces. Swirl is the likely cause. A single path picks up the swirl's cross-flow directly, the model leaves it out, and Mattingly and Yeh (1988) found swirl angles above 2° still present 100 diameters after a pair of welded elbows. The fit also rests on few tests, several of them the same meter at different distances, so they are not independent.

**Recalibrated numbers.** Table 5.9 repeats the main results of Sections 5.2 to 5.5 under the refitted prior. Brackets give the range over the fit's plausible region.

| Result | Section | Thesis prior (%) | Refitted prior (%) |
| --- | --- | --- | --- |
| Unavoidable error, 4 paths, 5D | 5.2 | 0.20 | 0.78 (0.59–1.03) |
| Unavoidable error, 4 + 4 paths 90° apart, 5D | 5.2 | 0.14 | 0.53 (0.39–0.69) |
| Unavoidable error, 8 paths, 5D | 5.2 | 0.0006 | 0.02 (0.01–0.04) |
| Unavoidable error, 2 paths, 5D | 5.2 | 2.17 | 3.9 (2.9–5.1) |
| Unavoidable error, 4 paths, 2D | 5.3 | 0.78 | 1.62 (1.24–2.08) |
| Unavoidable error, 4 paths, 10D | 5.3 | 0.035 | 0.29 (0.19–0.43) |
| Unavoidable error, 4 paths, 15D | 5.3 | 0.012 | 0.12 (0.08–0.22) |
| Unavoidable error, 8 paths, 2D | 5.3 | 0.023 | 0.17 (0.12–0.24) |
| Distance at which 4 paths reach 0.2 per cent unavoidable | 5.3 | 5D | about 12D (10–16D) |
| Best estimate, Gauss–Chebyshev 4 paths, 5D | 5.4 | 0.258 | 0.80 (0.61–1.04) |
| Best estimate, flow-rate layout of Table 5.3, 5D | 5.4 | 0.158 (39 per cent lower) | 0.36 (55 per cent lower) |
| Unavoidable error, 4-path pair at 5D and 10D, 45° apart | 5.5 | 0.032 | 0.26 (0.18–0.38) |

Table 5.9. Main results under the thesis prior and the prior refitted to real data. Best estimates use 0.3 per cent noise per path; the series row is noise-free.

- **The ranking survives.** Eight paths remain far ahead of two crossed four-path planes, which beat four paths, which beat two. New distances from the centre still matter more than new viewing angles.
- **Placing paths for the flow rate gains more, not less.** The layout of Table 5.3 cuts the error by 55 per cent under the refitted prior, against 39 under the thesis prior. Re-optimised for the refitted prior, the best four-path layout is symmetric, at ±0.22R and ±0.65R, with 0.31 per cent.
- **Meters in series.** The 5D + 10D pair still barely beats the 10D meter alone (0.26 against 0.29 per cent), so the conclusion of Section 5.5 stands. The fitted fading rate, 0.43 times the model's, is close to the half-rate case of Section 5.5, where the model's reported uncertainty was five times too small.
- **The absolute numbers change.** Unavoidable errors grow 4 times at 5D and 8 to 11 times at 10 to 15D. A four-path meter needs about 12D, not 5D, to bring its unavoidable error to 0.2 per cent. Eight paths stay below 0.05 per cent at 5D, but no eight-path test entered the fit, so that result is untested.
- **The prior needs a mean.** A bend leaves a slow centre of one sign, which a zero-mean prior treats as random. A prior mean for the ring-shaped deficit, fading with distance, is the most direct improvement.

&#91;image: Real-data test: measured bend flow, meters simulated on it, and real meter tests against the thesis and refitted priors\]

Figure 5.7. Real-data test. Left: axial velocity measured 0.67D after a 90° bend at Re = 34,000 (Kalpakli et al., 2012) along the bend-plane and vertical diameters, against a developed 1/7-power profile carrying the same flow. Middle: flow-rate error of meters simulated on the rebuilt flow, by chord direction, with the thesis prior's ±2σ band. Right: shifts of real meters (Vulovic et al., 1995; Grimley, 1997) against distance, with the 2σ spread of the thesis prior (dashed) and the refitted prior (solid); the dotted line is the test rig's repeatability.

## 6. Discussion

### 6.1 Why a double bend leaves an error that processing cannot remove

A double bend does more than push the velocity peak to one side. It also reshapes the profile in the radial direction, making it flatter in some places and sharper in others. It adds two-lobed Dean patterns and swirl. Each of these is a combination of the disturbance shapes of Section 4.1.

The meter reduces all of this to four numbers. Some combinations of shapes leave all four numbers unchanged yet change the flow rate: these are the harmful null fields of Figure 5.1. For a four-path meter the most probable one is mainly a radial reshaping, with fast fluid concentrated between the inner paths and slow fluid between the inner and outer paths. A double bend produces exactly this kind of radial reshaping. Whatever part of its distortion lies along the harmful null field changes the flow rate while producing the same readings as an undisturbed flow. No algorithm can correct an error that the data cannot reveal. This is what unavoidable means, and it is why the four-path error at 5D cannot be processed below 0.20 per cent.

The displaced peak on its own does much less harm. A pattern that is lopsided in one direction raises the readings on one side of the pipe and lowers them equally on the other, and symmetric weights cancel it (Section 5.5). The damage comes from the radial reshaping that accompanies it.

Unavoidable does not mean permanent. The error is unavoidable for a given layout and a given state of knowledge, and both can change.

- **Measure differently.** Paths at more distances from the centre (eight paths: 0.0006 per cent at 5D), paths placed for the flow rate (39 per cent lower uncertainty), or a meter further downstream (0.035 per cent at 10D).
- **Know more about the flow.** A simulation of the actual pipework, or a measurement of the profile during commissioning, narrows the prior along the harmful null direction. An installation-specific calibration does exactly this, and the framework says how much it is worth: halving the plausible size of the disturbance roughly halves the unavoidable error (Section 5.3).

### 6.2 Dealing with turbulence

Turbulence enters the problem in three separate ways, and each is handled differently.

- **Fluctuations become noise.** A meter averages many pulses, so the velocity fluctuations appear as random noise on each reading that shrinks with averaging time. Section 5.3 shows when this matters. Close to a disturbance with four paths, the error is layout-limited and longer averaging does nothing. With eight paths, or far downstream, it is noise-limited and averaging helps directly.
- **Mixing sets how fast the flow recovers.** In the time-averaged equations, the effect of the fluctuations on the mean flow is represented by an eddy viscosity. This thesis uses a constant value, which gives each shape a fixed fading rate. The results are sensitive to it. If the true eddy viscosity is half the assumed value, the reported uncertainty is five times too small (Section 5.5). Three improvements are possible, in increasing order of effort. The eddy viscosity can be treated as an unknown and inferred along with the flow rate; meters in series make this possible, since they see the disturbance fade. A mixing-length or k–ε turbulence model can be built into the Bayesian PINN, as Gafoor CTP et al. (2025) did for wind-turbine wakes; this is nonlinear, which is where the PINN is needed. Or the fading rates can be calibrated against simulations or laser measurements of real bend flows.
- **The Reynolds number changes the developed profile.** Higher Reynolds numbers give flatter profiles. A model that assumes the wrong profile is biased, by 0.23 per cent at eight paths in this study. Carrying the profile exponent as an uncertain quantity (Section 4.1) removes this bias.

None of this needs the instantaneous turbulent flow to be resolved. The flow rate depends only on the time-averaged velocity, so the problem needs a model of the mean flow and an honest uncertainty, not a turbulence simulation.

### 6.3 Direct versus corrected reconstruction

Molnar and Grauer (2022) found that a PINN fitted directly to the line measurements is about a hundred times more accurate than one that corrects a conventional reconstruction. This thesis tested the same question for the flow rate and found no difference (Sections 5.5 and 5.6). The reason is that the two problems ask for different things. A conventional reconstruction throws away information about the field, which tomography needs. A meter's own flow-rate output throws away information about the field too, but keeps almost all the information about the flow rate, because the best weights for a single plane are nearly the Gauss–Chebyshev weights (Section 5.1).

Direct use of the readings still matters in three cases.

- A four-path meter very close to the disturbance, where it gains 3 to 4 per cent.
- A meter with a non-standard layout, such as the flow-rate layout of Section 5.4, whose own Gauss–Chebyshev output would be wrong.
- Any question about the field rather than the flow rate, such as diagnosing what kind of disturbance is present.

The practical consequence is useful. A physics-based correction for meters in series can be applied using only the flow-rate outputs that existing meters already report, without access to their raw path readings.

### 6.4 Potential uses

| Application | What this work provides | Supporting result |
| --- | --- | --- |
| Metering after bends where the straight run is short: process plants, retrofits, offshore and ship installations | The unavoidable error as a function of distance and layout, so the meter can be chosen for the site | Table 5.2: four paths 0.78 per cent at 2D; eight paths 0.024 per cent |
| Adding a second meter, for example a clamp-on meter, to check or improve an existing one | How to combine the two (never by averaging) and where to put the second meter | Tables 5.4 and 5.5, Figure 5.4 |
| Gas custody transfer with check meters in tandem | A correct combination of two meters, and a way to tell a disagreement caused by distorted flow from one caused by a faulty meter | Sections 5.5 and 3.2 |
| Hydropower turbine acceptance tests by the acoustic transit-time method, often with short intakes | An uncertainty budget that separates the unavoidable, noise and processing parts, and path positions chosen for the flow rate | Sections 5.2 to 5.4 |
| Feedwater flow in nuclear plants, where lower flow uncertainty permits a power uprate | A physics-based figure for the installation part of the uncertainty | Sections 5.3 and 6.1 |
| Meters that report their own uncertainty | A posterior uncertainty computed with every reading, and a warning when the readings fit no plausible flow | Sections 3.2 and 5.6 |
| Designing path layouts for new meters | Layouts chosen for the flow rate: 39 per cent lower uncertainty at 5D with the same hardware, four times lower at low noise | Section 5.4 |

Table 6.1. Potential uses of the results.

Each use needs a prior that fits the installation. A library of priors for common fittings (single bends, double bends, reducers, partly open valves), calibrated against simulations and measurements, would make the framework usable in practice. That library is the main step between this thesis and an industrial method.

### 6.5 What changed from the previous version

The previous version asked whether a PINN could correct the readings of a single meter. It covered developed flow, profile asymmetry, swirl, pulsating flow and steady streaming, using a modal PINN with enforced Fourier modes (Raynaud et al., 2022). Its main finding was negative: with only the meter's readings, the PINN reproduced the meter's own estimate, and the error came from what the paths could not see.

This version makes that finding the subject of the thesis. Some material was removed and some kept.

- **Removed.** The sections on pulsating flow (the Womersley solution, Section 5.6), nonlinear coupling and steady streaming (Section 5.7), the modal PINN formulation, and the error-budget tables (Tables 6.1 and 6.2). These concern how a time-varying flow alters the readings, not what the readings can see. They can return later as extra noise or bias terms in the decomposition of Section 3.2.
- **Kept and corrected.** The developed-flow baseline, the swirl results (with an impermeable reference flow; Section 5.7), and the laminar result that the PINN reproduces the meter's estimate, now explained as Bayesian quadrature (Section 2.5).
- **New.** The harmful null field and the unavoidable error, the flow-recovery model, path placement for the flow rate, meters in series, and the Bayesian PINN.

## 7. Conclusions

### 7.1 Principal findings

1. The flow-rate error of a multi-path meter splits into an unavoidable part, a noise part and a processing part. The unavoidable part is the flow carried by the most probable harmful null field, a pattern every path reads as zero. It can be computed for a layout before the meter is installed.
2. Five diameters after a disturbance, a four-path meter has an unavoidable error of 0.20 per cent. The best possible processing reduces its total error from 0.285 to 0.258 per cent. Better processing cannot rescue a four-path meter close to a disturbance.
3. Paths at new distances from the centre matter more than new viewing angles. Eight paths in one plane leave 0.0006 per cent unavoidable at 5D; two crossed four-path planes leave 0.143 per cent.
4. Placing paths for the flow rate rather than the field changes the design. An asymmetric four-path layout lowers the flow-rate uncertainty by 39 per cent at 5D, and by up to four times on out-of-family flows at low noise. Four paths cannot reconstruct the field: the field error stays near 8.5 per cent whatever the layout.
5. Meters in series should be combined, not averaged. Combining reduces the error by a factor of 1.4 to 5. Most of the gain comes from trusting the downstream meter, which sees a more recovered flow. A second meter adds genuinely new information when it is close to the first (24 per cent at 5D and 6D) or when noise dominates. One eight-path meter beats two four-path meters.
6. A Bayesian PINN built after Molnar and Grauer (2022) reproduces the exact flow-rate estimate within 0.02 percentage points. Its uncertainty is about 20 per cent too narrow. For the flow rate, fitting raw path readings directly gives no advantage over correcting each meter's own output.
7. A double bend leaves an unavoidable error because it reshapes the profile radially, along the direction the paths cannot see. Turbulence enters in three ways: as noise, as mixing that sets the recovery rate, and through the Reynolds-number dependence of the developed profile. Each is handled separately.
8. Real data confirm the structure of these results but not their size. A measured bend flow puts 26 per cent of its disturbance in the ring-shaped direction (the prior: 10), and that part causes most of a four-path meter's error. Published meter tests show disturbances fading 2.3 times more slowly than modelled. Under the refitted prior a four-path meter at 5D has an unavoidable error of about 0.8 per cent, needs about 12D to reach 0.2 per cent, and gains 55 per cent from flow-rate path placement.

### 7.2 Limits

- **Linear recovery.** Recovery is modelled with a constant eddy viscosity. Real recovery is nonlinear, and the eddy viscosity varies across the pipe. If the true value is half the assumed one, the reported uncertainty is five times too small. Real data suggest about 0.43 times the assumed value (Section 5.8).
- **Synthetic prior.** The disturbance prior (25 per cent root-mean-square, k⁻¹·⁵ spectrum) was set before seeing real data. Section 5.8 refits its size and fading rate against one measured bend flow and 17 published meter shifts, but the fit rests on few, partly dependent tests and on no eight-path data.
- **Test flows.** The out-of-family test flows are rougher and finer than the model's, but they are built from the same kind of shapes. They are not simulations or measurements of a real bend.
- **Time-averaged flow only.** Pulsating flow and steady streaming are excluded. Swirl is modelled as a rotation of the pattern, and its cross-flow is assumed cancelled by crossed paths.
- **One PINN case.** The Bayesian PINN was tested on one flow and one layout. Checking whether its intervals contain the truth at the stated rate needs many flows.
- **No experiments.** None were run for this thesis. Section 5.8 uses public measurements and meter tests; everything else is computational.

### 7.3 Further work

1. Calibrate the prior and the recovery rates against simulations (RANS and large-eddy simulation) and published laser measurements downstream of single and double bends, and build a library of priors for common fittings.
2. Treat the eddy viscosity as unknown and infer it with the flow rate, using meters in series to observe the recovery.
3. Extend the Bayesian PINN to a nonlinear mixing-length or k–ε model, and test it on simulated bend flows where the linear model fails.
4. Test the method on a flow loop with two clamp-on meters downstream of a double bend and a calibrated reference meter.
5. Optimise path positions, planes and stations together, with robustness to an imperfect prior built into the design.
6. Check the calibration of the Bayesian PINN's intervals over many test flows, and correct the width of its weight prior accordingly.
7. Give the prior a non-zero mean for the slow centre a bend leaves, add the swirl cross-flow that single paths pick up, and refit both against more meter tests, including eight-path meters.

## References

1. Attia, A., Alexanderian, A. and Saibaba, A. K. (2018). Goal-oriented optimal design of experiments for large-scale Bayesian linear inverse problems. Inverse Problems, 34(9), 095009. DOI 10.1088/1361-6420/aad210.
2. Braun, H. and Hauck, A. (1991). Tomographic reconstruction of vector fields. IEEE Transactions on Signal Processing, 39(2), 464–471.
3. Cai, S., Wang, Z., Fuest, F., Jeon, Y. J., Gray, C. and Karniadakis, G. E. (2021). Flow over an espresso cup: inferring 3-D velocity and pressure fields from tomographic background oriented Schlieren via physics-informed neural networks. Journal of Fluid Mechanics, 915, A102.
4. Dean, W. R. (1928). The stream-line motion of fluid in a curved pipe. Philosophical Magazine, 5(30), 673–695.
5. Diaconis, P. (1988). Bayesian numerical analysis. In S. S. Gupta and J. O. Berger (eds), Statistical Decision Theory and Related Topics IV, Vol. 1, 163–175. Springer, New York.
6. Gafoor CTP, A., Kumar Boya, S., Jinka, R., Gupta, A., Tyagi, A., Sarkar, S. and Subramani, D. N. (2025). A physics-informed neural network for turbulent wake simulations behind wind turbines. Physics of Fluids, 37(1), 015110. DOI 10.1063/5.0245113.
7. Gautschi, W. (2004). Orthogonal Polynomials: Computation and Approximation. Oxford University Press.
8. Golomb, M. and Weinberger, H. F. (1959). Optimal approximation and error bounds. In R. E. Langer (ed.), On Numerical Approximation, 117–190. University of Wisconsin Press, Madison.
9. Grimley, T. A. (1997). Performance testing of ultrasonic flow meters. North Sea Flow Measurement Workshop 1997. Norwegian Society of Chartered Engineers and Norwegian Society for Oil and Gas Measurement. [Available from NFOGM](https://nfogm.no/wp-content/uploads/2019/02/1997-19-Performance-Testing-of-Ultrasonic-Flow-Meters-Grimley-Southwest-Research-Institute.pdf).
10. Kaipio, J. and Somersalo, E. (2005). Statistical and Computational Inverse Problems. Springer, New York.
11. Kalpakli, A., Örlü, R. and Alfredsson, P. H. (2012). Dean vortices in turbulent flows: rocking or rolling? Journal of Visualization, 15, 37–38. DOI 10.1007/s12650-011-0108-8. Data: [KTH bend-pipe data](https://www.mech.kth.se/~ramis/DATA/BendPipe/).
12. Kalpakli, A. and Örlü, R. (2013). Turbulent pipe flow downstream a 90° pipe bend with and without superimposed swirl. International Journal of Heat and Fluid Flow, 41, 103–110. Data: [KTH bend-pipe data](https://www.mech.kth.se/~ramis/DATA/BendPipe/).
13. Kalpakli Vester, A., Sattarzadeh, S. S. and Örlü, R. (2016). Combined hot-wire and PIV measurements of a swirling turbulent flow at the exit of a 90° pipe bend. Journal of Visualization, 19(2), 261–273. DOI [10.1007/s12650-015-0310-1](https://doi.org/10.1007/s12650-015-0310-1).
14. Lynnworth, L. C. and Liu, Y. (2006). Ultrasonic flowmeters: half-century progress report, 1955–2005. Ultrasonics, 44, e1371–e1378.
15. Mattingly, G. E. and Yeh, T. T. (1988). NBS' industry–government consortium research program on flowmeter installation effects: summary report with emphasis on research period July–December 1987. NISTIR 88-3898, National Institute of Standards and Technology, Gaithersburg. [Available from NIST](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir88-3898.pdf).
16. Micchelli, C. A. and Rivlin, T. J. (1977). A survey of optimal recovery. In C. A. Micchelli and T. J. Rivlin (eds), Optimal Estimation in Approximation Theory, 1–54. Plenum Press, New York.
17. Molnar, J. P. and Grauer, S. J. (2022). Flow field tomography with uncertainty quantification using a Bayesian physics-informed neural network. Measurement Science and Technology, 33(6), 065305.
18. Neal, R. M. (2011). MCMC using Hamiltonian dynamics. In S. Brooks, A. Gelman, G. L. Jones and X.-L. Meng (eds), Handbook of Markov Chain Monte Carlo, 113–162. CRC Press, Boca Raton.
19. Norton, S. J. (1988). Tomographic reconstruction of 2-D vector fields: application to flow imaging. Geophysical Journal International, 97(1), 161–168.
20. Raissi, M., Perdikaris, P. and Karniadakis, G. E. (2019). Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, 686–707.
21. Raynaud, G., Houde, S. and Gosselin, F. P. (2022). ModalPINN: an extension of physics-informed neural networks with enforced truncated Fourier decomposition for periodic flow reconstruction using a limited number of imperfect sensors. Journal of Computational Physics, 464, 111271.
22. Vulovic, F., Harbrink, B. and van Bloemendaal, K. (1995). Installation effects on a multipath ultrasonic flow meter designed for profile disturbances. North Sea Flow Measurement Workshop 1995, paper 18. Norwegian Society of Chartered Engineers and Norwegian Society for Oil and Gas Measurement. [Available from NFOGM](https://nfogm.no/wp-content/uploads/2019/02/1995-21-Installation-Effects-on-Multipath-Ultrasonic-Flow-Meter-Designed-for-Profile-Disturbances-Vulovic-Gaz-de-France.pdf).
23. Wilms, H., Ekat, K., Hertha-Dunkel, J., Eichler, T. and Schmelter, S. (2025). Enhanced flow rate prediction of disturbed pipe flow using a shallow neural network. Flow, 5, E39. DOI 10.1017/flo.2025.10030.

**Note on references.** Entries 1, 3, 5, 6, 10, 17, 18, 20, 21 and 23 have been checked against published sources or their DOIs; entries 4 and 7 were checked for the previous version. Entries 9, 11, 12, 13, 15 and 22, added for Section 5.8, were checked against the reports themselves, the citations in the data files, or Crossref. Entries 2, 8, 14, 16 and 19 were cited from memory: their volume, pages and year need confirming before submission. Entries of the previous version's list that the new text no longer cites (Wang et al., Peng et al., Erichson et al., Womersley, Trefethen, Lu et al., Shin et al., Riezebos et al. and Ren et al.) have been dropped.
