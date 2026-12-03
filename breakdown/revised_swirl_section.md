# Revised swirl text for the thesis

Replacement text for Sections 4.6, 5.5.2, 5.5.3 and 5.5.4, Table 5.2, the swirl row of Table 6.1, and the matching sentences in the abstract and Section 7.1. Every number comes from `swirl_revised.py` (stored in `swirl_revised.json`). The written style follows the thesis.

---

## Section 4.6, verification strategy (replace the Dean-flow item)

> …a counter-rotating vortex pair representing Dean secondary flow, with Lamb–Oseen cores of radius 0.30R centred at ±0.45R across the path plane. Two impermeable versions are used. In the first, image vortices are placed at R²/d. In the second, the pair's stream function is multiplied by (1 − r²)², which enforces both impermeability and no-slip. Swirl intensity is reported as the 99th percentile over the cross-section of the local flow angle arctan(|u⊥|/w).

Add one sentence explaining why impermeability matters, since it is what changes the conclusions:

> For any divergence-free in-plane field with zero normal velocity at the wall, the integral of the transverse velocity over the cross-section vanishes identically, since ∫u_x dA = ∮ x (u·n) ds = 0. A reference flow that violates impermeability therefore carries a net cross-flow that no physical flow can have, and any meter will report it as flow rate.

## Section 5.5.2, Dean vortices (replace from "Results are given in Table 5.2")

> An out-of-plane double bend generates a counter-rotating vortex pair rather than a single centred cell. When the pair is stacked across the path plane, its transverse component is even in the coordinate across the paths, so the symmetric weights do not cancel it. Results are given in Table 5.2.

**Table 5.2.** Flow-rate error against swirl intensity for a counter-rotating Dean pair at a beam inclination of 45 degrees, with the bend plane aligned as in Figure 5.2. The no-swirl baseline is +0.118 per cent at four paths and +0.015 per cent at eight.

| Swirl angle (99th percentile) | Four paths, image pair (%) | Four paths, no-slip pair (%) | Eight paths, image pair (%) | Eight paths, no-slip pair (%) | Conventional swirl number |
|---|---|---|---|---|---|
| 3.6° | +0.23 | +0.120 | +0.011 | +0.016 | −0.000 |
| 7.1° | +0.33 | +0.121 | +0.007 | +0.017 | −0.000 |
| 10.6° | +0.44 | +0.122 | +0.003 | +0.018 | −0.000 |
| 17.3° | +0.66 | +0.125 | −0.005 | +0.021 | −0.000 |
| 26.5° | +0.98 | +0.128 | −0.017 | +0.024 | −0.000 |

> The conventional swirl number is approximately zero for a counter-rotating pair, because the cells carry no net angular momentum, even though the measurement error is not zero. Studies that report error against swirl number will see no dependence. The swirl angle should be used instead.

## Section 5.5.3, three interventions (replace the section)

> **Beam inclination.** The swirl contribution grows linearly with the tangent of the beam inclination, with a normalised slope that is identical at 30, 45 and 60 degrees. A steeper beam makes the error strictly worse.
>
> **Path count.** Because the transverse velocity integrates to zero over the cross-section, the contribution it makes to the reading is a quadrature error, and it falls as paths are added. At a swirl angle of 17.3 degrees, the worst bend-plane orientation gives a contribution of up to 1.24 percentage points at four paths. Six paths reduce it to 0.12 points, and eight paths keep it within 0.02 points at every orientation (Figure 5.2b).
>
> **Bend-plane orientation.** Orientation sets both the sign and the size of the four-path error. With the pair stacked across the path plane, the contribution at 17.3 degrees is +0.006 points for the no-slip pair and +0.54 points for the image pair. Rotating the bend plane to between 60 and 120 degrees raises it to 1.0–1.24 points. Rotating it by exactly 90 degrees makes the transverse component odd along every chord, and the contribution vanishes. The low-order Dean cell, whose chord averages are a polynomial of degree four, is integrated exactly at every orientation.
>
> **Crossed paths.** Paths at plus and minus the beam inclination reverse the sign of the transverse contribution, so averaging each pair cancels it exactly, at every swirl intensity and orientation tested. In the configuration of Table 5.2, a two per cent chord offset between the paired paths leaves at most 0.095 points at 17.3 degrees. The cancellation is robust, so geometric mismatch does not provide an opening for correction.

## Section 5.5.4, identifiability under swirl (keep the argument, flag the numbers)

The argument stands: each single-direction path returns one scalar that mixes the axial and transverse fields, and under the developed-flow assumption the in-plane field obeys no local equation. However, the network experiment (+4.79 per cent against the meter's +5.68 per cent at 10.6 degrees) used the leaking reference flow. It must be rerun against an impermeable reference before any figure is quoted. At 10.6 degrees, the corrected four-path meter error is +0.44 per cent for the image pair and +0.122 per cent for the no-slip pair, so the "sixteen per cent recovered" statement no longer applies.

Suggested closing sentence:

> Swirl therefore does not limit a chordal meter once the configuration is chosen well: crossed paths remove it exactly, and additional single-direction paths remove it as a quadrature error. What it does limit is reconstruction. The transverse field is not identifiable from single-direction readings, so a physics-constrained fit cannot use swirl to say anything about the axial field.

## Section 2.4 (one-line change)

> Swirl corrupts the inputs rather than the axial integration. The measured quantity contains a contribution from transverse velocity through the beam projection. For a flow that respects the wall, this contribution integrates to zero over the cross-section, so it appears as a quadrature error that the path layout determines, rather than as a bias the integration rule cannot remove.

## Table 6.1, swirl row

| Mechanism | Four-path error | More paths | Crossed paths | Correctable by physics |
|---|---|---|---|---|
| Dean swirl at 17 degrees | up to ±1.2%, depending on bend orientation | Yes, within 0.02% at eight | Exact removal | Not identifiable; not needed |

Also revise the sentence after Table 6.1. Swirl now falls under "removed by instrument geometry", and steady streaming is still the only entry that combines a multi-percent error, poor response to path count and exact physical recovery.

## Abstract and Section 7.1 (swirl sentence)

> …swirl is shown to enter the measurement through beam projection rather than through the quadrature, to be cancelled exactly by the crossed-path configuration and suppressed as a quadrature error by additional single-direction paths, and to be unidentifiable from a single-direction configuration because four scalar measurements cannot determine two independent velocity fields.

Remove the phrases "reaches fifteen per cent" (Section 5.5.2) and "doubling the path count reduces the error by 6.7 per cent… the signature of an error that is not a quadrature error" (Section 5.5.3).
