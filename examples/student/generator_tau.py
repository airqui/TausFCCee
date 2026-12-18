"""Study terminal tau kinematics and longitudinal polarization in one HepMC3 file."""
import argparse
import csv
from itertools import islice
from math import hypot
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyhepmc

from modules.fcc_tau_spin import (
    boost_four_vector, cos_theta_tau_minus, find_beams, find_tau_pair,
    fit_longitudinal_polarization, inspect_terminal_decay,
    inspect_terminal_rho_decay, polarimetric_rho_nu, records_from_hepmc_event,
    tau_minus_longitudinal_axis_in_rest, tau_minus_pi_nu_observables,
)
from scripts.analysis.benchmark_tau_spin_raw_three_mc import BIN_EDGES, BIN_LABELS, bin_index, project_direction


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("--events", type=int, default=1000)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir()

angles, energies, transverse_momenta = [], [], []
polarimeters = {channel: [[] for _ in BIN_LABELS] for channel in ("pi", "rho")}
with pyhepmc.open(str(args.input)) as reader:
    for event in islice(reader, args.events):
        particles = records_from_hepmc_event(event)
        try:
            electron, _ = find_beams(particles)
            minus, plus = find_tau_pair(particles)
        except (IndexError, ValueError):
            continue

        tau = particles[minus.terminal_index].momentum
        antitau = particles[plus.terminal_index].momentum
        cosine = cos_theta_tau_minus(electron.momentum, tau, antitau)
        # Add acceptance cuts here, before filling the distributions.
        angles.append(cosine)
        energies.append(tau.energy)
        transverse_momenta.append(hypot(tau.px, tau.py))

        pi = inspect_terminal_decay(particles, minus)
        if pi.classification == "pi_nu_clean":
            pion = particles[pi.pion_index].momentum
            h_l = tau_minus_pi_nu_observables(electron.momentum, tau, antitau, pion).h_l
            polarimeters["pi"][bin_index(cosine)].append(h_l)
        else:
            rho = inspect_terminal_rho_decay(particles, minus)
            if rho.classification == "rho_nu_clean":
                h_lab = polarimetric_rho_nu(
                    tau, particles[rho.charged_pion_index].momentum,
                    particles[rho.neutral_pion_index].momentum,
                    particles[rho.neutrino_index].momentum, 15,
                )
                h_rest = boost_four_vector(h_lab, tau, to_rest=True)
                axis = tau_minus_longitudinal_axis_in_rest(tau, antitau)
                polarimeters["rho"][bin_index(cosine)].append(project_direction(h_rest, axis))

# Fit each angular bin and then the inclusive list with the same likelihood.
angular_fits = {channel: {} for channel in polarimeters}
with (args.out / "fits.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["channel", "cos_theta_bin", "events", "P_L", "interval_low", "interval_high"])
    for channel, bins in polarimeters.items():
        inclusive = [h for values in bins for h in values]
        for label, values in zip((*BIN_LABELS, "inclusive"), (*bins, inclusive), strict=True):
            fit = fit_longitudinal_polarization(values) if values else None
            result = (fit.p_hat, fit.interval_low, fit.interval_high) if fit else ("", "", "")
            writer.writerow([channel, label, len(values), *result])
            if label != "inclusive" and fit is not None:
                angular_fits[channel][label] = fit

def plot_h_l(axis, values_by_channel):
    """Overlay unit-area densities with the same h_L bins for both channels."""
    for channel, values in values_by_channel.items():
        if values:
            axis.hist(values, bins=20, range=(-1, 1), density=True, histtype="step",
                      label=f"{channel} (N={len(values)})")
    axis.set(xlabel=r"$h_L$", ylabel=r"$(1/N)\,dN/dh_L$")
    if any(values_by_channel.values()):
        axis.legend()


fig, axes = plt.subplots(2, 2, layout="constrained")
axes[0, 0].hist(angles, bins=BIN_EDGES, histtype="step")
axes[0, 0].set_xlabel(r"$\cos\theta_\tau$")
axes[0, 1].hist(energies, bins=30, histtype="step")
axes[0, 1].set_xlabel(r"$E_{\tau^-}$ [GeV]")
axes[1, 0].hist(transverse_momenta, bins=30, histtype="step")
axes[1, 0].set_xlabel(r"$p_{T,\tau^-}$ [GeV]")
plot_h_l(axes[1, 1], {
    channel: [h for values in bins for h in values]
    for channel, bins in polarimeters.items()
})
fig.savefig(args.out / "generator_tau.png")

# One panel per angular interval, with the same h_L bins for both channels.
fig, axes = plt.subplots(2, 2, sharex=True, layout="constrained")
for index, (axis, label) in enumerate(zip(axes.flat, BIN_LABELS, strict=True)):
    plot_h_l(axis, {channel: bins[index] for channel, bins in polarimeters.items()})
    axis.set_title(rf"$\cos\theta_\tau$ en {label}")
fig.savefig(args.out / "h_l_por_intervalo.png")

# Plot the same fits as in fits.csv, at the centres of the angular intervals.
fig, axis = plt.subplots(layout="constrained")
channel_styles = {"pi": (r"$\pi\nu$", "o"), "rho": (r"$\rho\nu$", "s")}
for channel, (label, marker) in channel_styles.items():
    centers, polarization, lower_errors, upper_errors = [], [], [], []
    for bin_label, left, right in zip(BIN_LABELS, BIN_EDGES[:-1], BIN_EDGES[1:], strict=True):
        fit = angular_fits[channel].get(bin_label)
        if fit is None:
            continue
        centers.append((left + right) / 2)
        polarization.append(fit.p_hat)
        lower_errors.append(fit.p_hat - fit.interval_low)
        upper_errors.append(fit.interval_high - fit.p_hat)
    axis.errorbar(centers, polarization, yerr=[lower_errors, upper_errors],
                  fmt=marker, capsize=3, label=label)
axis.axhline(0, color="0.5", linestyle="--")
axis.set(xlabel=r"$\cos\theta_\tau$", ylabel=r"$P_L$", xlim=(BIN_EDGES[0], BIN_EDGES[-1]))
axis.legend()
fig.savefig(args.out / "polarizacion_diferencial.png")
print(f"{len(angles)} valid tau pairs. Results in {args.out}")
