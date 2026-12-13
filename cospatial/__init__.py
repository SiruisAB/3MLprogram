# -*- coding: utf-8 -*-
"""MeV-GeV prompt emission co-spatiality modeling, inference, and Fermi RSP pipelines."""

from .bayesian import (
    BurstObservables,
    gamma_gg_q_factor,
    infer_posterior_eta_r,
    sample_peer07_from_posterior_chains,
)
from .theory import (
    breit_wheeler_powerlaw_prefactor,
    compute_twozone_g2_collimated,
    invert_q_g1,
    invert_q_g2_collimated,
    lithwick_sari_gamma_min_powerlaw,
    peer07_photosphere,
    radial_separation_cm,
    scale_gamma_gg_by_dt,
    sigma_gg_exact,
)

__all__ = [
    "BurstObservables",
    "breit_wheeler_powerlaw_prefactor",
    "compute_twozone_g2_collimated",
    "gamma_gg_q_factor",
    "infer_posterior_eta_r",
    "invert_q_g1",
    "invert_q_g2_collimated",
    "lithwick_sari_gamma_min_powerlaw",
    "peer07_photosphere",
    "radial_separation_cm",
    "sample_peer07_from_posterior_chains",
    "scale_gamma_gg_by_dt",
    "sigma_gg_exact",
]
