"""The methods compared in the paper: one edge rule and one cloud rule each (Section VII)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .aggregation import EdgeRule


@dataclass(frozen=True)
class Method:
    edge: EdgeRule
    cloud: str                         # "mean", "median" or "clip"
    dro_beta: float = 0.0              # FedAegis loss reweighting; 0 disables it
    dro_q_range: tuple[float, float] = (0.6, 6.0)
    description: str = field(default="", compare=False)


METHODS: dict[str, Method] = {
    "undefended": Method(EdgeRule("mean"), "mean", description="data-weighted mean at both tiers"),
    "rosehfl": Method(EdgeRule("trust"), "clip", description="RoSE-HFL: edge trust rule + cloud median-centred clipping"),
    "median": Method(EdgeRule("median"), "mean", description="coordinate median at the edges"),
    "fedaegis": Method(EdgeRule("median"), "mean", dro_beta=10.0, description="FedAegis (Zhou et al.)"),
    "median_clip": Method(EdgeRule("median"), "clip"),
    "trimmed_mean_clip": Method(EdgeRule("trimmed_mean", trim_ratio=0.2), "clip"),
    "trimmed_mean30_clip": Method(EdgeRule("trimmed_mean", trim_ratio=0.3), "clip"),
    "krum_clip": Method(EdgeRule("krum", krum_f=2, krum_m=1), "clip"),
    "multi_krum_clip": Method(EdgeRule("krum", krum_f=2, krum_m=0), "clip"),
    "bucketing_clip": Method(EdgeRule("bucketing", bucket_size=2), "clip"),
    "geomed_clip": Method(EdgeRule("geomed"), "clip"),
    "norm_bound_clip": Method(EdgeRule("norm_bound"), "clip"),
    # Ablations: one stage of RoSE-HFL replaced by the mean, or the cloud stage by the coordinate median.
    "trust_mean": Method(EdgeRule("trust"), "mean"),
    "mean_clip": Method(EdgeRule("mean"), "clip"),
    "trust_median": Method(EdgeRule("trust"), "median"),
}
