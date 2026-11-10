"""
T2 offline: instance-aware auto-configuration.

Featurise an MDFSMOVRP instance, assign it to a cluster (instance family),
and return the best Tabu parameter overlay learned for that family.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

INSTANCE_FEATURE_NAMES = [
    "log_n_customers",
    "n_depots",
    "customers_per_depot",
    "customer_dispersion",
    "nn_index",
    "demand_cv",
    "demand_centroid_shift",
    "mean_depot_dist_ratio",
    "capacity_tightness",
    "vt_capacity_cv",
    "depot_spread",
]


def _customers(problem):
    return [
        n for n in problem.graph.nodes
        if problem.graph.nodes[n]["type"] == "customer"
    ]


def _depots(problem):
    return list(problem.depots)


def extract_instance_features(problem) -> np.ndarray:
    """
    Cheap geometry/demand features for instance-family clustering.

    Returns:
        1-D float array aligned with INSTANCE_FEATURE_NAMES.
    """
    customers = _customers(problem)
    depots = _depots(problem)
    n_c = len(customers)
    n_d = max(len(depots), 1)

    if n_c == 0:
        return np.zeros(len(INSTANCE_FEATURE_NAMES), dtype=float)

    coords = np.array(
        [[problem.graph.nodes[c]["x"], problem.graph.nodes[c]["y"]] for c in customers],
        dtype=float,
    )
    demands = np.array(
        [problem.graph.nodes[c]["demand"] for c in customers], dtype=float
    )
    centroid = coords.mean(axis=0)
    dists_cent = np.linalg.norm(coords - centroid, axis=1)
    dispersion = float(dists_cent.std()) if n_c > 1 else 0.0

    # Nearest-neighbour index: mean NN distance / mean distance-to-centroid
    if n_c >= 2:
        nn_dists = []
        for i in range(n_c):
            d = np.linalg.norm(coords - coords[i], axis=1)
            d[i] = np.inf
            nn_dists.append(d.min())
        mean_nn = float(np.mean(nn_dists))
        nn_index = mean_nn / max(float(dists_cent.mean()), 1e-9)
    else:
        nn_index = 0.0

    demand_mean = float(demands.mean()) if n_c else 1.0
    demand_cv = float(demands.std() / max(demand_mean, 1e-9))

    # Demand-weighted centroid shift relative to geometric centroid
    weights = demands / max(demands.sum(), 1e-9)
    demand_centroid = (coords * weights[:, None]).sum(axis=0)
    bbox = max(float(np.ptp(coords, axis=0).max()), 1e-9)
    demand_centroid_shift = float(np.linalg.norm(demand_centroid - centroid) / bbox)

    # Mean customer–nearest-depot distance / max customer–depot distance
    depot_coords = np.array(
        [[problem.graph.nodes[d]["x"], problem.graph.nodes[d]["y"]] for d in depots],
        dtype=float,
    )
    all_cd = []
    nearest = []
    for c in customers:
        dists = [problem.euclidean_distance(c, d) for d in depots]
        all_cd.extend(dists)
        nearest.append(min(dists))
    mean_nearest = float(np.mean(nearest))
    max_cd = max(all_cd) if all_cd else 1.0
    mean_depot_dist_ratio = mean_nearest / max(max_cd, 1e-9)

    caps = [v["capacity"] for v in problem.vehicle_types.values()]
    max_cap = float(max(caps)) if caps else 1.0
    mean_cap = float(np.mean(caps)) if caps else 1.0
    total_demand = float(demands.sum())
    capacity_tightness = total_demand / max(max_cap * n_d, 1e-9)
    vt_capacity_cv = float(np.std(caps) / max(mean_cap, 1e-9)) if len(caps) > 1 else 0.0

    if n_d >= 2:
        depot_spread = float(
            np.mean(
                [
                    problem.euclidean_distance(depots[i], depots[j])
                    for i in range(n_d)
                    for j in range(i + 1, n_d)
                ]
            )
        )
    else:
        depot_spread = 0.0
    # Normalize depot spread by customer bbox
    depot_spread = depot_spread / bbox

    return np.asarray(
        [
            math.log1p(n_c),
            float(n_d),
            float(n_c) / n_d,
            dispersion / bbox,
            nn_index,
            demand_cv,
            demand_centroid_shift,
            mean_depot_dist_ratio,
            capacity_tightness,
            vt_capacity_cv,
            depot_spread,
        ],
        dtype=float,
    )


class InstanceConfigModel:
    """Scaler + clusterer + per-cluster Tabu parameter overlays."""

    def __init__(
        self,
        scaler,
        clusterer,
        cluster_configs: Dict[int, Dict[str, Any]],
        default_config: Dict[str, Any],
        feature_names: Optional[List[str]] = None,
        cluster_members: Optional[Dict[int, List[str]]] = None,
    ):
        self.scaler = scaler
        self.clusterer = clusterer
        self.cluster_configs = {int(k): dict(v) for k, v in cluster_configs.items()}
        self.default_config = dict(default_config)
        self.feature_names = feature_names or list(INSTANCE_FEATURE_NAMES)
        self.cluster_members = {
            int(k): list(v) for k, v in (cluster_members or {}).items()
        }

    def save(self, path: str) -> None:
        import joblib

        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "clusterer": self.clusterer,
                "cluster_configs": self.cluster_configs,
                "default_config": self.default_config,
                "feature_names": self.feature_names,
                "cluster_members": self.cluster_members,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "InstanceConfigModel":
        import joblib

        payload = joblib.load(path)
        return cls(
            scaler=payload["scaler"],
            clusterer=payload["clusterer"],
            cluster_configs=payload["cluster_configs"],
            default_config=payload["default_config"],
            feature_names=payload.get("feature_names"),
            cluster_members=payload.get("cluster_members"),
        )

    def predict_cluster(self, problem) -> int:
        x = extract_instance_features(problem).reshape(1, -1)
        xs = self.scaler.transform(x)
        return int(self.clusterer.predict(xs)[0])

    def select_params(self, problem) -> Dict[str, Any]:
        """Return a parameter overlay for this instance's family."""
        cluster = self.predict_cluster(problem)
        cfg = self.cluster_configs.get(cluster)
        if cfg is None:
            return dict(self.default_config)
        out = dict(self.default_config)
        out.update(cfg)
        out["instance_cluster"] = cluster
        return out


def default_instance_config_path() -> str:
    return os.path.normpath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "models",
            "instance_config_model.joblib",
        )
    )


def resolve_params_with_instance_config(problem, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    If ``use_instance_config`` is set, overlay the cluster's tuned TS params.

    Caller flags (adaptive_operators, use_learned_partition, seeds, paths)
    are preserved and take precedence over the cluster overlay.
    """
    params = dict(params)
    if not params.get("use_instance_config"):
        return params

    path = params.get("instance_config_path") or default_instance_config_path()
    if not os.path.exists(path):
        print(f"Warning: instance config model not found at {path}; using base params")
        return params

    model = InstanceConfigModel.load(path)
    selected = model.select_params(problem)

    # Keys the offline selector is allowed to set
    overlay_keys = (
        "operator_profile",
        "tabu_tenure",
        "num_neighbors",
        "diversification_frequency",
        "ruin_fraction",
        "aspiration_factor",
        "max_iter_no_improve",
        "max_iterations",
        "adaptive_operators",
        "adaptive_reaction_factor",
        "adaptive_segment_length",
        "adaptive_min_weight",
        "adaptive_warmup_iterations",
    )
    locks = set(params.get("instance_config_lock") or [])
    for key in overlay_keys:
        if key in selected and key not in locks:
            params[key] = selected[key]
    params["instance_cluster"] = selected.get("instance_cluster")
    return params
