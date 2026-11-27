"""
Simulation Engine for GPS and Indoor Position Estimator
-------------------------------------------------------
Integrates:
- Beacon positioning & true location management
- Signal strength (RSSI) modeling
- MaxHeap-based top-k beacon selection (DSA)
- Linear Algebra linearization and Normal Equations solver
- Residual orthogonality proof
- SQLite storage
"""

import math
import random
import uuid
from typing import List, Tuple, Dict, Any, Optional

from src.linear_algebra import (
    euclidean_distance,
    linearize_beacon_equations,
    solve_least_squares_normal_equations
)
from src.dsa_heap import (
    calculate_rssi,
    select_top_k_beacons_heap,
    sort_beacons_by_signal
)
from src.database import (
    upsert_beacon,
    save_simulation_run
)

# Standard preset 8-10 beacon configurations for indoor maps (e.g. 20m x 20m room)
DEFAULT_BEACONS = [
    ("Beacon_1", 2.0, 2.0),
    ("Beacon_2", 18.0, 2.0),
    ("Beacon_3", 18.0, 18.0),
    ("Beacon_4", 2.0, 18.0),
    ("Beacon_5", 10.0, 1.0),
    ("Beacon_6", 19.0, 10.0),
    ("Beacon_7", 10.0, 19.0),
    ("Beacon_8", 1.0, 10.0),
    ("Beacon_9", 5.0, 14.0),
    ("Beacon_10", 15.0, 6.0),
]


class PositioningSimulator:
    def __init__(
        self, 
        beacons: Optional[List[Tuple[str, float, float]]] = None,
        true_position: Tuple[float, float] = (10.0, 10.0),
        db_path: Optional[str] = None
    ):
        self.beacons = list(beacons) if beacons else list(DEFAULT_BEACONS)
        self.true_position = true_position
        self.db_path = db_path
        self._sync_beacons_to_db()

    def _sync_beacons_to_db(self) -> None:
        """Saves current beacons to SQLite database."""
        self.beacon_db_ids = {}
        for name, x, y in self.beacons:
            b_id = upsert_beacon(name, x, y, self.db_path)
            self.beacon_db_ids[name] = b_id

    def set_true_position(self, x: float, y: float) -> None:
        self.true_position = (float(x), float(y))

    def set_beacons(self, beacons: List[Tuple[str, float, float]]) -> None:
        if len(beacons) < 3:
            raise ValueError("Must provide at least 3 beacons.")
        self.beacons = list(beacons)
        self._sync_beacons_to_db()

    def generate_raw_measurements(
        self, 
        noise_std: float, 
        random_seed: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Generates noisy distance measurements and RSSI values for all beacons.
        r_i = true_dist + Gaussian(0, noise_std)
        """
        rng = random.Random(random_seed) if random_seed is not None else random.Random()
        records = []

        for name, bx, by in self.beacons:
            true_d = euclidean_distance(self.true_position, (bx, by))
            
            # Add Gaussian noise (distance cannot be negative)
            noise_val = rng.gauss(0.0, noise_std) if noise_std > 0 else 0.0
            measured_d = max(true_d + noise_val, 0.05)
            
            # Compute RSSI with path loss and small random shadowing
            shadowing = rng.gauss(0.0, 0.5) if noise_std > 0 else 0.0
            rssi = calculate_rssi(measured_d, p0=-40.0, path_loss_exp=2.5, noise=shadowing)

            records.append({
                "beacon_name": name,
                "beacon_id": self.beacon_db_ids.get(name),
                "coords": (bx, by),
                "true_distance": round(true_d, 4),
                "measured_distance": round(measured_d, 4),
                "noise_added": round(noise_val, 4),
                "signal_strength": rssi,
                "signal_strength_rssi": rssi,
            })

        return records

    def run_estimation(
        self,
        k: int,
        noise_std: float,
        random_seed: Optional[int] = None,
        save_to_db: bool = True
    ) -> Dict[str, Any]:
        """
        Executes complete simulation pipeline:
        1. Generates noisy measurements for all beacons.
        2. DSA Heap selects top-k beacons with strongest RSSI.
        3. Linearizes equations by subtracting reference beacon.
        4. Solves Normal Equations A^T A x_hat = A^T b.
        5. Computes residual r and verifies A^T r approx 0.
        6. Computes positioning error.
        7. Saves run into SQLite database.
        """
        if k > len(self.beacons):
            raise ValueError(f"Requested k={k} exceeds beacon count {len(self.beacons)}")
        if k < 3:
            raise ValueError(f"Need at least 3 beacons for 2D positioning (requested {k})")

        session_id = str(uuid.uuid4())
        
        # 1. Raw measurements
        all_measurements = self.generate_raw_measurements(noise_std, random_seed)

        # 2. DSA Selection using MaxHeap
        top_k_beacons = select_top_k_beacons_heap(all_measurements, k)
        top_k_names = {b["beacon_name"] for b in top_k_beacons}

        # Mark which measurements were selected in top-k
        for m in all_measurements:
            m["is_selected"] = (m["beacon_name"] in top_k_names)

        # 3. Extract coordinates and measured distances for top-k
        selected_coords = [b["coords"] for b in top_k_beacons]
        selected_dists = [b["measured_distance"] for b in top_k_beacons]

        # 4. Linearization
        A, b, ref_coords, ref_dist = linearize_beacon_equations(selected_coords, selected_dists)

        # 5. Solve via Normal Equations & verify residual orthogonality
        solver_res = solve_least_squares_normal_equations(A, b)
        est_x, est_y = solver_res["estimated_position"]

        # 6. Error calculation
        error_dist = euclidean_distance(self.true_position, (est_x, est_y))

        # 7. Save to Database
        if save_to_db:
            save_simulation_run(
                session_id=session_id,
                true_pos=self.true_position,
                est_pos=(est_x, est_y),
                error_dist=error_dist,
                noise_level=noise_std,
                num_total=len(self.beacons),
                num_used=k,
                residual_norm=solver_res["residual_norm"],
                at_r_norm=solver_res["norm_AT_r"],
                is_orthogonal=solver_res["is_orthogonal"],
                measurements=all_measurements,
                db_path=self.db_path
            )

        return {
            "session_id": session_id,
            "true_position": self.true_position,
            "estimated_position": (round(est_x, 4), round(est_y, 4)),
            "error_distance": round(error_dist, 4),
            "k_used": k,
            "num_total_beacons": len(self.beacons),
            "noise_std": noise_std,
            "all_measurements": all_measurements,
            "selected_beacons": top_k_beacons,
            "reference_beacon": ref_coords,
            "reference_distance": ref_dist,
            "A": solver_res["A"],
            "b": solver_res["b"],
            "ATA": solver_res["ATA"],
            "ATA_inv": solver_res["ATA_inv"],
            "ATb": solver_res["ATb"],
            "residual": solver_res["residual"],
            "residual_norm": round(solver_res["residual_norm"], 6),
            "AT_r": solver_res["AT_r"],
            "norm_AT_r": solver_res["norm_AT_r"],
            "is_orthogonal": solver_res["is_orthogonal"]
        }
