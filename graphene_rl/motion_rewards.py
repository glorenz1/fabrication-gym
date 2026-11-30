"""Additional geometry terms evaluated only after the unbiased hold."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MotionRewards:
    geometry: float = 0.25
    bonding: float = 0.3
    disturbance: float = 0.05
    instability: float = 2.0

    def terms(self, old, new, valid, attempted, si_count, carbon, previous_sites, current_sites, target):
        _, old_adj, _, d0 = old
        frame, adj, _, d1 = new
        others = np.arange(len(adj)) >= si_count
        if carbon is not None:
            others[carbon] = False
        shift = frame["unwrapped"][others] - old[0]["unwrapped"][others]
        rms = float(np.sqrt(np.mean(np.sum(shift**2, axis=1)))) if len(shift) else 0.0

        def target_bonds(sites, adjacency):
            occupants = np.argsort(sites)
            score = sum(
                occupants[s] < si_count and adjacency[occupants[s]].sum() == target.coordination
                for s in target.sites
            )
            for i, j in target.required_bonds:
                a, b = occupants[[i, j]]
                if i in target.sites and j in target.sites:
                    score += int(a < si_count and b < si_count and adjacency[a, b])
            return score

        gain = (
            target_bonds(current_sites, adj) - target_bonds(previous_sites, old_adj)
            if valid and attempted
            else 0.0
        )
        return dict(
            geometry=self.geometry * (d0 - d1) if valid and attempted else 0.0,
            bonding=float(self.bonding * gain),
            disturbance=-self.disturbance * rms if attempted else 0.0,
            instability=-self.instability if attempted and not valid else 0.0,
        )
