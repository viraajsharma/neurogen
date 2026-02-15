import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.energy import compute_energy
from core.network import Network
from core.update_rules import adjust_weights
from data.synthetic_dataset import generate_dataset
from utils.seeds import set_seed


def test_full_dataset_convergence():
    """Verify training across the full synthetic dataset stays finite and stable."""
    set_seed(123)

    dataset = generate_dataset(num_samples=20, input_size=64)
    network = Network(num_neurons=64, connection_density=0.2)

    initial_energies = []
    final_energies = []

    for sample in dataset:
        network.forward(sample, steps=2)
        initial_energies.append(compute_energy(network))

        for _ in range(5):
            network.forward(sample, steps=2)
            adjust_weights(network, learning_rate=0.01)

        final_energies.append(compute_energy(network))

    avg_initial = float(np.mean(initial_energies))
    avg_final = float(np.mean(final_energies))

    assert np.isfinite(avg_initial), "Initial average energy is non-finite"
    assert np.isfinite(avg_final), "Final average energy is non-finite"
    assert abs(avg_final) < 1000, f"Final average energy exploded: {avg_final:.4f}"
