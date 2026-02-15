import os
import sys

import numpy as np

# Adjust path to import core modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.energy import compute_energy
from core.network import Network
from core.update_rules import adjust_weights
from data.synthetic_dataset import generate_dataset
from utils.seeds import set_seed


def test_stability():
    """Ensure energy, weights, and activations remain bounded during training."""
    set_seed(42)

    dataset = generate_dataset(num_samples=1, input_size=64)
    sample = dataset[0]
    network = Network(num_neurons=64, connection_density=0.3)

    energies = []
    for _ in range(50):
        network.forward(sample, steps=5)
        energies.append(compute_energy(network))
        adjust_weights(network, learning_rate=0.01)

    # Energy should not explode and should generally trend down over this short run.
    assert np.isfinite(energies).all(), "Energy contained non-finite values"
    assert energies[-1] <= energies[0], (
        f"Expected energy to decrease/stabilize (start={energies[0]:.4f}, end={energies[-1]:.4f})"
    )

    # Weights should stay clipped by the learning rule.
    weights = [w for n in network.neurons for _, w in n.connections]
    max_weight = max(np.abs(weights)) if weights else 0.0
    assert max_weight <= 1.0, f"Weight bound exceeded: {max_weight:.4f}"

    # Activations should stay in tanh range.
    activations = network.get_activations()
    assert np.all(np.abs(activations) <= 1.0), "Activation bound exceeded"
