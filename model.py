"""
Deep Belief Nets from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - logistic
import numpy as np


def logistic(a):
    """
    Compute the logistic (sigmoid) function elementwise.

    Uses a numerically stable implementation to avoid overflow
    for very large positive or negative input values.

    Parameters
    ----------
    a : numpy.ndarray
        Input array containing real-valued activations.

    Returns
    -------
    numpy.ndarray
        Elementwise sigmoid probabilities as float64 values.
    """
    a = np.asarray(a, dtype=np.float64)

    # Allocate the output array.
    result = np.empty_like(a, dtype=np.float64)

    # Handle non-negative and negative values separately
    # to avoid numerical overflow in the exponential.
    positive = a >= 0

    # For non-negative inputs:
    # sigmoid(a) = 1 / (1 + exp(-a))
    result[positive] = 1.0 / (1.0 + np.exp(-a[positive]))

    # For negative inputs:
    # sigmoid(a) = exp(a) / (1 + exp(a))
    exp_a = np.exp(a[~positive])
    result[~positive] = exp_a / (1.0 + exp_a)

    return result


def sample_states(p, rng):
    """
    Sample independent binary states from Bernoulli distributions.

    Each element is sampled independently, with its corresponding
    probability determined by p.

    Parameters
    ----------
    p : numpy.ndarray
        Array of Bernoulli probabilities.

    rng : numpy.random.Generator
        NumPy random-number generator used for sampling.

    Returns
    -------
    numpy.ndarray
        Float64 array containing binary states (0.0 or 1.0),
        with the same shape as p.
    """
    p = np.asarray(p, dtype=np.float64)

    # Generate independent uniform random values and compare
    # them against the corresponding Bernoulli probabilities.
    states = p > rng.random(p.shape)

    return states.astype(np.float64)

# Step 2 - rbm_energy
def rbm_energy(v, h, W, b, c):
    """
    Compute the energy of a Restricted Boltzmann Machine (RBM).

    The energy for each visible-hidden configuration is:

        E(v, h) = -v.b - h.c - v.W.h

    Parameters
    ----------
    v : numpy.ndarray
        Visible-unit states with shape (n, nv).
    h : numpy.ndarray
        Hidden-unit states with shape (n, nh).
    W : numpy.ndarray
        Weight matrix with shape (nv, nh).
    b : numpy.ndarray
        Visible-unit biases with shape (nv,).
    c : numpy.ndarray
        Hidden-unit biases with shape (nh,).

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n,) containing the energy
        of each visible-hidden configuration.
    """

    # Convert inputs to float64 for consistent numerical computation.
    v = np.asarray(v, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)

    # Compute the visible-unit bias contribution.
    visible_bias = v @ b

    # Compute the hidden-unit bias contribution.
    hidden_bias = h @ c

    # Compute the interaction between visible and hidden units.
    interaction = np.sum((v @ W) * h, axis=1)

    # Combine all contributions to obtain the RBM energy.
    energy = -(visible_bias + hidden_bias + interaction)

    return energy.astype(np.float64)

