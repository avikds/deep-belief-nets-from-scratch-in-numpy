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

# Step 3 - hidden_probs
def hidden_probs(v, W, c):
    """
    Compute the conditional activation probabilities of hidden units.

    The conditional probability is:

        p(h_j = 1 | v) = sigmoid(c_j + sum_i(v_i * W_ij))

    Parameters
    ----------
    v : numpy.ndarray
        Visible-unit states with shape (n, nv).
    W : numpy.ndarray
        Weight matrix with shape (nv, nh).
    c : numpy.ndarray
        Hidden-unit biases with shape (nh,).

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n, nh) containing hidden-unit
        activation probabilities.
    """

    # Calculate the total input received by each hidden unit.
    hidden_input = v @ W + c

    # Convert the activation values into probabilities.
    return logistic(hidden_input)


def visible_probs(h, W, b, n_labels=0):
    """
    Compute the conditional activation probabilities of visible units.

    Binary visible units use the logistic (sigmoid) function.
    When n_labels > 0, the last n_labels visible units form
    a mutually exclusive softmax group.

    Parameters
    ----------
    h : numpy.ndarray
        Hidden-unit states with shape (n, nh).
    W : numpy.ndarray
        Weight matrix with shape (nv, nh).
    b : numpy.ndarray
        Visible-unit biases with shape (nv,).
    n_labels : int, optional
        Number of visible label units forming the softmax group.
        Defaults to 0, meaning all visible units use the logistic
        function.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n, nv) containing visible-unit
        activation probabilities.
    """

    # Calculate the total input received by each visible unit.
    visible_input = h @ W.T + b

    # Initially apply the logistic function to all visible units.
    probabilities = logistic(visible_input)

    # Replace the probabilities of the label group with softmax
    # probabilities when label units are specified.
    if n_labels > 0:

        # Extract the logits corresponding to the label units.
        label_logits = visible_input[:, -n_labels:]

        # Subtract the maximum logit in each row for numerical stability.
        shifted_logits = label_logits - np.max(
            label_logits, axis=1, keepdims=True
        )

        # Calculate the exponentials of the shifted logits.
        exp_logits = np.exp(shifted_logits)

        # Normalize the exponentials so that each row sums to one.
        softmax_probs = exp_logits / np.sum(
            exp_logits, axis=1, keepdims=True
        )

        # Replace the logistic probabilities of the label units.
        probabilities[:, -n_labels:] = softmax_probs

    return probabilities

# Step 4 - free_energy
def free_energy(v, W, b, c):
    """
    Compute the free energy of visible vectors under a Restricted
    Boltzmann Machine (RBM).

    The free energy is:

        F(v) = -v.b - sum_j log(1 + exp(c_j + (v.W)_j))

    Uses numpy.logaddexp for numerical stability when hidden-unit
    inputs have very large positive or negative values.

    Parameters
    ----------
    v : numpy.ndarray
        Visible-unit states with shape (n, nv).
    W : numpy.ndarray
        Weight matrix with shape (nv, nh).
    b : numpy.ndarray
        Visible-unit biases with shape (nv,).
    c : numpy.ndarray
        Hidden-unit biases with shape (nh,).

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n,) containing the free energy
        of each visible configuration.
    """

    # Convert inputs to float64 for consistent numerical computation.
    v = np.asarray(v, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)

    # Calculate the total input received by each hidden unit.
    hidden_input = v @ W + c

    # Calculate the visible-unit bias contribution.
    visible_bias = v @ b

    # Compute log(1 + exp(hidden_input)) in a numerically
    # stable manner to prevent exponential overflow.
    hidden_contribution = np.sum(
        np.logaddexp(0.0, hidden_input),
        axis=1
    )

    # Combine the visible and hidden contributions.
    energy = -visible_bias - hidden_contribution

    return energy.astype(np.float64)

