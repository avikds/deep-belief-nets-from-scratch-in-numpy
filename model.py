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

# Step 5 - cd1_gradient
def cd1_gradient(v0, W, b, c, rng, n_labels=0):
    """
    Compute the Contrastive Divergence (CD-1) learning signal
    for a mini-batch using one full step of alternating Gibbs sampling.

    The procedure consists of:
        1. Sample hidden states from the original visible data.
        2. Reconstruct visible-unit probabilities.
        3. Sample hidden states from the reconstructed data.
        4. Calculate the positive-minus-negative phase gradients.

    Parameters
    ----------
    v0 : numpy.ndarray
        Original visible-unit data with shape (m, nv).
    W : numpy.ndarray
        Weight matrix with shape (nv, nh).
    b : numpy.ndarray
        Visible-unit biases with shape (nv,).
    c : numpy.ndarray
        Hidden-unit biases with shape (nh,).
    rng : numpy.random.Generator
        NumPy random-number generator used for sampling.
    n_labels : int, optional
        Number of visible label units forming a softmax group.
        Defaults to 0.

    Returns
    -------
    tuple
        A tuple containing:
        dW : numpy.ndarray
            Weight gradient with shape (nv, nh).
        db : numpy.ndarray
            Visible bias gradient with shape (nv,).
        dc : numpy.ndarray
            Hidden bias gradient with shape (nh,).
        v1 : numpy.ndarray
            Reconstructed visible probabilities with shape (m, nv).
    """

    # Convert the original visible data to float64.
    v0 = np.asarray(v0, dtype=np.float64)

    # Step 1: Calculate hidden activation probabilities from
    # the original training data and sample binary hidden states.
    h0 = sample_states(
        hidden_probs(v0, W, c),
        rng
    )

    # Step 2: Reconstruct visible-unit probabilities from h0.
    # Keep these probabilities rather than sampling visible states.
    v1 = visible_probs(
        h0, W, b, n_labels=n_labels
    )

    # Step 3: Calculate hidden activation probabilities from
    # the reconstructed visible data and sample binary states.
    h1 = sample_states(
        hidden_probs(v1, W, c),
        rng
    )

    # Determine the mini-batch size.
    m = v0.shape[0]

    # Step 4: Calculate the positive-minus-negative phase
    # visible-hidden correlation gradient.
    dW = (v0.T @ h0 - v1.T @ h1) / m

    # Calculate the visible-unit bias gradient.
    db = np.mean(v0 - v1, axis=0)

    # Calculate the hidden-unit bias gradient.
    dc = np.mean(h0 - h1, axis=0)

    # Return gradients and reconstructed visible probabilities.
    return (
        dW.astype(np.float64),
        db.astype(np.float64),
        dc.astype(np.float64),
        v1.astype(np.float64)
    )

# Step 6 - train_rbm
def train_rbm(data, labels, n_hidden, epochs, lr, rng, n_labels=0):
    """
    Train a Restricted Boltzmann Machine (RBM) using Contrastive
    Divergence with one Gibbs sampling step (CD-1).

    Training is performed using balanced mini-batches generated
    by balanced_batches(). The weights and biases are updated
    using the positive-minus-negative phase learning signals.

    Parameters
    ----------
    data : numpy.ndarray
        Training data with shape (N, nv), containing values in [0, 1].
    labels : numpy.ndarray
        Digit class labels used to construct balanced mini-batches.
    n_hidden : int
        Number of hidden units in the RBM.
    epochs : int
        Number of complete training sweeps through the dataset.
    lr : float
        Learning rate used for updating weights and biases.
    rng : numpy.random.Generator
        NumPy random-number generator used for initialization,
        mini-batch generation, and Gibbs sampling.
    n_labels : int, optional
        Number of visible label units forming a softmax group.
        Defaults to 0.

    Returns
    -------
    tuple
        rbm : dict
            Dictionary containing:
                "W": Weight matrix with shape (nv, n_hidden).
                "b": Visible biases with shape (nv,).
                "c": Hidden biases with shape (n_hidden,).

        errors : list
            Per-epoch reconstruction errors, calculated as the
            total squared reconstruction error divided by the
            number of training cases in each epoch.
    """

    # Determine the number of training cases and visible units.
    n_samples, n_visible = data.shape

    # Initialize the weight matrix with small random values.
    W = 0.01 * rng.standard_normal((n_visible, n_hidden))

    # Initialize visible and hidden biases to zero.
    b = np.zeros(n_visible, dtype=np.float64)
    c = np.zeros(n_hidden, dtype=np.float64)

    # Store the reconstruction error for each training epoch.
    errors = []

    # Train the RBM over the specified number of epochs.
    for epoch in range(epochs):

        # Generate balanced mini-batches using the digit labels.
        batches = balanced_batches(labels, rng)

        # Accumulate squared reconstruction errors for this epoch.
        total_reconstruction_error = 0.0

        # Track the total number of training cases processed.
        total_cases = 0

        # Process each balanced mini-batch.
        for idx in batches:

            # Extract the original visible vectors for this batch.
            # The original training data is not modified.
            v0 = data[idx]

            # Calculate the CD-1 learning signals and reconstruct
            # the visible-unit probabilities.
            dW, db, dc, v1 = cd1_gradient(
                v0, W, b, c, rng, n_labels=n_labels
            )

            # Update the weights using the positive-minus-negative
            # phase correlation signal.
            W += lr * dW

            # Update the visible-unit biases.
            b += lr * db

            # Update the hidden-unit biases.
            c += lr * dc

            # Accumulate the squared reconstruction error.
            # The sum includes every visible unit and every case.
            total_reconstruction_error += np.sum(
                (v0 - v1) ** 2
            )

            # Update the number of cases processed.
            total_cases += v0.shape[0]

        # Calculate the reconstruction error per training case
        # for the entire epoch.
        epoch_error = total_reconstruction_error / total_cases

        # Record this epoch's reconstruction error.
        errors.append(float(epoch_error))

    # Package the trained RBM parameters into a dictionary.
    rbm = {
        "W": W,
        "b": b,
        "c": c
    }

    return rbm, errors

# Step 7 - greedy_stack
def up_pass(x, layers):
    """
    Perform a deterministic bottom-up pass through a stack of RBMs.

    Each layer transforms its input into hidden activation
    probabilities using the corresponding RBM's weights and
    hidden biases.

    Parameters
    ----------
    x : numpy.ndarray
        Input data with shape (n, nv).
    layers : list
        List of trained RBM dictionaries, ordered from bottom
        layer to top layer.

    Returns
    -------
    numpy.ndarray
        Hidden activation probabilities of the final layer,
        with shape (n, sizes[-1]).
    """

    # Convert the input data to float64 without modifying
    # the original input array.
    activations = np.asarray(x, dtype=np.float64)

    # Propagate activation probabilities through each RBM.
    for layer in layers:

        # Calculate the hidden activation probabilities
        # using the current layer's weights and hidden biases.
        activations = hidden_probs(
            activations,
            layer["W"],
            layer["c"]
        )

    return activations


def greedy_stack(x, labels, sizes, epochs, lr, rng):
    """
    Train a Deep Belief Network using greedy layer-wise RBM pretraining.

    The first RBM is trained directly on the original input data.
    Each subsequent RBM is trained on the hidden activation
    probabilities produced by the previously trained RBM.

    Hidden probabilities are used as the next layer's training
    data rather than sampled binary hidden states.

    Parameters
    ----------
    x : numpy.ndarray
        Original training data with shape (N, nv).
    labels : numpy.ndarray
        Digit class labels used to construct balanced mini-batches.
    sizes : list or tuple
        Number of hidden units for each RBM, ordered from bottom
        layer to top layer.
    epochs : int
        Number of training epochs for each RBM.
    lr : float
        Learning rate used for RBM training.
    rng : numpy.random.Generator
        NumPy random-number generator used throughout training.

    Returns
    -------
    tuple
        layers : list
            List of trained RBM dictionaries, ordered from bottom
            layer to top layer.

        errors : list
            List containing the per-epoch reconstruction errors
            for each trained RBM.
    """

    # Convert the original training data to float64.
    # The input data itself is not modified.
    current_data = np.asarray(x, dtype=np.float64)

    # Store the trained RBMs in bottom-to-top order.
    layers = []

    # Store the reconstruction error history of each RBM.
    errors = []

    # Train one RBM for each requested hidden-layer size.
    for n_hidden in sizes:

        # Train the current RBM on the available input features.
        rbm, layer_errors = train_rbm(
            current_data,
            labels,
            n_hidden,
            epochs,
            lr,
            rng
        )

        # Save the trained RBM.
        layers.append(rbm)

        # Save this RBM's reconstruction error history.
        errors.append(layer_errors)

        # Generate deterministic hidden activation probabilities.
        # These become the training data for the next RBM.
        current_data = hidden_probs(
            current_data,
            rbm["W"],
            rbm["c"]
        )

    return layers, errors

# Step 8 - train_dbn
def train_dbn(x, labels, sizes, n_top, epochs, top_epochs, lr, rng):
    """
    Train a Deep Belief Network (DBN) using greedy layer-wise
    RBM pretraining and a label-aware top-level associative memory.

    The training procedure consists of:

        1. Greedy layer-wise training of the lower RBMs.
        2. Computing the final hidden activation probabilities.
        3. Appending one-hot encoded digit labels to those probabilities.
        4. Training the top RBM with ten softmax label units.

    Parameters
    ----------
    x : numpy.ndarray
        Original training data with shape (N, nv).
    labels : numpy.ndarray
        Digit class labels with values from 0 to 9.
    sizes : list or tuple
        Number of hidden units in each lower RBM, ordered
        from bottom layer to top layer.
    n_top : int
        Number of hidden units in the top associative-memory RBM.
    epochs : int
        Number of training epochs for each lower RBM.
    top_epochs : int
        Number of training epochs for the top RBM.
    lr : float
        Learning rate used for training all RBMs.
    rng : numpy.random.Generator
        NumPy random-number generator used throughout training.

    Returns
    -------
    dict
        Dictionary containing:

        "layers" : list
            Trained lower RBMs, ordered from bottom to top.

        "top" : dict
            Trained top-level associative-memory RBM.

        "errors" : list
            Reconstruction error histories for all lower RBMs
            followed by the top RBM.
    """

    # Convert labels into a one-dimensional integer array.
    label_indices = np.asarray(labels).reshape(-1).astype(np.int64)

    # Validate that every training example has a corresponding label.
    if label_indices.shape[0] != x.shape[0]:
        raise ValueError("The number of labels must match the number of training examples.")

    # Ensure that all labels correspond to valid MNIST digit classes.
    if np.any((label_indices < 0) | (label_indices >= 10)):
        raise ValueError("Labels must contain integers from 0 to 9.")

    # Step 1: Train the lower RBMs using greedy layer-wise pretraining.
    # Each subsequent RBM learns the hidden activation probabilities
    # produced by the RBM immediately below it.
    layers, errors = greedy_stack(
        x,
        label_indices,
        sizes,
        epochs,
        lr,
        rng
    )

    # Step 2: Perform a deterministic upward pass through all
    # lower RBMs to obtain the final hidden activation probabilities.
    pen = up_pass(x, layers)

    # Step 3: Convert digit labels into ten-dimensional one-hot vectors.
    # Each row contains exactly one active label unit.
    one_hot_labels = np.eye(10, dtype=np.float64)[label_indices]

    # Append the one-hot label vectors after the learned feature
    # probabilities to construct the top RBM's visible data.
    top_data = np.concatenate(
        (pen, one_hot_labels),
        axis=1
    )

    # Step 4: Train the top-level RBM using the combined feature
    # representations and digit labels.
    # The final ten visible units use a softmax distribution.
    top, top_errors = train_rbm(
        top_data,
        label_indices,
        n_top,
        top_epochs,
        lr,
        rng,
        n_labels=10
    )

    # Return the complete DBN model and reconstruction error histories.
    return {
        "layers": layers,
        "top": top,
        "errors": errors + [top_errors]
    }

# Step 9 - classify
def label_free_energies(pen, top):
    """
    Compute the free energies for all ten possible digit labels
    under the top-level associative-memory RBM.

    Each visible configuration consists of:
        - The penultimate-layer feature probabilities.
        - A one-hot vector representing one of the ten digit labels.

    The function calculates all ten label-conditioned free energies
    without explicitly constructing the full visible configuration
    for every possible label.

    Parameters
    ----------
    pen : numpy.ndarray
        Penultimate-layer activation probabilities with shape (n, k).
    top : dict
        Trained top-level RBM containing:
            "W": Weight matrix with shape (k + 10, nh).
            "b": Visible biases with shape (k + 10,).
            "c": Hidden biases with shape (nh,).

    Returns
    -------
    numpy.ndarray
        Float64 array with shape (n, 10), where entry [i, d]
        represents the free energy of sample i with label d.
    """

    # Convert inputs and model parameters to float64.
    pen = np.asarray(pen, dtype=np.float64)
    W = np.asarray(top["W"], dtype=np.float64)
    b = np.asarray(top["b"], dtype=np.float64)
    c = np.asarray(top["c"], dtype=np.float64)

    # Determine the number of feature units and hidden units.
    k = pen.shape[1]
    n_hidden = W.shape[1]

    # Separate the feature weights and label weights.
    W_features = W[:k, :]
    W_labels = W[k:k + 10, :]

    # Separate the feature biases and label biases.
    b_features = b[:k]
    b_labels = b[k:k + 10]

    # Calculate the hidden-unit input contributed by the
    # penultimate-layer features.
    # This contribution is shared across all ten labels.
    feature_hidden_input = pen @ W_features + c

    # Add each possible label's contribution to the hidden input.
    # Resulting shape: (n, 10, n_hidden).
    all_hidden_inputs = (
        feature_hidden_input[:, np.newaxis, :]
        + W_labels[np.newaxis, :, :]
    )

    # Compute the hidden-unit contribution using the numerically
    # stable log(1 + exp(x)) operation.
    hidden_contribution = np.sum(
        np.logaddexp(0.0, all_hidden_inputs),
        axis=2
    )

    # Calculate the visible-unit bias contribution from features.
    feature_visible_bias = pen @ b_features

    # Add the corresponding label bias for each possible digit.
    visible_contribution = (
        feature_visible_bias[:, np.newaxis]
        + b_labels[np.newaxis, :]
    )

    # Compute the free energy for every sample and every label.
    free_energies = (
        -visible_contribution
        - hidden_contribution
    )

    return free_energies.astype(np.float64)


def classify(x, dbn):
    """
    Classify input digit images using the free-energy method
    of a Deep Belief Network (DBN).

    The classification procedure consists of:
        1. Performing a deterministic bottom-up pass through
           the trained lower RBMs.
        2. Computing the free energy for all ten possible labels.
        3. Selecting the label with the lowest free energy.

    Parameters
    ----------
    x : numpy.ndarray
        Input digit images with shape (n, 784).
    dbn : dict
        Trained DBN containing:
            "layers": List of trained lower RBMs.
            "top": Trained top-level associative-memory RBM.

    Returns
    -------
    numpy.ndarray
        Integer array of shape (n,) containing predicted
        digit labels from 0 to 9.
    """

    # Step 1: Perform a deterministic upward pass through
    # all lower RBMs to obtain high-level feature probabilities.
    pen = up_pass(x, dbn["layers"])

    # Step 2: Calculate the free energies corresponding
    # to all ten possible digit labels.
    energies = label_free_energies(
        pen,
        dbn["top"]
    )

    # Step 3: Predict the label with the lowest free energy.
    predictions = np.argmin(energies, axis=1)

    return predictions

# Step 10 - down_pass
def down_pass(pen, layers, rng):
    """
    Perform a top-down generative pass through a stack of RBMs.

    Starting from binary states of the penultimate layer, propagate
    downward using the generative weights of each RBM.

    Intermediate layers are sampled into binary states, while the
    final visible pixel probabilities are returned without sampling.

    Parameters
    ----------
    pen : numpy.ndarray
        Binary states of the penultimate layer with shape (n, k).
    layers : list
        List of trained RBM dictionaries, ordered from bottom
        layer to top layer.
    rng : numpy.random.Generator
        NumPy random-number generator used for sampling intermediate
        binary states.

    Returns
    -------
    numpy.ndarray
        Float64 array containing the generated pixel probabilities
        with shape (n, 784).
    """

    # Convert the initial penultimate-layer states to float64.
    current_states = np.asarray(pen, dtype=np.float64)

    # Traverse the trained RBMs from the top layer down to the
    # bottom layer.
    for layer_idx in range(len(layers) - 1, -1, -1):

        # Retrieve the current RBM.
        rbm = layers[layer_idx]

        # Generate visible-unit probabilities using the generative
        # weights, which are the transpose of the recognition weights.
        visible_probabilities = visible_probs(
            current_states,
            rbm["W"],
            rbm["b"]
        )

        # If this is the bottom RBM, return pixel probabilities
        # without sampling them into binary states.
        if layer_idx == 0:
            return visible_probabilities.astype(np.float64)

        # For intermediate layers, sample binary states before
        # passing them to the next lower RBM.
        current_states = sample_states(
            visible_probabilities,
            rng
        )

    # An empty layer list cannot produce an image.
    raise ValueError("The layers list must contain at least one RBM.")

# Step 11 - generate
def generate(dbn, label, n, n_gibbs, rng):
    """
    Generate class-conditioned digit images using a trained
    Deep Belief Network (DBN).

    The generation procedure consists of:

        1. Initialize random binary images.
        2. Perform a stochastic upward pass through all lower RBMs.
        3. Run alternating Gibbs sampling in the top RBM while
           keeping the selected digit label clamped.
        4. Perform a downward generative pass to obtain pixel
           probabilities.

    Parameters
    ----------
    dbn : dict
        Trained Deep Belief Network containing:
            "layers": List of trained lower RBMs.
            "top": Trained top-level associative-memory RBM.

    label : int
        Digit class to generate, between 0 and 9.

    n : int
        Number of images to generate.

    n_gibbs : int
        Number of alternating Gibbs sampling iterations
        in the top-level RBM.

    rng : numpy.random.Generator
        NumPy random-number generator used for all sampling
        operations.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (n, 784) containing the generated
        pixel probabilities.
    """

    # Validate the requested digit label.
    if not isinstance(label, (int, np.integer)) or not 0 <= label < 10:
        raise ValueError("label must be an integer between 0 and 9.")

    # Initialize random binary images with each pixel having
    # an activation probability of 0.5.
    s = sample_states(
        np.full((n, 784), 0.5, dtype=np.float64),
        rng
    )

    # Step 2: Perform a stochastic upward pass through the
    # lower RBMs, starting with the bottom layer.
    for layer in dbn["layers"]:

        # Calculate hidden activation probabilities and
        # sample binary hidden states.
        s = sample_states(
            hidden_probs(s, layer["W"], layer["c"]),
            rng
        )

    # Determine the number of penultimate-layer feature units.
    k = s.shape[1]

    # Create a one-hot representation of the requested digit.
    # The same label is assigned to every generated sample.
    label_states = np.zeros((n, 10), dtype=np.float64)
    label_states[:, label] = 1.0

    # Retrieve the trained top-level associative-memory RBM.
    top = dbn["top"]

    # Step 3: Run alternating Gibbs sampling in the top RBM.
    # The ten label units remain clamped throughout sampling.
    for _ in range(n_gibbs):

        # Combine the current penultimate-layer states with
        # the fixed one-hot label states.
        top_visible = np.concatenate(
            (s, label_states),
            axis=1
        )

        # Sample the hidden states of the top-level RBM.
        t = sample_states(
            hidden_probs(
                top_visible,
                top["W"],
                top["c"]
            ),
            rng
        )

        # Reconstruct visible-unit probabilities.
        # The last ten visible units form the label softmax group.
        visible_p = visible_probs(
            t,
            top["W"],
            top["b"],
            n_labels=10
        )

        # Sample only the first k feature units.
        # The label units are never resampled.
        s = sample_states(
            visible_p[:, :k],
            rng
        )

    # Step 4: Perform a downward generative pass through
    # the lower RBMs to obtain the final pixel probabilities.
    images = down_pass(
        s,
        dbn["layers"],
        rng
    )

    return images.astype(np.float64)

