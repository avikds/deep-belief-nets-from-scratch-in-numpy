# Deep Belief Nets from Scratch in NumPy

A Fast Learning Algorithm for Deep Belief Nets (Hinton, Osindero and Teh, 2006), rebuilt in NumPy. Write the restricted Boltzmann machine the paper builds on: its energy, the two logistic conditionals that let a whole layer be sampled at once, the softmax group of label units, and the free energy. Train it with contrastive divergence in the paper's form, the correlation between a visible and a hidden unit on the data minus the same correlation after one step of alternating Gibbs sampling, on balanced mini-batches of MNIST digits. Then stack RBMs greedily the way the paper does: each new RBM learns the hidden activation probabilities of the one below as its data, and the top RBM learns those features together with ten label units, forming the associative memory. Classify held-out digits by the paper's method, picking the label whose setting gives the lowest free energy, and generate digits of every class by clamping a label, running the associative memory and making one down-pass through the generative weights. A smaller version of the paper's 784-500-500-2000 network, trained on a few thousand digits, reaches a test error of a few percent on a CPU in about a minute, and an independent classifier reads most of its generated digits as the clamped class.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** logistic
- [x] **2.** rbm_energy
- [x] **3.** hidden_probs
- [x] **4.** free_energy
- [x] **5.** cd1_gradient
- [x] **6.** train_rbm
- [x] **7.** greedy_stack
- [x] **8.** train_dbn
- [x] **9.** classify
- [x] **10.** down_pass
- [x] **11.** generate

---

Built on Deep-ML.
