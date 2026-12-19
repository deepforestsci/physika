NequIP: Equivariant Message Passing for Interatomic Potentials
================================================================

In this tutorial we implement NequIP in Physika, load the weights of the released NequIP-OAM-S foundation model, and fine-tune the model on ethanol from the rMD17 dataset with a loss that combines energies and forces [NequIPFM]_ [rMD17]_.

Introduction
------------

Neural Equivariant Interatomic Potentials (NequIP) are E(3)-equivariant, message-passing graph neural networks developed for learning interatomic potentials directly from ab initio data.
By encoding rotational, translational, and reflection symmetry at the level of tensors, NequIP enables data-efficient and accurate modeling of atomic-scale interactions for molecular dynamics, materials discovery, and complex phase simulations [Batzner2022]_.

.. figure:: /_static/tutorial_files/nequip_oams_architecture.png
   :alt: atomic numbers and positions to two interaction layers, readout, scale and shift, and the total energy
   :align: center
   :width: 700px

   Figure 1: Overview of NequIP-OAM-S [Batzner2022]_ [NequIPFM]_.

NequIP-OAM-S is a compact, speed-optimized model in a family of NequIP foundation models for inorganic materials.

Representing Geometric Tensors: Spherical Harmonics
---------------------------------------------------


In NequIP, the features of every atom are geometric tensors, which are described by the spherical harmonics :math:`Y_{\ell m}`.
The spherical harmonics are functions of a 3D vector, and they transform in a predictable way when the vector is rotated.
They are labeled by the *angular order* :math:`\ell \geq 0` and the *component* :math:`m` from :math:`-\ell` to :math:`\ell`, so every angular order has :math:`2\ell + 1` components [Thomas2018TFN]_ [Geiger2022]_.

.. figure:: /_static/tutorial_files/nequip_spherical_harmonics.png
   :alt: spherical harmonics from l=0 to l=3 plotted on the sphere
   :align: center
   :width: 700px

   Figure 2: Real spherical harmonics from :math:`\ell = 0` to :math:`\ell = 3` [e3nnCourse]_.

When we rotate a vector, :math:`\mathbf{r} \to R\,\mathbf{r}`, the spherical harmonics transform as

.. math::

   Y_{\ell m}(R\,\mathbf{r}) = \sum_{m'=-\ell}^{\ell} D^{\ell}_{m m'}(R)\, Y_{\ell m'}(\mathbf{r}),

where :math:`D^{\ell}(R)` is the Wigner D-matrix.
We store the scalars in an array of shape ``[n, 128]`` and the vectors in an array of shape ``[3, n, 64]``.

Combining Tensors: Tensor Products
----------------------------------

Two geometric tensors of orders :math:`\ell_1` and :math:`\ell_2` can be combined into a new one with the tensor product. The result is a dense matrix of size :math:`(2\ell_1+1)(2\ell_2+1)`, which can be decomposed into geometric tensors of orders :math:`|\ell_1 - \ell_2|, \dots, \ell_1 + \ell_2` via the Clebsch-Gordan decomposition.

.. figure:: /_static/tutorial_files/nequip_tensor_product.png
   :alt: dense tensor product of two vectors and its block diagonal form
   :align: center
   :width: 600px

   Figure 3: The tensor product of two vectors (left) becomes block diagonal after a change of basis (right). The blocks are a scalar, a vector and a rank-2 tensor [e3nnCourse]_.

For :math:`\ell_{max} = 1` there are only a few *paths*, which are the combinations of tensors that give a tensor of order :math:`\ell \leq 1`. The paths are:

- ``0e`` with ``0e`` gives ``0e`` (the product of two scalars)
- ``0e`` with ``1e`` gives ``1e`` (a scalar times a vector)
- ``1e`` with ``1e`` gives ``0e`` (the dot product of two vectors)

These paths are used in the convolution layers.


Dataset
-------

To compare with the pretrained model, we use a small rattled crystal: rock salt (NaCl) in its two-atom primitive cell. This checks that our implementation reproduces the results of the released model.

For the second part we use ethanol from rMD17. This dataset contains 100,000 structures from molecular dynamics for each of ten small organic molecules, with energies and forces computed at the PBE/def2-SVP level of theory.
The reference energies are in kcal/mol, the positions in Å, and the forces in kcal/mol/Å.
We convert the energies and forces to eV and eV/Å, and randomly pick 10,000 of the 100,000 ethanol structures for training and 2,000 other structures for testing [rMD17]_.

.. code-block:: text

   num_crystal_atoms: ℕ = 2
   crystal_positions: ℝ[num_crystal_atoms, 3] = [[0.05, -0.03, 0.02], [2.78, 2.84, 2.88]]
   crystal_numbers: ℝ[num_crystal_atoms] = [11.0, 17.0]
   crystal_cell: ℝ[3, 3] = [[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]]

   reference_energy: ℝ = -6.762415564745214
   reference_forces: ℝ[num_crystal_atoms, 3] = [[-0.13572571046112764, 0.0727003602951267, 0.057816490588266586], [0.1357257104611276, -0.07270036029512673, -0.0578164905882666]]

Loading the Released Weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We load the weights of the released model with the ``load_nequip_weights`` function. The weights are read from the ``.nequip.zip`` package of the released model, which can be downloaded from nequip.net or from the Zenodo record [NequIPFM]_.

.. note::
   ``load_nequip_weights`` and ``load_rmd17`` are not built-in Physika functions. To use them,
   add the following helpers to ``physika/runtime.py``:

   .. code-block:: python

      def load_nequip_weights(index):
          if not hasattr(load_nequip_weights, "weights"):
              import os
              import numpy as np
              dtype = torch.get_default_dtype()
              from ase.data import atomic_numbers
              from nequip.utils.global_state import set_global_state
              from nequip.model.saved_models.package import (
                  ModelFromPackage, ModelTypeNamesFromPackage)
              set_global_state()
              torch.set_default_dtype(dtype)
              path = os.environ["NEQUIP_PACKAGE"]  # path to the .nequip.zip package
              core = ModelFromPackage(path)["sole_model"].model.func
              names = ModelTypeNamesFromPackage(path)
              state = {k: v.detach().double().numpy()
                       for k, v in core.state_dict().items()}
              species = len(names)
              scale_shift = core.per_type_energy_scale_shift

              def per_type(x):
                  x = x.detach().double().numpy().reshape(-1)
                  return np.broadcast_to(x, (species,)).reshape(species, 1)

              a, b = "layer0_convnet.conv.", "layer1_convnet.conv."
              lin2_a, lin1_b = state[a + "linear_2.weight"], state[b + "linear_1.weight"]
              weights = [
                  [atomic_numbers[name] for name in names],
                  1.0 / core.edge_norm._rmax_recip.item(),
                  1.0 / core.layer0_convnet.conv.scatter_norm_factor ** 2,
                  per_type(scale_shift.shifts), per_type(scale_shift.scales),
                  state["type_embed.embed_module.weight"],
                  state[a + "linear_1.weight"].reshape(32, 32),
                  state[a + "edge_mlp.mlp.0.weight"], state[a + "edge_mlp.mlp.2.weight"],
                  lin2_a[:32 * 192].reshape(32, 192), lin2_a[32 * 192:].reshape(32, 64),
                  lin1_b[:128 * 128].reshape(128, 128), lin1_b[128 * 128:].reshape(64, 64),
                  state[b + "edge_mlp.mlp.0.weight"], state[b + "edge_mlp.mlp.2.weight"],
                  state[b + "linear_2.weight"].reshape(192, 128),
                  state[b + "sc.weight"].reshape(128, 32, 128).transpose(1, 0, 2),
                  state["per_atom_energy_readout.mlp_module.mlp.0.weight"],
                  state["bessel_encode.bessel_weights"],
                  np.array([atomic_numbers[name] for name in names], dtype=float).reshape(-1, 1)]
              load_nequip_weights.weights = [
                  torch.tensor(np.asarray(w), dtype=dtype, device=DEVICE) for w in weights]
          return load_nequip_weights.weights[int(index)]


      def load_rmd17(item):
          import os
          import numpy as np
          data = np.load(os.environ["RMD17_NPZ"])  # path to rmd17_ethanol.npz
          dtype = torch.get_default_dtype()
          if item == 0:
              return torch.tensor(data["nuclear_charges"], dtype=dtype)
          order = np.random.default_rng(0).permutation(len(data["energies"]))
          train, test = order[:10000], order[10000:12000]
          index = train if item <= 3 else test
          kcal_to_ev = 0.04336410
          if item in (1, 4):
              out = data["coords"][index].reshape(-1, 3)  
          elif item in (2, 5):
              out = (data["energies"][index] - data["energies"][train].mean()) * kcal_to_ev
          else:
              out = data["forces"][index].reshape(-1, 3) * kcal_to_ev
          return torch.tensor(out, dtype=dtype)

To keep training simple, ``load_rmd17`` subtracts the mean energy of the training structures before converting to eV, so the energies we use are relative to this mean.


The Structure as a Graph
------------------------

We turn a structure into a graph. The ``z_table`` lists the atomic numbers of the species that the model knows, and ``r_max`` is the cutoff radius.
The atoms are the nodes, and an edge is defined for every pair of atoms that are closer than the cutoff radius. For crystals, the neighbors of an atom also include periodic images of the atoms in the unit cell, so every edge stores the shift (a vector in Å) of the image that its neighbor sits in.

Every edge has the form ``[center, neighbor, shift_x, shift_y, shift_z]`` and the edge vector goes from the center atom to its neighbor, :math:`\mathbf{r}_{ij} = \mathbf{x}_j + \mathbf{s}_{ij} - \mathbf{x}_i`. The center atom is the one that receives the message.


.. code-block:: text

   num_species: ℕ = 89
   z_table: ℝ[num_species] = load_nequip_weights(0)
   r_max: ℝ = load_nequip_weights(1)

   def one_hot(numbers: ℝ[n], table: ℝ[s]): ℝ[n, s]:
       encoding: ℝ[n, s] = zeros(n, s)
       for atom:ℕ(n):
           for species:ℕ(s):
               if numbers[atom] == table[species]:
                   encoding[atom, species] = 1.0
       return encoding


``neighbor_search`` loops over every pair of atoms and over :math:`\mathrm{images}^3` periodic images. For every candidate, it computes the distance and keeps the pair as an edge if ``0 < distance < cutoff``. The edge array is allocated for the largest possible number of edges and is cut to the number of edges that were found.

.. code-block:: text

   def neighbor_search(positions: ℝ[n, 3], cell: ℝ[3, 3], cutoff: ℝ, images: ℕ): ℝ[m, 5]:
       offset: ℝ = (images - 1.0) / 2.0
       max_edges: ℕ = n * n * images * images * images
       edges: ℝ[max_edges, 5] = zeros(max_edges, 5)
       edge: ℕ = 0
       for center:ℕ(n):
           for neighbor:ℕ(n):
               for i:ℕ(images):
                   for j:ℕ(images):
                       for k:ℕ(images):
                           shift: ℝ[3] = (i - offset) * cell[0] + (j - offset) * cell[1] + (k - offset) * cell[2]
                           distance: ℝ = sqrt(∑((positions[neighbor] + shift - positions[center]) ** 2))
                           if distance > 0.0:
                               if distance < cutoff:
                                   edges[edge, 0] = center
                                   edges[edge, 1] = neighbor
                                   edges[edge, 2:5] = shift
                                   edge += 1
       return edges[0:edge]


We compute the edge vectors and lengths from the positions and edges. The edge vectors are used to compute the spherical harmonics, and the lengths are used for the radial embedding.


.. code-block:: text

   def edge_selector(edges: ℝ[e, 5], column: ℕ, num_atoms: ℕ): ℝ[e, num_atoms]:
       selector: ℝ[e, num_atoms] = zeros(e, num_atoms)
       for edge:ℕ(e):
           selector[edge, edges[edge, column]] = 1.0
       return selector

   def edge_vectors(positions: ℝ[n, 3], edge_shifts: ℝ[e, 3], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n]): ℝ[e, 3]:
       return neighbor_sel @ positions + edge_shifts - center_sel @ positions

   ones3: ℝ[3, 1] = exp(zeros(3, 1))

   def edge_lengths(vectors: ℝ[e, 3]): ℝ[e, 1]:
       return sqrt(vectors * vectors @ ones3)

Embeddings
----------

Node Embedding
~~~~~~~~~~~~~~

Every species has a learned embedding of 32 scalars. The embeddings are stored in a matrix, and the one-hot encoding of the species selects the row of each atom.

.. math::

   h_i^{(0)} = W_\mathrm{embed}[z_i]


.. code-block:: text

   num_embed: ℕ = 32
   w_embed: ℝ[num_species, num_embed] = load_nequip_weights(5)

   def node_embedding(node_attrs: ℝ[n, s], w: ℝ[s, num_embed]): ℝ[n, num_embed]:
       return node_attrs @ w


Radial Embedding
~~~~~~~~~~~~~~~~

The distance :math:`r_{ij}` between two atoms is expanded in 8 Bessel functions. Their frequencies :math:`\omega_n` are weights of the model. The Bessel functions are multiplied by a polynomial that goes smoothly to zero at the cutoff radius :math:`r_\mathrm{max}`, so that the energy has no jump when an atom leaves the neighborhood of another atom [DimeNet]_.

.. math::

   e_n(r) = \frac{2\pi}{r_\mathrm{max}^2} \; \omega_n\, \mathrm{sinc}\!\left(\frac{\omega_n r}{r_\mathrm{max}}\right) f_\mathrm{cut}\!\left(\frac{r}{r_\mathrm{max}}\right), \qquad n = 1, \dots, 8

.. math::

   f_\mathrm{cut}(x) = 1 - \frac{(p+1)(p+2)}{2} x^p + p(p+2) x^{p+1} - \frac{p(p+1)}{2} x^{p+2}, \qquad p = 5

where :math:`\mathrm{sinc}(y) = \sin(\pi y)/(\pi y)`.

.. code-block:: text

   num_bessel: ℕ = 8
   p_env: ℝ = 5.0
   π: ℝ = 3.141592653589793

   def polynomial_cutoff(x: ℝ[e, 1]): ℝ[e, 1]:
       c: ℝ[e, 1] = (x + 1.0 - abs(x - 1.0)) / 2.0
       return 1.0 - (p_env + 1.0) * (p_env + 2.0) / 2.0 * c ** p_env + p_env * (p_env + 2.0) * c ** (p_env + 1.0) - p_env * (p_env + 1.0) / 2.0 * c ** (p_env + 2.0)

   bessel_weights: ℝ[1, num_bessel] = load_nequip_weights(18)
   ones_bessel: ℝ[1, num_bessel] = exp(zeros(1, num_bessel))

   def radial_embedding(lengths: ℝ[e, 1]): ℝ[e, num_bessel]:
       x: ℝ[e, 1] = lengths / r_max
       y: ℝ[e, num_bessel] = x @ bessel_weights
       scale: ℝ[e, num_bessel] = x @ ones_bessel
       envelope: ℝ[e, num_bessel] = polynomial_cutoff(x) @ ones_bessel
       return sin(π * y) / (π * scale) * envelope * 2.0 * π / (r_max * r_max)

The figure shows the 8 functions of NequIP-OAM-S with the trained frequencies.

.. figure:: /_static/tutorial_files/nequip_oams_radial_basis.png
   :alt: eight Bessel basis functions multiplied by the polynomial cutoff, and the cutoff compared with a raw Bessel function
   :align: center
   :width: 700px

   Figure 4: Radial basis of NequIP-OAM-S (left) and the effect of the polynomial cutoff with :math:`p = 5` (right).

Spherical Harmonics
~~~~~~~~~~~~~~~~~~~

The model uses :math:`\ell_{max} = 1`, so we only need :math:`Y_0 = 1` and :math:`Y_1`. With the normalization used by e3nn, :math:`Y_1` is :math:`\sqrt{3}` times the unit vector [Geiger2022]_.


.. code-block:: text

   ones1x3: ℝ[1, 3] = exp(zeros(1, 3))

   def Y1(vectors: ℝ[e, 3], lengths: ℝ[e, 1]): ℝ[e, 3]:
       return sqrt(3.0) * vectors / (lengths @ ones1x3)

Interaction Blocks
------------------

The interaction blocks update the features of every atom with the features of its neighbors. Each block consists of a linear map, a convolution layer, a second linear map, and a nonlinearity. The second block also has a skip connection.
The convolution generates higher-order angular features from the lower-order features of the neighbors by coupling them with the spherical harmonics of the edges.

Each block lets information travel one neighbor further. Our model uses two blocks, so the energy of an atom depends on the atoms within two hops (up to twice the cutoff radius).

.. figure:: /_static/tutorial_files/nequip_receptive_field.png
   :alt: derivative of the features of the central atom with respect to atom positions after one, two and three layers
   :align: center
   :width: 700px

   Figure 5: The receptive field of an atom grows by one hop per message passing layer [e3nnCourse]_.

Normalized SiLU
~~~~~~~~~~~~~~~

The activation function is the SiLU [Elfwing2018]_, :math:`x / (1 + e^{-x})`, multiplied by a constant such that the second moment of its output is 1 for a standard normal input, as in e3nn.
Applying nonlinearities directly to vectors would break equivariance, so the vectors are instead multiplied by gate scalars that pass through the activation.

.. figure:: /_static/tutorial_files/nequip_normalized_activations.png
   :alt: sigmoid and tanh before and after normalization to unit second moment
   :align: center
   :width: 500px

   Figure 6: Activations before (dashed) and after (solid) the normalization used by e3nn [e3nnCourse]_.


.. code-block:: text

   avg_num_neighbors: ℝ = load_nequip_weights(2)
   num_scalars: ℕ = 128
   num_vectors: ℕ = 64
   radial_hidden: ℕ = 128

   silu_norm: ℝ = 1.679176792

   def silu(x: ℝ[e, h]): ℝ[e, h]:
       return silu_norm * x / (1.0 + exp(-x))


Radial MLP
~~~~~~~~~~

The radial MLP has one hidden layer of 128 units. Its output holds one weight for every channel of every path of the tensor product.
The first block has 32 weights for the scalar path and 32 for the vector path. The second block has 128 weights for the scalar path and 64 for the vector path.

.. code-block:: text

   w_rad1_a: ℝ[num_bessel, radial_hidden] = load_nequip_weights(7)
   w_rad2_a: ℝ[radial_hidden, 2 * num_embed] = load_nequip_weights(8)
   w_rad1_b: ℝ[num_bessel, radial_hidden] = load_nequip_weights(13)
   w_rad2_b: ℝ[radial_hidden, num_scalars + num_vectors] = load_nequip_weights(14)

   class MLP(w1: ℝ[input_dim, hidden_dim], w2: ℝ[hidden_dim, output_dim]):
       def λ(x: ℝ[n, input_dim]) -> ℝ[n, output_dim]:
           hidden: ℝ[n, hidden_dim] = x @ this.w1 / sqrt(input_dim)
           return hidden / (1.0 + exp(-hidden)) @ this.w2 * sqrt(2.0 / hidden_dim)

   radial_mlp_a: MLP = MLP(w_rad1_a, w_rad2_a)
   radial_mlp_b: MLP = MLP(w_rad1_b, w_rad2_b)


First Interaction Block
~~~~~~~~~~~~~~~~~~~~~~~

The input has 32 scalars per atom. A tensor product with :math:`Y_0` gives scalar features, and a tensor product with :math:`Y_1` gives vector features:

.. math::

   m_i^{(0)} = \sum_j w_{ij}^{(0)} \odot s_j, \qquad
   \mathbf{m}_i^{(1)} = \sum_j w_{ij}^{(1)} \odot s_j \; Y_1(\hat{\mathbf{r}}_{ij})

where :math:`s_j` are the normalized scalars of atom :math:`j`, and :math:`\odot` is the product over channels.

.. code-block:: text

   class Linear(w: ℝ[input_dim, output_dim]):
       def λ(x: ℝ[n, input_dim]) -> ℝ[n, output_dim]:
           return x @ this.w / sqrt(input_dim)

   w_lin1_a: ℝ[num_embed, num_embed] = load_nequip_weights(6)
   linear_a: Linear = Linear(w_lin1_a)

   ones_embed: ℝ[1, num_embed] = exp(zeros(1, num_embed))

   def conv_a(s: ℝ[n, num_embed], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], tp_weights: ℝ[e, 2 * num_embed], unit: ℝ[e, 3]): ℝ[4, n, num_embed]:
       agg: ℝ[4, n, num_embed] = zeros(4, n, num_embed)
       gathered: ℝ[e, num_embed] = neighbor_sel @ s
       agg[0] = center_selᵀ @ (gathered * tp_weights[:, 0:num_embed])
       for m:ℕ(3):
           agg[1 + m] = center_selᵀ @ (gathered * tp_weights[:, num_embed:2 * num_embed] * (unit[:, m:m + 1] @ ones_embed))
       return agg

The linear map gives 192 scalars (128 scalars and 64 gates). The scalars and gates pass through a SiLU, and the gates multiply the 64 output vectors without mixing their components.

.. code-block:: text

   w_lin2_s_a: ℝ[num_embed, num_scalars + num_vectors] = load_nequip_weights(9)
   w_lin2_v_a: ℝ[num_embed, num_vectors] = load_nequip_weights(10)

   def gate_scalars(agg: ℝ[4, n, num_embed], w2s: ℝ[num_embed, num_scalars + num_vectors]): ℝ[n, num_scalars]:
       return silu(agg[0] @ w2s[:, 0:num_scalars] / sqrt(num_embed))

   def gate_vectors(agg: ℝ[4, n, num_embed], w2s: ℝ[num_embed, num_scalars + num_vectors], w2v: ℝ[num_embed, num_vectors]): ℝ[3, n, num_vectors]:
       gates: ℝ[n, num_vectors] = silu(agg[0] @ w2s[:, num_scalars:num_scalars + num_vectors] / sqrt(num_embed))
       vec: ℝ[3, n, num_vectors] = zeros(3, n, num_vectors)
       for m:ℕ(3):
           vec[m] = agg[1 + m] @ w2v / sqrt(num_embed) * gates
       return vec

Second Interaction Block
~~~~~~~~~~~~~~~~~~~~~~~~

The second interaction block has two paths that produce scalars: the scalars combined with :math:`Y_0`, and the dot product of the vectors with :math:`Y_1`.

.. math::

   m_i = \sum_j \left[ w_{ij}^{(a)} \odot s_j \;\Big\|\; w_{ij}^{(b)} \odot \frac{\mathbf{v}_j \cdot Y_1(\hat{\mathbf{r}}_{ij})}{\sqrt{3}} \right]

where :math:`\|` joins the 128 and 64 channels into 192.


.. code-block:: text

   w_lin1_s_b: ℝ[num_scalars, num_scalars] = load_nequip_weights(11)
   w_lin1_v_b: ℝ[num_vectors, num_vectors] = load_nequip_weights(12)
   linear_b_s: Linear = Linear(w_lin1_s_b)
   linear_b_v: Linear = Linear(w_lin1_v_b)

   def linear_b_scalars(f0: ℝ[n, num_scalars]): ℝ[n, num_scalars]:
       return linear_b_s(f0) / sqrt(avg_num_neighbors)

   def linear_b_vectors(f1: ℝ[3, n, num_vectors]): ℝ[3, n, num_vectors]:
       out: ℝ[3, n, num_vectors] = zeros(3, n, num_vectors)
       for m:ℕ(3):
           out[m] = linear_b_v(f1[m]) / sqrt(avg_num_neighbors)
       return out

   ones_vectors: ℝ[1, num_vectors] = exp(zeros(1, num_vectors))

   def conv_b(s0: ℝ[n, num_scalars], s1: ℝ[3, n, num_vectors], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], tp_weights: ℝ[e, num_scalars + num_vectors], unit: ℝ[e, 3]): ℝ[n, num_scalars + num_vectors]:
       dot: ℝ[e, num_vectors] = zeros(e, num_vectors)
       for m:ℕ(3):
           dot = dot + neighbor_sel @ s1[m] * (unit[:, m:m + 1] @ ones_vectors)
       agg: ℝ[n, num_scalars + num_vectors] = zeros(n, num_scalars + num_vectors)
       agg[:, 0:num_scalars] = center_selᵀ @ (neighbor_sel @ s0 * tp_weights[:, 0:num_scalars])
       agg[:, num_scalars:num_scalars + num_vectors] = center_selᵀ @ (dot / sqrt(3.0) * tp_weights[:, num_scalars:num_scalars + num_vectors])
       return agg

   w_lin2_b: ℝ[num_scalars + num_vectors, num_scalars] = load_nequip_weights(15)
   linear_out: Linear = Linear(w_lin2_b)

Skip Connection
~~~~~~~~~~~~~~~

The second block also has a skip connection. It is a tensor product of the scalars from the first block with the initial *embedding of the species*,
which allows the new scalars of an atom to depend on the species of that atom.

.. math::

   \mathrm{sc}_{i,w} = \frac{1}{\sqrt{128 \cdot 32}} \sum_{u,v} W_{u v w}\, f_{i,u}\, h_{i,v}


.. code-block:: text

   w_sc_b: ℝ[num_embed, num_scalars, num_scalars] = load_nequip_weights(16)

   ones_scalars: ℝ[1, num_scalars] = exp(zeros(1, num_scalars))

   def self_connection(f0: ℝ[n, num_scalars], h: ℝ[n, num_embed], w: ℝ[num_embed, num_scalars, num_scalars]): ℝ[n, num_scalars]:
       sc: ℝ[n, num_scalars] = zeros(n, num_scalars)
       for v:ℕ(num_embed):
           sc = sc + (h[:, v:v + 1] @ ones_scalars) * (f0 @ w[v]) / sqrt(num_scalars * num_embed)
       return sc

Readout, Scale and Shift, and ZBL
---------------------------------

The energy of an atom is a linear map of its final scalars, :math:`E_i^\mathrm{net} = \mathbf{w}_\mathrm{out} \cdot f_i / \sqrt{128}`.
Because the released model was trained on energies of the order of several eV per atom, the output of the network is multiplied by a scale :math:`\sigma` and shifted by :math:`\mu`.
Every species has its own scale and baseline energy:

.. math::

   E_i = \sigma_{z_i}\, E_i^\mathrm{net} + \mu_{z_i}


.. code-block:: text

   w_readout: ℝ[num_scalars, 1] = load_nequip_weights(17)

   def readout(hidden: ℝ[n, num_scalars], w: ℝ[num_scalars, 1]): ℝ[n, 1]:
       return hidden @ w / sqrt(num_scalars)


The scale and shift of every species are loaded from the model and applied to the node energies:


.. code-block:: text

   shifts: ℝ[num_species, 1] = load_nequip_weights(3)
   scales: ℝ[num_species, 1] = load_nequip_weights(4)

   def scale_and_shift(node_energies: ℝ[n, 1], node_attrs: ℝ[n, s], scales: ℝ[s, 1], shifts: ℝ[s, 1]): ℝ[n, 1]:
       return node_energies * (node_attrs @ scales) + node_attrs @ shifts


Finally, we use the ZBL potential to add a repulsion between atoms that are very close to each other [ZBL1985]_.
The energy of an edge is the Coulomb repulsion between nuclei with charges :math:`Z_i` and :math:`Z_j`, multiplied by a screening function and the polynomial cutoff:

.. math::

   E_\mathrm{ZBL} = \sum_{(i,j)} \frac{1}{2}\, \frac{14.399645\, Z_i Z_j}{r_{ij}}\, \phi\!\left(\frac{(Z_i^{0.23} + Z_j^{0.23})\, r_{ij}}{0.4685}\right) f_\mathrm{cut}\!\left(\frac{r_{ij}}{r_\mathrm{max}}\right)

where the screening function is :math:`\phi(x) = 0.02817\, e^{-0.20162 x} + 0.28022\, e^{-0.40290 x} + 0.50986\, e^{-0.94229 x} + 0.18175\, e^{-3.19980 x}`.

.. code-block:: text

   z_column: ℝ[num_species, 1] = load_nequip_weights(19)

   def zbl_pair_energies(z_nodes: ℝ[n, 1], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], lengths: ℝ[e, 1]): ℝ[e, 1]:
       zi: ℝ[e, 1] = center_sel @ z_nodes
       zj: ℝ[e, 1] = neighbor_sel @ z_nodes
       x: ℝ[e, 1] = (zi ** 0.23 + zj ** 0.23) * lengths / 0.4685
       psi: ℝ[e, 1] = 0.02817 * exp(-0.20162 * x) + 0.28022 * exp(-0.40290 * x) + 0.50986 * exp(-0.94229 * x) + 0.18175 * exp(-3.19980 * x)
       return 0.5 * 14.399645 * zi * zj / lengths * psi * polynomial_cutoff(lengths / r_max)

Model Definition
----------------

We put the weights and functions together in a class.


.. code-block:: text

   class NequIP(w_embed: ℝ[num_species, num_embed], w_lin2_s_a: ℝ[num_embed, num_scalars + num_vectors], w_lin2_v_a: ℝ[num_embed, num_vectors],
                w_sc_b: ℝ[num_embed, num_scalars, num_scalars], w_readout: ℝ[num_scalars, 1], shifts: ℝ[num_species, 1]):
       def λ(positions: ℝ[n, 3], node_attrs: ℝ[n, num_species], edge_shifts: ℝ[e, 3], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], pool: ℝ[b, n]) -> ℝ[b, 1]:
           vectors: ℝ[e, 3] = edge_vectors(positions, edge_shifts, center_sel, neighbor_sel)
           lengths: ℝ[e, 1] = edge_lengths(vectors)
           edge_feats: ℝ[e, num_bessel], unit: ℝ[e, 3] = radial_embedding(lengths), Y1(vectors, lengths)
           h: ℝ[n, num_embed] = node_embedding(node_attrs, this.w_embed)
           s0: ℝ[n, num_embed] = linear_a(h) / sqrt(avg_num_neighbors)
           tp_weights_a: ℝ[e, 2 * num_embed] = radial_mlp_a(edge_feats)
           agg_a: ℝ[4, n, num_embed] = conv_a(s0, center_sel, neighbor_sel, tp_weights_a, unit)
           f0: ℝ[n, num_scalars], f1: ℝ[3, n, num_vectors] = gate_scalars(agg_a, this.w_lin2_s_a), gate_vectors(agg_a, this.w_lin2_s_a, this.w_lin2_v_a)
           t0: ℝ[n, num_scalars], t1: ℝ[3, n, num_vectors] = linear_b_scalars(f0), linear_b_vectors(f1)
           tp_weights_b: ℝ[e, num_scalars + num_vectors] = radial_mlp_b(edge_feats)
           agg_b: ℝ[n, num_scalars + num_vectors] = conv_b(t0, t1, center_sel, neighbor_sel, tp_weights_b, unit)
           out: ℝ[n, num_scalars] = linear_out(agg_b) + self_connection(f0, h, this.w_sc_b)
           hidden: ℝ[n, num_scalars] = silu(out)
           node_energies: ℝ[n, 1] = readout(hidden, this.w_readout)
           atom_energies: ℝ[n, 1] = scale_and_shift(node_energies, node_attrs, scales, this.shifts)
           pair_energies: ℝ[e, 1] = zbl_pair_energies(node_attrs @ z_column, center_sel, neighbor_sel, lengths)
           return pool @ (atom_energies + center_selᵀ @ pair_energies)

Predicting Energy and Forces on a Crystal
-----------------------------------------

We create the model with the pretrained weights and compute the energy and forces of the NaCl crystal. We first build the edges with ``neighbor_search`` using 5 x 5 x 5 periodic images. The forces are the negative gradient of the energy with respect to the positions, which we get with ``∇``:

.. math::

   \mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{x}_i}

.. code-block:: text

   crystal_edges: ℝ[m, 5] = neighbor_search(crystal_positions, crystal_cell, r_max, 5)
   crystal_attrs: ℝ[num_crystal_atoms, num_species] = one_hot(crystal_numbers, z_table)
   crystal_center_sel: ℝ[m, num_crystal_atoms] = edge_selector(crystal_edges, 0, num_crystal_atoms)
   crystal_neighbor_sel: ℝ[m, num_crystal_atoms] = edge_selector(crystal_edges, 1, num_crystal_atoms)
   crystal_pool: ℝ[1, num_crystal_atoms] = [[1.0, 1.0]]
   reference_energy: ℝ = -6.762415564745214
   reference_forces: ℝ[num_crystal_atoms, 3] = [[-0.13572571046112764, 0.0727003602951267, 0.057816490588266586], [0.1357257104611276, -0.07270036029512673, -0.0578164905882666]]

   model: NequIP = NequIP(w_embed, w_lin2_s_a, w_lin2_v_a, w_sc_b, w_readout, shifts)
   crystal_energies: ℝ[1, 1] = model(crystal_positions, crystal_attrs, crystal_edges[:, 2:5], crystal_center_sel, crystal_neighbor_sel, crystal_pool)
   crystal_energy: ℝ = crystal_energies[0, 0]
   crystal_forces: ℝ[num_crystal_atoms, 3] = -∇(crystal_energy, crystal_positions)
   print(crystal_energy)
   print(reference_energy)
   print(crystal_forces)
   print(reference_forces)

Output:

.. code-block:: text

   -6.762414932250977
   -6.762415564745214
   [[-0.13572531938552856, 0.07270053774118423, 0.057816267013549805], [0.13572531938552856, -0.07270054519176483, -0.0578162744641304]]
   [[-0.13572571046112764, 0.0727003602951267, 0.057816490588266586], [0.1357257104611276, -0.07270036029512673, -0.0578164905882666]]



Fine-Tuning on rMD17
--------------------

The pretrained model was trained on periodic crystals, with energies and forces from plane-wave DFT (PBE).
Ethanol is an isolated organic molecule computed with ORCA and Gaussian basis functions (PBE/def2-SVP), so we cannot expect the pretrained model to give accurate forces.
The molecule is also outside the data that the model was trained on. Fine-tuning adapts the model to the new data without training it from scratch.

What to Train
~~~~~~~~~~~~~

We fine-tune in two stages:

1. **Energy offset.** Different codes and basis sets give total energies that differ by a large constant per atom. We shift the energy of every species by the same amount so that the mean model energy on the training structures matches the mean reference energy. This is a closed-form regression and needs no gradient steps.
2. **Combined loss.** We train the readout weights and the per-species shifts with a loss that combines the energies and the forces.

Data
~~~~

We load 10,000 training structures and 2,000 test structures, randomly chosen from the 100,000 ethanol structures.

.. code-block:: text

   num_train: ℕ = 10000
   num_test: ℕ = 2000
   batch_size: ℕ = 20
   molecule_size: ℕ = 9
   ethanol_numbers: ℝ[molecule_size] = load_rmd17(0)
   train_positions: ℝ[num_train * molecule_size, 3] = load_rmd17(1)
   train_energies: ℝ[num_train] = load_rmd17(2)
   train_forces: ℝ[num_train * molecule_size, 3] = load_rmd17(3)
   test_positions: ℝ[num_test * molecule_size, 3] = load_rmd17(4)
   test_energies: ℝ[num_test] = load_rmd17(5)
   test_forces: ℝ[num_test * molecule_size, 3] = load_rmd17(6)
   molecule_cell: ℝ[3, 3] = zeros(3, 3)
   energy_weight: ℝ = 1.0
   force_weight: ℝ = 1.0


We process the structures in batches of ``batch_size = 20``.

.. code-block:: text

   def block_diagonal(single: ℝ[e, n], copies: ℕ): ℝ[copies * e, copies * n]:
       blocks: ℝ[copies * e, copies * n] = zeros(copies * e, copies * n)
       for copy:ℕ(copies):
           blocks[copy * e:(copy + 1) * e, copy * n:(copy + 1) * n] = single
       return blocks

   def stack_rows(single: ℝ[e, c], copies: ℕ): ℝ[copies * e, c]:
       stacked: ℝ[copies * e, c] = zeros(copies * e, c)
       for copy:ℕ(copies):
           stacked[copy * e:(copy + 1) * e] = single
       return stacked

   def batch_pool(copies: ℕ, num_atoms: ℕ): ℝ[copies, copies * num_atoms]:
       pool: ℝ[copies, copies * num_atoms] = zeros(copies, copies * num_atoms)
       for copy:ℕ(copies):
           pool[copy, copy * num_atoms:(copy + 1) * num_atoms] = 1.0
       return pool

   ethanol_edges: ℝ[m, 5] = neighbor_search(train_positions[0:molecule_size], molecule_cell, r_max, 1)
   ethanol_attrs: ℝ[molecule_size, num_species] = one_hot(ethanol_numbers, z_table)
   ethanol_center_sel: ℝ[m, molecule_size] = edge_selector(ethanol_edges, 0, molecule_size)
   ethanol_neighbor_sel: ℝ[m, molecule_size] = edge_selector(ethanol_edges, 1, molecule_size)
   batch_attrs: ℝ[m, num_species] = stack_rows(ethanol_attrs, batch_size)
   batch_shifts: ℝ[m, 3] = stack_rows(ethanol_edges[:, 2:5], batch_size)
   batch_center_sel: ℝ[m, k] = block_diagonal(ethanol_center_sel, batch_size)
   batch_neighbor_sel: ℝ[m, k] = block_diagonal(ethanol_neighbor_sel, batch_size)
   batch_pool_matrix: ℝ[b, m] = batch_pool(batch_size, molecule_size)

The Loss
~~~~~~~~

For a structure with :math:`N` atoms, the loss is

.. math::

   \mathcal{L} = \lambda_E \left( \frac{E_\mathrm{pred} - E_\mathrm{ref}}{N} \right)^2 + \lambda_F \frac{1}{3N} \sum_{i=1}^{N} \left\| \mathbf{F}_i^\mathrm{pred} - \mathbf{F}_i^\mathrm{ref} \right\|^2

The energy error is divided by the number of atoms, so the size of the molecule does not affect the loss. The loss weights :math:`\lambda_E` and :math:`\lambda_F` (``energy_weight`` and ``force_weight`` above) are both 1. The loss of a batch is the mean of the losses of its structures.

The predicted forces are not an output of the network. They are :math:`\mathbf{F}^\mathrm{pred} = -\nabla_{\mathbf{x}} E_\mathrm{pred}`. To train on them, we need the gradient of the loss with respect to the weights :math:`\theta`, so we differentiate the force:

.. math::

   \frac{\partial \mathcal{L}}{\partial \theta} \ni \frac{\partial \mathbf{F}^\mathrm{pred}}{\partial \theta} = -\frac{\partial}{\partial \theta} \frac{\partial E_\mathrm{pred}}{\partial \mathbf{x}}

.. code-block:: text

       def fit_energy_offset() -> ℝ:
           total: ℝ = 0.0
           for batch:ℕ(num_train / batch_size):
               first: ℕ = batch * batch_size
               energy: ℝ[batch_size, 1] = this(train_positions[first * molecule_size:(first + batch_size) * molecule_size], batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
               total = total + detach(∑(energy[:, 0]) - ∑(train_energies[first:first + batch_size]))
           δ: ℝ = total / (num_train * molecule_size)
           this.shifts = this.shifts - δ
           return δ
       def batch_loss(positions: ℝ[n, 3], energies_ref: ℝ[b], forces_ref: ℝ[n, 3]) -> ℝ:
           energy: ℝ[b, 1] = this(positions, batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
           total: ℝ = ∑(energy[:, 0])
           forces: ℝ[n, 3] = -∇(total, positions)
           energy_error: ℝ[b] = (energy[:, 0] - energies_ref) / molecule_size
           force_error: ℝ[n, 3] = forces - forces_ref
           return energy_weight * ∑(energy_error * energy_error) / batch_size + force_weight * ∑(force_error * force_error) / (3.0 * molecule_size * batch_size)
       def train(epochs: ℕ, lr: ℝ) -> ℝ:
           loss: ℝ = 0.0
           for epoch:ℕ(epochs):
               for batch:ℕ(num_train / batch_size):
                   first: ℕ = batch * batch_size
                   positions_i: ℝ[n, 3], forces_i: ℝ[n, 3] = train_positions[first * molecule_size:(first + batch_size) * molecule_size], train_forces[first * molecule_size:(first + batch_size) * molecule_size]
                   loss = this.batch_loss(positions_i, train_energies[first:first + batch_size], forces_i)
                   learnable_grads: ℝ[m] = ∇(loss, this.learnable_params)
                   this.update_params(lr, learnable_grads)
               print(loss)
           return loss
       def update_params(lr: ℝ, learnable_grads: ℝ[m]):
           this.w_readout = this.w_readout - lr * learnable_grads[4]
           this.shifts = this.shifts - lr * learnable_grads[5]


Evaluating the Model
~~~~~~~~~~~~~~~~~~~~

For rMD17, we measure the mean absolute error of the energy (in :math:`\mathrm{meV}`) and of the forces (in :math:`\mathrm{meV}/\mathrm{Å}`) over the test structures, one batch at a time.


.. code-block:: text

       def energy_mae(unit: ℝ) -> ℝ:
           total: ℝ = 0.0
           for batch:ℕ(num_test / batch_size):
               first: ℕ = batch * batch_size
               energy: ℝ[batch_size, 1] = this(test_positions[first * molecule_size:(first + batch_size) * molecule_size], batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
               total = total + detach(∑(abs(energy[:, 0] - test_energies[first:first + batch_size])))
           return unit * total / num_test
       def test_force_error(positions: ℝ[n, 3], forces_ref: ℝ[n, 3]) -> ℝ:
           energy: ℝ[b, 1] = this(positions, batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
           total: ℝ = ∑(energy[:, 0])
           forces: ℝ[n, 3] = -∇(total, positions)
           return ∑(abs(forces - forces_ref))
       def force_mae(unit: ℝ) -> ℝ:
           total: ℝ = 0.0
           for batch:ℕ(num_test / batch_size):
               first: ℕ = batch * batch_size
               positions_i: ℝ[n, 3], forces_i: ℝ[n, 3] = test_positions[first * molecule_size:(first + batch_size) * molecule_size], test_forces[first * molecule_size:(first + batch_size) * molecule_size]
               error: ℝ = this.test_force_error(positions_i, forces_i)
               total = total + detach(error)
           return unit * total / (num_test * 3.0 * molecule_size)

Fine-Tuning
~~~~~~~~~~~

We first compute the errors of the pretrained model on the test structures, then fit the energy offset, and then train.


.. code-block:: text

   ev_to_mev: ℝ = 1000.0
   mae_before_e: ℝ = model.energy_mae(ev_to_mev)
   mae_before_f: ℝ = model.force_mae(ev_to_mev)
   print(mae_before_e)
   print(mae_before_f)
   δ: ℝ = model.fit_energy_offset()
   print(δ)
   print(model.energy_mae(ev_to_mev))
   print(model.force_mae(ev_to_mev))
   lr: ℝ = 0.001
   epochs: ℕ = 50
   final_loss: ℝ = model.train(epochs, lr)
   print(final_loss)
   print(model.energy_mae(ev_to_mev))
   print(model.force_mae(ev_to_mev))

Output:

.. code-block:: text

   46406.16015625
   283.97320556640625
   -5.156260967254639
   89.38863372802734
   283.97320556640625
   0.06610167771577835
   0.06411474198102951
   0.06300172954797745
   0.06224897503852844
   0.06166291609406471
   ...
   0.05391611531376839
   0.05382942035794258
   0.053744278848171234
   0.05366044119000435
   0.05357816815376282
   0.05357816815376282
   87.5956039428711
   168.7012939453125

The first two numbers are the errors of the pretrained model on the test structures. The energy offset removes most of the energy error, from about 46 eV to 89 meV, because the energies of rMD17 are relative to the mean of the training set. After fine-tuning, the force error drops from 284 to 169 meV/Å, about a 41% reduction, and the energy error changes only slightly, from 89.4 to 87.6 meV.

Full Code
---------

.. code-block:: text

   # NequIP-OAM-S: a pretrained equivariant potential, fine-tuned on molecules

   # The structure as a graph
   num_species: ℕ = 89
   z_table: ℝ[num_species] = load_nequip_weights(0)
   r_max: ℝ = load_nequip_weights(1)

   def one_hot(numbers: ℝ[n], table: ℝ[s]): ℝ[n, s]:
       encoding: ℝ[n, s] = zeros(n, s)
       for atom:ℕ(n):
           for species:ℕ(s):
               if numbers[atom] == table[species]:
                   encoding[atom, species] = 1.0
       return encoding

   def neighbor_search(positions: ℝ[n, 3], cell: ℝ[3, 3], cutoff: ℝ, images: ℕ): ℝ[m, 5]:
       offset: ℝ = (images - 1.0) / 2.0
       max_edges: ℕ = n * n * images * images * images
       edges: ℝ[max_edges, 5] = zeros(max_edges, 5)
       edge: ℕ = 0
       for center:ℕ(n):
           for neighbor:ℕ(n):
               for i:ℕ(images):
                   for j:ℕ(images):
                       for k:ℕ(images):
                           shift: ℝ[3] = (i - offset) * cell[0] + (j - offset) * cell[1] + (k - offset) * cell[2]
                           distance: ℝ = sqrt(∑((positions[neighbor] + shift - positions[center]) ** 2))
                           if distance > 0.0:
                               if distance < cutoff:
                                   edges[edge, 0] = center
                                   edges[edge, 1] = neighbor
                                   edges[edge, 2:5] = shift
                                   edge += 1
       return edges[0:edge]

   def edge_selector(edges: ℝ[e, 5], column: ℕ, num_atoms: ℕ): ℝ[e, num_atoms]:
       selector: ℝ[e, num_atoms] = zeros(e, num_atoms)
       for edge:ℕ(e):
           selector[edge, edges[edge, column]] = 1.0
       return selector

   def edge_vectors(positions: ℝ[n, 3], edge_shifts: ℝ[e, 3], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n]): ℝ[e, 3]:
       return neighbor_sel @ positions + edge_shifts - center_sel @ positions

   ones3: ℝ[3, 1] = exp(zeros(3, 1))

   def edge_lengths(vectors: ℝ[e, 3]): ℝ[e, 1]:
       return sqrt(vectors * vectors @ ones3)

   # Embeddings
   num_embed: ℕ = 32
   w_embed: ℝ[num_species, num_embed] = load_nequip_weights(5)

   def node_embedding(node_attrs: ℝ[n, s], w: ℝ[s, num_embed]): ℝ[n, num_embed]:
       return node_attrs @ w

   num_bessel: ℕ = 8
   p_env: ℝ = 5.0
   π: ℝ = 3.141592653589793

   def polynomial_cutoff(x: ℝ[e, 1]): ℝ[e, 1]:
       c: ℝ[e, 1] = (x + 1.0 - abs(x - 1.0)) / 2.0
       return 1.0 - (p_env + 1.0) * (p_env + 2.0) / 2.0 * c ** p_env + p_env * (p_env + 2.0) * c ** (p_env + 1.0) - p_env * (p_env + 1.0) / 2.0 * c ** (p_env + 2.0)

   bessel_weights: ℝ[1, num_bessel] = load_nequip_weights(18)
   ones_bessel: ℝ[1, num_bessel] = exp(zeros(1, num_bessel))

   def radial_embedding(lengths: ℝ[e, 1]): ℝ[e, num_bessel]:
       x: ℝ[e, 1] = lengths / r_max
       y: ℝ[e, num_bessel] = x @ bessel_weights
       scale: ℝ[e, num_bessel] = x @ ones_bessel
       envelope: ℝ[e, num_bessel] = polynomial_cutoff(x) @ ones_bessel
       return sin(π * y) / (π * scale) * envelope * 2.0 * π / (r_max * r_max)

   ones1x3: ℝ[1, 3] = exp(zeros(1, 3))

   def Y1(vectors: ℝ[e, 3], lengths: ℝ[e, 1]): ℝ[e, 3]:
       return sqrt(3.0) * vectors / (lengths @ ones1x3)

   # Interaction blocks
   avg_num_neighbors: ℝ = load_nequip_weights(2)
   num_scalars: ℕ = 128
   num_vectors: ℕ = 64
   radial_hidden: ℕ = 128

   silu_norm: ℝ = 1.679176792

   def silu(x: ℝ[e, h]): ℝ[e, h]:
       return silu_norm * x / (1.0 + exp(-x))

   w_rad1_a: ℝ[num_bessel, radial_hidden] = load_nequip_weights(7)
   w_rad2_a: ℝ[radial_hidden, 2 * num_embed] = load_nequip_weights(8)
   w_rad1_b: ℝ[num_bessel, radial_hidden] = load_nequip_weights(13)
   w_rad2_b: ℝ[radial_hidden, num_scalars + num_vectors] = load_nequip_weights(14)

   class MLP(w1: ℝ[input_dim, hidden_dim], w2: ℝ[hidden_dim, output_dim]):
       def λ(x: ℝ[n, input_dim]) -> ℝ[n, output_dim]:
           hidden: ℝ[n, hidden_dim] = x @ this.w1 / sqrt(input_dim)
           return hidden / (1.0 + exp(-hidden)) @ this.w2 * sqrt(2.0 / hidden_dim)

   radial_mlp_a: MLP = MLP(w_rad1_a, w_rad2_a)
   radial_mlp_b: MLP = MLP(w_rad1_b, w_rad2_b)

   class Linear(w: ℝ[input_dim, output_dim]):
       def λ(x: ℝ[n, input_dim]) -> ℝ[n, output_dim]:
           return x @ this.w / sqrt(input_dim)

   w_lin1_a: ℝ[num_embed, num_embed] = load_nequip_weights(6)
   linear_a: Linear = Linear(w_lin1_a)

   ones_embed: ℝ[1, num_embed] = exp(zeros(1, num_embed))

   def conv_a(s: ℝ[n, num_embed], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], tp_weights: ℝ[e, 2 * num_embed], unit: ℝ[e, 3]): ℝ[4, n, num_embed]:
       agg: ℝ[4, n, num_embed] = zeros(4, n, num_embed)
       gathered: ℝ[e, num_embed] = neighbor_sel @ s
       agg[0] = center_selᵀ @ (gathered * tp_weights[:, 0:num_embed])
       for m:ℕ(3):
           agg[1 + m] = center_selᵀ @ (gathered * tp_weights[:, num_embed:2 * num_embed] * (unit[:, m:m + 1] @ ones_embed))
       return agg

   w_lin2_s_a: ℝ[num_embed, num_scalars + num_vectors] = load_nequip_weights(9)
   w_lin2_v_a: ℝ[num_embed, num_vectors] = load_nequip_weights(10)

   def gate_scalars(agg: ℝ[4, n, num_embed], w2s: ℝ[num_embed, num_scalars + num_vectors]): ℝ[n, num_scalars]:
       return silu(agg[0] @ w2s[:, 0:num_scalars] / sqrt(num_embed))

   def gate_vectors(agg: ℝ[4, n, num_embed], w2s: ℝ[num_embed, num_scalars + num_vectors], w2v: ℝ[num_embed, num_vectors]): ℝ[3, n, num_vectors]:
       gates: ℝ[n, num_vectors] = silu(agg[0] @ w2s[:, num_scalars:num_scalars + num_vectors] / sqrt(num_embed))
       vec: ℝ[3, n, num_vectors] = zeros(3, n, num_vectors)
       for m:ℕ(3):
           vec[m] = agg[1 + m] @ w2v / sqrt(num_embed) * gates
       return vec

   w_lin1_s_b: ℝ[num_scalars, num_scalars] = load_nequip_weights(11)
   w_lin1_v_b: ℝ[num_vectors, num_vectors] = load_nequip_weights(12)
   linear_b_s: Linear = Linear(w_lin1_s_b)
   linear_b_v: Linear = Linear(w_lin1_v_b)

   def linear_b_scalars(f0: ℝ[n, num_scalars]): ℝ[n, num_scalars]:
       return linear_b_s(f0) / sqrt(avg_num_neighbors)

   def linear_b_vectors(f1: ℝ[3, n, num_vectors]): ℝ[3, n, num_vectors]:
       out: ℝ[3, n, num_vectors] = zeros(3, n, num_vectors)
       for m:ℕ(3):
           out[m] = linear_b_v(f1[m]) / sqrt(avg_num_neighbors)
       return out

   ones_vectors: ℝ[1, num_vectors] = exp(zeros(1, num_vectors))

   def conv_b(s0: ℝ[n, num_scalars], s1: ℝ[3, n, num_vectors], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], tp_weights: ℝ[e, num_scalars + num_vectors], unit: ℝ[e, 3]): ℝ[n, num_scalars + num_vectors]:
       dot: ℝ[e, num_vectors] = zeros(e, num_vectors)
       for m:ℕ(3):
           dot = dot + neighbor_sel @ s1[m] * (unit[:, m:m + 1] @ ones_vectors)
       agg: ℝ[n, num_scalars + num_vectors] = zeros(n, num_scalars + num_vectors)
       agg[:, 0:num_scalars] = center_selᵀ @ (neighbor_sel @ s0 * tp_weights[:, 0:num_scalars])
       agg[:, num_scalars:num_scalars + num_vectors] = center_selᵀ @ (dot / sqrt(3.0) * tp_weights[:, num_scalars:num_scalars + num_vectors])
       return agg

   w_lin2_b: ℝ[num_scalars + num_vectors, num_scalars] = load_nequip_weights(15)
   linear_out: Linear = Linear(w_lin2_b)

   w_sc_b: ℝ[num_embed, num_scalars, num_scalars] = load_nequip_weights(16)

   ones_scalars: ℝ[1, num_scalars] = exp(zeros(1, num_scalars))

   def self_connection(f0: ℝ[n, num_scalars], h: ℝ[n, num_embed], w: ℝ[num_embed, num_scalars, num_scalars]): ℝ[n, num_scalars]:
       sc: ℝ[n, num_scalars] = zeros(n, num_scalars)
       for v:ℕ(num_embed):
           sc = sc + (h[:, v:v + 1] @ ones_scalars) * (f0 @ w[v]) / sqrt(num_scalars * num_embed)
       return sc

   # Readout, per-species scale and shift, and the ZBL core repulsion
   w_readout: ℝ[num_scalars, 1] = load_nequip_weights(17)

   def readout(hidden: ℝ[n, num_scalars], w: ℝ[num_scalars, 1]): ℝ[n, 1]:
       return hidden @ w / sqrt(num_scalars)

   z_column: ℝ[num_species, 1] = load_nequip_weights(19)

   def zbl_pair_energies(z_nodes: ℝ[n, 1], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], lengths: ℝ[e, 1]): ℝ[e, 1]:
       zi: ℝ[e, 1] = center_sel @ z_nodes
       zj: ℝ[e, 1] = neighbor_sel @ z_nodes
       x: ℝ[e, 1] = (zi ** 0.23 + zj ** 0.23) * lengths / 0.4685
       psi: ℝ[e, 1] = 0.02817 * exp(-0.20162 * x) + 0.28022 * exp(-0.40290 * x) + 0.50986 * exp(-0.94229 * x) + 0.18175 * exp(-3.19980 * x)
       return 0.5 * 14.399645 * zi * zj / lengths * psi * polynomial_cutoff(lengths / r_max)

   shifts: ℝ[num_species, 1] = load_nequip_weights(3)
   scales: ℝ[num_species, 1] = load_nequip_weights(4)

   def scale_and_shift(node_energies: ℝ[n, 1], node_attrs: ℝ[n, s], scales: ℝ[s, 1], shifts: ℝ[s, 1]): ℝ[n, 1]:
       return node_energies * (node_attrs @ scales) + node_attrs @ shifts

   # Dataset: rMD17 ethanol (energies in eV relative to the mean training energy, forces in eV/Å)
   num_train: ℕ = 10000
   num_test: ℕ = 2000
   batch_size: ℕ = 20
   molecule_size: ℕ = 9
   ethanol_numbers: ℝ[molecule_size] = load_rmd17(0)
   train_positions: ℝ[num_train * molecule_size, 3] = load_rmd17(1)
   train_energies: ℝ[num_train] = load_rmd17(2)
   train_forces: ℝ[num_train * molecule_size, 3] = load_rmd17(3)
   test_positions: ℝ[num_test * molecule_size, 3] = load_rmd17(4)
   test_energies: ℝ[num_test] = load_rmd17(5)
   test_forces: ℝ[num_test * molecule_size, 3] = load_rmd17(6)
   molecule_cell: ℝ[3, 3] = zeros(3, 3)
   energy_weight: ℝ = 1.0
   force_weight: ℝ = 1.0


   def block_diagonal(single: ℝ[e, n], copies: ℕ): ℝ[copies * e, copies * n]:
       blocks: ℝ[copies * e, copies * n] = zeros(copies * e, copies * n)
       for copy:ℕ(copies):
           blocks[copy * e:(copy + 1) * e, copy * n:(copy + 1) * n] = single
       return blocks

   def stack_rows(single: ℝ[e, c], copies: ℕ): ℝ[copies * e, c]:
       stacked: ℝ[copies * e, c] = zeros(copies * e, c)
       for copy:ℕ(copies):
           stacked[copy * e:(copy + 1) * e] = single
       return stacked

   def batch_pool(copies: ℕ, num_atoms: ℕ): ℝ[copies, copies * num_atoms]:
       pool: ℝ[copies, copies * num_atoms] = zeros(copies, copies * num_atoms)
       for copy:ℕ(copies):
           pool[copy, copy * num_atoms:(copy + 1) * num_atoms] = 1.0
       return pool

   ethanol_edges: ℝ[m, 5] = neighbor_search(train_positions[0:molecule_size], molecule_cell, r_max, 1)
   ethanol_attrs: ℝ[molecule_size, num_species] = one_hot(ethanol_numbers, z_table)
   ethanol_center_sel: ℝ[m, molecule_size] = edge_selector(ethanol_edges, 0, molecule_size)
   ethanol_neighbor_sel: ℝ[m, molecule_size] = edge_selector(ethanol_edges, 1, molecule_size)
   batch_attrs: ℝ[m, num_species] = stack_rows(ethanol_attrs, batch_size)
   batch_shifts: ℝ[m, 3] = stack_rows(ethanol_edges[:, 2:5], batch_size)
   batch_center_sel: ℝ[m, k] = block_diagonal(ethanol_center_sel, batch_size)
   batch_neighbor_sel: ℝ[m, k] = block_diagonal(ethanol_neighbor_sel, batch_size)
   batch_pool_matrix: ℝ[b, m] = batch_pool(batch_size, molecule_size)

   # Model definition
   class NequIP(w_embed: ℝ[num_species, num_embed], w_lin2_s_a: ℝ[num_embed, num_scalars + num_vectors], w_lin2_v_a: ℝ[num_embed, num_vectors],
                w_sc_b: ℝ[num_embed, num_scalars, num_scalars], w_readout: ℝ[num_scalars, 1], shifts: ℝ[num_species, 1]):
       def λ(positions: ℝ[n, 3], node_attrs: ℝ[n, num_species], edge_shifts: ℝ[e, 3], center_sel: ℝ[e, n], neighbor_sel: ℝ[e, n], pool: ℝ[b, n]) -> ℝ[b, 1]:
           vectors: ℝ[e, 3] = edge_vectors(positions, edge_shifts, center_sel, neighbor_sel)
           lengths: ℝ[e, 1] = edge_lengths(vectors)
           edge_feats: ℝ[e, num_bessel], unit: ℝ[e, 3] = radial_embedding(lengths), Y1(vectors, lengths)
           h: ℝ[n, num_embed] = node_embedding(node_attrs, this.w_embed)
           s0: ℝ[n, num_embed] = linear_a(h) / sqrt(avg_num_neighbors)
           tp_weights_a: ℝ[e, 2 * num_embed] = radial_mlp_a(edge_feats)
           agg_a: ℝ[4, n, num_embed] = conv_a(s0, center_sel, neighbor_sel, tp_weights_a, unit)
           f0: ℝ[n, num_scalars], f1: ℝ[3, n, num_vectors] = gate_scalars(agg_a, this.w_lin2_s_a), gate_vectors(agg_a, this.w_lin2_s_a, this.w_lin2_v_a)
           t0: ℝ[n, num_scalars], t1: ℝ[3, n, num_vectors] = linear_b_scalars(f0), linear_b_vectors(f1)
           tp_weights_b: ℝ[e, num_scalars + num_vectors] = radial_mlp_b(edge_feats)
           agg_b: ℝ[n, num_scalars + num_vectors] = conv_b(t0, t1, center_sel, neighbor_sel, tp_weights_b, unit)
           out: ℝ[n, num_scalars] = linear_out(agg_b) + self_connection(f0, h, this.w_sc_b)
           hidden: ℝ[n, num_scalars] = silu(out)
           node_energies: ℝ[n, 1] = readout(hidden, this.w_readout)
           atom_energies: ℝ[n, 1] = scale_and_shift(node_energies, node_attrs, scales, this.shifts)
           pair_energies: ℝ[e, 1] = zbl_pair_energies(node_attrs @ z_column, center_sel, neighbor_sel, lengths)
           return pool @ (atom_energies + center_selᵀ @ pair_energies)
       def fit_energy_offset() -> ℝ:
           total: ℝ = 0.0
           for batch:ℕ(num_train / batch_size):
               first: ℕ = batch * batch_size
               energy: ℝ[batch_size, 1] = this(train_positions[first * molecule_size:(first + batch_size) * molecule_size], batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
               total = total + detach(∑(energy[:, 0]) - ∑(train_energies[first:first + batch_size]))
           δ: ℝ = total / (num_train * molecule_size)
           this.shifts = this.shifts - δ
           return δ
       def batch_loss(positions: ℝ[n, 3], energies_ref: ℝ[b], forces_ref: ℝ[n, 3]) -> ℝ:
           energy: ℝ[b, 1] = this(positions, batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
           total: ℝ = ∑(energy[:, 0])
           forces: ℝ[n, 3] = -∇(total, positions)
           energy_error: ℝ[b] = (energy[:, 0] - energies_ref) / molecule_size
           force_error: ℝ[n, 3] = forces - forces_ref
           return energy_weight * ∑(energy_error * energy_error) / batch_size + force_weight * ∑(force_error * force_error) / (3.0 * molecule_size * batch_size)
       def train(epochs: ℕ, lr: ℝ) -> ℝ:
           loss: ℝ = 0.0
           for epoch:ℕ(epochs):
               for batch:ℕ(num_train / batch_size):
                   first: ℕ = batch * batch_size
                   positions_i: ℝ[n, 3], forces_i: ℝ[n, 3] = train_positions[first * molecule_size:(first + batch_size) * molecule_size], train_forces[first * molecule_size:(first + batch_size) * molecule_size]
                   loss = this.batch_loss(positions_i, train_energies[first:first + batch_size], forces_i)
                   learnable_grads: ℝ[m] = ∇(loss, this.learnable_params)
                   this.update_params(lr, learnable_grads)
               print(loss)
           return loss
       def update_params(lr: ℝ, learnable_grads: ℝ[m]):
           this.w_readout = this.w_readout - lr * learnable_grads[4]
           this.shifts = this.shifts - lr * learnable_grads[5]
       def energy_mae(unit: ℝ) -> ℝ:
           total: ℝ = 0.0
           for batch:ℕ(num_test / batch_size):
               first: ℕ = batch * batch_size
               energy: ℝ[batch_size, 1] = this(test_positions[first * molecule_size:(first + batch_size) * molecule_size], batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
               total = total + detach(∑(abs(energy[:, 0] - test_energies[first:first + batch_size])))
           return unit * total / num_test
       def test_force_error(positions: ℝ[n, 3], forces_ref: ℝ[n, 3]) -> ℝ:
           energy: ℝ[b, 1] = this(positions, batch_attrs, batch_shifts, batch_center_sel, batch_neighbor_sel, batch_pool_matrix)
           total: ℝ = ∑(energy[:, 0])
           forces: ℝ[n, 3] = -∇(total, positions)
           return ∑(abs(forces - forces_ref))
       def force_mae(unit: ℝ) -> ℝ:
           total: ℝ = 0.0
           for batch:ℕ(num_test / batch_size):
               first: ℕ = batch * batch_size
               positions_i: ℝ[n, 3], forces_i: ℝ[n, 3] = test_positions[first * molecule_size:(first + batch_size) * molecule_size], test_forces[first * molecule_size:(first + batch_size) * molecule_size]
               error: ℝ = this.test_force_error(positions_i, forces_i)
               total = total + detach(error)
           return unit * total / (num_test * 3.0 * molecule_size)

   # Pretrained inference on a crystal
   num_crystal_atoms: ℕ = 2
   crystal_positions: ℝ[num_crystal_atoms, 3] = [[0.05, -0.03, 0.02], [2.78, 2.84, 2.88]]
   crystal_numbers: ℝ[num_crystal_atoms] = [11.0, 17.0]
   crystal_cell: ℝ[3, 3] = [[0.0, 2.82, 2.82], [2.82, 0.0, 2.82], [2.82, 2.82, 0.0]]
   crystal_edges: ℝ[m, 5] = neighbor_search(crystal_positions, crystal_cell, r_max, 5)
   crystal_attrs: ℝ[num_crystal_atoms, num_species] = one_hot(crystal_numbers, z_table)
   crystal_center_sel: ℝ[m, num_crystal_atoms] = edge_selector(crystal_edges, 0, num_crystal_atoms)
   crystal_neighbor_sel: ℝ[m, num_crystal_atoms] = edge_selector(crystal_edges, 1, num_crystal_atoms)
   crystal_pool: ℝ[1, num_crystal_atoms] = [[1.0, 1.0]]
   reference_energy: ℝ = -6.762415564745214
   reference_forces: ℝ[num_crystal_atoms, 3] = [[-0.13572571046112764, 0.0727003602951267, 0.057816490588266586], [0.1357257104611276, -0.07270036029512673, -0.0578164905882666]]

   model: NequIP = NequIP(w_embed, w_lin2_s_a, w_lin2_v_a, w_sc_b, w_readout, shifts)
   crystal_energies: ℝ[1, 1] = model(crystal_positions, crystal_attrs, crystal_edges[:, 2:5], crystal_center_sel, crystal_neighbor_sel, crystal_pool)
   crystal_energy: ℝ = crystal_energies[0, 0]
   crystal_forces: ℝ[num_crystal_atoms, 3] = -∇(crystal_energy, crystal_positions)
   print(crystal_energy)
   print(reference_energy)
   print(crystal_forces)
   print(reference_forces)

   # Fine-tuning on rMD17 ethanol
   ev_to_mev: ℝ = 1000.0
   mae_before_e: ℝ = model.energy_mae(ev_to_mev)
   mae_before_f: ℝ = model.force_mae(ev_to_mev)
   print(mae_before_e)
   print(mae_before_f)
   δ: ℝ = model.fit_energy_offset()
   print(δ)
   print(model.energy_mae(ev_to_mev))
   print(model.force_mae(ev_to_mev))
   lr: ℝ = 0.001
   epochs: ℕ = 50
   final_loss: ℝ = model.train(epochs, lr)
   print(final_loss)
   print(model.energy_mae(ev_to_mev))
   print(model.force_mae(ev_to_mev))

References
----------

.. [Batzner2022] Batzner, S., Musaelian, A., Sun, L., Geiger, M., Mailoa, J. P., Kornbluth, M., Molinari, N., Smidt, T. E., & Kozinsky, B. (2022). *E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials*. Nature Communications, 13, 2453. arXiv:2101.03164. https://arxiv.org/abs/2101.03164

.. [NequIPFM] Kavanagh, S. R., Tan, C. W., Wang, M., Descoteaux, M. L., de Miranda Nascimento, G., Unneberg, U., Zichi, L., Libbi, F., Rivano, N., Glover, A., Bharadwaj, V., Johansson, A., Witt, W. C., Musaelian, A., & Kozinsky, B. (2026). *Fast and Accurate Equivariant Foundation Models for Atomistic Simulation*. arXiv:2607.28461. https://arxiv.org/abs/2607.28461. Model weights: Kavanagh, S. R., & MIR Group (2026). *NequIP & Allegro Foundation Potentials*, version 0.1a, Zenodo. https://doi.org/10.5281/zenodo.18775904. NequIP-OAM-S: https://www.nequip.net/models/mir-group/NequIP-OAM-S:0.1

.. [rMD17] Christensen, A. S., & von Lilienfeld, O. A. (2020). *On the role of gradients for machine learning of molecular energies and forces*. Machine Learning: Science and Technology, 1, 045018. arXiv:2007.09593. https://arxiv.org/abs/2007.09593

.. [DimeNet] Gasteiger, J., Groß, J., & Günnemann, S. (2020). *Directional Message Passing for Molecular Graphs*. ICLR. arXiv:2003.03123. https://arxiv.org/abs/2003.03123

.. [ZBL1985] Ziegler, J. F., Biersack, J. P., & Littmark, U. (1985). *The Stopping and Range of Ions in Solids*. Pergamon Press.

.. [Geiger2022] Geiger, M., & Smidt, T. (2022). *e3nn: Euclidean Neural Networks*. arXiv:2207.09453. https://arxiv.org/abs/2207.09453

.. [Thomas2018TFN] Thomas, N., Smidt, T., Kearnes, S., Yang, L., Li, L., Kohlhoff, K., & Riley, P. (2018). *Tensor field networks: Rotation- and translation-equivariant neural networks for 3D point clouds*. arXiv:1802.08219. https://arxiv.org/abs/1802.08219

.. [Elfwing2018] Elfwing, S., Uchibe, E., & Doya, K. (2018). *Sigmoid-weighted linear units for neural network function approximation in reinforcement learning*. Neural Networks. https://doi.org/10.1016/j.neunet.2017.12.012. arXiv:1702.03118. https://arxiv.org/abs/1702.03118

.. [e3nnCourse] MolSSI AI. *e3nn-course: Equivariant Neural Networks for Molecules and Materials*. MIT License. https://github.com/molssi-ai/e3nn-course
