Parameter Learning for simple ODE
=================================

In this tutorial we will learn how to learn a parameter of an ODE using
gradient descent in Physika. We will use a simple exponential decay equation
as our example.


The Equation
------------

We want to learn the following ODE:

.. math::

   \frac{dy}{dt} = -\theta y


Step 1: Define the ODE
----------------------

First we define the right hand side of the ODE as a function:

.. code-block:: text

    def f(y: ℝ, θ: ℝ): ℝ:
        return -θ * y

``f`` takes the current state ``y`` and parameter ``theta`` and returns
the derivative :math:`\frac{dy}{dt}`.


Step 2: Build the Solver
------------------------

Next we build a forward Euler solver that integrates the ODE over time:

.. code-block:: text

    timesteps: ℕ = 10
    Δt, y0: ℝ = 0.1, 1.0

    def solver(θ: ℝ, y0: ℝ, timesteps: ℕ, Δt: ℝ): ℝ[timesteps+1]:
        y_array: ℝ[1] = [y0]
        y: ℝ = y0
        for i:ℕ(timesteps):
            dy: ℝ = f(y, θ)
            y += Δt * dy
            y_array = append(y_array, y)
        return y_array

The solver starts from initial condition :math:`y_0 = 1.0` and steps forward
using:

.. math::

   y_{n+1} = y_n + \Delta t \cdot f(y_n, \theta)


Step 3: Generate Ground Truth Data
-----------------------------------

We pick a true value of :math:`\theta = 2.0` and generate the ground truth
trajectory:

.. code-block:: text

    true_θ: ℝ = 2.0
    y_true: ℝ[timesteps+1] = solver(true_θ, y0, timesteps, Δt)

This is the data we will try to recover by learning :math:`\theta`.


Step 4: Define the Loss
-----------------------

We use mean squared error (MSE) between predicted and true trajectories:

.. code-block:: text

    def calculate_loss(θ: ℝ, y0: ℝ, timesteps: ℕ, Δt: ℝ): ℝ:
        y_predicted: ℝ[timesteps+1] = solver(θ, y0, timesteps, Δt)
        L: ℝ = 0.0
        for i:ℕ(timesteps+1):
            L += (y_predicted[i] - y_true[i]) ** 2
        return L/timesteps+1

The loss measures how far our predicted trajectory is from the true one.
As :math:`\theta` approaches ``2.0``, the loss approaches ``0``.


Step 5: Train with Gradient Descent
-----------------------------------

We start with an initial guess of :math:`\theta = 1.0` and update it using
gradient descent:

.. code-block:: text

    θ: ℝ = 1.0
    lr: ℝ = 0.1
    epochs: ℝ = 1000

    for i:ℕ(epochs):
        l: ℝ = calculate_loss(θ, y0, timesteps, Δt)
        g: ℝ = ∇(l, θ)
        θ: ℝ = θ - lr * g

``grad(calculate_loss, theta)`` computes :math:`\frac{dL}{d\theta}`
automatically — Physika differentiates through the entire solver.


Step 6: Visualize Results
-------------------------

Finally we compare the predicted trajectory against ground truth:

.. code-block:: text

   y_predicted: ℝ[m] = solver(θ)
   plot_trajectories(y_true, y_predicted)

After training, ``theta`` should be close to ``2.0`` and the trajectories
should overlap.

.. note::
   ``plot_trajectories`` is not a built-in Physika function. To use it,
   add the following helper function to ``physika/runtime.py``:

   .. code-block:: python

      def plot_trajectories(y_true, y_predicted):
          import matplotlib.pyplot as plt

          plt.plot(y_true.detach().numpy(), label="true trajectory")
          plt.plot(y_predicted.detach().numpy(), "--", label="predicted trajectory")
          plt.legend()
          plt.show()

.. figure:: /_static/tutorial_files/output_ode_learn_parameter.png
   :alt: Learned ODE trajectory vs ground truth
   :align: center
   :width: 700px

   Comparison between ground truth and learned trajectory after training.


Full Code
---------

.. code-block:: text

    def append(u: ℝ[n], v: ℝ): ℝ[n+1]:
        return u + [v]

    # training code
    # dy/dt = -θy
    # here, θ is a parameter to learn

    def f(y: ℝ, θ: ℝ): ℝ:
        return -θ * y

    timesteps: ℕ = 10
    Δt, y0: ℝ = 0.1, 1.0

    def solver(θ: ℝ, y0: ℝ, timesteps: ℕ, Δt: ℝ): ℝ[timesteps+1]:
        y_array: ℝ[1] = [y0]
        y: ℝ = y0
        for i:ℕ(timesteps):
            dy: ℝ = f(y, θ)
            y += Δt * dy
            y_array = append(y_array, y)
        return y_array

    true_θ: ℝ = 2.0
    y_true: ℝ[timesteps+1] = solver(true_θ, y0, timesteps, Δt)


    def calculate_loss(θ: ℝ, y0: ℝ, timesteps: ℕ, Δt: ℝ): ℝ:
        y_predicted: ℝ[timesteps+1] = solver(θ, y0, timesteps, Δt)
        L: ℝ = 0.0
        for i:ℕ(timesteps+1):
            L += (y_predicted[i] - y_true[i]) ** 2
        return L/timesteps+1

    θ: ℝ = 1.0
    lr: ℝ = 0.1

    epochs: ℕ = 1000

    for i:ℕ(epochs):
        l: ℝ = calculate_loss(θ, y0, timesteps, Δt)
        g: ℝ = ∇(l, θ)
        θ: ℝ = θ - lr * g

    y_predicted: ℝ[timesteps+1] = solver(θ, y0, timesteps, Δt)
    plot_trajectories(y_true, y_predicted)
