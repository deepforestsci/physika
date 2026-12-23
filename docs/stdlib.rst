Standard Library
==========================

Physika provides standard library of reusable modules and utilities. The standard library
is located in the ``Physika/Std/`` directory.

Here is an example of how to import from the standard library:

.. code-block:: text

    from Std.linear_solvers import gaussian_solve



Linear solvers
---------------

The linear solvers module provides differentiable functions for solving linear systems.
The following functions are currently available:

* `Gaussian elimination method <https://github.com/deepforestsci/physika/blob/main/physika/Std/linear_solvers.phyk#L42>`_ 


Optimizers
---------------

The optimizers module holds update rules that tutorials would otherwise write for themselves.

* ``adam(α, g, m, v, t, lr)`` takes one `Adam <https://arxiv.org/abs/1412.6980>`_ step on a scalar parameter ``α`` with gradient ``g``. Start with ``m = 0.0``, ``v = 0.0`` and ``t = 1.0``, and pass the returned values back in on the next step. It returns ``[new parameter, new m, new v, t + 1]``.

.. code-block:: text

    from std.optimizers import adam
