Examples
========

All examples files are under ``examples/`` directory. Run any of them with:

.. code-block:: bash

   physika examples/<name>.phyk

Add ``--print-ast`` or ``--print-code`` to inspect the generated AST or
PyTorch source.

----

Data Types
----------

Physika supports three core numeric types ℝ for Real number, ℤ for integer
and ℂ for complex number which can be used to declare scalar, arrays, tensors, etc.

Declaring variables
~~~~~~~~~~~~~~~~~~~~~

Every variable is declared with a type annotation. Each numeric type can be
written in several equivalent notations (Unicode, LaTeX, or plain ASCII), and
the lexer maps all of them to the same underlying type:

- Real (ℝ): ``ℝ``, ``\mathbb{R}``, ``\R`` or ``R``
- Integer (ℤ): ``ℤ``, ``\mathbb{Z}``, ``\Z`` or ``Z``
- Natural (ℕ): ``ℕ``, ``\mathbb{N}``, ``\N`` or ``N``
- Complex (ℂ): ``ℂ``, ``\mathbb{C}``
- list : ``list``
- string: ``string``

.. note::

   Complex has no single-letter ASCII form. ``C`` is treated as an ordinary
   identifier, so use ``ℂ``, or ``\mathbb{C}`` instead.

The example below declares both scalars and arrays for every type using each
of these notations.

.. literalinclude:: ../examples/example_declarations.phyk
   :language: text

Numeric: ℝ and ℤ
~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/example_numeric_types.phyk
   :language: text

Complex: ℂ
~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/example_complex.phyk
   :language: text

string
~~~~~~

.. literalinclude:: ../examples/example_strings.phyk
   :language: text

Arrays
~~~~~~

.. literalinclude:: ../examples/example_arrays.phyk
   :language: text

Matrices
~~~~~~~~

.. literalinclude:: ../examples/example_matrices.phyk
   :language: text

Tensors (contravariant / covariant)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/example_tensors.phyk
   :language: text

Dependent types
~~~~~~~~~~~~~~~~
.. literalinclude:: ../examples/dep_types.phyk
   :language: text

Matrix inverse
~~~~~~~~~~~~~~
.. literalinclude:: ../examples/matrix_inverse.phyk
   :language: text

Gauss-Jordan matrix inverse
~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. literalinclude:: ../examples/gauss_jordan_matrix_inverse.phyk
   :language: text

Dimensional analysis
~~~~~~~~~~~~~~~~~~~~
.. literalinclude:: ../examples/units_basic.phyk
   :language: text

Lists
~~~~~

.. literalinclude:: ../examples/example_lists.phyk

Tuple unpack
~~~~~~~~~~~~

.. literalinclude:: ../examples/tuple_unpack.phyk
   :language: text

----

Control Flow Operators & Differentiation
----------------------------------------

Conditionals
~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/if_else_contexts.phyk
   :language: text

Differentiable conditional
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/diff_ifelse.phyk
   :language: text

Differentiable sin / cos
~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/diff_functions.phyk
   :language: text

Threshold optimisation (gradient descent)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/diff_threshold.phyk
   :language: text

For loops and for-expressions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/for.phyk
   :language: text

Differentiable for loops
~~~~~~~~~~~~~~~~~~~~~~~~~

All loop forms are differentiable. ``grad()`` returns a gradient vector for
scalar-output functions and a full Jacobian matrix for vector-output functions.

.. literalinclude:: ../examples/diff_for.phyk
   :language: text

Factorial (recursive)
~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/factorial.phyk
   :language: text

----

Classes
-------

Physika classes
~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/physika_class.phyk
   :language: text

Neural network classes
~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/networks.phyk
   :language: text

Training a fully connected network
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/train_fully_connected.phyk
   :language: text

----

Physics Simulations
-------------------

.. note::
   The following three examples open a GUI window (matplotlib / PyVista).

Harmonic oscillator
~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/harmonic_oscillator.phyk
   :language: text

Simple pendulum (RK4)
~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/pendulum_rk4.phyk
   :language: text

Spring pendulum (RK4)
~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/spring_pendulum_rk4.phyk
   :language: text

Hamiltonian Neural Network (HNN)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. literalinclude:: ../examples/hnn.phyk
   :language: text

Symbolic support
----------------

Physika supports symbolic math via sympy, letting you declare ``Symbol``, ``Function``,
and ``Equation`` types and use built-ins like ``diff``, ``subs``, ``lambdify`` and 
``symbolic_solve`` to derive and solve expressions analytically.

.. note::

   Physika uses ``SymPy`` for symbolic computation.

Core concepts
~~~~~~~~~~~~~

- ``Symbol`` — symbolic variables used in expressions
- ``Function`` — symbolic functions of one or more variables
- ``Equation`` — mathematical relationships between expressions

Operations
~~~~~~~~~~
- ``diff(expr, var)`` — compute derivative w.r.t. a variable
- ``subs(expr, old, new)`` — substitute part of an expression 
- ``lambdify(expr, vars)`` — convert to a numerical function
- ``symbolic_solve(eq, var)`` — solve equations analytically

.. literalinclude:: ../examples/example_symbolic.phyk
   :language: text

Greek Letters and Scientifc Notation
------------------------------------

Physika treats Greek letters as valid symbols and variables, allowing you to write
physics and mathematics in a natural, notation-friendly style. Variables like
``α``, ``β``, ``μ``, ``σ``, ``λ`` and all standard Greek letters are supported.

Scientific notation is also supported natively — values like ``1e5``, ``2.5e-3``,
or ``6.674e-11`` are valid numeric literals.

.. literalinclude:: ../examples/greek_letter_and_scientific_notation.phyk
   :language: text


.. _superscript-examples:

Superscript notation
--------------------

.. literalinclude:: ../examples/superscript_notation.phyk
   :language: text


Import statements
-----------------

Physika supports importing functions, classes from other Physika modules.

.. literalinclude:: ../examples/example_import_statement.phyk
   :language: text


GPU support
-----------------

Physika supports GPU acceleration, The backend automatically detects and assigns the
approriate device (CPU or GPU) at runtime.

.. literalinclude:: ../examples/example_gpu_support.phyk
   :language: text
