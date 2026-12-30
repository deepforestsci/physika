The Kobayashi Model of Dendritic Growth
=======================================

In this tutorial we simulate two-dimensional dendritic crystal growth using the
phase-field model of Ryo Kobayashi [Kobayashi1993]_. When a pure liquid is cooled below its freezing point, solidification rarely
produces a smooth, flat front. Instead, tiny solid seeds grow into intricate,
branched crystals called *dendrites* — familiar from snowflakes and the
internal microstructure of cast metals.

Building forward from :doc:`allen_cahn`, we extend the isotropic phase-field framework with a
direction-dependent interfacial energy and a coupled temperature field that
tracks the release and diffusion of latent heat.

We begin with a brief introduction to the phase-field method and Kobayashi's
equations. We then solve the *forward* problem — growing a crystal from a small
round seed — and the *inverse* problem: recovering the anisotropy strength
:math:`\delta` from the final fields by differentiating through the entire
solver.


The Fundamentals of Phase Field
-------------------------------

The phase-field method is a thermodynamics-based approach used mostly to model
phase transformations and microstructure evolution in materials. It is a
*mesoscale* method: it works at length scales between the atomic scale and a
few micrometres, where individual atoms are not resolved but the interfaces
between grains or phases still matter.

The state of the system is described by one or more fields that vary
continuously in space and time. Such a field is called an *order parameter*,
and we will denote it by :math:`\phi`. It can be an abstract indicator of phase
(for example :math:`\phi = 1` in the solid, :math:`\phi = 0` in the liquid, and
:math:`0 < \phi < 1` inside the interface between them), or a measurable
quantity such as concentration. Its evolution is determined by the free energy
of the system, which decreases monotonically as the system relaxes.

There are two kinds of order parameter. A *conserved* one has a fixed total:
atoms can move around, but the overall concentration stays the same. A
*non-conserved* one has no such constraint, since a region can change from liquid
to solid without anything flowing in. Conserved fields follow the Cahn–Hilliard
equation and non-conserved fields follow the Allen–Cahn equation. Our phase field
is non-conserved.

The Free Energy
~~~~~~~~~~~~~~~

The free energy has a bulk part and a gradient part:

.. math::

   F[\phi] = \int_V \left[
   \underbrace{f(\phi)}_{\text{bulk}}
   + \underbrace{\frac{\varepsilon^2}{2}|\nabla\phi|^2}_{\text{gradient}}
   \right] dV,
   \qquad
   f(\phi) = W\phi^2(1 - \phi)^2.

Here :math:`f` is a double well with minima at the two phases, :math:`W` sets the
height of the barrier between them, and :math:`\varepsilon` sets the cost of
spatial variation. The bulk part favours a thin interface, because intermediate
values of :math:`\phi` are costly. The gradient part favours a wide one. The
interface settles at a width where the two balance.

Gradient Flow
~~~~~~~~~~~~~

For a non-conserved field, the simplest way to lower :math:`F` is to move
:math:`\phi` downhill at every point, at a rate :math:`L > 0`:

.. math::

   \frac{\partial \phi}{\partial t}
   = -L\,\frac{\delta F}{\delta \phi}
   = -L\left[\frac{\partial f}{\partial \phi} - \varepsilon^2\nabla^2\phi\right].

This is the Allen–Cahn equation. The Laplacian comes from integrating the
gradient part by parts, and periodic boundaries leave no boundary term. The free
energy can only decrease, since
:math:`dF/dt = -L\int_V (\delta F/\delta\phi)^2\,dV \le 0`.

.. note::

   In :math:`\delta F/\delta\phi` the symbol :math:`\delta` marks a functional
   derivative. Everywhere else on this page, :math:`\delta` is the anisotropy
   strength.

The Interface Profile
~~~~~~~~~~~~~~~~~~~~~

We need the shape of a flat interface to set up the seed later. In one dimension
at equilibrium, :math:`\varepsilon^2 \phi'' = \partial f/\partial\phi`.
Multiplying by :math:`\phi'` and integrating once gives

.. math::

   \frac{\varepsilon^2}{2}\left(\frac{d\phi}{dx}\right)^2 = f(\phi),

so the two parts of the free energy are equal at every point. Integrating again
gives the profile and its width :math:`\lambda`:

.. math::

   \phi(x) = \frac{1}{2}\left[1 + \tanh\!\left(\frac{x - x_0}{\lambda}\right)\right],
   \qquad
   \lambda = \varepsilon\sqrt{\frac{2}{W}},

where :math:`x_0` is the position of the interface. Integrating the free energy
across this profile gives the interface energy per unit area:

.. math::

   \gamma_{\mathrm{int}}
   = \sqrt{2}\,\varepsilon\int_0^1 \sqrt{f(\phi)}\,d\phi
   = \frac{\varepsilon\sqrt{2W}}{6}.

How the Interface Moves
~~~~~~~~~~~~~~~~~~~~~~~

Now make the :math:`\phi = 1` well deeper by a small amount :math:`\Delta g`, and
let the interface have curvature :math:`\kappa`, positive when the
:math:`\phi = 1` region is convex. If the interface is thin compared with its
radius of curvature, it keeps the profile above and moves with normal velocity

.. math::

   v = \frac{L\varepsilon^2}{\gamma_{\mathrm{int}}}
   \left(\Delta g - \gamma_{\mathrm{int}}\kappa\right).

The first term makes the :math:`\phi = 1` phase grow. The second makes curved
regions shrink, and small ones shrink fastest. A seed therefore only grows if it
is large enough, and we use this law below to choose its size.


Kobayashi's Model
-----------------

Kobayashi's model has two fields:

- :math:`p(x, y, t)` is the phase field, with :math:`p = 0` in the liquid and
  :math:`p = 1` in the solid
- :math:`T(x, y, t)` is the dimensionless temperature. The liquid starts at
  :math:`T = 0` and the melting temperature is :math:`T_e = 1`

Freezing releases latent heat, which has to diffuse away before the crystal can
grow further. This is Eq. (5) of Kobayashi (1993):

.. math::

   \frac{\partial T}{\partial t}
   = \nabla^2 T + K \frac{\partial p}{\partial t},

where :math:`K` is the dimensionless latent heat.

The Undercooling Drive
~~~~~~~~~~~~~~~~~~~~~~

The phase field uses the free energy above, with a double well that can be tilted
by a parameter :math:`m`:

.. math::

   \begin{aligned}
   f(p, m) &= \tfrac{1}{4}p^4
   - \left(\tfrac{1}{2} - \tfrac{1}{3}m\right)p^3
   + \left(\tfrac{1}{4} - \tfrac{1}{2}m\right)p^2, \\
   -\frac{\partial f}{\partial p} &= p(1 - p)\left(p - \tfrac{1}{2} + m\right).
   \end{aligned}

The solid well lies below the liquid well by :math:`m/6`, so the crystal grows
when :math:`m > 0` and melts when :math:`m < 0`. Kobayashi sets :math:`m` from the
local temperature:

.. math::

   m(T) = \frac{\alpha}{\pi}\arctan\bigl(\gamma(T_e - T)\bigr),

where :math:`\alpha` sets the strength of the drive and :math:`\gamma` how sharply
it responds to temperature. This :math:`\gamma` is not the interface energy
:math:`\gamma_{\mathrm{int}}`. Since :math:`\alpha < 1`, we always have
:math:`|m| < \tfrac{1}{2}`, which keeps both phases at least locally stable.

For constant :math:`\varepsilon`, gradient flow with relaxation time
:math:`\tau = 1/L` gives

.. math::

   \tau\frac{\partial p}{\partial t}
   = \varepsilon^2\nabla^2 p + p(1 - p)\left(p - \tfrac{1}{2} + m(T)\right).

With :math:`m = 0` this is the equation from :doc:`allen_cahn` in different units.
Substituting :math:`p = (1 + \eta)/2` and measuring time in units of
:math:`4\tau` recovers it, with interface parameter :math:`2\varepsilon`.

Physika has ``atan2`` but no ``arctan``, so we write :math:`\arctan(z)` as
``atan2(z, 1)``:

.. code-block:: text

    # m(T) = (α/π) arctan(γ (Te - T)), with arctan(z) written as atan2(z, 1).
    def undercooling_drive(T: ℝ[m, n], Te: ℝ, α: ℝ, γ: ℝ, π: ℝ): ℝ[m, n]:
        one: ℝ[m, n] = 0.0 * T + 1.0
        angle: ℝ[m, n] = atan2(γ * (Te - T), one)
        return (α / π) * angle

Anisotropy and the Gradient Flux
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To give the crystal preferred directions, :math:`\varepsilon` is made to depend on
the angle :math:`\theta` of the interface normal:

.. math::

   \varepsilon(\theta) = \bar{\varepsilon}\,
   \bigl(1 + \delta \cos(j(\theta - \theta_0))\bigr),
   \qquad
   \theta = \operatorname{atan2}(p_y, p_x),

where:

- :math:`p_x` and :math:`p_y` are the components of :math:`\nabla p`
- :math:`\bar{\varepsilon}` is the mean value of :math:`\varepsilon`
- :math:`\delta` is the anisotropy strength
- :math:`j` is the number of preferred directions
- :math:`\theta_0` is the orientation of the crystal

We use four arms aligned with the grid, :math:`j = 4` and :math:`\theta_0 = 0`:

.. math::

   \varepsilon(\theta) = \bar{\varepsilon}\,(1 + \delta \cos 4\theta),
   \qquad
   \varepsilon'(\theta) = -4\,\bar{\varepsilon}\,\delta \sin 4\theta.

Changing :math:`\nabla p` now also changes :math:`\theta`, so the gradient energy
:math:`\tfrac{1}{2}\varepsilon(\theta)^2|\nabla p|^2` produces extra terms.
Differentiating it with respect to :math:`p_x` and :math:`p_y` gives the flux

.. math::

   \mathbf{J} =
   \begin{pmatrix}
   \varepsilon^2 p_x - \varepsilon\varepsilon' p_y \\
   \varepsilon^2 p_y + \varepsilon\varepsilon' p_x
   \end{pmatrix},

and the phase-field equation becomes Eq. (3) of Kobayashi (1993), written here as
a single divergence:

.. math::

   \tau \frac{\partial p}{\partial t}
   = \nabla \cdot \mathbf{J}
   + p(1 - p)\left(p - \tfrac{1}{2} + m(T) + a\,\chi\right).

We have included the noise :math:`a\,\chi` from Section 3 of the paper, where
:math:`a` is its amplitude and :math:`\chi` is drawn uniformly from
:math:`[-\tfrac{1}{2}, \tfrac{1}{2}]`. The factor :math:`p(1 - p)` is zero in both
bulk phases, so the drive and the noise only act at the interface.

.. note::

   The interface stiffness is :math:`\varepsilon + \varepsilon'' =
   \bar{\varepsilon}(1 - 15\,\delta\cos 4\theta)`. It must stay positive in
   every direction, otherwise the equation is ill-posed and the interface forms
   corners. This requires :math:`\delta < 1/15 \approx 0.067`. We use
   :math:`\delta = 0.05`, the largest four-fold value in Kobayashi (1993).

We do not need :math:`\theta` itself. Expanding :math:`(p_x + i p_y)^4` gives
both harmonics as polynomials in the gradient:

.. math::

   \begin{aligned}
   \cos 4\theta &= \frac{p_x^4 - 6 p_x^2 p_y^2 + p_y^4}{(p_x^2 + p_y^2)^2}, \\
   \sin 4\theta &= \frac{4 p_x p_y (p_x^2 - p_y^2)}{(p_x^2 + p_y^2)^2}.
   \end{aligned}

Away from the interface :math:`\nabla p = 0` and both fractions become
:math:`0/0`. Adding :math:`10^{-12}` to the denominator makes them zero there
and keeps their derivatives finite, which we need for ``∇`` later. At the
interface the denominator is about :math:`10^5`, so the change is negligible.

.. code-block:: text

    # Flux J for ε(θ) = ε_bar (1 + δ cos 4θ). cos 4θ and sin 4θ are polynomials
    # in the gradient (px, py), so θ itself is never needed.
    def anisotropic_flux(px: ℝ[m, n], py: ℝ[m, n], ε_bar: ℝ, δ: ℝ): ℝ[2, m, n]:
        px2: ℝ[m, n] = px * px
        py2: ℝ[m, n] = py * py
        r4: ℝ[m, n] = (px2 + py2)**2 + 1e-12    # 1e-12 avoids 0/0 where p is flat
        cos4: ℝ[m, n] = (px2**2 - 6.0 * px2 * py2 + py2**2) / r4
        sin4: ℝ[m, n] = 4.0 * px * py * (px2 - py2) / r4
        ε: ℝ[m, n] = ε_bar * (1.0 + δ * cos4)
        dε: ℝ[m, n] = -4.0 * ε_bar * δ * sin4
        Jx: ℝ[m, n] = ε**2 * px - ε * dε * py
        Jy: ℝ[m, n] = ε**2 * py + ε * dε * px
        return [Jx, Jy]

Conservation of Enthalpy
~~~~~~~~~~~~~~~~~~~~~~~~

We use a square domain with **periodic** boundary conditions. Moving the latent
heat to the left-hand side of the heat equation gives
:math:`\partial_t (T - Kp) = \nabla^2 T`, and the integral of
:math:`\nabla^2 T` over a periodic domain is zero. The total enthalpy is
therefore constant:

.. math::

   \frac{d}{dt}\int (T - K p)\,dx\,dy = 0.

We use this to check the solver.


The Numerical Method
--------------------

**Laplacian.** The heat equation uses the same five-point stencil as
:doc:`allen_cahn`:

.. code-block:: text

    def laplacian(u: ℝ[m, n], dx: ℝ): ℝ[m, n]:
        s: ℝ[m, n] = roll(u, 1, 0) + roll(u, -1, 0) + roll(u, 1, 1) + roll(u, -1, 1)
        return (s - 4.0 * u) / dx**2

**Divergence of the flux.** We evaluate :math:`\mathbf{J}` on the faces between
cells and take differences across each cell, as in a finite volume method
[ProvatasElder2010]_:

.. math::

   (\nabla \cdot \mathbf{J})_{i,j} \approx
   \frac{J^x_{i+1/2,\,j} - J^x_{i-1/2,\,j}
   + J^y_{i,\,j+1/2} - J^y_{i,\,j-1/2}}{\Delta x}.

Each face needs both components of the gradient. On the face
:math:`(i + \tfrac{1}{2}, j)`, :math:`p_x` is a difference between the two
neighbouring cells and :math:`p_y` is the average of their central differences:

.. math::

   \begin{aligned}
   (p_x)_{i+1/2,\,j} &= \frac{p_{i+1,j} - p_{i,j}}{\Delta x}, \\
   (p_y)_{i+1/2,\,j} &= \frac{1}{2}\left(
      \frac{p_{i,j+1} - p_{i,j-1}}{2\Delta x}
      + \frac{p_{i+1,j+1} - p_{i+1,j-1}}{2\Delta x}\right).
   \end{aligned}

The faces :math:`(i, j + \tfrac{1}{2})` are the same with the roles of
:math:`x` and :math:`y` swapped. For :math:`\delta = 0` this reduces to
:math:`\bar{\varepsilon}^2` times the five-point Laplacian.

**Time stepping.** Kobayashi uses a simple explicit scheme for :math:`p` and an
implicit one for :math:`T`. We advance both fields with forward Euler, which
avoids a linear solve at every step:

.. math::

   \begin{aligned}
   \Delta p &= \frac{\Delta t}{\tau}\left[\nabla \cdot \mathbf{J}^n
   + p^n(1 - p^n)\left(p^n - \tfrac{1}{2} + m(T^n) + a\,\chi\right)\right], \\
   p^{n+1} &= p^n + \Delta p, \\
   T^{n+1} &= T^n + \Delta t\,\nabla^2 T^n + K\,\Delta p.
   \end{aligned}

Using the same :math:`\Delta p` in both updates is what conserves enthalpy in
the discrete scheme.

.. code-block:: text

    def kobayashi_step(state: ℝ[2, m, n], χ: ℝ[m, n], δ: ℝ, K: ℝ, noise_amp: ℝ): ℝ[2, m, n]:
        p: ℝ[m, n] = state[0]
        T: ℝ[m, n] = state[1]
        p_xp: ℝ[m, n] = roll(p, -1, 0)
        p_xm: ℝ[m, n] = roll(p, 1, 0)
        p_yp: ℝ[m, n] = roll(p, -1, 1)
        p_ym: ℝ[m, n] = roll(p, 1, 1)
        # Central differences at cell centres.
        dpx_c: ℝ[m, n] = (p_xp - p_xm) / (2.0 * dx)
        dpy_c: ℝ[m, n] = (p_yp - p_ym) / (2.0 * dx)
        # Gradient on the x-faces (i+1/2, j) and the y-faces (i, j+1/2).
        px_xf: ℝ[m, n] = (p_xp - p) / dx
        py_xf: ℝ[m, n] = 0.5 * (dpy_c + roll(dpy_c, -1, 0))
        px_yf: ℝ[m, n] = 0.5 * (dpx_c + roll(dpx_c, -1, 1))
        py_yf: ℝ[m, n] = (p_yp - p) / dx
        flux_xf: ℝ[2, m, n] = anisotropic_flux(px_xf, py_xf, ε_bar, δ)
        flux_yf: ℝ[2, m, n] = anisotropic_flux(px_yf, py_yf, ε_bar, δ)
        Jx: ℝ[m, n] = flux_xf[0]
        Jy: ℝ[m, n] = flux_yf[1]
        div_J: ℝ[m, n] = (Jx - roll(Jx, 1, 0) + Jy - roll(Jy, 1, 1)) / dx
        # Forward Euler update of p, then of T with the latent heat K dp.
        drive: ℝ[m, n] = undercooling_drive(T, Te, α, γ, π) + noise_amp * χ
        reaction: ℝ[m, n] = p * (1.0 - p) * (p - 0.5 + drive)
        dp: ℝ[m, n] = (dt / τ) * (div_J + reaction)
        next_p: ℝ[m, n] = p + dp
        next_T: ℝ[m, n] = T + dt * laplacian(T, dx) + K * dp
        return [next_p, next_T]

The solver repeats this step. It takes the initial state, the noise field and
the parameters as inputs, and the symbolic sizes ``m`` and ``n`` let it run on
any grid:

.. code-block:: text

    def solver(ic: ℝ[2, m, n], χ: ℝ[m, n], δ: ℝ, K: ℝ, noise_amp: ℝ, steps: ℕ): ℝ[2, m, n]:
        state: ℝ[2, m, n] = ic
        for s: ℕ(steps):
            state: ℝ[2, m, n] = kobayashi_step(state, χ, δ, K, noise_amp)
        return state

.. note::

   In :doc:`allen_cahn` we used a semi-implicit scheme to take large steps.
   Here an explicit step is good enough. Diffusion with coefficient :math:`D`
   is stable in two dimensions when
   :math:`D\,\Delta t / \Delta x^2 \le 1/4` [LeVeque2007]_. With the parameters
   below:

   - for the temperature, :math:`D = 1` and the ratio is 0.192
   - for the phase field, the largest diffusivity over all directions is
     :math:`D = \bar{\varepsilon}^2 (1 - \delta)(1 + 15\,\delta)/\tau
     \approx 0.554`, and the ratio is 0.106

   The factor :math:`(1 - \delta)(1 + 15\,\delta)` includes the
   :math:`\varepsilon'` and :math:`\varepsilon''` terms. Using
   :math:`\varepsilon^2` alone would underestimate :math:`D`.


Parameters and Initial Seed
---------------------------

.. code-block:: text

    dx: ℝ = 0.025           # grid spacing
    dt: ℝ = 1.2e-4          # time step
    τ: ℝ = 0.0003           # relaxation time of p
    ε_bar: ℝ = 0.01         # mean interface parameter
    K: ℝ = 1.6              # latent heat
    Te: ℝ = 1.0             # melting temperature
    α: ℝ = 0.9              # strength of the undercooling drive
    γ: ℝ = 10.0             # steepness of the undercooling drive
    π: ℝ = 3.141592653589793
    noise_amp: ℝ = 0.08     # noise amplitude a

    r0: ℝ = 0.08                            # seed radius
    w0: ℝ = 1.4142135623730951 * ε_bar      # seed interface width, √2 ε_bar

The values of :math:`\tau`, :math:`\bar{\varepsilon}`, :math:`\alpha` and
:math:`\gamma` are the ones used in Kobayashi (1993). The rest of the setup is
chosen for this tutorial and differs from the paper:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * -
     - Kobayashi (1993)
     - This tutorial
   * - Domain and grid
     - :math:`9 \times 9`, :math:`300 \times 300` cells
     - :math:`5.5 \times 5.5`, :math:`220 \times 220` cells
   * - Grid spacing
     - 0.03
     - 0.025
   * - Time step
     - :math:`2 \times 10^{-4}`
     - :math:`1.2 \times 10^{-4}`
   * - Boundaries
     - no flux
     - periodic
   * - Noise amplitude :math:`a`
     - 0.01
     - 0.08, with one fixed noise field

The seed is a disc of radius :math:`r_0` in the middle of the domain:

.. math::

   p(r, 0) = \frac{1}{1 + \exp\bigl((r - r_0)/w_0\bigr)},
   \qquad w_0 = \sqrt{2}\,\bar{\varepsilon},

where :math:`r` is the distance from the centre. At :math:`m = 0`,
:math:`f(p, 0) = \tfrac{1}{4}p^2(1 - p)^2` has :math:`W = \tfrac{1}{4}`, so our
1D equilibrium profile above has :math:`\lambda = \bar{\varepsilon}\sqrt{2/W} =
2\sqrt{2}\,\bar{\varepsilon}`, and :math:`\tfrac{1}{2}[1 + \tanh((r_0 - r)/\lambda)]`
simplifies to :math:`1/\bigl(1 + \exp((r - r_0)/w_0)\bigr)` with
:math:`w_0 = \lambda/2 = \sqrt{2}\,\bar{\varepsilon}`.

The seed must also be large enough to overcome curvature and grow. Setting
:math:`v = 0` in the sharp-interface velocity law with 2D curvature
:math:`\kappa = 1/R_c`, interface energy
:math:`\gamma_{\mathrm{int}} = \bar{\varepsilon}\sqrt{2W}/6 = \bar{\varepsilon}/(6\sqrt{2})`,
and bulk energy difference :math:`\Delta g = m(0)/6` gives the critical radius

.. math::

   R_c = \frac{\gamma_{\mathrm{int}}}{\Delta g}
   = \frac{\bar{\varepsilon}}{\sqrt{2}\,m(0)} \approx 0.017.

This is an isothermal sharp-interface estimate, since it ignores latent heat and
the finite width of the interface. We take :math:`r_0 = 0.08`, almost five times
larger.

.. code-block:: text

    def initial_state(Nx: ℕ, dx: ℝ, r0: ℝ, w0: ℝ): ℝ[2, Nx, Nx]:
        center: ℝ = 0.5 * Nx * dx
        x: ℝ[Nx] = for k: ℕ(Nx) → (k + 0.5) * dx
        dx_sq: ℝ[Nx] = (x - center)**2
        p0: ℝ[Nx, Nx] = for k: ℕ(Nx) → 1.0 / (1.0 + exp((sqrt(dx_sq[k] + dx_sq) - r0) / w0))
        T0: ℝ[Nx, Nx] = 0.0 * p0
        return [p0, T0]


The Forward Problem: Growing a Dendrite
---------------------------------------

We use a :math:`220 \times 220` grid, which gives a domain of side 5.5, and run
1500 steps to :math:`t = 0.18`. The noise field ``χ_fwd`` is drawn once and
reused at every step:

.. code-block:: text

    Nx_fwd: ℕ = 220
    steps_fwd: ℕ = 1500
    true_δ: ℝ = 0.05

    ic_fwd: ℝ[2, Nx_fwd, Nx_fwd] = initial_state(Nx_fwd, dx, r0, w0)
    χ_fwd: ℝ[Nx_fwd, Nx_fwd] = for k: ℕ(Nx_fwd) → ξ : ℝ[Nx_fwd] ~ 𝒰(-0.5, 0.5, Nx_fwd)
    dendrite: ℝ[2, Nx_fwd, Nx_fwd] = solver(ic_fwd, χ_fwd, true_δ, K, noise_amp, steps_fwd)

    # The mean of T - K p should not change, up to rounding.
    enthalpy_drift: ℝ = mean((dendrite[1] - K * dendrite[0]) - (ic_fwd[1] - K * ic_fwd[0]))
    enthalpy_drift

    # The plot helpers are not built in; see the tutorial docs for their code.
    #plot_dendritic_growth(ic_fwd, kobayashi_step, true_δ, K, noise_amp, dx, dt, steps_fwd)
    #plot_anisotropy_comparison(ic_fwd, solver, K, noise_amp, dx, steps_fwd)

``enthalpy_drift`` is the change in the mean of :math:`T - Kp`. It prints a
value of order :math:`10^{-8}`, which is ``float32`` rounding error.

To draw Figure 1, add the following helper to ``physika/runtime.py`` and
uncomment its call:

.. code-block:: python

    def plot_dendritic_growth(ic, kobayashi_step, delta, K, noise_amp, dx, dt,
                              steps, path="kobayashi_dendritic_growth.png"):
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Fixed seed, so the figure is the same every time.
        torch.manual_seed(123)
        Nx = ic.shape[1]
        noise = (torch.rand(Nx, Nx) - 0.5).to(ic.device)

        shown = [0, steps // 4, steps // 2, 3 * steps // 4, steps]
        L = Nx * dx
        fig, axes = plt.subplots(2, len(shown), figsize=(11.8, 5.0),
                                 sharex=True, sharey=True,
                                 constrained_layout=True)

        state = ic
        for s in range(steps + 1):
            if s in shown:
                col = shown.index(s)
                p, T = state.cpu().numpy()
                im_p = axes[0, col].imshow(p.T, origin="lower",
                                           extent=(0, L, 0, L),
                                           vmin=0.0, vmax=1.0, cmap="Blues")
                im_T = axes[1, col].imshow(T.T, origin="lower",
                                           extent=(0, L, 0, L),
                                           vmin=0.0, vmax=1.15, cmap="inferno")
                axes[0, col].set_title(f"t = {s * dt:.3f}")
                axes[1, col].set_xlabel("x")
            state = kobayashi_step(state, noise, delta, K, noise_amp)

        for ax in axes[:, 0]:
            ax.set_ylabel("y")
        fig.colorbar(im_p, ax=axes[0, :], label="phase field p")
        fig.colorbar(im_T, ax=axes[1, :], label="temperature T")
        fig.savefig(path, dpi=170)
        plt.close(fig)

.. figure:: /_static/tutorial_files/kobayashi_dendritic_growth.png
   :alt: Two rows of five panels at t = 0, 0.045, 0.09, 0.135 and 0.18. The top row shows the phase field growing from a small round seed into a crystal with four arms along the axes and many side-branches. The bottom row shows the temperature, which is close to 1 inside the crystal and falls to 0 in the liquid just outside it.
   :align: center
   :width: 100%

   Figure 1: The phase field :math:`p` (top) and temperature :math:`T` (bottom) for :math:`\delta = 0.05`, :math:`K = 1.6` and :math:`a = 0.08`. Each row uses one fixed colour scale.

The seed first grows into a rounded diamond, because the anisotropy favours
growth along the axes. The corners then pull ahead: a tip sticks out into cold
liquid and loses its latent heat more easily than a flat side does.
Side-branches form behind the tips in the same way. The liquid between the
branches warms up to about :math:`T_e`, which stops growth there.

We stop at :math:`t = 0.18`, while the liquid at the edge of the domain is still
cold (:math:`T \approx 0.01`). Beyond that, the arms start to feel their own
heat through the periodic boundary.

.. note::

   The program draws a new noise field on every run, so your side-branches will
   differ in detail. The plot helpers for Figures 1 and 2 call
   ``torch.manual_seed(123)`` and always draw the same crystal.

Figure 2 repeats the run with three values of :math:`\delta` and the same
noise. Add this helper to draw it:

.. code-block:: python

    def plot_anisotropy_comparison(ic, solver, K, noise_amp, dx, steps,
                                   path="kobayashi_anisotropy_comparison.png"):
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Same seed as Figure 1.
        torch.manual_seed(123)
        Nx = ic.shape[1]
        noise = (torch.rand(Nx, Nx) - 0.5).to(ic.device)

        L = Nx * dx
        fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.3), sharey=True,
                                 constrained_layout=True)
        for ax, delta in zip(axes, [0.0, 0.025, 0.05]):
            p = solver(ic, noise, delta, K, noise_amp, steps)[0].cpu().numpy()
            im = ax.imshow(p.T, origin="lower", extent=(0, L, 0, L),
                           vmin=0.0, vmax=1.0, cmap="Blues")
            ax.set_title(rf"$\delta = {delta}$")
            ax.set_xlabel("x")
        axes[0].set_ylabel("y")
        fig.colorbar(im, ax=axes, label="phase field p")
        fig.savefig(path, dpi=170)
        plt.close(fig)

.. figure:: /_static/tutorial_files/kobayashi_anisotropy_comparison.png
   :alt: Three crystals at t = 0.18. With delta = 0 the crystal is roughly round, with fingers that split and point in all directions. With delta = 0.025 it is diamond-shaped with irregular branches. With delta = 0.05 it has four clear arms along the axes with side-branches.
   :align: center
   :width: 96%

   Figure 2: The phase field at :math:`t = 0.18` for three anisotropy strengths, with the same noise field and colour scale.

Without anisotropy no direction is preferred, and the crystal grows fingers that
keep splitting. As :math:`\delta` increases, growth concentrates along the four
axes.


The Inverse Problem: Recovering the Anisotropy
----------------------------------------------

Now suppose we are given the final fields :math:`p` and :math:`T`, and want to
find the :math:`\delta` that produced them. The loss is the mean squared error
over both fields:

.. math::

   \mathcal{L}(\delta) = \frac{1}{2N^2}\sum_{i,j}\left[
   \bigl(p_{i,j}(\delta) - p^{\text{obs}}_{i,j}\bigr)^2
   + \bigl(T_{i,j}(\delta) - T^{\text{obs}}_{i,j}\bigr)^2\right],

where :math:`N` is the number of grid points along each side.

``∇`` has to differentiate through every time step, so we use a smaller
:math:`64 \times 64` grid and 300 steps. We also switch the noise off. The
observed fields come from the solver itself with :math:`\delta = 0.05`, so we
know the right answer.

.. code-block:: text

    Nx_inv: ℕ = 64
    steps_inv: ℕ = 300
    ic_inv: ℝ[2, Nx_inv, Nx_inv] = initial_state(Nx_inv, dx, r0, w0)
    χ_inv: ℝ[Nx_inv, Nx_inv] = zeros(Nx_inv, Nx_inv)
    true_state: ℝ[2, Nx_inv, Nx_inv] = solver(ic_inv, χ_inv, true_δ, K, 0.0, steps_inv)

    def calculate_loss(δ: ℝ): ℝ:
        pred: ℝ[2, m, n] = solver(ic_inv, χ_inv, δ, K, 0.0, steps_inv)
        loss: ℝ = mean((pred - true_state)**2)
        return loss

We start from :math:`\delta = 0.01` and use gradient descent:

.. code-block:: text

    δ: ℝ = 0.01
    learning_rate: ℝ = 0.035

    # ------------------------------------------------------------------
    # Set epochs to 30 to fully recover δ ≈ 0.05; here it is 1 so the
    # tutorial runs quickly through tests/test_tutorials.py.
    # ------------------------------------------------------------------
    epochs: ℕ = 1

    for epoch: ℕ(epochs):
        g: ℝ = ∇(calculate_loss(δ), δ)
        δ: ℝ = δ - learning_rate * g
        print(δ)

At the starting guess the loss is :math:`7.5 \times 10^{-3}` and the gradient is
about :math:`-0.345`, so the first step moves :math:`\delta` from 0.01 to 0.0221.
With ``epochs`` set to 30, :math:`\delta` reaches 0.0500 and the loss falls to
about :math:`2 \times 10^{-12}`.

This helper repeats the descent for 30 epochs and draws Figure 3:

.. code-block:: python

    def plot_inverse_convergence(calculate_loss, compute_grad, true_delta,
                                 learning_rate, epochs=30,
                                 path="kobayashi_inverse_convergence.png"):
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        delta = torch.tensor(0.01, requires_grad=True)
        deltas = [delta.item()]
        losses = [calculate_loss(delta).item()]
        for _ in range(epochs):
            g = compute_grad(calculate_loss, delta)
            delta = (delta - learning_rate * g).detach().requires_grad_(True)
            deltas.append(delta.item())
            losses.append(calculate_loss(delta).item())

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8),
                                       constrained_layout=True)
        ax1.plot(deltas, "o-", color="#1f4e8c", markersize=4)
        ax1.axhline(true_delta, color="black", linestyle="--",
                    label=rf"true $\delta = {true_delta}$")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel(r"$\delta$")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.semilogy(losses, color="tab:red", linewidth=2)
        ax2.set_xlabel("epoch")
        ax2.set_ylabel("loss (log scale)")
        ax2.grid(True, alpha=0.3)
        fig.savefig(path, dpi=170)
        plt.close(fig)

.. figure:: /_static/tutorial_files/kobayashi_inverse_convergence.png
   :alt: Left: delta rises from 0.01 and levels off at the dashed line at 0.05 after about 15 epochs. Right: the loss falls steadily on a logarithmic axis, from about 7e-3 to about 1e-12 after 30 epochs.
   :align: center
   :width: 94%

   Figure 3: The recovered :math:`\delta` (left) and the loss (right) during gradient descent.


What to Know
------------

The table shows what happens when one parameter of the forward run is changed
and the others are kept. The solid fraction is the share of the domain with
:math:`p > 0.5` at :math:`t = 0.18`, for the noise field used in Figure 1.

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Change
     - Solid fraction
     - Effect
   * - none
     - 0.24
     - the crystal in Figure 1
   * - ``K = 1.2``
     - 0.52
     - less heat to remove, so the arms are thicker and faster and have already
       reached the edge of the domain
   * - ``K = 2.0``
     - 0.13
     - more heat to remove, so the crystal is thinner and slower
   * - ``noise_amp = 0.0``
     - 0.22
     - symmetric crystal with shorter, regular side-branches

**Side-branches do not need noise.** They also appear with ``noise_amp = 0.0``,
both at this grid spacing and at half of it. The noise makes them longer and
irregular. Kobayashi finds the same (Fig. 9 of Kobayashi (1993)): side-branches
form even at :math:`a = 0`, and the noise changes their structure but not the
speed of the main tip. Wheeler et al. [Wheeler1993]_ study a similar model, and
find that side-branching also depends on the grid resolution.

**The grid has a preferred direction too.** The interface is only two to three
cells wide here. With :math:`\delta = 0` and no noise the crystal should stay
round, but on this grid it turns into a square with small bumps. Halving
:math:`\Delta x` makes it much rounder. The tutorial shows the right qualitative
behaviour, but quantitative results would need a finer grid.


Full Code
---------

.. code-block:: text

    # ============================================================================
    # Dendritic solidification with the 2D Kobayashi phase-field model
    # ============================================================================
    # Forward problem : grow a four-fold dendrite from a small solid seed in an
    #                   undercooled melt, and check that enthalpy is conserved.
    # Inverse problem : recover the anisotropy strength δ from the final fields,
    #                   by differentiating through the whole solver.
    #
    # p is the phase field (0 = liquid, 1 = solid) and T is the temperature.
    # ============================================================================

    def laplacian(u: ℝ[m, n], dx: ℝ): ℝ[m, n]:
        s: ℝ[m, n] = roll(u, 1, 0) + roll(u, -1, 0) + roll(u, 1, 1) + roll(u, -1, 1)
        return (s - 4.0 * u) / dx**2

    # m(T) = (α/π) arctan(γ (Te - T)), with arctan(z) written as atan2(z, 1).
    def undercooling_drive(T: ℝ[m, n], Te: ℝ, α: ℝ, γ: ℝ, π: ℝ): ℝ[m, n]:
        one: ℝ[m, n] = 0.0 * T + 1.0
        angle: ℝ[m, n] = atan2(γ * (Te - T), one)
        return (α / π) * angle

    # Flux J for ε(θ) = ε_bar (1 + δ cos 4θ). cos 4θ and sin 4θ are polynomials
    # in the gradient (px, py), so θ itself is never needed.
    def anisotropic_flux(px: ℝ[m, n], py: ℝ[m, n], ε_bar: ℝ, δ: ℝ): ℝ[2, m, n]:
        px2: ℝ[m, n] = px * px
        py2: ℝ[m, n] = py * py
        r4: ℝ[m, n] = (px2 + py2)**2 + 1e-12    # 1e-12 avoids 0/0 where p is flat
        cos4: ℝ[m, n] = (px2**2 - 6.0 * px2 * py2 + py2**2) / r4
        sin4: ℝ[m, n] = 4.0 * px * py * (px2 - py2) / r4
        ε: ℝ[m, n] = ε_bar * (1.0 + δ * cos4)
        dε: ℝ[m, n] = -4.0 * ε_bar * δ * sin4
        Jx: ℝ[m, n] = ε**2 * px - ε * dε * py
        Jy: ℝ[m, n] = ε**2 * py + ε * dε * px
        return [Jx, Jy]

    dx: ℝ = 0.025           # grid spacing
    dt: ℝ = 1.2e-4          # time step
    τ: ℝ = 0.0003           # relaxation time of p
    ε_bar: ℝ = 0.01         # mean interface parameter
    K: ℝ = 1.6              # latent heat
    Te: ℝ = 1.0             # melting temperature
    α: ℝ = 0.9              # strength of the undercooling drive
    γ: ℝ = 10.0             # steepness of the undercooling drive
    π: ℝ = 3.141592653589793
    noise_amp: ℝ = 0.08     # noise amplitude a

    r0: ℝ = 0.08                            # seed radius
    w0: ℝ = 1.4142135623730951 * ε_bar      # seed interface width, √2 ε_bar

    def initial_state(Nx: ℕ, dx: ℝ, r0: ℝ, w0: ℝ): ℝ[2, Nx, Nx]:
        center: ℝ = 0.5 * Nx * dx
        x: ℝ[Nx] = for k: ℕ(Nx) → (k + 0.5) * dx
        dx_sq: ℝ[Nx] = (x - center)**2
        p0: ℝ[Nx, Nx] = for k: ℕ(Nx) → 1.0 / (1.0 + exp((sqrt(dx_sq[k] + dx_sq) - r0) / w0))
        T0: ℝ[Nx, Nx] = 0.0 * p0
        return [p0, T0]

    def kobayashi_step(state: ℝ[2, m, n], χ: ℝ[m, n], δ: ℝ, K: ℝ, noise_amp: ℝ): ℝ[2, m, n]:
        p: ℝ[m, n] = state[0]
        T: ℝ[m, n] = state[1]
        p_xp: ℝ[m, n] = roll(p, -1, 0)
        p_xm: ℝ[m, n] = roll(p, 1, 0)
        p_yp: ℝ[m, n] = roll(p, -1, 1)
        p_ym: ℝ[m, n] = roll(p, 1, 1)
        # Central differences at cell centres.
        dpx_c: ℝ[m, n] = (p_xp - p_xm) / (2.0 * dx)
        dpy_c: ℝ[m, n] = (p_yp - p_ym) / (2.0 * dx)
        # Gradient on the x-faces (i+1/2, j) and the y-faces (i, j+1/2).
        px_xf: ℝ[m, n] = (p_xp - p) / dx
        py_xf: ℝ[m, n] = 0.5 * (dpy_c + roll(dpy_c, -1, 0))
        px_yf: ℝ[m, n] = 0.5 * (dpx_c + roll(dpx_c, -1, 1))
        py_yf: ℝ[m, n] = (p_yp - p) / dx
        flux_xf: ℝ[2, m, n] = anisotropic_flux(px_xf, py_xf, ε_bar, δ)
        flux_yf: ℝ[2, m, n] = anisotropic_flux(px_yf, py_yf, ε_bar, δ)
        Jx: ℝ[m, n] = flux_xf[0]
        Jy: ℝ[m, n] = flux_yf[1]
        div_J: ℝ[m, n] = (Jx - roll(Jx, 1, 0) + Jy - roll(Jy, 1, 1)) / dx
        # Forward Euler update of p, then of T with the latent heat K dp.
        drive: ℝ[m, n] = undercooling_drive(T, Te, α, γ, π) + noise_amp * χ
        reaction: ℝ[m, n] = p * (1.0 - p) * (p - 0.5 + drive)
        dp: ℝ[m, n] = (dt / τ) * (div_J + reaction)
        next_p: ℝ[m, n] = p + dp
        next_T: ℝ[m, n] = T + dt * laplacian(T, dx) + K * dp
        return [next_p, next_T]

    def solver(ic: ℝ[2, m, n], χ: ℝ[m, n], δ: ℝ, K: ℝ, noise_amp: ℝ, steps: ℕ): ℝ[2, m, n]:
        state: ℝ[2, m, n] = ic
        for s: ℕ(steps):
            state: ℝ[2, m, n] = kobayashi_step(state, χ, δ, K, noise_amp)
        return state

    # ----------------------------------------------------------------------------
    # Forward problem: grow a dendrite on a 220 x 220 grid.
    # ----------------------------------------------------------------------------
    Nx_fwd: ℕ = 220
    steps_fwd: ℕ = 1500
    true_δ: ℝ = 0.05

    ic_fwd: ℝ[2, Nx_fwd, Nx_fwd] = initial_state(Nx_fwd, dx, r0, w0)
    χ_fwd: ℝ[Nx_fwd, Nx_fwd] = for k: ℕ(Nx_fwd) → ξ : ℝ[Nx_fwd] ~ 𝒰(-0.5, 0.5, Nx_fwd)
    dendrite: ℝ[2, Nx_fwd, Nx_fwd] = solver(ic_fwd, χ_fwd, true_δ, K, noise_amp, steps_fwd)

    # The mean of T - K p should not change, up to rounding.
    enthalpy_drift: ℝ = mean((dendrite[1] - K * dendrite[0]) - (ic_fwd[1] - K * ic_fwd[0]))
    enthalpy_drift

    # The plot helpers are not built in; see the tutorial docs for their code.
    #plot_dendritic_growth(ic_fwd, kobayashi_step, true_δ, K, noise_amp, dx, dt, steps_fwd)
    #plot_anisotropy_comparison(ic_fwd, solver, K, noise_amp, dx, steps_fwd)

    # ----------------------------------------------------------------------------
    # Inverse problem: recover δ on a 64 x 64 grid, without noise.
    # ----------------------------------------------------------------------------
    Nx_inv: ℕ = 64
    steps_inv: ℕ = 300
    ic_inv: ℝ[2, Nx_inv, Nx_inv] = initial_state(Nx_inv, dx, r0, w0)
    χ_inv: ℝ[Nx_inv, Nx_inv] = zeros(Nx_inv, Nx_inv)
    true_state: ℝ[2, Nx_inv, Nx_inv] = solver(ic_inv, χ_inv, true_δ, K, 0.0, steps_inv)

    def calculate_loss(δ: ℝ): ℝ:
        pred: ℝ[2, m, n] = solver(ic_inv, χ_inv, δ, K, 0.0, steps_inv)
        loss: ℝ = mean((pred - true_state)**2)
        return loss

    δ: ℝ = 0.01
    learning_rate: ℝ = 0.035

    # ------------------------------------------------------------------
    # Set epochs to 30 to fully recover δ ≈ 0.05; here it is 1 so the
    # tutorial runs quickly through tests/test_tutorials.py.
    # ------------------------------------------------------------------
    epochs: ℕ = 1

    for epoch: ℕ(epochs):
        g: ℝ = ∇(calculate_loss(δ), δ)
        δ: ℝ = δ - learning_rate * g
        print(δ)

    #plot_inverse_convergence(calculate_loss, compute_grad, true_δ, learning_rate)


References
----------

.. [Kobayashi1993] R\. Kobayashi, "Modeling and numerical simulations of dendritic crystal growth," *Physica D: Nonlinear Phenomena*, 63(3–4), 410–423, 1993. https://doi.org/10.1016/0167-2789(93)90120-P

.. [Wheeler1993] A\. A. Wheeler, B. T. Murray, and R. J. Schaefer, "Computation of dendrites using a phase field model," *Physica D: Nonlinear Phenomena*, 66(1–2), 243–262, 1993. https://doi.org/10.1016/0167-2789(93)90242-S. Free report version: https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir4894.pdf

.. [ProvatasElder2010] N\. Provatas and K. Elder, *Phase-Field Methods in Materials Science and Engineering*, Wiley-VCH, 2010, Section 5.7 and Appendix B.2. https://doi.org/10.1002/9783527631520

.. [LeVeque2007] R\. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations: Steady-State and Time-Dependent Problems*, SIAM, 2007, ch. 9. https://doi.org/10.1137/1.9780898717839
