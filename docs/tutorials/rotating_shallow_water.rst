Rotating shallow water on a periodic square
===========================================

A raised patch of water on a still surface does not stay put. Gravity pulls
the extra water down, and the surface disturbance spreads outward as waves.
On a rotating planet the moving water is also pushed sideways, so part of the
outward flow is turned into a swirling flow. This tutorial adds that sideways
push to a small shallow-water simulation and compares the result with the
same simulation without rotation. A final, separate experiment learns the
rotation rate from synthetic velocities using Physika automatic differentiation.

The shallow-water model describes a thin layer of fluid whose horizontal
extent is much larger than its depth. It tracks the depth of the layer and the
horizontal velocity averaged over that depth, rather than the full
three-dimensional flow. With a rotation term added, the same model is a
standard starting point for studying large-scale ocean and atmosphere
dynamics [Vallis2017]_.

The example starts from a smooth bump of water at rest in the middle of a
periodic unit square, with a constant rotation rate. We discretize space with
finite volumes, advance time with a three-stage Runge–Kutta method, and
build the Physika program piece by piece. The complete program is listed at
the end.

This example is a teaching baseline. It uses a flat bottom, a constant
rotation rate, periodic boundaries and dimensionless quantities. It is not a
calibrated ocean model, and its numerical method is deliberately simple. The
:doc:`shallow_water_rk3` tutorial covers the nonrotating version of the same
solver, including how the dimensionless quantities relate to physical units.

The rotating shallow-water equations
------------------------------------

Let :math:`x` point east, :math:`y` point north and :math:`t` denote time.
The fluid depth is :math:`h(x,y,t)`, and :math:`H` is a constant reference
depth. The surface displacement :math:`\eta = h - H` measures how far the
surface sits above or below that reference level. The depth-averaged
velocities are :math:`u` in the :math:`x` direction and :math:`v` in the
:math:`y` direction. The positive constant :math:`g` is gravity in the units
of the simulation.

The solver stores the *conserved* variables

.. math::

   \mathbf q = \begin{pmatrix}h\\hu\\hv\end{pmatrix},
   \qquad u = \frac{hu}{h}, \qquad v = \frac{hv}{h}, \qquad h > 0.

Here :math:`hu` and :math:`hv` are products: the depth-integrated momentum
per unit area, with the constant density divided out. They are not extra
velocity variables. Storing them, rather than :math:`u` and :math:`v`, lets
the update keep track of how much water and momentum crosses each cell face.

Rotation enters through the Coriolis parameter :math:`f`, here a constant.
With the physical fluxes :math:`\mathbf F` and :math:`\mathbf G` in the
:math:`x` and :math:`y` directions and a rotation source term
:math:`\mathbf S`, the equations are [Vallis2017]_ [LeVequeFVM2002]_

.. math::

   \frac{\partial\mathbf q}{\partial t}
   +\frac{\partial\mathbf F(\mathbf q)}{\partial x}
   +\frac{\partial\mathbf G(\mathbf q)}{\partial y}
   =\mathbf S(\mathbf q),

.. math::

   \mathbf F(\mathbf q)=
   \begin{pmatrix}hu\\hu^2+\tfrac12gh^2\\huv\end{pmatrix},
   \qquad
   \mathbf G(\mathbf q)=
   \begin{pmatrix}hv\\huv\\hv^2+\tfrac12gh^2\end{pmatrix},

.. math::

   \mathbf S(\mathbf q)=
   \begin{pmatrix}0\\f\,hv\\-f\,hu\end{pmatrix}.

The first row conserves water. The second and third rows describe
:math:`x` and :math:`y` momentum: the flow carries momentum with it, and the
term :math:`\tfrac12gh^2` is the depth-integrated hydrostatic pressure divided
by density. Without :math:`\mathbf S`, these are the equations solved in
:doc:`shallow_water_rk3`.

The source term is the only new physics. It has no depth component, so
rotation never creates or removes water directly. It only turns the momentum
vector. For spatially uniform flow with :math:`u > 0`, :math:`v = 0` and
:math:`f > 0`, the flux divergence vanishes. The third row then gives
:math:`\partial(hv)/\partial t = -f\,hu < 0`, so the flow starts to
turn south. For positive :math:`f`, uniform flow therefore turns clockwise
when viewed from above. In the continuous equations the Coriolis term does no
work, because it is always perpendicular to the velocity:
:math:`u(fv) + v(-fu) = 0` [Vallis2017]_.

Two scales describe the effect of rotation. Uniform flow with no pressure
gradient completes one turn in the *inertial period* :math:`2\pi/|f|`.
Small-amplitude gravity waves about depth :math:`H` travel at speed
:math:`\sqrt{gH}`, and the distance such a wave
covers in time :math:`1/|f|` is the *deformation radius*

.. math::

   L_d = \frac{\sqrt{gH}}{|f|}.

Disturbances much wider than :math:`L_d` are strongly affected by rotation.
Much narrower disturbances mostly radiate away as gravity waves before
rotation has much time to act [Vallis2017]_. In this example
:math:`g = H = 1` and :math:`f = 5`, so :math:`2\pi/f \approx 1.257` and
:math:`L_d = 0.2`.

In the program, the rotation enters ``rhs`` as two added terms. ``f`` is the
Coriolis parameter, and ``hu`` and ``hv`` are the momentum components of the
state passed to ``rhs``:

.. code-block:: text

   dhu: ℝ[m, n] = (divergence(hu, Fx_hu, Fy_hu, ax, ay, dx, dy)
                  + f * hv)
   dhv: ℝ[m, n] = (divergence(hv, Fx_hv, Fy_hv, ax, ay, dx, dy)
                  - f * hu)

The ``Fx_`` and ``Fy_`` names identify the physical flux components.
The ``divergence`` calls supply the transport terms; the next sections
explain them.

Cells, array axes and periodic neighbours
-----------------------------------------

The unit square is divided into :math:`N_x \times N_y` equal cells with widths
:math:`\Delta x = 1/N_x` and :math:`\Delta y = 1/N_y`. Cell :math:`(i,j)` is
centred at

.. math::

   \begin{aligned}
   x_i &= (i+\tfrac12)\Delta x, & i &= 0,\ldots,N_x-1,\\
   y_j &= (j+\tfrac12)\Delta y, & j &= 0,\ldots,N_y-1.
   \end{aligned}

The state array ``q`` has type ``ℝ[3, m, n]``. The first index selects the
component (0 for :math:`h`, 1 for :math:`hu`, 2 for :math:`hv`), and
``m, n`` are the grid sizes :math:`N_x, N_y`. The component count 3 is fixed
by the physics; ``m`` and ``n`` are left general so that the same functions
work on any grid. Inside ``rhs`` the components are unpacked with a typed
tuple assignment:

.. code-block:: text

   h, hu, hv: ℝ[m, n] = q[0], q[1], q[2]
   u, v: ℝ[m, n] = hu / h, hv / h

Each component is an ``ℝ[m, n]`` array in which **axis 0 is x and axis 1 is
y**. ``roll`` fetches neighbouring values. ``roll(w, -1, 0)`` places the
value of the next cell in :math:`x` at each index, and ``roll(w, 1, 0)``
places the previous one there. Axis 1 does the same in :math:`y`:

.. math::

   [\operatorname{roll}(w,-1,0)]_{ij}=w_{i+1,j}, \qquad
   [\operatorname{roll}(w,-1,1)]_{ij}=w_{i,j+1}.

The indices wrap around, so the last cell in :math:`x` sees the first cell as
its next neighbour. This makes the boundaries *periodic*: water leaving one
edge enters at the opposite edge. There are no walls and no open boundaries.
``roll`` only selects neighbours; it does not move water by itself.

Finite-volume cell balance
--------------------------

A finite-volume method stores one average value per cell. The cell average
of the state is

.. math::

   \overline{\mathbf q}_{ij}(t)
   =\frac1{\Delta x\Delta y}\int_{x_i-\Delta x/2}^{x_i+\Delta x/2}
    \int_{y_j-\Delta y/2}^{y_j+\Delta y/2}\mathbf q(x,y,t)\,dy\,dx,

read “q-bar”. Integrating the equations over the cell turns the flux
derivatives into differences of fluxes through the four cell faces
[LeVequeFVM2002]_:

.. math::

   \frac{d\overline{\mathbf q}_{ij}}{dt}
   =-\frac{\overline{\mathbf F}_{i+1/2,j}-\overline{\mathbf F}_{i-1/2,j}}{\Delta x}
    -\frac{\overline{\mathbf G}_{i,j+1/2}-\overline{\mathbf G}_{i,j-1/2}}{\Delta y}
    +\overline{\mathbf S}_{ij}.

The half-integer indices label faces: :math:`i+1/2` is the face between cells
:math:`i` and :math:`i+1`. The barred fluxes are averages over a face. Flow
out through the right or top face lowers the cell value, and flow in through
the left or bottom face raises it; the minus signs express this.

The key property is that neighbouring cells share each face flux. Whatever
leaves cell :math:`(i,j)` through its right face enters cell :math:`(i+1,j)`
through its left face. Summed over the periodic grid, all face fluxes cancel.

The numerical state ``q[k, i, j]`` approximates
:math:`\overline{\mathbf q}_{ij}`, and the bar is dropped below. Each cell is
treated as having a constant state, which makes the method first-order
accurate in space. The rotation source is evaluated from the cell's own
state, :math:`\mathbf S(\mathbf q_{ij})`.

Rusanov face fluxes
-------------------

The exact face flux is unknown, because the state jumps from one cell to the
next. A numerical flux estimates it from the two adjacent cell states. This
solver uses the Rusanov, or local Lax–Friedrichs, flux
[Rusanov1962]_ [LeVequeFVM2002]_.

The Rusanov flux needs an upper bound on the speed at which information
travels across each face. In shallow water, gravity waves move relative to
the fluid with speed :math:`c = \sqrt{gh}` [ClawpackSW]_. In the :math:`x`
direction the signal speeds are :math:`u - c`, :math:`u` and :math:`u + c`,
and similarly for :math:`y` [LeVequeFVM2002]_. The largest magnitudes in
each cell are

.. math::

   c_{ij}=\sqrt{g h_{ij}}, \qquad
   s^x_{ij}=|u_{ij}|+c_{ij}, \qquad
   s^y_{ij}=|v_{ij}|+c_{ij}.

The superscripts label directions, not powers. Each face takes the larger
speed from its two cells:

.. math::

   a^x_{i+1/2,j}=\max(s^x_{ij},s^x_{i+1,j}), \qquad
   a^y_{i,j+1/2}=\max(s^y_{ij},s^y_{i,j+1}).

``face_speed`` computes this elementwise maximum using
:math:`\max(a,b)=\tfrac12(a+b+|a-b|)`. Its argument ``a`` holds a cell speed
for every cell, and ``axis`` selects the direction:

.. code-block:: text

   def face_speed(a: ℝ[m, n], axis: ℕ): ℝ[m, n]:
       neighbor: ℝ[m, n] = roll(a, -1, axis)
       return 0.5 * (a + neighbor + abs(a - neighbor))

In ``rhs``, the speeds are computed from the state of the current
evaluation:

.. code-block:: text

   c: ℝ[m, n] = sqrt(g * h)
   ax: ℝ[m, n] = face_speed(abs(u) + c, 0)
   ay: ℝ[m, n] = face_speed(abs(v) + c, 1)

A hat marks a numerical face flux. The Rusanov fluxes through the right and
top faces of cell :math:`(i,j)` are

.. math::

   \widehat{\mathbf F}_{i+1/2,j}
   =\tfrac12\left[\mathbf F(\mathbf q_{ij})+\mathbf F(\mathbf q_{i+1,j})\right]
    -\tfrac12a^x_{i+1/2,j}\left(\mathbf q_{i+1,j}-\mathbf q_{ij}\right),

.. math::

   \widehat{\mathbf G}_{i,j+1/2}
   =\tfrac12\left[\mathbf G(\mathbf q_{ij})+\mathbf G(\mathbf q_{i,j+1})\right]
    -\tfrac12a^y_{i,j+1/2}\left(\mathbf q_{i,j+1}-\mathbf q_{ij}\right).

The first term averages the physical fluxes of the two cells. The second term
is proportional to the jump in the state across the face and smooths out
differences between neighbours. This smoothing is *numerical diffusion*. It
helps control oscillations under a suitable time-step restriction. It is
not physical viscosity, and for smooth, resolved solutions its leading
spatial contribution decreases as the grid is refined.

Replacing the face averages in the cell balance by these numerical fluxes
gives the spatial operator :math:`\mathcal L`:

.. math::

   \begin{aligned}
   \frac{d\mathbf q_{ij}}{dt} &= \mathcal L(\mathbf q)_{ij},\\
   \mathcal L(\mathbf q)_{ij}
   &=-\frac{\widehat{\mathbf F}_{i+1/2,j}-\widehat{\mathbf F}_{i-1/2,j}}{\Delta x}
    -\frac{\widehat{\mathbf G}_{i,j+1/2}-\widehat{\mathbf G}_{i,j-1/2}}{\Delta y}
    +\mathbf S(\mathbf q_{ij}).
   \end{aligned}

Space is now discrete but time is still continuous, so this is a large system
of ordinary differential equations, one per cell and component.

``divergence`` computes the flux part of :math:`\mathcal L` for one
component. ``w`` is that component, ``fx`` and ``fy`` are its physical fluxes
in :math:`x` and :math:`y`, and ``ax`` and ``ay`` are the face speeds. ``F``
and ``G`` hold the numerical fluxes through each cell's right and top faces.
Rolling them by ``+1`` fetches the flux through the left and bottom faces,
which are the right and top faces of the previous cells:

.. code-block:: text

   def divergence(w: ℝ[m, n], fx: ℝ[m, n], fy: ℝ[m, n],
                  ax: ℝ[m, n], ay: ℝ[m, n], dx: ℝ, dy: ℝ): ℝ[m, n]:
       F: ℝ[m, n] = (0.5 * (fx + roll(fx, -1, 0))
                    - 0.5 * ax * (roll(w, -1, 0) - w))
       G: ℝ[m, n] = (0.5 * (fy + roll(fy, -1, 1))
                    - 0.5 * ay * (roll(w, -1, 1) - w))
       return -(F - roll(F, 1, 0)) / dx - (G - roll(G, 1, 1)) / dy

The function already returns the *negative* flux divergence, so its result is
added to the source term, not subtracted. The same face speed is used for all
three components.

The right-hand side
-------------------

The physical fluxes and rotation source map to code component by component.
The table uses :math:`p=gh^2/2`, named ``pressure`` in the program:

.. list-table:: Formula and Physika expression
   :header-rows: 1
   :widths: 45 55

   * - Mathematical component
     - Physika expression
   * - :math:`p=gh^2/2`
     - ``pressure = 0.5 * g * h * h``
   * - :math:`F_h=hu`
     - ``Fx_h = hu``
   * - :math:`F_{hu}=hu^2+p`
     - ``Fx_hu = hu * u + pressure``
   * - :math:`F_{hv}=huv`
     - ``Fx_hv = hu * v``
   * - :math:`G_h=hv`
     - ``Fy_h = hv``
   * - :math:`G_{hu}=huv`
     - ``Fy_hu = hv * u``
   * - :math:`G_{hv}=hv^2+p`
     - ``Fy_hv = hv * v + pressure``
   * - :math:`S_h=0`
     - No source added to ``dh``
   * - :math:`S_{hu}=f(hv)`
     - ``+ f * hv`` in ``dhu``
   * - :math:`S_{hv}=-f(hu)`
     - ``- f * hu`` in ``dhv``

The subscripts label the state component, not a derivative. In particular,
``hu * u`` means :math:`h u^2`, not :math:`(hu)^2`. The physical flux
components ``Fx_h`` through ``Fy_hv`` are distinct from the numerical
face fluxes ``F`` and ``G`` built inside ``divergence``.

``rhs`` evaluates :math:`\mathcal L(\mathbf q)` for a whole grid state. It
recovers the velocities, computes the face speeds and the pressure term, calls
``divergence`` once per component with that component's fluxes from
:math:`\mathbf F` and :math:`\mathbf G`, and adds the rotation terms:

.. code-block:: text

   def rhs(q: ℝ[3, m, n], g: ℝ, f: ℝ, dx: ℝ, dy: ℝ): ℝ[3, m, n]:
       h, hu, hv: ℝ[m, n] = q[0], q[1], q[2]
       u, v: ℝ[m, n] = hu / h, hv / h
       c: ℝ[m, n] = sqrt(g * h)
       ax: ℝ[m, n] = face_speed(abs(u) + c, 0)
       ay: ℝ[m, n] = face_speed(abs(v) + c, 1)
       pressure: ℝ[m, n] = 0.5 * g * h * h
       # Components of F(q) and G(q), in the order h, hu, hv.
       Fx_h, Fx_hu, Fx_hv: ℝ[m, n] = hu, hu * u + pressure, hu * v
       Fy_h, Fy_hu, Fy_hv: ℝ[m, n] = hv, hv * u, hv * v + pressure
       dh: ℝ[m, n] = divergence(h, Fx_h, Fy_h, ax, ay, dx, dy)
       dhu: ℝ[m, n] = (divergence(hu, Fx_hu, Fy_hu, ax, ay, dx, dy)
                      + f * hv)
       dhv: ℝ[m, n] = (divergence(hv, Fx_hv, Fy_hv, ax, ay, dx, dy)
                      - f * hu)
       return [dh, dhu, dhv]

The outputs ``dh``, ``dhu`` and ``dhv`` are rates of change, not changes over
a time step. ``dh`` contains no rotation term, matching the zero in
:math:`\mathbf S`. Rotation still affects the depth indirectly: it changes
``hu`` and ``hv``, and those momenta move water at the next evaluation. The
divisions by ``h`` and the square root require a positive depth; the solver
has no treatment for dry cells.

What is conserved
~~~~~~~~~~~~~~~~~

Because face fluxes cancel in pairs on the periodic grid, the total water
:math:`\sum_{ij}h_{ij}\Delta x\Delta y` is conserved exactly in exact
arithmetic. Rounding errors leave a small residual.

Momentum behaves differently from the nonrotating case. Let
:math:`P_x=\sum_{ij}(hu)_{ij}\Delta x\Delta y` and
:math:`P_y=\sum_{ij}(hv)_{ij}\Delta x\Delta y` be the domain totals. The flux
terms still cancel, but the rotation terms do not, so

.. math::

   \frac{dP_x}{dt}=f P_y, \qquad \frac{dP_y}{dt}=-f P_x.

The total momentum vector rotates, and neither component is conserved on its
own in general. In this example the water starts at rest, so
:math:`P_x = P_y = 0` initially and both stay zero.

Advancing in time with SSPRK3
-----------------------------

The time integrator is the three-stage, third-order strong-stability-preserving
Runge–Kutta method SSPRK(3,3) [GottliebShuRK1998]_. Let :math:`\Delta t` be
the fixed time step and :math:`\mathbf q^n` the grid state after :math:`n`
steps, at time :math:`t^n = n\Delta t`. With the forward Euler map
:math:`E(\mathbf q)=\mathbf q+\Delta t\,\mathcal L(\mathbf q)`, one step is

.. math::

   \begin{aligned}
   \mathbf q^{(1)} &= E(\mathbf q^n),\\
   \mathbf q^{(2)} &= \tfrac34\mathbf q^n+\tfrac14E(\mathbf q^{(1)}),\\
   \mathbf q^{n+1} &= \tfrac13\mathbf q^n+\tfrac23E(\mathbf q^{(2)}).
   \end{aligned}

:math:`\mathbf q^{(1)}` and :math:`\mathbf q^{(2)}` are intermediate stage
states, not solutions at separate physical times. In ``rk3_step`` they are
``q1`` and ``q2``, and the returned value is :math:`\mathbf q^{n+1}`:

.. code-block:: text

   def rk3_step(q: ℝ[3, m, n], g: ℝ, f: ℝ, dx: ℝ, dy: ℝ, Δt: ℝ): ℝ[3, m, n]:
       q1: ℝ[3, m, n] = q + Δt * rhs(q, g, f, dx, dy)
       q2: ℝ[3, m, n] = 0.75 * q + 0.25 * (q1 + Δt * rhs(q1, g, f, dx, dy))
       q_next: ℝ[3, m, n] = q / 3.0 + (2.0 / 3.0) * (q2 + Δt * rhs(q2, g, f, dx, dy))
       return q_next

Each ``rhs`` call works on the full state of its own stage. The Coriolis terms
in the second call use the momenta of ``q1``, not the old ``q``. Rotation is
therefore part of every stage, rather than applied in a separate splitting
step.

Each stage combines states with non-negative weights that sum to one. This is
the property that lets SSPRK3 carry stability properties of a single forward
Euler step over to the full step, provided that the forward Euler map
has the required stability property [GottliebShuRK1998]_. This does not
by itself prove stability for the rotating equations: forward Euler
amplifies a pure inertial oscillation at every nonzero step size. We
therefore check the rotation step separately below. SSPRK3 retains the
time integrator of the nonrotating tutorial while adding the Coriolis
source. For smooth solutions it is third-order accurate in time; the
spatial discretization remains first order.

Choosing the time step
----------------------

The step size is fixed at ``Δt = 0.003``. Two separate checks support this
choice for this example.

The first is the wave Courant number, which compares the distance a signal
can travel in one step with the cell size. We use

.. math::

   C = \Delta t\left(\frac{\max_{ij}(|u_{ij}|+c_{ij})}{\Delta x}
       +\frac{\max_{ij}(|v_{ij}|+c_{ij})}{\Delta y}\right),

with each maximum taken over all cells. At the start the water is at rest
and the deepest cell has :math:`h \approx 1.0434`, which gives
:math:`C \approx 0.147`. We also evaluated :math:`C` for every intermediate
stage state in all 200 steps. The largest value was the initial one,
:math:`C \approx 0.147`, and it decreases slowly as the bump spreads. These
values describe this run; they are not a general stability or
positivity bound for the coupled nonlinear rotating system.

The wave Courant number does not involve :math:`f`, so it says nothing about
whether rotation is resolved in time. The second check is
:math:`|f|\Delta t = 0.015`. One inertial period, :math:`2\pi/f \approx 1.257`,
spans about 419 steps. For the rotation terms alone, one SSPRK3 step
multiplies the size of a turning velocity by
:math:`\sqrt{1-\theta^4/12+\theta^6/36}` with :math:`\theta = |f|\Delta t`.
At :math:`\theta = 0.015` this is smaller than one by about
:math:`2\times10^{-9}`. The discrete rotation is therefore very slightly
damped rather than exactly energy-neutral, but at this step size the effect
is negligible. For this pure-rotation subsystem, the amplification factor
is no greater than one when :math:`|f|\Delta t \leq \sqrt{3}`. This is
not a stability or positivity guarantee for the coupled nonlinear scheme.

The program does not check either quantity while it runs. If you change the
grid, :math:`f`, the bump amplitude or the step size, check :math:`C`,
:math:`|f|\Delta t` and :math:`h > 0` again at every stage.

The initial bump
----------------

The initial surface is a smooth bump centred at :math:`(0.5, 0.5)`, and the
water starts at rest:

.. math::

   \begin{aligned}
   B(x,y) &= \exp\!\left(
     \frac{\cos(2\pi(x-0.5))+\cos(2\pi(y-0.5))-2}{0.12}\right),\\
   h(x,y,0) &= H + A\,B(x,y), \qquad u(x,y,0)=v(x,y,0)=0,
   \end{aligned}

with :math:`H = 1` and amplitude :math:`A = 0.05`. Cosines inside the
exponential make the profile and all its derivatives match across opposite
edges, so the bump fits the periodic domain without a kink at the boundary.
The constant 0.12 controls the width: a smaller value gives a narrower bump.

``initial_state`` samples :math:`B` at the cell centres and returns zero
momentum:

.. code-block:: text

   def initial_state(Nx: ℕ, Ny: ℕ, H: ℝ, amplitude: ℝ): ℝ[3, Nx, Ny]:
       x: ℝ[Nx] = for i:ℕ(Nx) -> (i + 0.5) / Nx
       y: ℝ[Ny] = for j:ℕ(Ny) -> (j + 0.5) / Ny
       π: ℝ = 3.141592653589793
       bump: ℝ[Nx, Ny] = for i:ℕ(Nx) -> for j:ℕ(Ny) -> exp(
           (cos(2 * π * (x[i] - 0.5)) + cos(2 * π * (y[j] - 0.5)) - 2.0) / 0.12)
       h: ℝ[Nx, Ny] = H + amplitude * bump
       zero: ℝ[Nx, Ny] = 0.0 * h
       return [h, zero, zero]

On the 24 × 24 grid no cell centre falls exactly on the peak, so the largest
sampled displacement is about 0.0434, not 0.05. The bump adds water, so the
mean depth starts slightly above :math:`H`, at about :math:`1.00099`. Mass
conservation keeps that mean; it does not bring it back to :math:`H`.

Near its centre the bump is close to a Gaussian with standard deviation
:math:`\sqrt{0.12}/(2\pi) \approx 0.055`. That is narrower than the
deformation radius :math:`L_d = 0.2`, so most of the initial disturbance is
expected to leave as gravity waves. It is also only about 1.3 cells wide,
which matters for the numerical diffusion discussed below.

The forward parameters are chosen for a small, fast demonstration, not copied
from a published benchmark. The inverse experiment below fits only the
rotation rate to synthetic data; no real observations are used.

Running the example
-------------------

The forward part of the program sets the parameters, builds
the initial state and applies
``rk3_step`` 200 times:

.. code-block:: text

   Nx: ℕ = 24
   Ny: ℕ = 24
   H, g, f: ℝ = 1.0, 1.0, 5.0
   # Positive f gives clockwise inertial rotation for x east, y north.
   dx, dy: ℝ = 1.0 / Nx, 1.0 / Ny
   Δt: ℝ = 0.003
   steps: ℕ = 200
   # Fixed Δt is for this example only. Check h > 0 and the wave CFL at
   # every stage if changing parameters; also resolve rotation (|f| * Δt << 1).
   # No wetting/drying, topography, viscosity, or geostrophic well-balancing.
   initial: ℝ[3, Nx, Ny] = initial_state(Nx, Ny, H, 0.05)
   final: ℝ[3, Nx, Ny] = initial
   for step:ℕ(steps):
       final = rk3_step(final, g, f, dx, dy, Δt)

``initial`` keeps the starting state. ``final`` initially refers to that
same state and is replaced, rather than modified in place, on every pass
through the loop, so after the loop it holds only the
last state, at :math:`t = 200\,\Delta t = 0.6`. The program does not store
the states in between. The simulated time is about half of one inertial
period.

The forward part first prints the change in mean depth:

.. math::

   \delta\overline h=\frac1{N_xN_y}\sum_{i=0}^{N_x-1}\sum_{j=0}^{N_y-1}
   \left(h^{\mathrm{final}}_{ij}-h^{\mathrm{initial}}_{ij}\right).

It is zero in exact arithmetic because the face fluxes cancel. With Physika's
default single-precision arithmetic, the printed value was about
:math:`3.1\times10^{-6}`. Running the same functions in double precision gave
about :math:`-7.5\times10^{-15}`, which is consistent with the residual being dominated by
floating-point roundoff.

Results
-------

The figures below were produced by calling the functions of this program,
generated by the Physika compiler, with the same parameters. A plotting script
saved the state after steps 0, 50, 100 and 200 instead of only the last one.
Colours show the surface displacement :math:`\eta = h - H`, and arrows show
the velocity :math:`(u, v)` in every second cell.

.. figure:: /_static/images/rotating_shallow_water_snapshots.png
   :alt: Four panels of surface displacement with velocity arrows at t = 0, 0.15, 0.30 and 0.60 for f = 5
   :width: 100%
   :align: center

   Figure 1: Surface displacement and velocity for :math:`f = 5` after 0, 50,
   100 and 200 steps (:math:`t = 0, 0.15, 0.30, 0.60`). Each panel has its own
   symmetric colour scale, because the displacement shrinks by about a factor
   of ten after the first panel. Arrows use one common scale. The first panel
   has no arrows because the water starts at rest.

In Figure 1, the bump first collapses and sends out a ring-shaped wave. At :math:`t = 0.15` the flow near the centre points outward but is already
turned clockwise.
By :math:`t = 0.30` the ring has spread across most of the square, and the
flow near the centre clearly circulates clockwise around a shallow
depression. By :math:`t = 0.60` waves have crossed the periodic boundaries and
met their copies from neighbouring periods, and a weak raised region sits at
the centre.

To see which features come from rotation, we ran the forward part with
``f`` changed to ``0.0`` and nothing else altered. Figure 2 compares the two
runs at :math:`t = 0.6`. The bottom row shows the relative vorticity
:math:`\zeta = \partial v/\partial x - \partial u/\partial y`, which measures
local spinning. Negative :math:`\zeta` means clockwise rotation. The plotting
script computes it from the cell velocities with centred periodic
differences.

.. figure:: /_static/images/rotating_shallow_water_f0_vs_f5.png
   :alt: Comparison of f = 0 and f = 5 at t = 0.6: surface displacement with arrows and relative vorticity
   :width: 100%
   :align: center

   Figure 2: The same initial bump without rotation (left, :math:`f = 0`) and
   with rotation (right, :math:`f = 5`) after 200 steps, :math:`t = 0.6`. Top:
   surface displacement and velocity. Bottom: relative vorticity. Each row
   uses one colour scale for both runs.

Without rotation, the largest :math:`|\zeta|` is about
:math:`2.5\times10^{-6}`, much smaller than in the rotating run. It
persists in double precision, so it is not merely rounding error. The
spatial discretization and discrete curl diagnostic need not preserve
continuous irrotationality. The centre has
returned to roughly the reference level (:math:`\eta \approx -1\times10^{-4}`).
With rotation, the centre keeps a raised surface (:math:`\eta \approx
3\times10^{-3}`) and a clockwise circulation, with :math:`\zeta \approx
-1.2\times10^{-2}` at the centre. The Coriolis term turned the outward flow
to the right, which is clockwise for :math:`f > 0`. This retained, rotating
remnant is the qualitative behaviour expected from geostrophic adjustment
[Vallis2017]_. This short, coarse run does not show whether the remnant has
reached a steady balanced state.

.. figure:: /_static/images/rotating_shallow_water_diagnostics.png
   :alt: Time series of minimum depth, wave Courant number and normalized perturbation energy for f = 5 and f = 0
   :width: 100%
   :align: center

   Figure 3: Diagnostics for both runs over 200 steps. Left: the smallest
   depth over all cells and Runge–Kutta stages. Centre: the wave Courant
   number :math:`C`, maximized over the stages of each step. Right: the
   perturbation energy divided by its initial value.

Figure 3 shows the checks from the time-step section over the whole run. The
smallest depth over all cells and stages was about 0.9977 with rotation and
0.9961 without, so the depth stayed positive. This is an observation for this
run, not a guarantee: the solver has no positivity limiter. The Courant number
never rose above its initial value of about 0.147. The domain momentum totals
stayed at rounding level (below :math:`2\times10^{-10}`), as expected for water
that starts at rest.

The right panel shows a large loss of energy. We measure the perturbation
energy

.. math::

   E' = \sum_{ij}\left[\frac{(hu)_{ij}^2+(hv)_{ij}^2}{2h_{ij}}
        +\frac g2\left(h_{ij}-H\right)^2\right]\Delta x\Delta y,

which differs from total energy by a constant when mass is conserved
exactly (approximately in floating-point arithmetic). Smooth solutions
of the inviscid continuous equations conserve total energy on this
periodic domain; shocks can dissipate energy. By
:math:`t = 0.6` about 89% of :math:`E'` is gone in both runs. A run with a
four times smaller time step lost the same fraction, to three significant
digits, while runs with :math:`f = 5` at :math:`48 \times 48` and
:math:`96 \times 96` cells, to the same time, lost about 80% and 66%.
These refinement checks used double precision, with time steps 0.0015
and 0.00075 on the finer grids. They indicate that the large loss is
dominated by numerical diffusion from the first-order spatial scheme,
acting on a bump only about 1.3 cells wide on the original grid. Temporal
errors, including the small rotational damping of SSPRK3, are not zero.
A sharper picture would need a finer grid or a higher-order spatial method.

Learning the rotation rate from synthetic velocities
----------------------------------------------------

The final part of the **same Physika program** learns :math:`f` instead of
prescribing it. This separate experiment uses a 12 × 12 grid, the same bump,
:math:`g=H=1` and :math:`\Delta t=0.003`. ``fit_velocity`` calls ``rk3_step``
40 times and returns :math:`\mathbf w(f)=(hu/h,hv/h)` at :math:`t=0.12`.
Noise-free observations are generated once with :math:`f_\star=5`:

.. code-block:: text

   true_f: ℝ = 5.0
   observed: ℝ[2, fit_N, fit_N] = fit_velocity(true_f)

We fit both velocity components in every cell using the normalized error

.. math::

   J(f)=\frac{\operatorname{mean}[(\mathbf w(f)-\mathbf w^{obs})^2]}
             {\operatorname{mean}[(\mathbf w^{obs})^2]}.

Here ``mean`` averages over cells and components. The fixed denominator is
nonzero at this observation time:

.. code-block:: text

   def fit_loss(candidate_f: ℝ): ℝ:
       predicted: ℝ[2, fit_N, fit_N] = fit_velocity(candidate_f)
       return mean((predicted - observed)**2) / mean(observed**2)

Physika's ``grad`` differentiates through all 40 steps, including each
Runge–Kutta stage, with respect to the candidate parameter only. Gradient
descent applies :math:`f_{r+1}=f_r-\alpha J'(f_r)` with :math:`\alpha=100` (``learning_rate``). ``∇`` is Physika's gradient operator:

.. code-block:: text

   learned_f, learning_rate: ℝ = 2.0, 100.0
   epochs: ℕ = 8
   initial_loss: ℝ = fit_loss(learned_f)
   for epoch:ℕ(epochs):
       dJ_df: ℝ = ∇(fit_loss, learned_f)
       learned_f = learned_f - learning_rate * dJ_df
   final_loss: ℝ = fit_loss(learned_f)

After the forward mass diagnostic, the program prints ``true_f``,
``initial_loss``, ``learned_f`` and ``final_loss``. In a standard
single-precision run these were 5, approximately 0.04138, 5 and 0;
the zero is a finite-precision result, not a proof of exact recovery.
Double precision gave :math:`\widehat f\approx4.999999989` and
:math:`J\approx5.7\times10^{-19}`. This step size and iteration count are
chosen for this small experiment, not a general convergence guarantee.

The observations and predictions use the same discretization, so this tests
differentiation and synthetic recovery, not accuracy against real data.
There is no noise, sparse sensing, held-out validation or model mismatch;
the forward solver's numerical diffusion remains. Changing the grid,
observation time or starting guess requires new stability and recovery checks.

Full code
---------

The complete program below produces the forward snapshot for :math:`f=5`
and then runs the separate native parameter fit.
The figures use these same solver functions, with intermediate states
saved by a plotting driver; the comparison also sets :math:`f=0`.

.. code-block:: text

   # Nonlinear rotating shallow water on a periodic unit square, flat bottom.
   # Dimensionless quantities; q = [h, hu, hv], with positive water depth h.
   # Constant Coriolis parameter f: source = [0, f*hv, -f*hu].
   # First-order Rusanov finite volumes + third-order SSPRK(3,3).
   # Adapted from the existing Physika shallow_water_rk3 tutorial.

   def face_speed(a: ℝ[m, n], axis: ℕ): ℝ[m, n]:
       neighbor: ℝ[m, n] = roll(a, -1, axis)
       return 0.5 * (a + neighbor + abs(a - neighbor))

   # Negative conservative flux divergence; axis 0 is x and axis 1 is y.
   def divergence(w: ℝ[m, n], fx: ℝ[m, n], fy: ℝ[m, n],
                  ax: ℝ[m, n], ay: ℝ[m, n], dx: ℝ, dy: ℝ): ℝ[m, n]:
       F: ℝ[m, n] = (0.5 * (fx + roll(fx, -1, 0))
                    - 0.5 * ax * (roll(w, -1, 0) - w))
       G: ℝ[m, n] = (0.5 * (fy + roll(fy, -1, 1))
                    - 0.5 * ay * (roll(w, -1, 1) - w))
       return -(F - roll(F, 1, 0)) / dx - (G - roll(G, 1, 1)) / dy

   def rhs(q: ℝ[3, m, n], g: ℝ, f: ℝ, dx: ℝ, dy: ℝ): ℝ[3, m, n]:
       h, hu, hv: ℝ[m, n] = q[0], q[1], q[2]
       u, v: ℝ[m, n] = hu / h, hv / h
       c: ℝ[m, n] = sqrt(g * h)
       ax: ℝ[m, n] = face_speed(abs(u) + c, 0)
       ay: ℝ[m, n] = face_speed(abs(v) + c, 1)
       pressure: ℝ[m, n] = 0.5 * g * h * h
       # Components of F(q) and G(q), in the order h, hu, hv.
       Fx_h, Fx_hu, Fx_hv: ℝ[m, n] = hu, hu * u + pressure, hu * v
       Fy_h, Fy_hu, Fy_hv: ℝ[m, n] = hv, hv * u, hv * v + pressure
       dh: ℝ[m, n] = divergence(h, Fx_h, Fy_h, ax, ay, dx, dy)
       dhu: ℝ[m, n] = (divergence(hu, Fx_hu, Fy_hu, ax, ay, dx, dy)
                      + f * hv)
       dhv: ℝ[m, n] = (divergence(hv, Fx_hv, Fy_hv, ax, ay, dx, dy)
                      - f * hu)
       return [dh, dhu, dhv]

   # Include rotation in EVERY stage, using that stage's momenta.
   def rk3_step(q: ℝ[3, m, n], g: ℝ, f: ℝ, dx: ℝ, dy: ℝ, Δt: ℝ): ℝ[3, m, n]:
       q1: ℝ[3, m, n] = q + Δt * rhs(q, g, f, dx, dy)
       q2: ℝ[3, m, n] = 0.75 * q + 0.25 * (q1 + Δt * rhs(q1, g, f, dx, dy))
       q_next: ℝ[3, m, n] = q / 3.0 + (2.0 / 3.0) * (q2 + Δt * rhs(q2, g, f, dx, dy))
       return q_next

   # Smooth periodic surface bump, initially at rest.
   def initial_state(Nx: ℕ, Ny: ℕ, H: ℝ, amplitude: ℝ): ℝ[3, Nx, Ny]:
       x: ℝ[Nx] = for i:ℕ(Nx) -> (i + 0.5) / Nx
       y: ℝ[Ny] = for j:ℕ(Ny) -> (j + 0.5) / Ny
       π: ℝ = 3.141592653589793
       bump: ℝ[Nx, Ny] = for i:ℕ(Nx) -> for j:ℕ(Ny) -> exp(
           (cos(2 * π * (x[i] - 0.5)) + cos(2 * π * (y[j] - 0.5)) - 2.0) / 0.12)
       h: ℝ[Nx, Ny] = H + amplitude * bump
       zero: ℝ[Nx, Ny] = 0.0 * h
       return [h, zero, zero]

   Nx: ℕ = 24
   Ny: ℕ = 24
   H, g, f: ℝ = 1.0, 1.0, 5.0
   # Positive f gives clockwise inertial rotation for x east, y north.
   dx, dy: ℝ = 1.0 / Nx, 1.0 / Ny
   Δt: ℝ = 0.003
   steps: ℕ = 200
   # Fixed Δt is for this example only. Check h > 0 and the wave CFL at
   # every stage if changing parameters; also resolve rotation (|f| * Δt << 1).
   # No wetting/drying, topography, viscosity, or geostrophic well-balancing.
   initial: ℝ[3, Nx, Ny] = initial_state(Nx, Ny, H, 0.05)
   final: ℝ[3, Nx, Ny] = initial
   for step:ℕ(steps):
       final = rk3_step(final, g, f, dx, dy, Δt)

   mean_depth_change: ℝ = mean(final[0] - initial[0])
   mean_depth_change

   # Separate inverse experiment: noise-free velocities at t = 0.12.
   fit_N: ℕ = 12
   fit_steps: ℕ = 40
   fit_dx: ℝ = 1.0 / fit_N
   fit_initial: ℝ[3, fit_N, fit_N] = initial_state(fit_N, fit_N, H, 0.05)

   def fit_velocity(candidate_f: ℝ): ℝ[2, fit_N, fit_N]:
       q: ℝ[3, fit_N, fit_N] = fit_initial
       for k:ℕ(fit_steps):
           q = rk3_step(q, g, candidate_f, fit_dx, fit_dx, Δt)
       return [q[1] / q[0], q[2] / q[0]]

   true_f: ℝ = 5.0
   observed: ℝ[2, fit_N, fit_N] = fit_velocity(true_f)

   def fit_loss(candidate_f: ℝ): ℝ:
       predicted: ℝ[2, fit_N, fit_N] = fit_velocity(candidate_f)
       return mean((predicted - observed)**2) / mean(observed**2)

   learned_f, learning_rate: ℝ = 2.0, 100.0
   epochs: ℕ = 8
   initial_loss: ℝ = fit_loss(learned_f)
   for epoch:ℕ(epochs):
       dJ_df: ℝ = ∇(fit_loss, learned_f)
       learned_f = learned_f - learning_rate * dJ_df
   final_loss: ℝ = fit_loss(learned_f)
   true_f
   initial_loss
   learned_f
   final_loss


Limitations
-----------

* The bottom is flat, the Coriolis parameter is constant, and the boundaries
  are periodic.
* There is no physical viscosity, wind forcing, wetting and drying, or
  topography.
* The spatial method is first order. Its numerical diffusion is large on this
  grid and removes most of the wave energy within the run.
* The time step is fixed. The program does not check the Courant number,
  :math:`|f|\Delta t` or positive depth while it runs.
* The scheme is not designed to preserve a balanced, steady rotating state
  exactly.
* No formal convergence study or comparison with real observations was carried
  out. Synthetic parameter recovery is not validation of the physical model.

References
----------

.. [Vallis2017] G. K. Vallis. *Atmospheric and Oceanic Fluid Dynamics:
   Fundamentals and Large-Scale Circulation*, 2nd edition. Cambridge
   University Press, 2017. DOI: https://doi.org/10.1017/9781107588417

.. [LeVequeFVM2002] R. J. LeVeque. *Finite Volume Methods for Hyperbolic
   Problems*. Cambridge University Press, 2002.
   DOI: https://doi.org/10.1017/CBO9780511791253

.. [Rusanov1962] V. V. Rusanov. “The calculation of the interaction of
   non-stationary shock waves and obstacles.” *USSR Computational Mathematics
   and Mathematical Physics*, 1(2), 304–320, 1962.
   DOI: https://doi.org/10.1016/0041-5553(62)90062-9

.. [ClawpackSW] R. J. LeVeque. “The shallow water equations.” *Riemann
   Problems and Jupyter Solutions* (Clawpack Riemann book).
   https://www.clawpack.org/riemann_book/html/Shallow_water.html

.. [GottliebShuRK1998] S. Gottlieb and C.-W. Shu. “Total variation
   diminishing Runge–Kutta schemes.” *Mathematics of Computation*, 67(221),
   73–85, 1998. DOI: https://doi.org/10.1090/S0025-5718-98-00913-2
