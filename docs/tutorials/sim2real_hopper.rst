Sim-to-Real in Physika: A Hopping Robot on Sand
===============================================

Introduction
------------

In this tutorial we use Physika to do a **sim-to-real** task on a small example: a simulator predicts one hop height, the real robot gives another, and we fit the simulator to a little real data. The **sim-to-real gap** is the discrepancy between a simulator and the real system [Aljalbout2025]_.

The example is a one-legged hopper with a spring leg, hopping straight up and down. We want the top of the hop to reach 0.60 m. The simulator says a thrust of about 4.7 N does it. On the real robot, which hops on sand, the same thrust reaches only 0.41 m, and it needs about 10.9 N.

There is no hardware, so the "real" robot is a second Physika program that the fit never sees. We run two short tests on it, fit the simulator to them, and then check it on thrusts it has not seen. Every force in the simulator has a unit, which Physika checks before the program runs.


Step 1: Define the Simulator
----------------------------

The hopper is a body of mass :math:`M = 1` kg on a spring leg of rest length :math:`L_0 = 0.30` m, moving only up and down. We track the height :math:`y` and the speed :math:`v`, positive upward. The leg is squashed by

.. math::
    :nowrap:

    \begin{equation}
    \delta = L_0 - y,
    \label{squash}
    \end{equation}

and it only pushes while :math:`\delta > 0`. The acceleration is

.. math::
    :nowrap:

    \begin{equation}
    a = -g + \frac{F}{M},
    \label{accel}
    \end{equation}

with :math:`F = 0` in the air and, in contact,

.. math::
    :nowrap:

    \begin{equation}
    F = k\,\delta - c\,v - \mu\,\sigma - \beta\,\sigma\, v^2 + T\,\frac{\sigma^2 + \sigma}{2},
    \qquad \sigma = \operatorname{sign}(v).
    \label{force}
    \end{equation}

Here :math:`k` is the stiffness, :math:`c` the damping, :math:`T` the thrust, and :math:`\mu` and :math:`\beta` are the sand: a constant friction and a drag on :math:`v^2`. Both act against the motion, which is why they carry :math:`\sigma`. The simulator starts without sand, :math:`\mu = \beta = 0`.

The thrust should only act on the way up. The factor :math:`(\sigma^2 + \sigma)/2` is 1 for :math:`\sigma = 1` and 0 for :math:`\sigma = -1` or 0, so no ``if`` is needed.

At :math:`y = 0.25` m and :math:`v = -2` m/s, with :math:`k = 400`, :math:`c = 1` and no thrust, the spring gives :math:`400 \times 0.05 = 20` N and the damper gives 2 N. So :math:`F = 22` N and :math:`a = -9.81 + 22 = 12.19` m/s². On the way up at :math:`v = 2` m/s with :math:`T = 12`, the same height gives :math:`F = 20 - 2 + 12 = 30` N and :math:`a = 20.19` m/s².

The force term of equation :math:`\eqref{force}` in Physika, with units:

.. code-block:: text

    g: ℝ = 9.81
    L0: ℝ = 0.3
    dt: ℝ = 0.004

    def sign(v: ℝ): ℝ:
        s: ℝ = 0.0
        if v > 0.0:
            s = 1.0
        if v < 0.0:
            s = -1.0
        return s

    def accel(δ: ℝ ← [m], v: ℝ ← [m, s**-1], σ: ℝ, T: ℝ ← [kg, m, s**-2],
              k: ℝ ← [kg, s**-2], c: ℝ ← [kg, s**-1], μ: ℝ ← [kg, m, s**-2],
              β: ℝ ← [kg, m**-1], M: ℝ ← [kg]): ℝ ← [m, s**-2]:
        return (k * δ - c * v - μ * σ - β * σ * v * v + T * (σ * σ + σ) / 2.0) / M

The part after ``←`` is the unit of that value. The mass is called ``M`` because ``m`` is the metre. The ``return`` line is equation :math:`\eqref{force}` divided by :math:`M`.

Every term of :math:`F` has to come out in newtons, or Physika refuses to add it. Table 1 shows the units of each term.

.. list-table:: Table 1: Units of each term of the force F. Each term comes out in kg m s⁻², which is a newton.
    :header-rows: 1
    :width: 70%
    :widths: 34 38 28

    * - Term
      - Units
      - Result
    * - :math:`k\,\delta`
      - kg s⁻² × m
      - kg m s⁻²
    * - :math:`c\,v`
      - kg s⁻¹ × m s⁻¹
      - kg m s⁻²
    * - :math:`\mu\,\sigma`
      - kg m s⁻²
      - kg m s⁻²
    * - :math:`\beta\,\sigma\,v^2`
      - kg m⁻¹ × m² s⁻²
      - kg m s⁻²
    * - :math:`T\,(\sigma^2+\sigma)/2`
      - kg m s⁻²
      - kg m s⁻²

Writing the drag as :math:`\beta\,\sigma\,v` instead of :math:`v^2` gives kg s⁻¹, and Physika flags it before the program runs.

For the time step we use semi-implicit Euler, with the new speed in the height update:

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    v_{\text{new}} &= v + \Delta t\, a, \\
    y_{\text{new}} &= y + \Delta t\, v_{\text{new}},
    \end{aligned}
    \label{step}
    \end{equation}

with :math:`\Delta t = 0.004` s. For the falling body above, :math:`v_{\text{new}} = -2 + 0.004 \times 12.19 = -1.9512` m/s and :math:`y_{\text{new}} = 0.2422` m.

.. code-block:: text

    def step(y: ℝ, v: ℝ, T: ℝ, q: ℝ[4]): ℝ[2]:
        δ: ℝ = L0 - y
        a: ℝ = -g
        if δ > 0.0:
            σ: ℝ = sign(v)
            a = a + accel(δ, v, σ, T, q[0], q[1], q[2], q[3], 1.0)
        w: ℝ = v + dt * a
        return [y + dt * w, w]

The four leg numbers ``q = [k, c, μ, β]`` travel together as one vector, because the fit in Step 5 changes all of them at once. The ``if`` is the contact rule: in the air the acceleration is just gravity. Calling ``step(0.25, -2.0, 0.0, [400.0, 1.0, 0.0, 0.0])`` returns :math:`[0.2422, -1.9512]`, matching the hand calculation.

As a check, with no damping, no sand and no thrust, a body dropped from 0.55 m comes back to 0.5502 m, so the stepping loses almost no energy.

Step 2: Define the Real Robot
-----------------------------

The simulator needs something to be compared with, so the real robot is a second program, written separately from ``step``. The sand is in the force and the time step is finer, so the fit cannot simply recover its own equations.

The sand pushes back harder the deeper the foot sinks, and harder the faster it moves:

.. math::
    :nowrap:

    \begin{equation}
    F_{\text{real}} = 400\,\delta - v - 30\,\delta\,\sigma - 0.3\,\sigma\, v^2 + T\,\frac{\sigma^2 + \sigma}{2}.
    \label{real-force}
    \end{equation}

The spring and the damper are the same as in equation :math:`\eqref{force}`. The depth term :math:`30\,\delta\,\sigma` follows measurements on a plate pushed through sand, where the resistance at slow speed is nearly proportional to depth [Li2013]_. The speed term :math:`0.3\,\sigma\, v^2` follows the stopping force of a ball dropped into sand, which has a part that grows with speed squared [Katsuragi2007]_. The numbers 30 and 0.3 are ours. There is no constant friction :math:`\mu` here.

At the falling state of Step 1, :math:`y = 0.25` m and :math:`v = -2` m/s, the depth term gives :math:`30 \times 0.05 = 1.5` N and the drag gives :math:`0.3 \times 4 = 1.2` N, both pushing up. So :math:`F_{\text{real}} = 20 + 2 + 1.5 + 1.2 = 24.7` N and :math:`a = 14.89` m/s², against 12.19 m/s² for the simulator. The sand stops the fall 2.7 m/s² harder than the simulator expects, and this difference is what the fit has to find.

.. code-block:: text

    def real_step(y: ℝ, v: ℝ, T: ℝ): ℝ[2]:
        for j:ℕ(4):
            δ: ℝ = L0 - y
            a: ℝ = -g
            if δ > 0.0:
                σ: ℝ = sign(v)
                a = a + 400.0 * δ - v - 30.0 * δ * σ - 0.3 * σ * v * v + T * (σ * σ + σ) / 2.0
            v = v + 0.25 * dt * a
            y = y + 0.25 * dt * v
        return [y, v]

The loop takes four sub-steps of :math:`\Delta t/4`, each the update of equation :math:`\eqref{step}`, so one call still moves the robot forward by :math:`\Delta t`. The force is equation :math:`\eqref{real-force}` with the numbers written in directly. The units are left off here because this function stands in for hardware and is not part of what we are building.

The two programs also integrate differently. The finer step alone moves the top of a hop by less than 1 cm, while the sand moves it by about 0.31 m at thrust 12, so what the fit finds is the sand.


Step 3: Generate the Real Data
------------------------------

A sensor on a real robot reports heights with some error. We run the real robot of Step 2 and add noise to what it gives:

.. math::
    :nowrap:

    \begin{equation}
    y^{\text{meas}}_i = y^{\text{real}}_i + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0,\ 0.003^2).
    \label{noisy-data}
    \end{equation}

Each :math:`\varepsilon_i` is drawn independently, with a standard deviation of 3 mm. The fit only ever sees :math:`y^{\text{meas}}`.

Both robots start at rest at :math:`y = 0.55` m. The body falls 0.25 m to the rest length :math:`L_0 = 0.30` m in :math:`\sqrt{2 \times 0.25 / 9.81} = 0.23` s, about 56 steps, and then the leg takes over. We record 450 steps, which is 1.8 s.

.. code-block:: text

    physika.seed(0)

    SIM: ℝ = 0.0
    REAL: ℝ = 1.0

    def hop(T: ℝ, who: ℝ, q: ℝ[4], n: ℕ): ℝ[n]:
        y: ℝ = 0.55
        v: ℝ = 0.0
        s: ℝ[2] = [y, v]
        h: ℝ[n] = zeros(n)
        for i:ℕ(n):
            if who > 0.5:
                s = real_step(y, v, T)
            else:
                s = step(y, v, T, q)
            y = s[0]
            v = s[1]
            h[i] = y
        return h

``hop`` returns the height at each of ``n`` steps. The flag ``who`` picks the program: ``SIM`` runs the simulator of Step 1 and ``REAL`` runs the real robot of Step 2. Only the simulator reads ``q``. The return type ``ℝ[n]`` gives the length of the result.

We run two tests on the real robot. In the first the thrust is 0, so the robot is dropped and bounces on its leg. In the second the thrust is 12 N, so it hops. The two tests reach different speeds, and the sand resists differently at different speeds.

.. code-block:: text

    noise_drop: ℝ[450] ~ 𝒩(0.0, 0.003, 450)
    noise_hop: ℝ[450] ~ 𝒩(0.0, 0.003, 450)
    plain: ℝ[4] = [400.0, 1.0, 0.0, 0.0]
    y_drop: ℝ[450] = hop(0.0, REAL, plain, 450) + noise_drop
    y_hop: ℝ[450] = hop(12.0, REAL, plain, 450) + noise_hop

The ``~`` draws a sample. ``𝒩(0.0, 0.003, 450)`` gives 450 independent values with mean 0 and standard deviation 0.003, one for each step, which are the :math:`\varepsilon_i` of equation :math:`\eqref{noisy-data}`. Adding them to the real heights gives ``y_drop`` and ``y_hop``. The vector ``plain`` is the plain simulator, :math:`k = 400`, :math:`c = 1` and no sand. ``hop`` asks for a ``q`` even though the real robot ignores it, and we reuse ``plain`` later for the plain simulator.

``physika.seed(0)`` fixes the random draw before the noise is sampled, so running the program again on the same machine gives the same numbers. Another machine can differ in the last digit.

Step 4: Define the Loss
-----------------------

The loss measures how far the simulator's heights are from the measured ones. For one test we run the simulator with thrust :math:`T` and leg numbers :math:`q = [k, c, \mu, \beta]`, and average the squared miss over the :math:`N = 450` steps:

.. math::
    :nowrap:

    \begin{equation}
    \mathcal{L}_T(q) = \frac{1}{N} \sum_{i=1}^{N} \left( y^{\text{sim}}_i(T, q) - y^{\text{meas}}_i \right)^2.
    \label{miss}
    \end{equation}

The measured heights carry the noise of equation :math:`\eqref{noisy-data}`, so the loss cannot reach zero, even for a perfect simulator. Each term is then :math:`\varepsilon_i^2`, which averages :math:`0.003^2 = 9 \times 10^{-6}`. Two tests are added below, so the floor is :math:`1.8 \times 10^{-5}`.

.. code-block:: text

    # (1 / 450) Σ (y_sim - y_measured)²
    def miss(T: ℝ, q: ℝ[4], data: ℝ[450]): ℝ:
        d: ℝ[450] = hop(T, SIM, q, 450) - data
        return ∑(d * d) / 450.0

``hop`` is the function from Step 3, run on the simulator. The subtraction gives the miss at every step and ``∑`` adds up the squares.

The fit does not move :math:`q` directly. It moves four numbers :math:`w`, and :math:`q` follows from them:

.. math::
    :nowrap:

    \begin{equation}
    q = \left[\, 100\,w_0,\ \ w_1,\ \ 4\,w_2^2,\ \ w_3^2 \,\right].
    \label{phys}
    \end{equation}

The stiffness is around 400 and the damping around 1, so dividing by 100 puts :math:`w_0` on the same scale as the rest. The factor 4 on friction is a scaling choice in the same spirit. Friction and drag are squares, which keeps them positive. A negative friction would push along the motion.

The squares also matter for the gradient. We have :math:`d\mu/dw_2 = 8\,w_2`, which is 2.4 at :math:`w_2 = 0.3` and 0 at :math:`w_2 = 0`. At zero the slope of the loss with respect to :math:`w_2` is 0 as well, so :math:`w_2` never leaves it. Starting a strength at 0 therefore switches that effect off for the whole fit.

.. code-block:: text

    # fitted numbers to simulator constants: the strengths are squares, so they can never be negative
    def phys(w: ℝ[4]): ℝ[4]:
        return [100.0 * w[0], w[1], 4.0 * w[2] * w[2], w[3] * w[3]]

The loss we minimize is the sum over the two tests of Step 3, :math:`\mathcal{L}_{\text{drop}}` at thrust 0 and :math:`\mathcal{L}_{\text{hop}}` at thrust 12, each one equation :math:`\eqref{miss}`:

.. math::
    :nowrap:

    \begin{equation}
    \mathcal{L}(w) = \mathcal{L}_{\text{drop}}\big(q(w)\big) + \mathcal{L}_{\text{hop}}\big(q(w)\big).
    \label{loss}
    \end{equation}

.. code-block:: text

    # two tests, a drop (thrust 0) and a hop (thrust 12). the two errors add up
    def lossf(w: ℝ[4], y_drop: ℝ[450], y_hop: ℝ[450]): ℝ:
        q: ℝ[4] = phys(w)
        return miss(0.0, q, y_drop) + miss(12.0, q, y_hop)


Step 5: Fit with Gradient Descent
---------------------------------

We give each entry of :math:`w` its own learning rate, :math:`\eta = [40, 40, 4, 4]`, and run 300 steps. These values are our choice.

.. math::
    :nowrap:

    \begin{equation}
    w_{k+1} = w_k - \eta \odot \nabla \mathcal{L}(w_k),
    \label{descent}
    \end{equation}

where :math:`\odot` multiplies element by element.

.. code-block:: text

    # w ← w - η ∇loss, on w = [k / 100, c, friction strength, drag strength]
    # a strength that starts at 0 stays 0, because the slope of its square is 0 there
    def fit(start: ℝ[4], epochs: ℕ): ℝ[4]:
        w: ℝ[4] = start
        η: ℝ[4] = [40.0, 40.0, 4.0, 4.0]
        for it:ℕ(epochs):
            grad: ℝ[4] = ∇(lossf(w, y_drop, y_hop), w)
            w = w - η * grad
        return w

``∇(lossf(w, y_drop, y_hop), w)`` is the gradient of the loss with respect to ``w``, taken through the 900 simulator steps of the two tests.

In the first step, from :math:`w = [4, 1, 0, 0]`, the loss is 0.037 and the gradient is about [0.0074, -0.0185, 0, 0]. The stiffness entry is positive and the damping entry is negative, so the update lowers :math:`k` and raises :math:`c`. Multiplying by :math:`\eta` gives [0.296, -0.741, 0, 0], and subtracting that takes :math:`w` to about [3.704, 1.741, 0, 0]. The last two entries are 0, so the strengths do not move.

We do not know which sand effect is missing, so we fit three times. The sand may act as a constant friction :math:`\mu` or as a drag :math:`\beta` that grows with :math:`v^2`. A strength that starts at 0 stays at 0, so the starting point decides which of the two can move:

.. code-block:: text

    w_none: ℝ[4] = fit([4.0, 1.0, 0.0, 0.0], 300)
    w_fric: ℝ[4] = fit([4.0, 1.0, 0.3, 0.0], 300)
    w_drag: ℝ[4] = fit([4.0, 1.0, 0.0, 0.3], 300)

All three start from :math:`k = 400` and :math:`c = 1`. The first fit has both strengths at 0, so only :math:`k` and :math:`c` change. The second starts the friction at 0.3, which is :math:`\mu = 4 \times 0.3^2 = 0.36`. The third starts the drag at 0.3, which is :math:`\beta = 0.3^2 = 0.09`. Each result is named after the effect it allows.

Step 6: Find the Missing Effect
-------------------------------

The three fits of Step 5 are all trying to match the same data, so we can compare them by their loss. A simulator that is correct should land near the noise floor of Step 4, :math:`1.8 \times 10^{-5}`. A loss far above it means the simulator still misses by more than the noise can explain.

.. code-block:: text

    l0: ℝ = lossf(w_none, y_drop, y_hop)
    l1: ℝ = lossf(w_fric, y_drop, y_hop)
    l2: ℝ = lossf(w_drag, y_drop, y_hop)
    print([l0, l1, l2])

Table 2 lists the three losses the program prints, next to the noise floor.

.. list-table:: Table 2: Loss of each fit on the two tests, against the noise floor. Printed by the code above.
    :header-rows: 1
    :width: 70%
    :widths: 40 60

    * - Fit
      - Loss
    * - noise floor
      - :math:`1.8 \times 10^{-5}`
    * - neither
      - :math:`1.65 \times 10^{-4}`
    * - friction
      - :math:`1.7 \times 10^{-4}`
    * - drag
      - :math:`3.02 \times 10^{-5}`

With only :math:`k` and :math:`c` free, the loss is 9.2 times the floor, so something is missing. Adding friction leaves it where it was. Adding drag brings it down to 1.7 times the floor.

We want the program to make this call itself. Let :math:`F = 2 \times 0.003^2` be the floor, :math:`\mathcal{L}_{\text{none}}` the loss of the numbers-only fit, and :math:`\mathcal{L}_c` the loss of a candidate :math:`c`. An effect is missing when

.. math::
    :nowrap:

    \begin{equation}
    \mathcal{L}_{\text{none}} > 1.8\,F
    \quad \text{and} \quad
    \mathcal{L}_c < 0.6\,\mathcal{L}_{\text{none}}.
    \label{rule}
    \end{equation}

In words, the numbers-only loss is clearly above the floor, and a candidate brings it down to 60 percent or less. If both candidates pass, the lower loss wins. The numbers 1.8 and 0.6 are our own choice.

Here :math:`1.8\,F = 3.2 \times 10^{-5}`, and the numbers-only loss is above it. The second threshold is :math:`0.6\,\mathcal{L}_{\text{none}} = 9.9 \times 10^{-5}`. Friction at :math:`1.7 \times 10^{-4}` is above it and fails. Drag at :math:`3.02 \times 10^{-5}` is below it and passes.

.. code-block:: text

    # l0 is the error with numbers only, l1 and l2 with friction, then drag added.
    # an effect is missing when l0 is over 1.8 times the noise floor and a candidate cuts it
    # to 60 percent or less. 0: none
    def diagnose(l0: ℝ, l1: ℝ, l2: ℝ, floor: ℝ): ℝ:
        dec: ℝ = 0.0
        if l0 > 1.8 * floor:
            if l1 < 0.6 * l0:
                dec = 1.0
            if l2 < 0.6 * l0:
                if l2 < l1:
                    dec = 2.0
        return dec

    def best(d: ℝ, w_none: ℝ[4], w_fric: ℝ[4], w_drag: ℝ[4]): ℝ[4]:
        r: ℝ[4] = w_none
        if d > 0.5:
            r = w_fric
        if d > 1.5:
            r = w_drag
        return r

``diagnose`` is equation :math:`\eqref{rule}` as ``if`` statements. It starts at 0, meaning nothing is missing, and the two tests can raise it to 1 for friction or 2 for drag. The drag test comes last, so when both pass and drag has the lower loss, the 2 replaces the 1. ``best`` returns the :math:`w` that goes with that number.

.. code-block:: text

    # two tests are added in the loss, so the noise floor is 2 * 0.003 squared
    dec: ℝ = diagnose(l0, l1, l2, 2.0 * 0.003 * 0.003)
    print(dec)
    wb: ℝ[4] = best(dec, w_none, w_fric, w_drag)

The floor passed in is :math:`2 \times 0.003^2`, because the loss adds two tests and each contributes :math:`0.003^2`.

Step 7: Retune the Thrust and Test on New Thrusts
-------------------------------------------------

We want the thrust that makes the hopper reach 0.60 m. The plain simulator gives one thrust and the real robot needs another. The fitted simulator should give one that works on the real robot.

The hops keep growing for a while, so there is no steady height. We take the highest point between 1.8 s and 3.0 s, which is steps 451 to 750:

.. math::
    :nowrap:

    \begin{equation}
    y_{\text{apex}}(T) = \max_{451 \le i \le 750} \; y_i(T).
    \label{apex}
    \end{equation}

.. code-block:: text

    # top of the hop: the highest point after the first 450 steps
    def apex(T: ℝ, who: ℝ, q: ℝ[4]): ℝ:
        h: ℝ[750] = hop(T, who, q, 750)
        top: ℝ = max(h[450:])
        return top

``h[450:]`` keeps everything after the first 450 entries.

A larger thrust gives a higher apex, so we can find the right thrust by bisection. Start with the interval [0, 40]. Try its midpoint. If the apex is below 0.60, the answer is in the upper half, otherwise in the lower half. After 12 halvings the interval is 0.01 wide, and we return its middle.

.. code-block:: text

    # bisection on the thrust so that the hop reaches 0.60 m
    def design(who: ℝ, q: ℝ[4]): ℝ:
        lo: ℝ = 0.0
        hi: ℝ = 40.0
        for it:ℕ(12):
            mid: ℝ = 0.5 * (lo + hi)
            if apex(mid, who, q) < 0.6:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

``who`` says which program to tune on. We design the thrust on a simulator, then run it on the real robot and see how high it gets. ``ours`` holds the leg numbers of the drag fit and ``fitonly`` those of the numbers-only fit.

.. code-block:: text

    ours: ℝ[4] = phys(wb)
    fitonly: ℝ[4] = phys(w_none)
    print(design(SIM, plain))
    print(design(REAL, plain))
    print(apex(design(SIM, plain), REAL, plain))
    print(apex(design(SIM, fitonly), REAL, plain))
    print(apex(design(SIM, ours), REAL, plain))

The first two lines print the thrust the bisection finds on the plain simulator, 4.71 N, and on the real robot itself, 10.88 N. The last three print the height the real robot reaches with a thrust designed on the plain simulator, on the numbers-only fit and on the drag fit: 0.411 m, 0.605 m and 0.600 m. The plain simulator's thrust falls 0.19 m short on the real robot. Both fits land within a centimetre of 0.60 m.

A thrust tuned for one height proves little, because the fit has seen thrusts 0 and 12. So we test on three it has not seen: 8, 16 and 25. For each, we compare the apex the simulator predicts with the apex of the real robot,

.. math::
    :nowrap:

    \begin{equation}
    e(T) = y^{\text{sim}}_{\text{apex}}(T) - y^{\text{real}}_{\text{apex}}(T),
    \label{heldout}
    \end{equation}

so a positive error means the simulator predicts a hop that is too high.

.. code-block:: text

    # thrusts the fit never saw: predicted top height minus the real top height, for
    # the plain simulator, the numbers-only fit and ours
    def heldout(T: ℝ): ℝ[3]:
        top: ℝ = apex(T, REAL, plain)
        return [apex(T, SIM, plain) - top, apex(T, SIM, fitonly) - top, apex(T, SIM, ours) - top]

    print(heldout(8.0))
    print(heldout(16.0))
    print(heldout(25.0))

Table 3 gives the errors in centimetres.

.. list-table:: Table 3: Predicted apex minus real apex, in cm, at three thrusts the fit never saw (N). Printed by the code above.
    :header-rows: 1
    :width: 80%
    :widths: 16 28 28 28

    * - Thrust
      - Plain simulator
      - Numbers-only fit
      - Drag fit
    * - 8
      - 26.2
      - -0.8
      - 0.2
    * - 16
      - 30.1
      - 1.3
      - 0.4
    * - 25
      - 52.0
      - 6.0
      - 1.4

The plain simulator predicts hops 26 to 52 cm too high. Fitting only :math:`k` and :math:`c` brings that down to between 1 and 6 cm, and the drag fit does better at every thrust. Thrust 25 is twice the largest thrust the fit used, and it has the largest error for both fits. For the single target height above, the numbers-only fit was already enough.

Figure 1 shows a hop. The commented last line of the program runs thrust 12 on the real robot, the plain simulator and the fitted simulator for 3 s and hands the three height arrays to ``plot_hops``.

.. note::
   ``plot_hops`` is not a built-in Physika function. To draw the figure, add the
   following helper to ``physika/runtime.py`` and uncomment the last line of the program:

   .. code-block:: python

      def plot_hops(real, plain, ours, dt=0.004):
          import numpy as np
          import matplotlib.pyplot as plt

          time = dt * np.arange(1, len(real) + 1)
          plt.figure(figsize=(6, 4))
          plt.plot(time, plain.detach().numpy(), "--", color="gray", linewidth=2, label="plain simulator")
          plt.plot(time, ours.detach().numpy(), color="#1f77b4", linewidth=4, label="fitted simulator")
          plt.plot(time, real.detach().numpy(), color="black", linewidth=1.5, label="real robot")
          plt.axhline(0.3, color="tab:brown", linestyle=":", linewidth=1)
          plt.xlabel("time (s)")
          plt.ylabel("body height (m)")
          plt.legend(loc="upper left")
          plt.grid(True)
          plt.tight_layout()
          plt.savefig("sim2real_hops.png", dpi=150)
          plt.close()

.. figure:: /_static/tutorial_files/sim2real_hops.png
   :alt: Body height over 3 seconds at thrust 12. The plain simulator's hops climb towards 0.94 m, while the real robot and the fitted simulator stay together below about 0.65 m.
   :align: center
   :width: 60%

   Figure 1: Body height at thrust 12 N for the real robot, the plain simulator and the fitted simulator. The dotted line is the leg rest length, 0.30 m. Generated with the helper above.

The fitted simulator follows the real robot through all the hops. The plain simulator climbs higher on each one, because it has no sand to take the energy out.


Summary
-------

The thrust designed on the fitted simulator takes the real robot to 0.600 m, where the thrust from the plain simulator reached only 0.41 m. The numbers-only fit already reaches the target height. The drag term matters for thrusts well outside the fitted ones. The real sand also has a depth term and the candidates were only constant friction and drag, so the drag fit may be standing in for both. With real measurements, ``y_drop`` and ``y_hop`` would be replaced by measured heights.

Full Code
---------

.. code-block:: text

    # Sand: a spring-leg robot hops, and the simulator is missing the sand.
    # The "real" robot is a second program, written differently (finer steps, sand that resists with
    # depth, speed-squared drag). It is a stand-in, not hardware, and the fit never sees it.
    # q = [k, c, μ, β]: stiffness, damping, sand friction, sand drag. Real sand: 400, 1, 30 per metre of depth, 0.3
    physika.seed(0)

    g: ℝ = 9.81
    L0: ℝ = 0.3
    dt: ℝ = 0.004
    SIM: ℝ = 0.0
    REAL: ℝ = 1.0

    def sign(v: ℝ): ℝ:
        s: ℝ = 0.0
        if v > 0.0:
            s = 1.0
        if v < 0.0:
            s = -1.0
        return s

    # a = (k δ - c v - μ σ - β σ v² + T (σ² + σ) / 2) / M, with σ = sign(v)
    # every term is a force, so a wrong term is flagged by the units
    def accel(δ: ℝ ← [m], v: ℝ ← [m, s**-1], σ: ℝ, T: ℝ ← [kg, m, s**-2],
              k: ℝ ← [kg, s**-2], c: ℝ ← [kg, s**-1], μ: ℝ ← [kg, m, s**-2],
              β: ℝ ← [kg, m**-1], M: ℝ ← [kg]): ℝ ← [m, s**-2]:
        return (k * δ - c * v - μ * σ - β * σ * v * v + T * (σ * σ + σ) / 2.0) / M

    # δ = L0 - y, a = -g + accel (in contact, δ > 0), v' = v + dt a, y' = y + dt v'
    def step(y: ℝ, v: ℝ, T: ℝ, q: ℝ[4]): ℝ[2]:
        δ: ℝ = L0 - y
        a: ℝ = -g
        if δ > 0.0:
            σ: ℝ = sign(v)
            a = a + accel(δ, v, σ, T, q[0], q[1], q[2], q[3], 1.0)
        w: ℝ = v + dt * a
        return [y + dt * w, w]

    # the same step on the real robot: sand that resists with depth (30 δ σ) and speed squared (0.3 σ v²),
    # taken in four finer sub-steps of dt / 4
    def real_step(y: ℝ, v: ℝ, T: ℝ): ℝ[2]:
        for j:ℕ(4):
            δ: ℝ = L0 - y
            a: ℝ = -g
            if δ > 0.0:
                σ: ℝ = sign(v)
                a = a + 400.0 * δ - v - 30.0 * δ * σ - 0.3 * σ * v * v + T * (σ * σ + σ) / 2.0
            v = v + 0.25 * dt * a
            y = y + 0.25 * dt * v
        return [y, v]

    # the height of the body at each of n steps, dropped from 0.55 m (q is not used by the real robot)
    def hop(T: ℝ, who: ℝ, q: ℝ[4], n: ℕ): ℝ[n]:
        y: ℝ = 0.55
        v: ℝ = 0.0
        s: ℝ[2] = [y, v]
        h: ℝ[n] = zeros(n)
        for i:ℕ(n):
            if who > 0.5:
                s = real_step(y, v, T)
            else:
                s = step(y, v, T, q)
            y = s[0]
            v = s[1]
            h[i] = y
        return h

    # top of the hop: the highest point after the first 450 steps
    def apex(T: ℝ, who: ℝ, q: ℝ[4]): ℝ:
        h: ℝ[750] = hop(T, who, q, 750)
        top: ℝ = max(h[450:])
        return top

    # (1 / 450) Σ (y_sim - y_measured)²
    def miss(T: ℝ, q: ℝ[4], data: ℝ[450]): ℝ:
        d: ℝ[450] = hop(T, SIM, q, 450) - data
        return ∑(d * d) / 450.0

    # fitted numbers to simulator constants: the strengths are squares, so they can never be negative
    def phys(w: ℝ[4]): ℝ[4]:
        return [100.0 * w[0], w[1], 4.0 * w[2] * w[2], w[3] * w[3]]

    # two tests, a drop (thrust 0) and a hop (thrust 12). the two errors add up
    def lossf(w: ℝ[4], y_drop: ℝ[450], y_hop: ℝ[450]): ℝ:
        q: ℝ[4] = phys(w)
        return miss(0.0, q, y_drop) + miss(12.0, q, y_hop)

    # bisection on the thrust so that the hop reaches 0.60 m
    def design(who: ℝ, q: ℝ[4]): ℝ:
        lo: ℝ = 0.0
        hi: ℝ = 40.0
        for it:ℕ(12):
            mid: ℝ = 0.5 * (lo + hi)
            if apex(mid, who, q) < 0.6:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    noise_drop: ℝ[450] ~ 𝒩(0.0, 0.003, 450)
    noise_hop: ℝ[450] ~ 𝒩(0.0, 0.003, 450)
    plain: ℝ[4] = [400.0, 1.0, 0.0, 0.0]
    y_drop: ℝ[450] = hop(0.0, REAL, plain, 450) + noise_drop
    y_hop: ℝ[450] = hop(12.0, REAL, plain, 450) + noise_hop

    # w ← w - η ∇loss, on w = [k / 100, c, friction strength, drag strength]
    # a strength that starts at 0 stays 0, because the slope of its square is 0 there
    def fit(start: ℝ[4], epochs: ℕ): ℝ[4]:
        w: ℝ[4] = start
        η: ℝ[4] = [40.0, 40.0, 4.0, 4.0]
        for it:ℕ(epochs):
            grad: ℝ[4] = ∇(lossf(w, y_drop, y_hop), w)
            w = w - η * grad
        return w

    # l0 is the error with numbers only, l1 and l2 with friction, then drag added.
    # an effect is missing when l0 is over 1.8 times the noise floor and a candidate cuts it
    # to 60 percent or less. 0: none
    def diagnose(l0: ℝ, l1: ℝ, l2: ℝ, floor: ℝ): ℝ:
        dec: ℝ = 0.0
        if l0 > 1.8 * floor:
            if l1 < 0.6 * l0:
                dec = 1.0
            if l2 < 0.6 * l0:
                if l2 < l1:
                    dec = 2.0
        return dec

    def best(d: ℝ, w_none: ℝ[4], w_fric: ℝ[4], w_drag: ℝ[4]): ℝ[4]:
        r: ℝ[4] = w_none
        if d > 0.5:
            r = w_fric
        if d > 1.5:
            r = w_drag
        return r

    w_none: ℝ[4] = fit([4.0, 1.0, 0.0, 0.0], 300)
    w_fric: ℝ[4] = fit([4.0, 1.0, 0.3, 0.0], 300)
    w_drag: ℝ[4] = fit([4.0, 1.0, 0.0, 0.3], 300)
    l0: ℝ = lossf(w_none, y_drop, y_hop)
    l1: ℝ = lossf(w_fric, y_drop, y_hop)
    l2: ℝ = lossf(w_drag, y_drop, y_hop)
    print([l0, l1, l2])
    # two tests are added in the loss, so the noise floor is 2 * 0.003 squared
    dec: ℝ = diagnose(l0, l1, l2, 2.0 * 0.003 * 0.003)
    print(dec)
    wb: ℝ[4] = best(dec, w_none, w_fric, w_drag)
    ours: ℝ[4] = phys(wb)
    fitonly: ℝ[4] = phys(w_none)
    # retune the hop thrust in each simulator, then run it on the real robot
    print(design(SIM, plain))
    print(design(REAL, plain))
    print(apex(design(SIM, plain), REAL, plain))
    print(apex(design(SIM, fitonly), REAL, plain))
    print(apex(design(SIM, ours), REAL, plain))

    # thrusts the fit never saw: predicted top height minus the real top height, for
    # the plain simulator, the numbers-only fit and ours
    def heldout(T: ℝ): ℝ[3]:
        top: ℝ = apex(T, REAL, plain)
        return [apex(T, SIM, plain) - top, apex(T, SIM, fitonly) - top, apex(T, SIM, ours) - top]

    print(heldout(8.0))
    print(heldout(16.0))
    print(heldout(25.0))

    # plot_hops is not built in; see the tutorial docs for a matplotlib helper.
    #plot_hops(hop(12.0, REAL, plain, 750), hop(12.0, SIM, plain, 750), hop(12.0, SIM, ours, 750))


References
----------

.. [Aljalbout2025] E\. Aljalbout, J. Xing, A. Romero, I. Akinola, C. R. Garrett, E. Heiden, A. Gupta, T. Hermans, Y. Narang, D. Fox, D. Scaramuzza, and F. Ramos, "The Reality Gap in Robotics: Challenges, Solutions, and Best Practices," arXiv:2510.20808, 2025. https://arxiv.org/abs/2510.20808

.. [Li2013] C\. Li, T. Zhang, and D. I. Goldman, "A Terradynamics of Legged Locomotion on Granular Media," *Science*, 339(6126), 1408–1411, 2013. DOI: https://doi.org/10.1126/science.1229163

.. [Katsuragi2007] H\. Katsuragi and D. J. Durian, "Unified force law for granular impact cratering," *Nature Physics*, 3, 420–423, 2007. DOI: https://doi.org/10.1038/nphys583
