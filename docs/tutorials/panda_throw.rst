Throwing a Ball with a Franka Panda Arm
=======================================

In this tutorial we implement the Franka Panda ball throw from the paper [Qiao2021]_ in Physika.

Introduction
------------

The Franka Panda is a robot arm. It has seven joints that turn, and in its hand two fingers that slide, so nine joints in all. A ball sits between the fingers, and the task is to throw it so that it lands on a target point.

All we control is the torque at each joint, at every small step of time. A torque makes a link of the arm accelerate, the acceleration changes how fast it moves, and that changes where it is. Because the links are joined in a chain, a torque at the shoulder moves the whole arm.

The fingers hold the ball by pushing on it, and friction keeps it from slipping. Once the arm swings and the ball leaves the hand, only gravity acts on it.

We write all of this in Physika, step by step. A throw is scored by its loss, the distance between the point where the ball ends up and the target, divided by :math:`\sqrt{3}`. To improve the throw we need the gradient of this loss with respect to every torque, which tells us how the loss changes when one torque changes. The authors of that paper, Qiao et al., worked this gradient out by hand. Here a single call to ``∇`` computes it from the Physika code, and Adam uses it to update the torques.

The video below is the throw our Physika code produces, replayed in the MeshCat 3D viewer.

.. raw:: html

    <div style="text-align: center">
    <video controls loop muted autoplay playsinline style="width: 70%">
    <source src="../_static/tutorial_files/panda_arm_throw.mp4" type="video/mp4">
    </video>
    </div>

.. centered:: Figure 1: The throw from [Qiao2021]_ computed by the Physika code on this page, replayed in the MeshCat 3D viewer. The blue ball leaves the fingers and flies toward the red target. Table 1 compares this motion with the code released with the paper [DiffArticulated]_.

We start with the robot's data.

The Robot and Its URDF
----------------------

The Panda has a fixed base, seven turning joints that make up the arm, and a hand with two sliding fingers. Its data comes from ``panda.urdf`` in [DiffArticulated]_. A URDF is a text file that lists the links of a robot, which are its rigid pieces, and the joints that connect them. Each joint is followed by one link, so joint ``i`` and link ``i`` go together. We number them from 0 to 8: joint 0 is ``panda_joint1`` in the file, joint 6 is ``panda_joint7``, and joints 7 and 8 are the fingers.

.. code-block:: text

    n_space: ℕ = 3
    n_spatial: ℕ = 2 * n_space
    n_joints: ℕ = 9

    parent: ℝ[n_joints] = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0]
    jt: ℝ[n_joints] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    axis: ℝ[n_joints, n_space] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
    xyz: ℝ[n_joints, n_space] = [[0.0, 0.0, 0.333], [0.0, 0.0, 0.0], [0.0, -0.316, 0.0], [0.0825, 0.0, 0.0], [-0.0825, 0.384, 0.0], [0.0, 0.0, 0.0], [0.088, 0.0, 0.0], [0.0, 0.0, 0.0584], [0.0, 0.0, 0.0584]]
    rpy: ℝ[n_joints, n_space] = [[0.0, 0.0, 0.0], [-1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [-1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    mass: ℝ[n_joints] = [2.7, 2.73, 2.04, 2.08, 3.0, 1.3, 0.2, 3.0, 3.0]
    com: ℝ[n_joints, n_space] = [[0.0, -0.04, -0.05], [0.0, -0.04, 0.06], [0.01, 0.01, -0.05], [-0.03, 0.03, 0.02], [0.0, 0.04, -0.12], [0.04, 0.0, 0.0], [0.0, 0.0, 0.08], [0.0, 0.01, 0.02], [0.0, -0.01, 0.02]]

``n_space`` is 3, the number of entries of a point in space, and ``n_spatial`` is 6, the number of entries of a spatial vector, which stacks two of them. They replace the plain 3 and 6 wherever a size is meant. Every array below has one row per joint, with values copied from ``panda.urdf``.

- ``parent``: ℝ[n_joints]: the joint before joint ``i``, with -1 for the fixed base. The arm is a plain chain, and both fingers hang from joint 6.
- ``jt``: ℝ[n_joints]: 0 for a joint that turns about its axis, 1 for one that slides along it.
- ``axis``: ℝ[n_joints, n_space]: the direction it turns about or slides along. The arm joints use z, the fingers y and -y.
- ``xyz``: ℝ[n_joints, n_space]: a shift in metres from the parent to the joint.
- ``rpy``: ℝ[n_joints, n_space]: the turn from the parent, as a roll about x, a pitch about y and a yaw about z.
- ``mass``: ℝ[n_joints]: mass of the link in kilograms.
- ``com``: ℝ[n_joints, n_space]: centre of mass of the link, the point where it balances.

``n_fingers`` is 2 and ``fingers`` is 7, the index of the first finger, because the fingers are the last two joints.

.. note::

   All angles are in radians. The value 1.5708 is a quarter turn, 90 degrees.

The numbers are the dimensions of the real robot. Joint 0 sits 0.333 m above the base, the upper arm is 0.316 m long, and the forearm is 0.384 m long, with small sideways steps of 0.0825 m at the elbow and 0.088 m at the wrist. These match the dimensions Franka publishes for the Panda [FrankaDocs]_. Every arm joint spins about the z axis of its own link, and ``rpy`` says how that link is turned relative to the link before it. With no turns, every joint would spin about a vertical line and the arm could only move in a flat plane. A quarter turn about x tips an axis onto its side, so the next joint bends the arm another way. This is why ``rpy`` is 0 or a quarter turn, with alternating signs, the pattern in Franka's table. ``mass`` and ``com`` are the rounded numbers given in the URDF.

For example, joint 0, the shoulder, has parent -1, so it sits on the base, at ``xyz[0] = [0, 0, 0.333]``. An axis is written as three numbers, the amounts along x, y and z, so its axis ``[0, 0, 1]`` is the z axis, pointing straight up, and joint 0 spins the whole arm. Joint 1 sits at the same point, but ``rpy[1]`` starts with -1.5708, a quarter turn about x, which lays its z axis on its side. Joint 1 then swings the arm forward and back instead of spinning it. The two fingers have axes ``[0, 1, 0]`` and ``[0, -1, 0]``, one along y and one against it, so they slide in opposite directions and open and close on the ball.

The hand, a rigid piece between the arm and the fingers, gets its own section later.

Moving and Turning in 3D
------------------------

The arm is a chain of links, each turned and shifted relative to the one before it. Finding where every link is takes a handful of small pieces of 3D maths. They are defined once here, and the later sections only call them.

Small Helpers
~~~~~~~~~~~~~

The 3×3 identity :math:`I` and the 3×3 matrix of zeros come first. Several names of one type can share a line, with the values matched to them in order, but not when the size is a name like ``n_space`` and the values are written out, so ``I3`` and ``Z3`` get a line each.

.. code-block:: text

    I3: ℝ[n_space, n_space] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    Z3: ℝ[n_space, n_space] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

``δ`` is a switch. It is 1 when two numbers are equal and 0 when they are different whole numbers.

.. math::

    \delta(a, b) = \max(0,\; 1 - |a - b|).

.. code-block:: text

    def δ(a: ℝ, b: ℝ): ℝ:
        w: ℝ = 1.0 - |a - b|
        return (w + |w|) / 2.0

``w`` is :math:`1 - |a - b|` and :math:`(w + |w|)/2` is :math:`\max(0, w)`, so ``δ(3.0, 3.0)`` is 1.0 and ``δ(3.0, 6.0)`` is 0.0. Later sections use it to pick one entry out of an array inside an expression, for example to add the hand to link 6 and to no other link. The section on gradients gives a second use.

The product of a matrix :math:`M` and a vector :math:`v` is

.. math::

    (M v)_i = \sum_j M_{ij}\, v_j.

.. code-block:: text

    def mv3(M: ℝ[n_space, n_space], v: ℝ[n_space]): ℝ[n_space]:
        return for i:ℕ(n_space) → ∑(for j:ℕ(n_space) → M[i, j] * v[j])

    def mv6(M: ℝ[n_spatial, n_spatial], v: ℝ[n_spatial]): ℝ[n_spatial]:
        return for i:ℕ(n_spatial) → ∑(for j:ℕ(n_spatial) → M[i, j] * v[j])

The arm is a chain of links, and finding where the hand ends up means working from one link to the next, where each step is a matrix times a vector. ``mv3`` is for a point in space, which takes ``n_space`` numbers, x, y and z. ``mv6`` is for the motion of a link, which takes ``n_spatial``, three for how fast it turns and three for how fast it moves along. Both sizes are named constants, like the nine joints, ``n_joints``, and are set once at the top of the code.

Rotations
~~~~~~~~~

Every link has its own x, y and z directions that turn with it, called its frame. A point on the forearm has fixed numbers in the forearm's frame, but the base does not turn with the forearm, so it needs different numbers for the same point. A 3×3 rotation matrix converts the numbers of one frame into the numbers of another, and ``mv3`` applies it. These matrices are made from the cross product, which also gives the speed of a spinning link.

A link that spins with angular velocity :math:`\omega` moves a point at position :math:`r` with velocity :math:`\omega \times r`. For a spin of 2 rad/s about z, :math:`\omega =` ``[0, 0, 2]``, the point at ``[1, 0, 0]`` moves along y at speed 2, so its velocity is ``[0, 2, 0]``. The code only multiplies a matrix by a vector, so :math:`a \times b` is written as a matrix applied to :math:`b`:

.. math::

    v^\times =
    \begin{bmatrix} 0 & -v_z & v_y \\ v_z & 0 & -v_x \\ -v_y & v_x & 0 \end{bmatrix},
    \qquad v^\times w = v \times w.

.. code-block:: text

    def skew(v: ℝ[n_space]): ℝ[n_space, n_space]:
        K: ℝ[n_space, n_space] = zeros(n_space, n_space)
        K[0, 1] = -v[2]
        K[0, 2] = v[1]
        K[1, 0] = v[2]
        K[1, 2] = -v[0]
        K[2, 0] = -v[1]
        K[2, 1] = v[0]
        return K

``skew`` builds this matrix. The diagonal is zero, so ``K`` starts as zeros and six entries are filled in. For the spin above, ``K[0, 1] = -2`` and ``K[1, 0] = 2``, and multiplying by ``[1, 0, 0]`` gives ``[0, 2, 0]``, as before. ``cross3`` does that multiplication.

.. code-block:: text

    def cross3(a: ℝ[n_space], b: ℝ[n_space]): ℝ[n_space]:
        return mv3(skew(a), b)

A turn by an angle :math:`q` about a unit axis :math:`n` has the matrix

.. math::
    :nowrap:

    \begin{equation}
    R = I + \sin q \, K + (1 - \cos q)\, K^2, \qquad K = n^\times .
    \label{rodrigues}
    \end{equation}

.. code-block:: text

    def rot_axis(axis: ℝ[n_space], q: ℝ): ℝ[n_space, n_space]:
        K: ℝ[n_space, n_space] = skew(axis)
        return I3 + sin(q) * K + (1.0 - cos(q)) * (K @ K)

The code is the formula term by term, with ``K @ K`` for :math:`K^2`. The ``@`` works for a matrix times a matrix, and only a matrix times a vector needs ``mv3``. For the z axis and a quarter turn, :math:`\sin q = 1` and :math:`\cos q = 0`, so :math:`R = I + K + K^2`. Its rows are ``[0, -1, 0]``, ``[1, 0, 0]`` and ``[0, 0, 1]``, and it turns ``[1, 0, 0]`` into ``[0, 1, 0]``. A vector along :math:`n` does not move, since :math:`K n = 0`.

The URDF gives the turn of a joint as a roll :math:`\alpha` about x, a pitch :math:`\beta` about y and a yaw :math:`\gamma` about z, combined as

.. math::

    R = R_z(\gamma)\, R_y(\beta)\, R_x(\alpha).

.. code-block:: text

    def rot_rpy(a: ℝ[n_space]): ℝ[n_space, n_space]:
        return rot_axis([0.0, 0.0, 1.0], a[2]) @ rot_axis([0.0, 1.0, 0.0], a[1]) @ rot_axis([1.0, 0.0, 0.0], a[0])

``rot_rpy`` multiplies three ``rot_axis`` matrices in that order. The order matters, because turning about x and then y ends somewhere else than y and then x, and the matrix next to the vector acts first. ``a`` holds :math:`[\alpha, \beta, \gamma]`. For ``rpy[1] = [-1.5708, 0, 0]``, the turn of joint 1 in the URDF section, the matrix is ``[[1, 0, 0], [0, 0, 1], [0, -1, 0]]`` and the joint's z axis ``[0, 0, 1]`` becomes ``[0, 1, 0]`` in the frame of its parent. Joint 1 therefore turns about a horizontal axis, which is why it swings the arm forward and back.

Spatial Vectors and Matrices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The throw needs the speed of every link and the forces on it, not only points moved between frames. A moving link turns with an angular velocity :math:`\omega` and moves along with a linear velocity :math:`\nu`. Featherstone's spatial vectors put the two in one 6-vector, :math:`\omega` on top, and do the same for a force and its turning effect [Featherstone2008]_. A single 6×6 matrix then handles both parts. Qiao et al. build their dynamics on Featherstone's algorithm, and so does the code here.

.. math::

    v = \begin{bmatrix} \omega \\ \nu \end{bmatrix} \in \mathbb{R}^6 .

``join6`` puts two 3-vectors into one 6-vector. ``block6`` puts four 3×3 blocks into one 6×6 matrix, :math:`A` and :math:`B` on top, :math:`C` and :math:`D` below.

.. code-block:: text

    def join6(w: ℝ[n_space], v: ℝ[n_space]): ℝ[n_spatial]:
        out: ℝ[n_spatial] = zeros(n_spatial)
        out[0:n_space] = w
        out[n_space:n_spatial] = v
        return out

.. code-block:: text

    def block6(A: ℝ[n_space, n_space], B: ℝ[n_space, n_space], C: ℝ[n_space, n_space], D: ℝ[n_space, n_space]): ℝ[n_spatial, n_spatial]:
        out: ℝ[n_spatial, n_spatial] = zeros(n_spatial, n_spatial)
        out[0:n_space, 0:n_space] = A
        out[0:n_space, n_space:n_spatial] = B
        out[n_space:n_spatial, 0:n_space] = C
        out[n_space:n_spatial, n_space:n_spatial] = D
        return out

``0:3`` is entries 0 to 2 and ``3:6`` is entries 3 to 5, so ``out[0:3, 3:6] = B`` fills the top right corner.

A link moves with its parent, so its motion follows from the parent's by multiplying by

.. math::
    :nowrap:

    \begin{equation}
    X =
    \begin{bmatrix} E^\top & 0 \\ -E^\top r^\times & E^\top \end{bmatrix}.
    \label{x-motion}
    \end{equation}

:math:`E` is the turn of the child frame relative to the parent, and :math:`r` is the position of the child's origin in the parent frame. Featherstone's :math:`E` is our :math:`E^\top`. The lower-left block is there because the velocity of a point depends on where it is. A point at :math:`r` moves with :math:`\omega \times r = -r^\times \omega` on top of the velocity of the origin. With a spin of 1 rad/s about z, :math:`r = [1, 0, 0]` and :math:`E` the identity, the child's origin moves at ``[0, 1, 0]``.

.. code-block:: text

    def X_motion(E: ℝ[n_space, n_space], r: ℝ[n_space]): ℝ[n_spatial, n_spatial]:
        return block6(Eᵀ, Z3, Z3 - Eᵀ @ skew(r), Eᵀ)

``Eᵀ`` is :math:`E^\top`, the transpose of ``E``.

Mass matters too, and where it sits. Both go into the spatial inertia of a link, with mass :math:`m`, centre of mass :math:`c` and rotational inertia :math:`I_c` about the centre of mass,

.. math::
    :nowrap:

    \begin{equation}
    \mathcal{I} =
    \begin{bmatrix} I_c + m\, C C^\top & m\, C \\ m\, C^\top & m\, \mathbf{1} \end{bmatrix},
    \qquad C = c^\times .
    \label{spatial-inertia}
    \end{equation}

.. code-block:: text

    def spatial_inertia(m: ℝ, c: ℝ[n_space], Ic: ℝ[n_space, n_space], Id: ℝ[n_space, n_space]): ℝ[n_spatial, n_spatial]:
        C: ℝ[n_space, n_space] = skew(c)
        return block6(Ic + m * (C @ Cᵀ), m * C, m * Cᵀ, m * Id)

Multiplied by :math:`[\omega;\, \nu]` it gives the momentum of the link, which is the linear momentum :math:`m(\nu + \omega \times c)` plus the angular momentum about the origin. The :math:`C` terms come from the centre of mass sitting at :math:`c`, not at the origin. For :math:`c = 0` only :math:`I_c` and :math:`m` are left. A 2 kg link with :math:`I_c = 0.1 \cdot \mathbf{1}` and its centre 1 m along x, spinning at 1 rad/s about z, has linear momentum 2 along y and angular momentum :math:`0.1 + 2 \cdot 1^2 = 2.1`. The URDF gives every link :math:`I_c = 0.1 \cdot \mathbf{1}`. In the code ``C`` is :math:`C`, ``Cᵀ`` is :math:`C^\top` and ``Id`` is :math:`\mathbf{1}`, the matrix ``I3`` passed in as an argument, because Physika reports a type error for ``m * I3`` inside this function.

The last two functions are the spatial cross products. For a motion vector :math:`v = [\omega;\, \nu]`,

.. math::
    :nowrap:

    \begin{equation}
    \operatorname{crm}(v) =
    \begin{bmatrix} \omega^\times & 0 \\ \nu^\times & \omega^\times \end{bmatrix}.
    \label{crm}
    \end{equation}

.. code-block:: text

    def crm(v: ℝ[n_spatial]): ℝ[n_spatial, n_spatial]:
        return block6(skew(v[0:n_space]), Z3, skew(v[n_space:n_spatial]), skew(v[0:n_space]))

A vector carried along by a body with spatial velocity :math:`v` changes at the rate :math:`\operatorname{crm}(v)` times that vector. The top-left block is the :math:`\omega \times r` case from ``cross3`` and the other blocks add the effect of :math:`\nu`. The dynamics section uses it for the terms that depend on how fast the links are already moving.

``crf`` is the transpose of ``crm`` and acts on forces:

.. code-block:: text

    def crf(v: ℝ[n_spatial]): ℝ[n_spatial, n_spatial]:
        Vm: ℝ[n_spatial, n_spatial] = crm(v)
        return Vmᵀ

Featherstone's force version has a minus sign in front of this transpose. Here the sign is written where ``crf`` is used, in the dynamics section, so the product is the same.

Where Every Link Is
-------------------

To push the ball, the arm needs to know where each link is and how fast a point on it moves, for any joint values :math:`q`. This section works both out from the URDF arrays. The fixed parts of the hand go onto link 6 first. Then each joint gets a transform, a turn and a shift, chained from the base outwards.

Folding the Hand into Link 6
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The URDF continues past joint 6 with three fixed joints, the flange ``panda_link8``, the hand and the grasp target, a marked point on the hand. A fixed joint never moves, so all three travel rigidly with link 6 and need no links of their own. The code folds them into link 6. The fingers hang from the hand in the URDF, so they are attached to link 6 as well.

The hand is reached through a chain of fixed offsets, and each step combines like this. Suppose frame :math:`B` sits at :math:`r_{AB}` with turn :math:`E_{AB}` relative to frame :math:`A`, and frame :math:`C` sits at :math:`r_{BC}` with turn :math:`E_{BC}` relative to :math:`B`. Then :math:`C` relative to :math:`A` is

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    E_{AC} &= E_{AB}\, E_{BC}, \\
    r_{AC} &= r_{AB} + E_{AB}\, r_{BC}.
    \end{aligned}
    \label{compose}
    \end{equation}

The turns multiply, and the position of :math:`C` is the position of :math:`B` plus the position of :math:`C` seen from :math:`B`, rewritten in the axes of :math:`A` by :math:`E_{AB}`.

The URDF gives the fixed joints as shifts ``fx_xyz`` and turns ``fx_rpy``. The flange has turn ``E1`` and shift ``fx_xyz[0]`` relative to link 6. The hand sits at ``fx_xyz[1]`` with turn ``rot_rpy(fx_rpy[1])`` relative to the flange. So ``Eh`` and ``rh`` are the turn and position of the hand relative to link 6, and ``Eg`` and ``rg`` are the same for the grasp target, which sits at ``gt_xyz`` on the hand.

.. code-block:: text

    E1: ℝ[n_space, n_space] = rot_rpy(fx_rpy[0])
    Eh: ℝ[n_space, n_space] = E1 @ rot_rpy(fx_rpy[1])
    rh: ℝ[n_space] = fx_xyz[0] + mv3(E1, fx_xyz[1])
    Eg: ℝ[n_space, n_space] = Eh @ rot_rpy(gt_rpy)
    rg: ℝ[n_space] = rh + mv3(Eh, gt_xyz)

Every joint also has a fixed turn :math:`E_{T,i}` and shift :math:`r_{T,i}` relative to its parent, :math:`E_{T,i}` from ``rpy`` and :math:`r_{T,i}` from ``xyz``. These are the arrays ``ET`` and ``rT``. The parent of the two fingers is now link 6 and not the hand, so equation :math:`\eqref{compose}` is applied to them once more.

.. code-block:: text

    ET: ℝ[n_joints, n_space, n_space] = for i:ℕ(n_joints) → rot_rpy(rpy[i])
    rT: ℝ[n_joints, n_space] = for i:ℕ(n_joints) → xyz[i]
    for f:ℕ(n_fingers):
        ET[fingers + f] = Eh @ ET[fingers + f]
        rT[fingers + f] = rh + mv3(Eh, xyz[fingers + f])

For the first finger, ``rT[fingers]`` is ``[0, 0, 0.1654]``, which is 0.107 + 0.0584, and ``ET[fingers]`` is the turn of the hand.

The mass has to move as well. Let a piece have spatial inertia :math:`\mathcal{I}_p` in its own frame, and let :math:`X` be the matrix of equation :math:`\eqref{x-motion}` that takes motion of link 6 to motion of the piece. A motion :math:`v` of link 6 is the motion :math:`Xv` of the piece, so its kinetic energy is :math:`\tfrac12 (Xv)^\top \mathcal{I}_p (Xv) = \tfrac12 v^\top (X^\top \mathcal{I}_p X) v`. Link 6 therefore gains :math:`X^\top \mathcal{I}_p X` from each piece [Featherstone2008]_:

.. math::
    :nowrap:

    \begin{equation}
    \mathcal{I}_6 = \mathcal{I}_{6,\text{own}} + \sum_{p} X_p^\top\, \mathcal{I}_p\, X_p ,
    \qquad p \in \{\text{flange},\ \text{hand},\ \text{grasp target}\}.
    \label{inertia-moved}
    \end{equation}

.. code-block:: text

    def moved(m: ℝ, c: ℝ[n_space], E: ℝ[n_space, n_space], r: ℝ[n_space]): ℝ[n_spatial, n_spatial]:
        X: ℝ[n_spatial, n_spatial] = X_motion(E, r)
        return Xᵀ @ spatial_inertia(m, c, Ic_urdf * I3, I3) @ X

.. code-block:: text

    Is: ℝ[n_joints, n_spatial, n_spatial] = for i:ℕ(n_joints) → spatial_inertia(mass[i], com[i], Ic_urdf * I3, I3) + δ(i, hand_body) * (moved(zero_mass, zero_com, E1, fx_xyz[0]) + moved(hand_mass, hand_com, Eh, rh) + moved(zero_mass, zero_com, Eg, rg))

``moved`` is :math:`X^\top \mathcal{I}_p X` for one piece, built from equation :math:`\eqref{spatial-inertia}` with the URDF's rotational inertia ``Ic_urdf * I3``. ``Is[i]`` is the inertia of link ``i``. The switch ``δ(i, hand_body)`` is 1 for link 6 and 0 for every other link, so the three pieces are added to link 6 only. The flange and the grasp target have no mass, only the rotational inertia the URDF gives them. Link 6 now weighs 0.2 + 0.81 = 1.01 kg, so the mass entry ``Is[6, 3, 3]`` is 1.01, while ``Is[5, 3, 3]`` is 1.3, the mass of link 5.

Joint Transforms
~~~~~~~~~~~~~~~~

The fixed offsets are settled, so each joint now adds the part that changes with its value :math:`q`. A turning joint turns its link by :math:`q` about the joint axis :math:`a`, and a sliding joint moves it by :math:`q` along :math:`a`. The axis is given in the frame of the joint, after the fixed turn :math:`E_T`, so a slide has to be rewritten in the axes of the parent. Let :math:`t_j` be 0 for a turning joint and 1 for a sliding one, stored in ``jt`` in the code. Then

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    E_j &= E_{T,j}\, R\big(a_j,\, q_j (1 - t_j)\big), \\
    r_j &= r_{T,j} + E_{T,j}\, a_j\, q_j\, t_j, \\
    X_j &= X(E_j,\, r_j).
    \end{aligned}
    \label{joint-transform}
    \end{equation}

:math:`R` is equation :math:`\eqref{rodrigues}` and :math:`X` is equation :math:`\eqref{x-motion}`. The factors :math:`t_j` and :math:`1 - t_j` switch the turn and the slide on and off, so one formula serves both kinds of joint. :math:`X_j` moves a motion vector from the parent of joint :math:`j` to joint :math:`j`.

A joint also adds velocity. A turning joint adds a spin :math:`\dot q` about :math:`a`, and a sliding joint adds a speed :math:`\dot q` along :math:`a`. As a spatial vector,

.. math::
    :nowrap:

    \begin{equation}
    v_{J,j} = S_j\, \dot q_j, \qquad
    S_j = \begin{bmatrix} a_j (1 - t_j) \\ a_j\, t_j \end{bmatrix}.
    \label{joint-velocity}
    \end{equation}

The velocity of a link is its parent's, moved by :math:`X_j`, plus this joint term.

.. code-block:: text

    class Panda(parent: ℝ[n_joints], jt: ℝ[n_joints], axis: ℝ[n_joints, n_space], ET: ℝ[n_joints, n_space, n_space], rT: ℝ[n_joints, n_space], Is: ℝ[n_joints, n_spatial, n_spatial]):
        def joint_transform(q: ℝ[n_joints], j: ℕ) → ℝ[n_spatial, n_spatial]:
            E: ℝ[n_space, n_space] = ET[j] @ rot_axis(axis[j], q[j] * (1.0 - jt[j]))
            r: ℝ[n_space] = rT[j] + mv3(ET[j], axis[j] * (q[j] * jt[j]))
            return X_motion(E, r)
        def joint_axis(j: ℕ) → ℝ[n_spatial]:
            return join6(axis[j] * (1.0 - jt[j]), axis[j] * jt[j])

``joint_transform`` returns :math:`X_j` and ``joint_axis`` returns :math:`S_j`. Inside the class the arrays ``ET``, ``rT``, ``axis`` and ``jt`` are used by their own names. For the first finger at ``q = 0.02`` the slide is :math:`0.02\, E_{T,7} [0, 1, 0] = [0.0141, 0.0141, 0]`, 2 cm along the y axis of the hand, written in the axes of link 6, which are turned 45 degrees from the hand's.

Frames of the Links
~~~~~~~~~~~~~~~~~~~

Chaining the joints from the base outwards gives the frame of every link in the world. Equation :math:`\eqref{compose}` with :math:`A` the world, :math:`B` the parent :math:`p(i)` and :math:`C` joint :math:`i` gives

.. math::
    :nowrap:

    \begin{equation}
    R_i = R_{p(i)}\, E_i, \qquad o_i = o_{p(i)} + R_{p(i)}\, r_i ,
    \label{frame-chain}
    \end{equation}

where :math:`R_i` and :math:`o_i` are the turn and the origin of frame :math:`i` in the world, :math:`E_i` and :math:`r_i` come from equation :math:`\eqref{joint-transform}`, and the base has :math:`R = I` and :math:`o = 0`.

``frames(q)`` is a method of ``Panda`` and returns ``F``, one 4×3 block per frame, with :math:`R_i` in rows 0 to 2 and :math:`o_i` in row 3, so a frame is a single array entry. The base sits in the last row, ``F[n_joints]``, so the parent -1 of joint 0 finds it by counting back from the end. ``rot`` and ``org`` read :math:`R_k` and :math:`o_k` out again. A parent always comes before its children, so one pass over the joints fills the array.

.. code-block:: text

    def rot(F: ℝ[n_frames, n_space + 1, n_space], k: ℕ): ℝ[n_space, n_space]:
        return for a:ℕ(n_space) → for b:ℕ(n_space) → F[k, a, b]

    def org(F: ℝ[n_frames, n_space + 1, n_space], k: ℕ): ℝ[n_space]:
        return for b:ℕ(n_space) → F[k, n_space, b]

.. code-block:: text

        def frames(q: ℝ[n_joints]) → ℝ[n_frames, n_space + 1, n_space]:
            F: ℝ[n_frames, n_space + 1, n_space] = zeros(n_frames, n_space + 1, n_space)
            F[n_joints, 0:n_space] = I3
            for i:ℕ(n_joints):
                Rp: ℝ[n_space, n_space] = rot(F, parent[i])
                Ri: ℝ[n_space, n_space] = Rp @ ET[i] @ rot_axis(axis[i], q[i] * (1.0 - jt[i]))
                ri: ℝ[n_space] = org(F, parent[i]) + mv3(Rp, rT[i] + mv3(ET[i], axis[i] * (q[i] * jt[i])))
                F[i, 0:n_space] = Ri
                F[i, n_space] = ri
            return F

How a Point on the Arm Moves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The contact section needs the velocity of a point :math:`p` fixed on a link, for example where a finger touches the ball. A joint moves :math:`p` only if it lies on the chain from the base to that link. A turning joint spins everything beyond it about its axis through :math:`o_j`, so :math:`p` moves with :math:`\omega \times (p - o_j)`, the cross product from Rotations. A sliding joint moves it along its axis. With :math:`z_j = R_j a_j` the axis in the world,

.. math::
    :nowrap:

    \begin{equation}
    J_j =
    \begin{cases}
    z_j \times (p - o_j) & \text{turning joint,} \\
    z_j & \text{sliding joint,}
    \end{cases}
    \qquad v_p = \sum_j J_j\, \dot q_j ,
    \label{point-jacobian}
    \end{equation}

and :math:`J_j = 0` for joints that are not on the chain. The rows :math:`J_j` stacked together are the Jacobian ``Jc``, which turns joint speeds into the speed of :math:`p`.

``point_jacobian(F, link, c)`` is another method of the class. It returns ``Jc``, one row per joint, for the point ``c`` given in world coordinates. ``zk`` is :math:`z_j` and ``col`` is :math:`J_j`. The loop starts at ``link`` and follows ``parent`` towards the base, adding one row each time with the switch ``δ``. The test ``k > -0.5`` fails once ``k`` reaches the base, which is -1.

.. code-block:: text

        def point_jacobian(F: ℝ[n_frames, n_space + 1, n_space], link: ℝ, c: ℝ[n_space]) → ℝ[n_joints, n_space]:
            Jc: ℝ[n_joints, n_space] = zeros(n_joints, n_space)
            k: ℝ = link
            for t:ℕ(n_joints):
                if k > -0.5:
                    zk: ℝ[n_space] = mv3(rot(F, k), axis[k])
                    col: ℝ[n_space] = (1.0 - jt[k]) * cross3(zk, c - org(F, k)) + jt[k] * zk
                    Jc = for j:ℕ(n_joints) → Jc[j] + δ(k, j) * col
                    k = parent[k]
            return Jc

From Torque to Acceleration
---------------------------

The torques at the joints and the present state of the arm decide how each joint accelerates. Going from :math:`\tau`, :math:`q` and :math:`\dot q` to :math:`\ddot q` is forward dynamics, and every later step of the throw rests on it. The code uses the articulated-body algorithm of Featherstone, which Qiao et al. use as well [Featherstone2008]_ [Qiao2021]_. It gives two methods of ``Panda``, ``q_ddot`` for the acceleration and ``Minv`` for the inverse of the inertia matrix applied to a vector, which contact needs later.

Newton's Law for a Chain
~~~~~~~~~~~~~~~~~~~~~~~~

All nine joints obey one equation,

.. math::
    :nowrap:

    \begin{equation}
    M(q)\, \ddot q + h(q, \dot q) = \tau ,
    \label{eom}
    \end{equation}

where :math:`M` is the :math:`9 \times 9` joint-space inertia matrix and :math:`h` collects gravity and the forces that exist because the links are already moving, the centrifugal and Coriolis terms. With :math:`M` and :math:`h` at hand, :math:`\ddot q = M^{-1}(\tau - h)` would finish the job. Writing them out for a chain is tedious, though, because the inertia of every link is felt through all the joints before it. The articulated-body algorithm never forms either of them.

It starts from Newton's law for one link in spatial form,

.. math::
    :nowrap:

    \begin{equation}
    f = \mathcal{I}\, a + p ,
    \label{newton}
    \end{equation}

with :math:`f` the force on the link, :math:`a` its acceleration, :math:`\mathcal{I}` its spatial inertia from equation :math:`\eqref{spatial-inertia}` and :math:`p` the bias force, the force the link needs just to keep moving the way it moves. A link at rest has :math:`p = 0`. For a single link this is solved at once. In a chain the next link pushes back on this one, and how hard depends on the link after that. The algorithm therefore starts at the tip. The last link has nothing beyond it, so it is a plain rigid body. It passes its effect to its parent, which adds it to its own inertia and bias force and from then on behaves as one body with an inertia :math:`\mathcal{I}^A` and a bias force :math:`p^A`, called the articulated-body inertia and bias force. Repeating this link by link reaches the base, and the accelerations are then worked out from the base outwards. That makes three sweeps over the links. The first carries velocities outwards, the second collects the articulated values inwards, and the third works out the accelerations outwards again.

First Sweep: Velocities Outwards
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The base is at rest. Every other link moves with the velocity of its parent, moved into its own axes by :math:`X_i` from equation :math:`\eqref{joint-transform}`, plus the motion of its own joint from equation :math:`\eqref{joint-velocity}`. Here :math:`p(i)` is the parent of link :math:`i`, as in equation :math:`\eqref{frame-chain}`. The axes of link :math:`i` are carried along by this motion, and a joint velocity measured in them changes with them. That adds an acceleration :math:`c_i` which is present even when :math:`\ddot q_i = 0`:

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    v_i &= X_i\, v_{p(i)} + S_i\, \dot q_i , \\
    c_i &= \operatorname{crm}(v_i)\, S_i\, \dot q_i .
    \end{aligned}
    \label{velocity-sweep}
    \end{equation}

The matrix :math:`\operatorname{crm}` is equation :math:`\eqref{crm}`. Each link also starts with its own inertia as its articulated inertia, and with the bias force of equation :math:`\eqref{newton}` for :math:`a = 0`. For forces the cross product carries a minus sign, which was left for this section when ``crf`` was defined:

.. math::
    :nowrap:

    \begin{equation}
    \mathcal{I}^A_i = \mathcal{I}_i , \qquad
    p^A_i = -\operatorname{crm}(v_i)^\top\, \mathcal{I}_i\, v_i .
    \label{bias-init}
    \end{equation}

(The letter :math:`p` in :math:`p(i)` and in :math:`p^A` has two unrelated origins, the parent and the bias force. The superscript tells them apart.)

``q_ddot`` is the next method of ``Panda``. Its arguments are the joint angles, the joint speeds, the torques and the gravity vector ``gr``. The first lines of the body create the arrays that the sweeps fill. ``X`` holds :math:`X_i`, ``S`` holds :math:`S_i`, ``cc`` holds :math:`c_i`, ``v`` the velocities, ``IA`` and ``pA`` the articulated values :math:`\mathcal{I}^A_i` and :math:`p^A_i`, ``a`` the accelerations and ``q_dd`` the answer. As in ``frames``, ``v`` and ``a`` have ``n_frames`` rows with the base in the last one, so the parent -1 of joint 0 reads the base, which is at rest.

.. code-block:: text

        def q_ddot(q: ℝ[n_joints], q_dot: ℝ[n_joints], τ: ℝ[n_joints], gr: ℝ[n_space]) → ℝ[n_joints]:
            X: ℝ[n_joints, n_spatial, n_spatial] = zeros(n_joints, n_spatial, n_spatial)
            IA: ℝ[n_joints, n_spatial, n_spatial] = zeros(n_joints, n_spatial, n_spatial)
            S: ℝ[n_joints, n_spatial] = zeros(n_joints, n_spatial)
            cc: ℝ[n_joints, n_spatial] = zeros(n_joints, n_spatial)
            v: ℝ[n_frames, n_spatial] = zeros(n_frames, n_spatial)
            pA: ℝ[n_joints, n_spatial] = zeros(n_joints, n_spatial)
            a: ℝ[n_frames, n_spatial] = zeros(n_frames, n_spatial)
            z3: ℝ[n_space] = zeros(n_space)
            q_dd: ℝ[n_joints] = zeros(n_joints)
            for i:ℕ(n_joints):
                Xi: ℝ[n_spatial, n_spatial] = joint_transform(q, i)
                Si: ℝ[n_spatial] = joint_axis(i)
                vJ: ℝ[n_spatial] = q_dot[i] * Si
                vi: ℝ[n_spatial] = mv6(Xi, v[parent[i]]) + vJ
                X[i] = Xi
                S[i] = Si

                v = for k:ℕ(n_frames) → v[k] + δ(i, k) * vi
                cc[i] = mv6(crm(vi), vJ)
                IA[i] = Is[i]
                pA[i] = -mv6(crf(vi), mv6(Is[i], vi))

``vJ`` is :math:`S_i \dot q_i`, ``vi`` is :math:`v_i`, ``cc[i]`` is :math:`c_i`, and ``crf(vi)`` in the last line is :math:`\operatorname{crm}(v_i)^\top`, so the minus sign of equation :math:`\eqref{bias-init}` is the one written in front of ``mv6``.

Take the arm at the starting angles with only joint 0 turning, at 1 rad/s. Link 0 has ``v = [0, 0, 1, 0, 0, 0]`` and link 6 has ``[0, 0, -1, 0, -0.088, 0]``. At zero angles the axes of link 6 are the axes of the base turned half a turn about x, so z and y change sign, and the origin of link 6, 0.088 m from the vertical axis, moves at 0.088 m/s.

.. note::
    The rows of ``v`` are added through the switch ``δ(i, k)``, which is 1 for ``k = i`` and 0 for every other ``k``, so that ``v`` is rebuilt at each step and not changed in place. ``IA``, ``pA`` and ``a`` are treated the same way. The section on gradients explains why.

Second Sweep: Folding Each Link into Its Parent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The second sweep counts the links from the last to the first, so that a link has collected everything beyond it before its own turn comes. For link :math:`j` the values :math:`\mathcal{I}^A_j` and :math:`p^A_j` are complete at that point, and three quantities are formed from them:

.. math::
    :nowrap:

    \begin{equation}
    U_j = \mathcal{I}^A_j\, S_j , \qquad
    d_j = S_j^\top U_j , \qquad
    u_j = \tau_j - S_j^\top p^A_j .
    \label{joint-terms}
    \end{equation}

:math:`U_j` is the force the articulated body needs for a unit acceleration along the joint's own direction. :math:`d_j` is the inertia the joint itself feels, and it is a single number. For a turning joint with nothing beyond it, it is the moment of inertia about the axis, and for a slide it is the mass. :math:`u_j` is what is left of the torque after the bias force has taken its share along the joint. The parent must not see the link as a rigid body, because the joint is free to move. The inertia and bias force that the parent sees are

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    \mathcal{I}^a_j &= \mathcal{I}^A_j - \frac{U_j U_j^\top}{d_j} , \\
    p^a_j &= p^A_j + \mathcal{I}^a_j\, c_j + \frac{U_j\, u_j}{d_j} .
    \end{aligned}
    \label{reduced}
    \end{equation}

Multiplying the first line by :math:`S_j` gives :math:`U_j - U_j (S_j^\top U_j) / d_j = 0`. A push along the joint's own direction meets no resistance from this link, since the joint simply moves, and only the other directions are passed on. The last term of :math:`p^a_j` carries the effect of the torque. The parent then takes both values over, moved into its own axes. The inertia moves with :math:`X^\top \mathcal{I} X`, the rule of equation :math:`\eqref{inertia-moved}`, and the force with :math:`X^\top`:

.. math::
    :nowrap:

    \begin{equation}
    \mathcal{I}^A_{p(j)} \leftarrow \mathcal{I}^A_{p(j)} + X_j^\top\, \mathcal{I}^a_j\, X_j , \qquad
    p^A_{p(j)} \leftarrow p^A_{p(j)} + X_j^\top\, p^a_j .
    \label{to-parent}
    \end{equation}

.. code-block:: text

            for t:ℕ(n_joints):
                j: ℕ = n_joints - 1 - t
                Uj: ℝ[n_spatial] = mv6(IA[j], S[j])
                dj: ℝ = S[j] @ Uj
                uj: ℝ = τ[j] - S[j] @ pA[j]
                Ia: ℝ[n_spatial, n_spatial] = IA[j] - (1.0 / dj) * (for r:ℕ(n_spatial) → for c:ℕ(n_spatial) → Uj[r] * Uj[c])
                pa: ℝ[n_spatial] = pA[j] + mv6(Ia, cc[j]) + (uj / dj) * Uj
                Xc: ℝ[n_spatial, n_spatial] = X[j]
                IA = for k:ℕ(n_joints) → IA[k] + δ(parent[j], k) * (Xcᵀ @ Ia @ Xc)
                pA = for k:ℕ(n_joints) → pA[k] + δ(parent[j], k) * mv6(Xcᵀ, pa)

``j`` counts down from the last joint. ``Uj``, ``dj`` and ``uj`` are :math:`U_j`, :math:`d_j` and :math:`u_j`. ``Ia`` is :math:`\mathcal{I}^a_j`, where the double ``for`` builds the product :math:`U_j U_j^\top` entry by entry, and ``pa`` is :math:`p^a_j`. Physika takes the transpose of a named variable, which is why ``Xc`` is a copy of ``X[j]``, and ``Xcᵀ`` is its transpose. The two lines at the end add to the row of the parent only, because ``δ(parent[j], k)`` is 1 for the parent and 0 for every other row. For joint 0 the parent -1 matches no row, so the base receives nothing. Both fingers have link 6 as their parent, and both are handled before link 6 is.

The last finger is the simplest case. Nothing lies beyond it, so :math:`\mathcal{I}^A_8` is its own inertia, and :math:`d_8` comes out as 3.0, the mass of the finger in kilograms.

Third Sweep: Accelerations, and Where Gravity Enters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With the articulated values complete, the accelerations follow from the base outwards. Link :math:`i` is carried along by its parent, which gives it :math:`a'_i`, the acceleration it would have if its own joint did not accelerate. Holding that against the articulated inertia takes :math:`U_i^\top a'_i` of the joint force, so what is left for the joint is :math:`u_i - U_i^\top a'_i`, and this acts on the inertia :math:`d_i`:

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    a'_i &= X_i\, a_{p(i)} + c_i , \\
    \ddot q_i &= \frac{u_i - U_i^\top a'_i}{d_i} , \\
    a_i &= a'_i + S_i\, \ddot q_i .
    \end{aligned}
    \label{accel-sweep}
    \end{equation}

:math:`U_i`, :math:`d_i` and :math:`u_i` are the quantities of equation :math:`\eqref{joint-terms}`, now with the finished :math:`\mathcal{I}^A_i` and :math:`p^A_i`.

Gravity enters through the base, and it is the one place where the weight of the links is accounted for. Hanging a weight on every link would add a force term per link. Instead the base is given the acceleration :math:`a_{\text{base}} = [0;\, -g]`, no spin and a linear part :math:`-g`. A base that accelerates upward at :math:`|g|` in empty space loads the links exactly as weight does for a base that stands still, so the joint torques come out the same. With :math:`g = [0, 0, -9.8]` the base row is ``[0, 0, 0, 0, 0, 9.8]``.

.. code-block:: text

            a[n_joints] = join6(z3, -gr)
            for i:ℕ(n_joints):
                a1: ℝ[n_spatial] = mv6(X[i], a[parent[i]]) + cc[i]
                Ui: ℝ[n_spatial] = mv6(IA[i], S[i])
                qi: ℝ = (τ[i] - S[i] @ pA[i] - Ui @ a1) / (S[i] @ Ui)
                q_dd[i] = qi
                a = for k:ℕ(n_frames) → a[k] + δ(i, k) * (a1 + qi * S[i])
            return q_dd

``gr`` is the gravity vector. It is an argument so that ``Minv`` below can switch gravity off. ``join6`` stacks the two halves of the base acceleration, and ``z3``, a zero vector made in the first lines of the body, fills the spin half. ``a1`` is :math:`a'_i`, ``Ui`` is :math:`U_i`, and ``qi`` is :math:`\ddot q_i`. The arrays ``IA`` and ``pA`` now hold the final values from the second sweep, so ``S[i] @ pA[i]`` and ``Ui @ a1`` are the products of equation :math:`\eqref{accel-sweep}` with no further work. Each ``qi`` is stored, and ``a`` is extended by the switch ``δ`` as before.

Inverse Inertia Without the Matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The contact section needs :math:`M^{-1}` applied to a vector, and :math:`M` itself does not exist anywhere in the code. The product can still be had from ``q_ddot``. Put :math:`\dot q = 0` and :math:`g = 0` in equation :math:`\eqref{eom}`. Then :math:`h = 0` and :math:`\ddot q = M^{-1}\tau`, so a call with the vector in the place of the torque returns the product:

.. math::
    :nowrap:

    \begin{equation}
    M^{-1} w = \ddot q \Big|_{\dot q = 0,\; g = 0,\; \tau = w} .
    \label{minv}
    \end{equation}

.. code-block:: text

        def Minv(q: ℝ[n_joints], v: ℝ[n_joints]) → ℝ[n_joints]:
            z9: ℝ[n_joints] = zeros(n_joints)
            z3: ℝ[n_space] = zeros(n_space)
            s: ℝ = ∑(for i:ℕ(n_joints) → |v[i]|)
            res: ℝ[n_joints] = zeros(n_joints)
            if s > 0.0:
                res = q_ddot(q, z9, v, z3)
            return res
    panda: Panda = Panda(parent, jt, axis, ET, rT, Is)

``v`` is the vector :math:`w` of equation :math:`\eqref{minv}`, ``z9`` the zero velocity and ``z3`` the zero gravity. The sum ``s`` of the absolute values of ``v`` is zero only when every entry of ``v`` is zero, and then the answer is zero and the three sweeps are skipped. The last line builds the robot from the arrays of the previous sections, and ``panda.q_ddot`` and ``panda.Minv`` are the calls the rest of the page makes.

Calling ``Minv`` once for each of the nine unit vectors gives the columns of :math:`M^{-1}`.

How the Fingers Hold the Ball
-----------------------------

The ball starts between the two finger boxes. A finger can push on it but never pull, and friction decides whether it slips. The model is the one in the code released with the paper [DiffArticulated]_. Qiao et al. write the contact as a mixed linear complementarity problem and solve it by projected Gauss-Seidel, both explained below, and the code does the same (Section 4.1 of [Qiao2021]_). The ball is a sphere of radius 1 cm and mass 0.05 kg, each finger a box of 2 cm by 2 cm by 10 cm, and the friction coefficient is 2.

Settings of the Contact Model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three sizes are needed first. ``n_ball`` is the number of entries of the ball's velocity, three for the spin and three for the linear motion. ``n_cd`` is the length of one contact record, which ``box_contact`` returns below, and ``n_rows`` is the number of contact rows, a normal row and a friction row for each of the two fingers.

.. code-block:: text

    n_ball: ℕ = n_spatial
    n_cd: ℕ = 1 + 3 * n_space
    n_rows: ℕ = 2 * n_fingers

The ball's rotational inertia is set to 1, as in the released code. ``box_h`` holds the half-sides of a finger box, which sits on the origin of its link. ``slide_tol`` is the sliding speed below which the ball counts as not sliding. ``erp``, ``cfm``, ``normal_cap``, ``n_sweeps`` and ``eps_dir`` are explained where they first matter, and ``eps_len``, ``joint_limit`` and ``clampable`` belong to the time step.

.. code-block:: text

    r_ball: ℝ, m_ball: ℝ, I_ball: ℝ = 0.01, 0.05, 1.0
    box_h: ℝ[n_space] = [0.01, 0.01, 0.05]
    μ: ℝ, erp: ℝ, cfm: ℝ, slide_tol: ℝ = 2.0, 0.01, 0.00001, 0.0001
    n_sweeps: ℕ = 50
    normal_cap: ℝ, joint_limit: ℝ = 1000.0, 0.1
    eps_dir: ℝ, eps_len: ℝ = 1e-10, 1e-13
    clampable: ℝ[n_joints] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]

Where the Ball Touches the Box
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The distance from the centre of the ball to a box is the distance to the nearest point of the box. A box is a product of three intervals, so the squared distance is a sum of three independent terms, one per coordinate, and each is smallest at the clamped value. In the axes of the finger the nearest point is therefore found by clamping each coordinate of the ball's centre to the half-sides of the box. Let :math:`p` be the centre of the ball, :math:`o` and :math:`R` the origin and turn of the finger link from equation :math:`\eqref{frame-chain}`, :math:`h` the half-sides ``box_h`` and :math:`r` the ball radius. Then

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    \rho &= R^\top (p - o), \qquad \kappa = \operatorname{clip}(\rho,\, -h,\, h), \\
    d &= \lVert \rho - \kappa \rVert - r, \qquad n = -\frac{R\,(\rho - \kappa)}{\lVert \rho - \kappa \rVert}, \\
    y_A &= R\,\kappa + o, \qquad y_B = y_A - d\, n .
    \end{aligned}
    \label{contact-geometry}
    \end{equation}

:math:`\rho` is the ball's centre in the axes of the finger and :math:`\kappa` the nearest point of the box in the same axes. The gap :math:`d` is the distance between the two surfaces, positive when the ball is clear of the box and negative when it has been pressed in. The normal :math:`n` lies along the line from the nearest point to the centre, flipped so it points from the ball towards the box. :math:`y_A` is the contact point on the box and :math:`y_B` the one on the ball.

.. code-block:: text

    def clipv(x: ℝ, h: ℝ): ℝ:
        return (abs(x + h) - abs(x - h)) / 2.0

.. code-block:: text

    def box_contact(F: ℝ[n_frames, n_space + 1, n_space], k: ℕ, pb: ℝ[n_space]): ℝ[n_cd]:
        Rm: ℝ[n_space, n_space] = rot(F, k)
        c: ℝ[n_space] = org(F, k)
        rel: ℝ[n_space] = mv3(Rmᵀ, pb - c)
        cp: ℝ[n_space] = for i:ℕ(n_space) → clipv(rel[i], box_h[i])
        diff: ℝ[n_space] = rel - cp
        ln: ℝ = sqrt((diff @ diff))
        Rd: ℝ[n_space] = mv3(Rm, diff)
        nbx: ℝ[n_space] = -Rd / ln
        pa: ℝ[n_space] = mv3(Rm, cp) + c
        dist: ℝ = ln - r_ball
        pbw: ℝ[n_space] = pa - dist * nbx
        out: ℝ[n_cd] = zeros(n_cd)
        out[0] = dist
        out[1:1 + n_space] = nbx
        out[1 + n_space:1 + 2 * n_space] = pa
        out[1 + 2 * n_space:n_cd] = pbw
        return out

``rel`` is :math:`\rho`, ``cp`` is :math:`\kappa`, ``dist`` is :math:`d`, ``nbx`` is :math:`n`, ``pa`` is :math:`y_A` and ``pbw`` is :math:`y_B`, and ``clipv`` clamps with ``abs``. The record that comes back is ``[d, n, y_A, y_B]``, ten numbers, which is ``n_cd``.

At the starting angles with the ball at ``[0.090644, -0.008667, 0.82423]`` m, the first finger gives ``d = -0.007998``, so the ball is pressed 8.0 mm into it, with ``n = [0.7071, -0.7071, 0]``. The second finger gives ``d = +0.007998``, 8.0 mm of clear space. The ball sits 8.0 mm inside the first finger and 8.0 mm clear of the second, so at the start only the first touches it.

What an Impulse Does
~~~~~~~~~~~~~~~~~~~~

The solver works with impulses, a force multiplied by the time step :math:`\Delta t`, so that one number per row stands for the whole step. Take one contact. The point of the finger moves with :math:`v_a = J_c \dot q`, the point Jacobian of equation :math:`\eqref{point-jacobian}` taken at :math:`y_A`. The point of the ball moves with :math:`v_b + \omega \times r_b`, where :math:`u = [\omega;\, v_b]` are the six velocity entries of the ball and :math:`r_b = y_B - p`. The speed at which the finger point moves away from the ball along :math:`n` is

.. math::
    :nowrap:

    \begin{equation}
    s = n \cdot (v_a - v_b - \omega \times r_b) = J_a\, \dot q - J_b\, u , \qquad
    J_a = n^\top J_c , \quad J_b = \big[\, r_b \times n ,\; n \,\big] ,
    \label{separation}
    \end{equation}

where the ball part uses :math:`n \cdot (\omega \times r_b) = \omega \cdot (r_b \times n)`. :math:`J_a` is a row of ``ra`` and :math:`J_b` a row of ``rb``, which the next section builds. In the example above :math:`r_b` lies along :math:`n`, so the spin entries of :math:`J_b` are zero and the linear entries are :math:`n`.

An impulse :math:`\lambda` along :math:`n` pushes the finger one way and the ball the other. Integrating :math:`M \ddot q = \tau` over a short time gives :math:`M\, \Delta\dot q = J_a^\top \lambda` for the arm, with :math:`M` from equation :math:`\eqref{eom}`. The ball changes its linear velocity by :math:`-n \lambda / m` and its spin by :math:`-I^{-1} (r_b \times n) \lambda`. With several rows, :math:`\lambda` becomes a vector :math:`x` with one entry per row, and

.. math::
    :nowrap:

    \begin{equation}
    \Delta\dot q = M^{-1} J_a^\top x , \qquad
    \Delta u = -M_b^{-1} J_b^\top x , \qquad
    s^{+} = s + A\, x ,
    \label{delassus-eq}
    \end{equation}

where :math:`s^{+}` is the value of :math:`s` after the impulses, :math:`M_b = \operatorname{diag}(I, I, I, m, m, m)`, and the matrix that takes impulses to changes of speed is

.. math::
    :nowrap:

    \begin{equation}
    A = J_a\, M^{-1} J_a^\top + J_b\, M_b^{-1} J_b^\top + \mathrm{cfm}\, \mathbf{1} .
    \label{delassus}
    \end{equation}

Entry :math:`A_{rs}` is the change of the speed of row :math:`r` for a unit impulse on row :math:`s`, once through the arm and once through the ball. The term ``cfm`` on the diagonal keeps :math:`A_{ii}` positive. The product :math:`M^{-1} J_a^\top` is ``W`` in the code, one call of ``Minv`` from equation :math:`\eqref{minv}` for each row.

.. code-block:: text

    Mb_inv: ℝ[n_ball] = [1.0 / I_ball, 1.0 / I_ball, 1.0 / I_ball, 1.0 / m_ball, 1.0 / m_ball, 1.0 / m_ball]

    def delassus(ra: ℝ[n_rows, n_joints], rb: ℝ[n_rows, n_ball], W: ℝ[n_rows, n_joints]): ℝ[n_rows, n_rows]:
        return for r:ℕ(n_rows) → for s:ℕ(n_rows) → ∑(for j:ℕ(n_joints) → ra[r, j] * W[s, j]) + ∑(for j:ℕ(n_ball) → rb[r, j] * Mb_inv[j] * rb[s, j]) + cfm * δ(r, s)

Pushing but Never Pulling
~~~~~~~~~~~~~~~~~~~~~~~~~

A normal impulse can only push, so :math:`x \ge 0`. It must also stop the finger from moving into the ball faster than the overlap is being removed. ``erp`` is the fraction of the overlap that may be removed in one step, so the finger must end up separating at least as fast as :math:`-\mathrm{erp}\, d / \Delta t`, and :math:`s^{+} \ge -\mathrm{erp}\, d / \Delta t`. Putting :math:`s^{+} = s + A x` into this gives :math:`A x \ge b` with :math:`b_n = -s - \mathrm{erp}\, d / \Delta t`. The impulse is zero unless the limit is reached, so for a normal row :math:`r`

.. math::
    :nowrap:

    \begin{equation}
    x_r \ge 0 , \qquad (A\, x - b)_r \ge 0 , \qquad x_r\, (A\, x - b)_r = 0 .
    \label{lcp}
    \end{equation}

Equation :math:`\eqref{lcp}` says that for each row either the impulse is zero or the limit is met exactly, which is what the word complementarity stands for. It is equation (5) in [Qiao2021]_, with :math:`b` taken with the opposite sign. For a single row it has the answer :math:`x = \max(0,\, b / A)`. If :math:`b \le 0` the finger is already leaving fast enough and nothing is applied, and otherwise the impulse is exactly the one that brings :math:`s^{+}` to its limit.

At the start of the throw the ball is at rest and ``d = -0.007998``, so :math:`b = 0.01 \cdot 0.007998 / 0.01 = 0.007998` m/s. With :math:`A = 20.3337` the impulse is :math:`x = 3.93 \cdot 10^{-4}` N s. The ball picks up :math:`x / m = 0.0079` m/s away from the finger and the finger gains 0.00013 m/s, and the two add up to :math:`A x = b`. About 98 percent of the separation comes from the ball moving.

Which Way Friction Pushes
~~~~~~~~~~~~~~~~~~~~~~~~~

Friction acts along the direction in which the finger slides over the ball. Let :math:`w = v_a - v_b - \omega \times r_b` be the relative velocity of the two contact points. Its part along :math:`n` is the normal speed :math:`s`. What is left is the sliding velocity, and its direction is the direction of the friction row:

.. math::
    :nowrap:

    \begin{equation}
    \ell = w - (n \cdot w)\, n , \qquad t = \frac{\ell}{\lVert \ell \rVert} , \qquad b_f = -\, t \cdot w .
    \label{friction-dir}
    \end{equation}

The row is built like the normal row, with :math:`t` in place of :math:`n`. While the finger slides, :math:`t \cdot w = \lVert \ell \rVert > 0`, so :math:`b_f` is negative and the solved impulse comes out negative, against the motion. Coulomb's law limits it to :math:`\lvert x_f \rvert \le \mu\, x_n`, with :math:`x_n` the normal impulse of the same finger. If the impulse that would stop the sliding, :math:`b_f / A_{ff}`, lies inside this range, the contact sticks. Otherwise it is cut to :math:`\pm \mu x_n` and the finger slides on.

Below the speed ``slide_tol`` the direction of :math:`\ell` means nothing, and the code takes a fixed unit vector perpendicular to :math:`n`. For :math:`n = (n_x, n_y, n_z)` this is :math:`(0, -n_z, n_y) / \sqrt{n_y^2 + n_z^2}` when :math:`n_z^2 > 1/2`, and :math:`(-n_y, n_x, 0) / \sqrt{n_x^2 + n_y^2}` otherwise. The dot product with :math:`n` is zero in both cases, and the choice keeps the square root away from zero. ``eps_dir`` keeps the division by :math:`\lVert \ell \rVert` safe. The function is ``friction_dir``:

.. code-block:: text

    def friction_dir(nb: ℝ[n_space], lat: ℝ[n_space], ll: ℝ, tol: ℝ): ℝ[n_space]:
        fr: ℝ[n_space] = for i:ℕ(n_space) → lat[i] / (ll + eps_dir)
        if ll < tol:
            if nb[2] * nb[2] > 0.5:
                a: ℝ = nb[1] * nb[1] + nb[2] * nb[2]
                kk: ℝ = 1.0 / sqrt(a)
                fr = for i:ℕ(n_space) → δ(i, 1) * (-nb[2] * kk) + δ(i, 2) * (nb[1] * kk)
            else:
                a2: ℝ = nb[0] * nb[0] + nb[1] * nb[1]
                k2: ℝ = 1.0 / sqrt(a2)
                fr = for i:ℕ(n_space) → δ(i, 0) * (-nb[1] * k2) + δ(i, 1) * (nb[0] * k2)
        return fr

Solving All Rows Together
~~~~~~~~~~~~~~~~~~~~~~~~~

The rows are coupled, because :math:`A` has entries off the diagonal. An impulse on one finger changes the speed of the other rows through the ball and the arm. Row :math:`i` of :math:`A x = b` reads :math:`A_{ii} x_i + \sum_{j \ne i} A_{ij} x_j = b_i`. Solving it for :math:`x_i` with the other impulses held fixed, and cutting the result to the limits of the row, gives the projected Gauss-Seidel update

.. math::
    :nowrap:

    \begin{equation}
    x_i \leftarrow \operatorname{clip}\!\left( \frac{b_i - \sum_{j \ne i} A_{ij}\, x_j}{A_{ii}},\; l_i,\; u_i \right) .
    \label{pgs-update}
    \end{equation}

Going through the rows in order and repeating this ``n_sweeps`` times, 50 here, settles the impulses. ``cfm`` keeps :math:`A_{ii}` away from zero, so the division is safe. For a normal row the lower limit is :math:`l_i = 0` and the upper limit is ``normal_cap``, a large 1000. For a friction row they are :math:`l_i = -\mu\, x_n` and :math:`u_i = \mu\, x_n`, and the normal rows come first in each sweep, so :math:`x_n` is already up to date. While that normal impulse is not positive, the code uses 1 in its place, so the friction limits never close to zero.

.. code-block:: text

    def pgs(A: ℝ[n_rows, n_rows], b: ℝ[n_rows]): ℝ[n_rows]:
        x: ℝ[n_rows] = zeros(n_rows)
        for it:ℕ(n_sweeps):
            for i:ℕ(n_rows):
                d: ℝ = ∑(for j:ℕ(n_rows) → (1.0 - δ(i, j)) * A[i, j] * x[j])
                xi: ℝ = (b[i] - d) / A[i, i]
                lo: ℝ = 0.0
                hi: ℝ = normal_cap
                if i >= n_fingers:
                    s: ℝ = ∑(for j:ℕ(n_rows) → δ(j, i - n_fingers) * x[j])
                    if s <= 0.0:
                        s = 1.0
                    lo = -μ * s
                    hi = μ * s
                if xi < lo:
                    xi = lo
                if xi > hi:
                    xi = hi
                x = for j:ℕ(n_rows) → x[j] + δ(i, j) * (xi - x[j])
        return x

``xi`` is the quotient of equation :math:`\eqref{pgs-update}` and ``lo`` and ``hi`` its limits. The last line of the sweep replaces entry ``i`` of ``x`` through the switch ``δ``, for the same reason as in the dynamics section.

Advancing the Throw One Step
----------------------------

A throw is a chain of small steps. Each one takes the arm and the ball as they are at one instant and returns them a hundredth of a second later, and the loss looks only at the last of them. Everything the optimiser learns about the torques has to travel along this chain, so the step is written once, as a function of the state and the torques, and then repeated.

The State and Its Settings
~~~~~~~~~~~~~~~~~~~~~~~~~~

The state collects everything that changes, which is the nine joint angles :math:`q` and their rates :math:`\dot q`, and the ball's position :math:`p`, velocity :math:`v` and spin :math:`\omega`,

.. math::
    :nowrap:

    \begin{equation}
    z = \big[\, q ,\; \dot q ,\; p ,\; v ,\; \omega \,\big] \in \mathbb{R}^{27} .
    \label{state}
    \end{equation}

``z_ball`` is 18, the place in ``z`` where the ball's entries start, and ``n_z`` is the length 27. ``n_cols`` is the width of one contact row from the previous section: nine joint entries, six ball entries and the right-hand side.

.. code-block:: text

    n_cols: ℕ = n_joints + n_ball + 1
    z_ball: ℕ = 2 * n_joints
    n_z: ℕ = z_ball + 3 * n_space
    Δt: ℝ = 0.01
    g: ℝ[n_space] = [0.0, 0.0, -1.0 / 980.0]
    p_0: ℝ[n_space] = [0.090644, -0.008667, 0.82423]
    q_0: ℝ[n_joints] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.02]

The time step, the gravity vector, the ball's start and the arm's start are the values in the throw script released with the paper (``exp_throw.py`` in [DiffArticulated]_). Gravity there is :math:`1/980` of a metre per second squared, about a ten-thousandth of the usual 9.8, so the arm and the ball weigh almost nothing and the throw is made by the torques. The arm starts with its seven turning joints at zero and the fingers at 0.02 m, and the ball sits between the finger boxes.

Physika can report where every link sits at these starting angles. ``frames`` from the section Where Every Link Is returns the transforms of all links, and the origin of link ``k`` is ``org(F0, k)``.

.. code-block:: text

    F0: ℝ[n_frames, n_space + 1, n_space] = panda.frames(q_0)

Figure 2 shows the result as a side view. Add the following helper to ``physika/runtime.py`` to draw it from ``F0``:

.. code-block:: python

    def draw_arm(F, p, path="panda_start_pose.png"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        o = F[:, 3, :].detach().numpy()
        hand = (o[7] + o[8]) / 2
        pts = [[0, 0]] + [[o[k, 0], o[k, 2]] for k in range(7)] + [[hand[0], hand[2]]]
        fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=150)
        ax.plot(*zip(*pts), "o-", color="#1f77b4", linewidth=3)
        for k, side in zip(range(7), (1, -1, -1, 1, 1, -1, 1)):
            ax.annotate(str(k), (o[k, 0], o[k, 2]), (10 * side, 4), textcoords="offset points", ha="center", fontsize=8)
        ax.plot(o[7:9, 0], o[7:9, 2], "s", color="tab:orange", label="fingers 7 and 8")
        ax.plot(p[0].item(), p[2].item(), "o", color="tab:red", label="ball")
        ax.set_xlim(-0.3, 0.4)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

Calling ``draw_arm(F0, p_0)`` saves the picture as ``panda_start_pose.png``.

.. figure:: /_static/tutorial_files/panda_start_pose.png
   :alt: Side view of the Panda at the starting angles, an upright chain of seven joints with the two fingers below joint 6 and the ball between them.
   :align: center
   :width: 50%

   Figure 2: The Panda at ``q_0`` seen from the side. The positions are the origins that ``frames`` computes for the robot data of [DiffArticulated]_. Joints 0 and 1 share one origin, and so do joints 4 and 5, since the file places them at the same point.

The upright chain is the one described in the section The Robot and Its URDF, with the 0.333 m of the base, the upper arm of 0.316 m, the forearm of 0.384 m and the small steps at the elbow and the wrist. The fingers hang 0.165 m below joint 6. Each box is 10 cm long and centred on its finger's origin, so the ball, at a height of 0.824 m, lies within the height of both boxes.

One Time Step
~~~~~~~~~~~~~

A step has three parts. First every body moves freely, as if there were no contact. The arm's velocities change by the acceleration of equation :math:`\eqref{eom}` over :math:`\Delta t`, and the ball's by gravity:

.. math::
    :nowrap:

    \begin{equation}
    \dot q^{*} = \dot q + \Delta t\, \ddot q(q, \dot q, \tau) , \qquad
    v^{*} = v + \Delta t\, g , \qquad
    \omega^{*} = \omega .
    \label{free-motion}
    \end{equation}

Then the contact problem of the previous section is solved for these free velocities, with the geometry measured at :math:`q` and :math:`p`, and its impulses :math:`x` change the velocities by the amounts of equation :math:`\eqref{delassus-eq}`:

.. math::
    :nowrap:

    \begin{equation}
    \dot q^{+} = \dot q^{*} + M^{-1} J_a^\top x , \qquad
    \begin{bmatrix} \omega^{+} \\ v^{+} \end{bmatrix} =
    \begin{bmatrix} \omega^{*} \\ v^{*} \end{bmatrix} - M_b^{-1} J_b^\top x .
    \label{contact-update}
    \end{equation}

Last come the positions, which move with the new velocities:

.. math::
    :nowrap:

    \begin{equation}
    q^{+} = q + \Delta t\, \dot q^{+} , \qquad
    p^{+} = p + \Delta t\, v^{+} .
    \label{positions}
    \end{equation}

Updating the velocities first and moving the bodies with the updated values is the semi-implicit Euler method. Moving with the old velocities instead would let the ball travel one more step into a finger whose impulse had already stopped it, and in oscillating systems it adds a little energy at every step. Here it also fixes the order of events. The contact is found at the old positions, the impulse changes the velocities, and the new velocities carry the bodies.

The two rows of one finger are built by ``contact_rows``. They are the rows of equations :math:`\eqref{separation}` and :math:`\eqref{friction-dir}`, with the right-hand side :math:`b` as the last entry, and a finger that is not pressed into the ball (:math:`d \ge 0`) returns rows of zeros.

.. code-block:: text

    class Throw(arm: Panda):
        def contact_rows(F: ℝ[n_frames, n_space + 1, n_space], link: ℕ, cd: ℝ[n_cd], qd: ℝ[n_joints], pb: ℝ[n_space], vb: ℝ[n_space], wb: ℝ[n_space]) → ℝ[2, n_cols]:
            out: ℝ[2, n_cols] = zeros(2, n_cols)
            if cd[0] < 0.0:
                nb: ℝ[n_space] = cd[1:1 + n_space]
                Jc: ℝ[n_joints, n_space] = arm.point_jacobian(F, link, cd[1 + n_space:1 + 2 * n_space])
                va: ℝ[n_space] = for a:ℕ(n_space) → ∑(for j:ℕ(n_joints) → Jc[j, a] * qd[j])
                rb: ℝ[n_space] = cd[1 + 2 * n_space:n_cd] - pb
                rel: ℝ[n_space] = va - vb - cross3(wb, rb)
                nrv: ℝ = (nb @ rel)
                lat: ℝ[n_space] = rel - nrv * nb
                fr: ℝ[n_space] = friction_dir(nb, lat, sqrt((lat @ lat) + eps_len), slide_tol)
                b_n: ℝ = -nrv - erp * cd[0] / Δt
                b_f: ℝ = -(fr @ rel)
                out[0, 0:n_joints] = for j:ℕ(n_joints) → ∑(for a:ℕ(n_space) → Jc[j, a] * nb[a])
                out[1, 0:n_joints] = for j:ℕ(n_joints) → ∑(for a:ℕ(n_space) → Jc[j, a] * fr[a])
                out[0, n_joints:n_joints + n_space] = cross3(rb, nb)
                out[0, n_joints + n_space:n_joints + n_ball] = nb
                out[1, n_joints:n_joints + n_space] = cross3(rb, fr)
                out[1, n_joints + n_space:n_joints + n_ball] = fr
                out[0, n_cols - 1] = b_n
                out[1, n_cols - 1] = b_f
            return out

``contact_delta`` stacks the rows of both fingers in the order normal 1, normal 2, friction 1, friction 2, forms :math:`W = M^{-1} J_a^\top` with ``Minv`` from equation :math:`\eqref{minv}`, builds :math:`A` and solves for :math:`x` with ``pgs``. It returns the changes of equation :math:`\eqref{contact-update}`, joint rates first and then the ball's spin and velocity. If no finger is pressed in, nothing is solved and the changes are zero. The code is in the Full Code section.

.. note::

    The ball receives all four solved impulses, but for the arm the two friction rows are multiplied by the normal impulses, ``cf[n_fingers:n_rows] = x[0:n_fingers]``, not by the friction impulses. The code released with the paper does the same (``p_a_fr`` in ``tiny_mb_constraint_solver.h``), and the comparison with it later on this page is made against that behaviour.

At the start of the throw only the first finger is pressed in. Its normal impulse is :math:`3.93 \cdot 10^{-4}` N s and its friction impulse :math:`4.2 \cdot 10^{-8}` N s, far inside the limit :math:`\mu\, x_n = 7.9 \cdot 10^{-4}`, so the contact sticks. The second finger gives rows of zeros and no impulse. The ball leaves the first finger at 7.87 mm/s, along :math:`-n`, which is :math:`x/m`, and gains :math:`-1.02 \cdot 10^{-5}` m/s downward from gravity, which is :math:`\Delta t\, g`. In one step it moves 0.079 mm, so the 8.0 mm overlap shrinks by 1 percent, the share ``erp`` allows. The arm hardly moves. Its largest free rate is :math:`3.9 \cdot 10^{-5}` rad/s and the contact adds at most :math:`1.1 \cdot 10^{-4}` to the first finger.

Figure 3 draws both rows from the numbers Physika computes. ``F0``, built earlier in this section, holds the transforms of all links at the starting angles, and ``box_contact`` returns one record for each finger, from which the corners of each box and the gap are known.

.. code-block:: text

    c_1: ℝ[n_cd] = box_contact(F0, fingers, p_0)
    c_2: ℝ[n_cd] = box_contact(F0, fingers + 1, p_0)

Add the following helper to ``physika/runtime.py`` to draw the contact from above:

.. code-block:: python

    def draw_contact(F, c_1, c_2, p, box_h, r_ball, path="panda_contact_geometry.png"):
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Polygon

        fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
        h = box_h.detach().numpy()
        for k, c in ((7, c_1), (8, c_2)):
            R, o, c = F[k, :3, :].detach().numpy(), F[k, 3, :].detach().numpy(), c.detach().numpy()
            box = [o[:2] + R[:2, :2] @ [sx * h[0], sy * h[1]] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            ax.add_patch(Polygon(np.array(box) * 1e3, fill=False, color="gray", linewidth=2))
            pa, n = c[4:6] * 1e3, c[1:3]
            ax.annotate("", pa, pa - 5 * n, arrowprops=dict(arrowstyle="->", color="tab:green"))
            ax.text(*(pa + 6 * n), f"d = {c[0] * 1e3:.3f} mm", fontsize=7, ha="center", va="center")
        ax.add_patch(Circle(p[:2].detach().numpy() * 1e3, r_ball * 1e3, color="tab:red", alpha=0.35))
        ax.set_xlim(62, 112)
        ax.set_ylim(-22, 28)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

After ``c_1`` and ``c_2`` are built, ``draw_contact(F0, c_1, c_2, p_0, box_h, r_ball)`` saves the picture as ``panda_contact_geometry.png``.

.. figure:: /_static/tutorial_files/panda_contact_geometry.png
   :alt: Top view of the ball between two finger boxes. The ball overlaps the lower box and is separated from the upper box by a gap of equal size.
   :align: center
   :width: 50%

   Figure 3: The ball between the two finger boxes at the start of the throw, seen from above. The arrows are the normals :math:`n` of ``box_contact``, from the ball towards each box, and :math:`d` is the gap of each finger. The values are those printed by Physika for the model of [DiffArticulated]_.

Keeping the Wrist and Fingers in Range
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After the positions are updated, the last four joints are held inside :math:`\pm 0.1`. These are the last two turning joints, in radians, and the two fingers, in metres. With :math:`c_i` equal to 1 for these joints and 0 for the first five,

.. math::
    :nowrap:

    \begin{equation}
    q_i^{+} \leftarrow q_i^{+} + c_i \big( \operatorname{clip}(q_i^{+},\, -0.1,\, 0.1) - q_i^{+} \big) .
    \label{joint-clamp}
    \end{equation}

The released script clips the same joints after every step. ``clampable`` holds :math:`c`, ``joint_limit`` is 0.1 and ``clipv`` from the contact section does the clipping.

.. code-block:: text

        def step(z: ℝ[n_z], τ: ℝ[n_joints]) → ℝ[n_z]:
            q: ℝ[n_joints] = z[0:n_joints]
            q_dot: ℝ[n_joints] = z[n_joints:z_ball]
            p: ℝ[n_space] = z[z_ball:z_ball + n_space]
            v: ℝ[n_space] = z[z_ball + n_space:z_ball + 2 * n_space]
            ω: ℝ[n_space] = z[z_ball + 2 * n_space:z_ball + 3 * n_space]
            gv: ℝ[n_space] = g
            q_dot_free: ℝ[n_joints] = q_dot + Δt * arm.q_ddot(q, q_dot, τ, gv)
            v_free: ℝ[n_space] = v + Δt * g
            dl: ℝ[n_joints + n_ball] = contact_delta(q, q_dot_free, p, v_free, ω)
            q_dot_new: ℝ[n_joints] = q_dot_free + dl[0:n_joints]
            v_new: ℝ[n_space] = v_free + dl[n_joints + n_space:n_joints + n_ball]
            q_new: ℝ[n_joints] = q + Δt * q_dot_new
            z_new: ℝ[n_z] = zeros(n_z)
            z_new[0:n_joints] = for i:ℕ(n_joints) → q_new[i] + clampable[i] * (clipv(q_new[i], joint_limit) - q_new[i])
            z_new[n_joints:z_ball] = q_dot_new
            z_new[z_ball:z_ball + n_space] = p + Δt * v_new
            z_new[z_ball + n_space:z_ball + 2 * n_space] = v_new
            z_new[z_ball + 2 * n_space:z_ball + 3 * n_space] = ω + dl[n_joints:n_joints + n_space]
            return z_new

.. note::

    ``gv`` is a local copy of ``g``. Physika reports a type error when the global vector is passed straight into the method.

The Loss and the Rollout
~~~~~~~~~~~~~~~~~~~~~~~~

The throw is judged by where the ball is after the last step. Let :math:`p_N` be that position and :math:`p^\star` the target, the point 0.2679, 0.2135, 0.6616 m taken from ``exp_throw.py``. The loss is the root mean square of the three coordinate errors,

.. math::
    :nowrap:

    \begin{equation}
    L = \sqrt{ \frac{\lVert p_N - p^\star \rVert^2}{3} } ,
    \label{loss}
    \end{equation}

which is what ``get_loss`` computes in the released script, where a penalty on the size of the torques is written but switched off. The torques are a table :math:`T` with one row of nine torques for each step. The ball and the arm start from the state above, step :math:`k` uses row :math:`T_k`, and :math:`z_{k+1}` is the step applied to :math:`z_k`. Running the steps one after another, from the first state to the last, is the rollout. Since the first state is fixed, :math:`L` depends on :math:`T` alone, and a torque in an early row reaches the final position through every later step.

.. code-block:: text

    n_h: ℕ = 6
    target: ℝ[n_space] = [0.2679, 0.2135, 0.6616]

.. code-block:: text

        def end_position(z: ℝ[n_z]) → ℝ[n_space]:
            return z[z_ball:z_ball + n_space]
        def loss(z: ℝ[n_z]) → ℝ:
            d: ℝ[n_space] = end_position(z) - target
            return sqrt((d @ d) / 3.0)
        def rollout(z0: ℝ[n_z], T: ℝ[n_h, n_joints]) → ℝ[n_z]:
            z: ℝ[n_z] = z0
            for k:ℕ(n_h):
                z = step(z, T[k])
            return z
    sim: Throw = Throw(panda)

The released script runs 1000 steps of 0.01 s, a throw of 10 s. The code on this page uses ``n_h = 6`` so that the file runs quickly, and the comparisons with the released code later on use longer runs, whose settings are given there. With zero torques, six steps leave the ball less than half a millimetre from where it started, at :math:`p_N = (0.0903, -0.0083, 0.8242)` m. The distance to the target is 0.3274 m, and dividing by :math:`\sqrt{3}` gives :math:`L = 0.1890`, the loss the training starts from.

.. _panda-gradient:

From the Landing Point Back to the Torques
------------------------------------------

Training needs to know how the loss changes when a torque changes. There are :math:`n_h \times 9` torques, 54 here and 9000 for a throw of 1000 steps, so trying each one in turn and watching the loss would cost two throws per torque. Running the chain of steps backwards gives all of them in about the time of one more throw, and Physika does that with ``∇``.

Running the Chain Backwards
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Write one step as :math:`z_{k+1} = F(z_k, T_k)`, so that :math:`L = \operatorname{loss}(z_N)` and :math:`N = n_h`. The loss sees only the last state, and the torque :math:`T_k` reaches it through every state after step :math:`k`. The chain rule collects this in one sweep from the end. Starting from the derivative of the loss with respect to the final state, :math:`\lambda_N`, each earlier state gets

.. math::
    :nowrap:

    \begin{equation}
    \lambda_N = \frac{\partial L}{\partial z_N} , \qquad
    \lambda_k = \Big( \frac{\partial F}{\partial z_k} \Big)^{\!\top} \lambda_{k+1} , \qquad
    \frac{\partial L}{\partial T_k} = \Big( \frac{\partial F}{\partial T_k} \Big)^{\!\top} \lambda_{k+1} .
    \label{adjoint}
    \end{equation}

:math:`\lambda_k` says how much a small change of the state :math:`z_k` matters for the final loss. Only the ball's position matters directly, and from equation :math:`\eqref{loss}` that part is :math:`(p_N - p^\star) / (3L)`. For the zero-torque throw it is :math:`(-0.313,\, -0.391,\, 0.287)`, and the other 24 entries of :math:`\lambda_N` are zero. Each sweep through a step multiplies by the transposed derivative of that step, which means passing backwards through the position update, the contact solve with its 50 sweeps and the free motion.

Qiao et al. write this backward pass by hand for every stage, including one for the contact solver (``adj_solve_pgs`` in [DiffArticulated]_). In Physika it comes from the forward code. A function of the torque table is defined, and ``∇`` returns its derivative with respect to the table, an array of the same shape as ``T``.

.. code-block:: text

    z0: ℝ[n_z] = zeros(n_z)
    z0[0:n_joints] = q_0
    z0[z_ball:z_ball + n_space] = p_0
    T: ℝ[n_h, n_joints] = zeros(n_h, n_joints)
    def L(T: ℝ[n_h, n_joints]): ℝ:
        return sim.loss(sim.rollout(z0, T))
    G: ℝ[n_h, n_joints] = ∇(L, T)

``z0`` holds the arm at ``q_0`` and the ball at ``p_0``, with every velocity zero. ``G[k, j]`` is :math:`\partial L / \partial T_{k,j}`. In the training loop of the next section the last line sits inside the loop over epochs.

Reading the Gradient
~~~~~~~~~~~~~~~~~~~~

For the zero-torque throw the largest entry of ``G`` is :math:`-7.07 \cdot 10^{-5}`, the torque of the sixth joint in the first step. The sign says that a positive torque there lowers the loss, and the size says how little it does, since one newton metre for one hundredth of a second changes the loss by only about 0.00007. Down that column the entries fall to :math:`-1.18 \cdot 10^{-5}` in the last step, roughly in proportion to the number of steps left. A joint that has been pushed keeps its speed, so an early push has more steps to act.

A finite difference confirms the numbers. Changing the torque of the sixth joint in the first step by :math:`\pm 0.02` N m gives a slope of :math:`-7.078 \cdot 10^{-5}`, against :math:`-7.073 \cdot 10^{-5}` from ``∇``. For the fifth joint in the fourth step the two are :math:`-2.868 \cdot 10^{-5}` and :math:`-2.872 \cdot 10^{-5}`. The change has to stay small. With :math:`\pm 1` N m the same quotient gives :math:`-3.4 \cdot 10^{-5}`, because over that range the contact response changes, and the gradient is the slope at one point only.

The contact does make the loss piecewise smooth. The test ``d < 0``, the limits of ``pgs``, the absolute values in ``clipv`` and the joint clamp are switches, and at a given torque table ``∇`` follows the branch that was taken. Everywhere except exactly on a switch the derivative exists, which is the property that makes training with contact possible at all.

.. note::

    Writing the code so that the derivative survives took one rule. Physika compiles to PyTorch, and PyTorch needs every value that the backward pass uses to be unchanged when the pass arrives. A loop that stores ``x[i + 1] = x[i] * a`` and reads ``x[i]`` in the next round gives the right value going forward, but ``∇`` stops with the message that a variable needed for the gradient was modified by an in-place operation. A write that is only read afterwards, in a sum for example, was no problem. Wherever the code writes an element and reads it again, it builds a new array instead, as ``pgs`` does with ``x = for j:ℕ(n_rows) → x[j] + δ(i, j) * (xi - x[j])``. This is why ``δ`` appears in the contact solver and in the dynamics.

Training the Torques with Adam
------------------------------

With the gradient :math:`G = \partial L / \partial T` in hand, the obvious move is to step downhill, :math:`T \leftarrow T - \eta\, G`. Here that does not work. The entries of :math:`G` run from :math:`7 \cdot 10^{-5}` down to :math:`8 \cdot 10^{-8}`, so a step size that suits the largest entry moves the smallest one by almost nothing, and one that suits the smallest sends the largest far past its minimum. Adam removes the problem by dividing every entry by the typical size of its own gradient [Kingma2015]_, and it is the optimiser in the released script too, with the same learning rate of 0.001 [DiffArticulated]_.

The Update
~~~~~~~~~~

Adam keeps two running averages for every torque, one of its gradient and one of the square of its gradient, and divides the first by the square root of the second:

.. math::
    :nowrap:

    \begin{equation}
    \begin{aligned}
    m &\leftarrow \beta_1\, m + (1 - \beta_1)\, G , \qquad
    v \leftarrow \beta_2\, v + (1 - \beta_2)\, G^2 , \\
    \hat m &= \frac{m}{1 - \beta_1^{\,t}} , \qquad
    \hat v = \frac{v}{1 - \beta_2^{\,t}} , \qquad
    T \leftarrow T - \mathrm{lr}\, \frac{\hat m}{\sqrt{\hat v} + \epsilon} ,
    \end{aligned}
    \label{adam}
    \end{equation}

with every operation applied entry by entry. :math:`m` remembers which way a torque has been pushed, :math:`\sqrt{v}` how large its gradients have been, and :math:`\epsilon` only keeps the division finite. Both averages start at zero, which is why :math:`t`, the number of updates so far, enters the corrections :math:`\hat m` and :math:`\hat v`. At the first update they undo the start exactly, :math:`\hat m = G` and :math:`\hat v = G^2`, and the step becomes :math:`\mathrm{lr}\; G / (\lvert G \rvert + \epsilon)`, which is :math:`\mathrm{lr}` in the direction opposite to the gradient whatever its size.

The first epoch shows it. The largest entry, :math:`G = -7.07 \cdot 10^{-5}` for the sixth joint in the first step, moves to :math:`T = 0.99986 \cdot 10^{-3}`. The smallest arm entry, :math:`-8.2 \cdot 10^{-8}` for the first joint in the last step, moves to :math:`0.89 \cdot 10^{-3}`, since :math:`\epsilon = 10^{-8}` is not negligible next to it. Plain descent with the same rate would have moved them by :math:`7 \cdot 10^{-8}` and :math:`8 \cdot 10^{-11}`.

The Training Loop
~~~~~~~~~~~~~~~~~

The constants are the usual ones from the paper that introduced Adam, with a learning rate of 0.001 as in the released script, and ``epochs`` is 3.

.. code-block:: text

    lr: ℝ, β_1: ℝ, β_2: ℝ, ε: ℝ = 0.001, 0.9, 0.999, 1e-8
    epochs: ℕ = 3

The loop computes ``G``, applies equation :math:`\eqref{adam}` to the whole table at once, and prints the new loss. ``m_adam``, ``v_adam`` and ``t_adam`` are :math:`m`, :math:`v` and :math:`t`. These are Adam's own letters and have nothing to do with the mass and the velocity of the ball used earlier.

.. code-block:: text

    m_adam, v_adam: ℝ[n_h, n_joints] = zeros(n_h, n_joints), zeros(n_h, n_joints)
    t_adam: ℝ = 1.0
    for epoch:ℕ(epochs):
        G: ℝ[n_h, n_joints] = ∇(L, T)
        G[:, fingers:n_joints] = 0.0
        m_adam = β_1 * m_adam + (1.0 - β_1) * G
        v_adam = β_2 * v_adam + (1.0 - β_2) * G**2
        m_hat: ℝ[n_h, n_joints] = m_adam / (1.0 - β_1**t_adam)
        v_hat: ℝ[n_h, n_joints] = v_adam / (1.0 - β_2**t_adam)
        T = T - lr * m_hat / (sqrt(v_hat) + ε)
        t_adam = t_adam + 1.0
        print(sim.loss(sim.rollout(z0, T)))

The line ``G[:, fingers:n_joints] = 0.0`` keeps the two finger torques at zero. The released script trains the seven arm-joint torques only and holds the finger torques at zero, while ``∇`` also returns entries for the fingers, because a push on a finger changes the loss too. Those entries are set to zero by hand, and since Adam moves a torque only when its gradient is not zero, the finger columns of ``T`` stay at zero. The released script starts from random torques with a standard deviation of 0.03. Here the table starts at zero, so the first throw is the quiet one of the previous sections.

.. note::

    Six steps are far too short for the ball to reach the target, so the loss moves only in the sixth decimal. What this run shows is that the update does what the gradient predicts. To first order every arm entry moves by :math:`\mathrm{lr}` against its gradient, so the loss should fall by :math:`\mathrm{lr}\, \sum \lvert G \rvert = 0.001 \cdot 7.88 \cdot 10^{-4} = 7.9 \cdot 10^{-7}` in the first epoch. It falls from 0.18902842 to 0.18902764, which is :math:`7.8 \cdot 10^{-7}` against the :math:`7.9 \cdot 10^{-7}` predicted. The next two epochs end at 0.18902685 and 0.18902606.

Checking Against Qiao et al.
----------------------------

Agreement between two programs says little unless the programs could have disagreed. The checks below are chosen so that each one fails for a particular kind of mistake, and Table 1 lists them. Some have an answer that no code is needed for. The others are comparisons with independent implementations, Pinocchio for the arm and the code released with the paper [DiffArticulated]_ for the contact and the gradient.

.. list-table:: Table 1: Checks of the Panda model.
    :header-rows: 1
    :widths: 30 36 34

    * - Quantity
      - Compared with
      - Largest difference
    * - Gravity hold torque
      - Slope of the potential energy
      - :math:`5.7 \cdot 10^{-7}` (relative)
    * - Kinetic energy of a free arm
      - Its starting value
      - :math:`2 \cdot 10^{-7}` (relative)
    * - Joint accelerations :math:`\ddot q`
      - Pinocchio
      - :math:`3.4 \cdot 10^{-7}` and :math:`7.2 \cdot 10^{-7}`
    * - Throw, arm
      - Released code
      - :math:`1.2 \cdot 10^{-6}` rad
    * - Throw, ball
      - Released code
      - :math:`1.2 \cdot 10^{-7}` m
    * - Gradient of the loss
      - Finite differences
      - 0.07 % and 0.13 %
    * - Gradient of the loss
      - Released backward pass
      - :math:`6 \cdot 10^{-4}` (relative)

The settings of each check are given in the paragraphs below. Physika runs in single precision and the references in double, so differences of about :math:`10^{-7}` are rounding.

Physics With a Known Answer
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two checks need no reference program. An arm that is held still has :math:`\dot q = 0` and :math:`\ddot q = 0`, and equation :math:`\eqref{eom}` then says that the torque must cancel the gravity term, :math:`\tau = h`. For gravity alone :math:`h` is the slope of the potential energy :math:`U` with respect to the joint angles. The torque that Physika needs to hold the arm, taken from its own accelerations as :math:`-M \ddot q` at zero torque, can therefore be compared with a slope of :math:`U` obtained by differentiating the heights of the centres of mass that ``frames`` gives. In the pose :math:`q = (0.3, -0.5, 0.2, -1.5, 0.4, 1.2, 0.1)` with the fingers at 0.02 and 0.03 m, the first joint turns about the vertical, so gravity asks nothing of it, while the second needs -20.5806 N m both ways and the fourth 35.8861 N m. All nine agree to :math:`6 \cdot 10^{-7}` of the largest. This tests the mass matrix and the gravity term together, but only at rest.

Motion needs its own check. With no torque and no gravity nothing does work on the arm, so its kinetic energy :math:`\tfrac{1}{2} \dot q^\top M \dot q` has to stay constant however the joints swing. Starting from a mix of joint speeds, the energy stays at 1.91540 J over 400 steps of one millisecond, changing by 2e-7 in relative terms. The velocity terms :math:`c` and :math:`p^A` of the dynamics section are the only ones that matter here, and a wrong sign in any of them would drain or pump energy within a few steps.

Against Other Implementations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pinocchio is a widely used rigid-body library with its own articulated-body algorithm, and it reads the same URDF [Pinocchio]_. At twenty random poses with random velocities and torques, the accelerations agree to a few parts in :math:`10^7`, both with the small gravity of the throw and with 9.81, so the small gravity is not hiding a mistake.

The throw is the real test of the contact. The released script was run for 60 epochs and its torque table recorded. Physika is given that table and the same starting state, and the two runs are compared step by step for the full 10 s.

The arm differs by at most :math:`1.2 \cdot 10^{-6}` rad and the ball by :math:`1.2 \cdot 10^{-7}` m, and both end 2.7436 cm from the target. The difference between the two runs grows in small steps and then stays flat, which is how rounding behaves when one program works in single precision and the other in double. The ball leaves the fingers after about 5.4 s, so the second half of the path is free flight, but any error in the finger contact before that would have shown up in the release velocity and then in everything after it.

The Gradient
~~~~~~~~~~~~

Matching trajectories do not guarantee matching gradients, because a gradient can be wrong at a clamp or a switch that the trajectory barely touches. Two checks are made. The first asks whether ``∇`` is the derivative of Physika's own code: changing a single torque by :math:`\pm 0.02` N m and watching the loss gives a slope within 0.2 % of ``∇``, as in :ref:`panda-gradient`. The second asks whether that derivative is also the one of the released model. The released code has a backward pass written by hand, and for 600 steps and the seven arm joints the two give 4200 numbers. The largest differs by :math:`1.9 \cdot 10^{-5}` while the largest entry is :math:`3.3 \cdot 10^{-2}`, the relative difference of the whole vector is :math:`6 \cdot 10^{-4}`, and the cosine of the angle between the two vectors is 1.000000. The differences are largest in the first steps, where the backward sweep is longest, and fall to :math:`4.6 \cdot 10^{-6}` in the last hundred. The loss in that comparison follows the ball for 600 steps and then adds its free flight, which is exact once nothing touches it.

Taking ``∇`` of a rollout of 600 steps stores every step for the backward pass, at roughly 80 MB per step, so about 48 GB for 600 steps, far more than the 7 GB of the machine used here. The comparison therefore applies the backward sweep of equation :math:`\eqref{adjoint}` one step at a time. The states are stored in a forward pass, and for each step from the last to the first, PyTorch's autograd, which is what ``∇`` calls, differentiates ``sim.step`` once and passes the result on. This is the same recursion with the same derivative. It took 18 minutes on two CPU cores, against about 0.3 s for the released C++. The code on this page is meant for reading and for checking, not for speed.

Summary
-------

The Panda arm was built from its URDF file in one program, step by step. Its joint transforms and inertias come from the file, the positions of all the links from the chain of transforms, and the accelerations from the articulated-body algorithm. The ball and the two finger boxes are linked through a contact problem that is solved by projected Gauss-Seidel. One time step puts these together, and a throw is that step repeated. The loss is the distance of the ball from the target at the end, divided by :math:`\sqrt{3}`.

Figure 4 collects the equations of one throw in the order the program uses them. The numbers in the boxes are the numbers of the equations on this page. Add the following helper to ``physika/runtime.py``:

.. code-block:: python

    def draw_flow(boxes, path="panda_throw_flow.png"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch

        fig, ax = plt.subplots(figsize=(7, 9.6), dpi=150)
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10 * len(boxes))
        for i, (title, formula, eqs, color) in enumerate(boxes):
            y = 10 * (len(boxes) - i) - 8.6
            ax.add_patch(FancyBboxPatch((0.4, y), 9.2, 7.6, boxstyle="round,pad=0.1", fc=color, ec="black"))
            ax.text(5, y + 6.5, f"{title}   (eq. {eqs})", ha="center", fontsize=9, weight="bold")
            ax.text(5, y + 3.2, formula, ha="center", va="center", fontsize=10)
            if i < len(boxes) - 1:
                ax.annotate("", (5, y - 1.7), (5, y - 0.1), arrowprops=dict(arrowstyle="-|>", lw=1.5))
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)

Each box is a title, a formula, the equation numbers and a colour. The boxes of the call below give the picture:

.. code-block:: python

    boxes = [
        ("Free motion", r"$\ddot q = M^{-1}(\tau - h)$,  $\dot q^{*} = \dot q + \Delta t\,\ddot q$,  $v^{*} = v + \Delta t\,g$", "16, 33", "#e8f0e0"),
        ("Contact rows", r"$J_a = n^\top J_c$,  $J_b = [\,r_b \times n,\; n\,]$,  $s = J_a \dot q - J_b u$", "15, 26, 30", "#e0e8f5"),
        ("Contact impulses", r"$A = J_a M^{-1} J_a^\top + J_b M_b^{-1} J_b^\top + \mathrm{cfm}\,\mathbf{1}$,  $x \geq 0,\; Ax - b \geq 0$", "28, 29, 31", "#e0e8f5"),
        ("New state", r"$\dot q^{+} = \dot q^{*} + M^{-1} J_a^\top x$,   $q^{+} = q + \Delta t\,\dot q^{+}$   (repeat $n_h$ times)", "34, 35", "#e8f0e0"),
        ("Loss", r"$L = \sqrt{\Vert p_N - p^\star \Vert^2 / 3}$", "37", "#f5e8d8"),
        ("Backward pass, $\\nabla$", r"$\lambda_k = (\partial F / \partial z_k)^\top \lambda_{k+1}$,   $\partial L / \partial T_k = (\partial F / \partial T_k)^\top \lambda_{k+1}$", "38", "#f5e8d8"),
        ("Adam update of the torques", r"$T \leftarrow T - \mathrm{lr}\;\hat m / (\sqrt{\hat v} + \epsilon)$", "39", "#f5e8d8"),
    ]
    draw_flow(boxes)

.. figure:: /_static/tutorial_files/panda_throw_flow.png
   :alt: Flowchart of one throw, from the free motion of the arm through the contact rows, the contact impulses and the new state, then the loss, the backward pass and the Adam update.
   :align: center
   :width: 70%

   Figure 4: The equations of one throw, from the free motion of the arm to the update of the torques, following the contact formulation of [Qiao2021]_. The green boxes advance the state, the blue boxes solve the contact between the fingers and the ball, and the orange boxes train the torques.

No backward pass was written for any of it. ``∇`` takes the gradient of the loss with respect to every torque straight from the code of the throw, and Adam uses it to change the torques. Against Pinocchio for the arm and the code released with the paper for the throw, the trajectory of the arm and the ball over 1000 steps agrees to :math:`10^{-6}` and the gradient to :math:`6 \cdot 10^{-4}` relative. The price is time. Physika needs minutes for what the C++ does in a fraction of a second. The next section holds the full code.

Full Code
---------

The complete program is below. It prints the position of the origin of link 6 at the start, the gap to each finger, the ball position after six steps without torque, and the loss after each of the three epochs. On an Apple M1 Pro without a GPU the run takes about 26 seconds.

.. code-block:: text

    n_space: ℕ = 3
    n_spatial: ℕ = 2 * n_space
    n_joints: ℕ = 9
    n_fingers: ℕ = 2
    fingers: ℕ = n_joints - n_fingers
    n_frames: ℕ = n_joints + 1
    n_ball: ℕ = n_spatial
    n_cd: ℕ = 1 + 3 * n_space
    n_rows: ℕ = 2 * n_fingers
    n_cols: ℕ = n_joints + n_ball + 1
    z_ball: ℕ = 2 * n_joints
    n_z: ℕ = z_ball + 3 * n_space
    Δt: ℝ = 0.01
    g: ℝ[n_space] = [0.0, 0.0, -1.0 / 980.0]
    p_0: ℝ[n_space] = [0.090644, -0.008667, 0.82423]
    q_0: ℝ[n_joints] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.02]

    I3: ℝ[n_space, n_space] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    Z3: ℝ[n_space, n_space] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    def δ(a: ℝ, b: ℝ): ℝ:
        w: ℝ = 1.0 - |a - b|
        return (w + |w|) / 2.0

    def mv3(M: ℝ[n_space, n_space], v: ℝ[n_space]): ℝ[n_space]:
        return for i:ℕ(n_space) → ∑(for j:ℕ(n_space) → M[i, j] * v[j])

    def mv6(M: ℝ[n_spatial, n_spatial], v: ℝ[n_spatial]): ℝ[n_spatial]:
        return for i:ℕ(n_spatial) → ∑(for j:ℕ(n_spatial) → M[i, j] * v[j])

    def skew(v: ℝ[n_space]): ℝ[n_space, n_space]:
        K: ℝ[n_space, n_space] = zeros(n_space, n_space)
        K[0, 1] = -v[2]
        K[0, 2] = v[1]
        K[1, 0] = v[2]
        K[1, 2] = -v[0]
        K[2, 0] = -v[1]
        K[2, 1] = v[0]
        return K

    def cross3(a: ℝ[n_space], b: ℝ[n_space]): ℝ[n_space]:
        return mv3(skew(a), b)

    def rot_axis(axis: ℝ[n_space], q: ℝ): ℝ[n_space, n_space]:
        K: ℝ[n_space, n_space] = skew(axis)
        return I3 + sin(q) * K + (1.0 - cos(q)) * (K @ K)

    def rot_rpy(a: ℝ[n_space]): ℝ[n_space, n_space]:
        return rot_axis([0.0, 0.0, 1.0], a[2]) @ rot_axis([0.0, 1.0, 0.0], a[1]) @ rot_axis([1.0, 0.0, 0.0], a[0])

    def join6(w: ℝ[n_space], v: ℝ[n_space]): ℝ[n_spatial]:
        out: ℝ[n_spatial] = zeros(n_spatial)
        out[0:n_space] = w
        out[n_space:n_spatial] = v
        return out

    def block6(A: ℝ[n_space, n_space], B: ℝ[n_space, n_space], C: ℝ[n_space, n_space], D: ℝ[n_space, n_space]): ℝ[n_spatial, n_spatial]:
        out: ℝ[n_spatial, n_spatial] = zeros(n_spatial, n_spatial)
        out[0:n_space, 0:n_space] = A
        out[0:n_space, n_space:n_spatial] = B
        out[n_space:n_spatial, 0:n_space] = C
        out[n_space:n_spatial, n_space:n_spatial] = D
        return out

    def X_motion(E: ℝ[n_space, n_space], r: ℝ[n_space]): ℝ[n_spatial, n_spatial]:
        return block6(Eᵀ, Z3, Z3 - Eᵀ @ skew(r), Eᵀ)

    def spatial_inertia(m: ℝ, c: ℝ[n_space], Ic: ℝ[n_space, n_space], Id: ℝ[n_space, n_space]): ℝ[n_spatial, n_spatial]:
        C: ℝ[n_space, n_space] = skew(c)
        return block6(Ic + m * (C @ Cᵀ), m * C, m * Cᵀ, m * Id)

    def crm(v: ℝ[n_spatial]): ℝ[n_spatial, n_spatial]:
        return block6(skew(v[0:n_space]), Z3, skew(v[n_space:n_spatial]), skew(v[0:n_space]))

    def crf(v: ℝ[n_spatial]): ℝ[n_spatial, n_spatial]:
        Vm: ℝ[n_spatial, n_spatial] = crm(v)
        return Vmᵀ

    parent: ℝ[n_joints] = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0]
    jt: ℝ[n_joints] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    axis: ℝ[n_joints, n_space] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
    xyz: ℝ[n_joints, n_space] = [[0.0, 0.0, 0.333], [0.0, 0.0, 0.0], [0.0, -0.316, 0.0], [0.0825, 0.0, 0.0], [-0.0825, 0.384, 0.0], [0.0, 0.0, 0.0], [0.088, 0.0, 0.0], [0.0, 0.0, 0.0584], [0.0, 0.0, 0.0584]]
    rpy: ℝ[n_joints, n_space] = [[0.0, 0.0, 0.0], [-1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [-1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [1.57079632679, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    mass: ℝ[n_joints] = [2.7, 2.73, 2.04, 2.08, 3.0, 1.3, 0.2, 3.0, 3.0]
    com: ℝ[n_joints, n_space] = [[0.0, -0.04, -0.05], [0.0, -0.04, 0.06], [0.01, 0.01, -0.05], [-0.03, 0.03, 0.02], [0.0, 0.04, -0.12], [0.04, 0.0, 0.0], [0.0, 0.0, 0.08], [0.0, 0.01, 0.02], [0.0, -0.01, 0.02]]
    Ic_urdf, hand_body: ℝ = 0.1, 6.0
    fx_xyz: ℝ[2, n_space] = [[0.0, 0.0, 0.107], [0.0, 0.0, 0.0]]
    fx_rpy: ℝ[2, n_space] = [[0.0, 0.0, 0.0], [0.0, 0.0, -0.785398163397]]
    gt_xyz: ℝ[n_space] = [0.0, 0.0, 0.105]
    gt_rpy: ℝ[n_space] = [0.0, 0.0, 0.0]
    hand_com: ℝ[n_space] = [0.0, 0.0, 0.04]
    zero_com: ℝ[n_space] = [0.0, 0.0, 0.0]
    hand_mass, zero_mass: ℝ = 0.81, 0.0

    E1: ℝ[n_space, n_space] = rot_rpy(fx_rpy[0])
    Eh: ℝ[n_space, n_space] = E1 @ rot_rpy(fx_rpy[1])
    rh: ℝ[n_space] = fx_xyz[0] + mv3(E1, fx_xyz[1])
    Eg: ℝ[n_space, n_space] = Eh @ rot_rpy(gt_rpy)
    rg: ℝ[n_space] = rh + mv3(Eh, gt_xyz)
    ET: ℝ[n_joints, n_space, n_space] = for i:ℕ(n_joints) → rot_rpy(rpy[i])
    rT: ℝ[n_joints, n_space] = for i:ℕ(n_joints) → xyz[i]
    for f:ℕ(n_fingers):
        ET[fingers + f] = Eh @ ET[fingers + f]
        rT[fingers + f] = rh + mv3(Eh, xyz[fingers + f])

    def moved(m: ℝ, c: ℝ[n_space], E: ℝ[n_space, n_space], r: ℝ[n_space]): ℝ[n_spatial, n_spatial]:
        X: ℝ[n_spatial, n_spatial] = X_motion(E, r)
        return Xᵀ @ spatial_inertia(m, c, Ic_urdf * I3, I3) @ X

    Is: ℝ[n_joints, n_spatial, n_spatial] = for i:ℕ(n_joints) → spatial_inertia(mass[i], com[i], Ic_urdf * I3, I3) + δ(i, hand_body) * (moved(zero_mass, zero_com, E1, fx_xyz[0]) + moved(hand_mass, hand_com, Eh, rh) + moved(zero_mass, zero_com, Eg, rg))

    def rot(F: ℝ[n_frames, n_space + 1, n_space], k: ℕ): ℝ[n_space, n_space]:
        return for a:ℕ(n_space) → for b:ℕ(n_space) → F[k, a, b]

    def org(F: ℝ[n_frames, n_space + 1, n_space], k: ℕ): ℝ[n_space]:
        return for b:ℕ(n_space) → F[k, n_space, b]

    class Panda(parent: ℝ[n_joints], jt: ℝ[n_joints], axis: ℝ[n_joints, n_space], ET: ℝ[n_joints, n_space, n_space], rT: ℝ[n_joints, n_space], Is: ℝ[n_joints, n_spatial, n_spatial]):
        def joint_transform(q: ℝ[n_joints], j: ℕ) → ℝ[n_spatial, n_spatial]:
            E: ℝ[n_space, n_space] = ET[j] @ rot_axis(axis[j], q[j] * (1.0 - jt[j]))
            r: ℝ[n_space] = rT[j] + mv3(ET[j], axis[j] * (q[j] * jt[j]))
            return X_motion(E, r)
        def joint_axis(j: ℕ) → ℝ[n_spatial]:
            return join6(axis[j] * (1.0 - jt[j]), axis[j] * jt[j])
        def q_ddot(q: ℝ[n_joints], q_dot: ℝ[n_joints], τ: ℝ[n_joints], gr: ℝ[n_space]) → ℝ[n_joints]:
            X: ℝ[n_joints, n_spatial, n_spatial] = zeros(n_joints, n_spatial, n_spatial)
            IA: ℝ[n_joints, n_spatial, n_spatial] = zeros(n_joints, n_spatial, n_spatial)
            S: ℝ[n_joints, n_spatial] = zeros(n_joints, n_spatial)
            cc: ℝ[n_joints, n_spatial] = zeros(n_joints, n_spatial)
            v: ℝ[n_frames, n_spatial] = zeros(n_frames, n_spatial)
            pA: ℝ[n_joints, n_spatial] = zeros(n_joints, n_spatial)
            a: ℝ[n_frames, n_spatial] = zeros(n_frames, n_spatial)
            z3: ℝ[n_space] = zeros(n_space)
            q_dd: ℝ[n_joints] = zeros(n_joints)
            for i:ℕ(n_joints):
                Xi: ℝ[n_spatial, n_spatial] = joint_transform(q, i)
                Si: ℝ[n_spatial] = joint_axis(i)
                vJ: ℝ[n_spatial] = q_dot[i] * Si
                vi: ℝ[n_spatial] = mv6(Xi, v[parent[i]]) + vJ
                X[i] = Xi
                S[i] = Si
                v = for k:ℕ(n_frames) → v[k] + δ(i, k) * vi
                cc[i] = mv6(crm(vi), vJ)
                IA[i] = Is[i]
                pA[i] = -mv6(crf(vi), mv6(Is[i], vi))
            for t:ℕ(n_joints):
                j: ℕ = n_joints - 1 - t
                Uj: ℝ[n_spatial] = mv6(IA[j], S[j])
                dj: ℝ = S[j] @ Uj
                uj: ℝ = τ[j] - S[j] @ pA[j]
                Ia: ℝ[n_spatial, n_spatial] = IA[j] - (1.0 / dj) * (for r:ℕ(n_spatial) → for c:ℕ(n_spatial) → Uj[r] * Uj[c])
                pa: ℝ[n_spatial] = pA[j] + mv6(Ia, cc[j]) + (uj / dj) * Uj
                Xc: ℝ[n_spatial, n_spatial] = X[j]
                IA = for k:ℕ(n_joints) → IA[k] + δ(parent[j], k) * (Xcᵀ @ Ia @ Xc)
                pA = for k:ℕ(n_joints) → pA[k] + δ(parent[j], k) * mv6(Xcᵀ, pa)
            a[n_joints] = join6(z3, -gr)
            for i:ℕ(n_joints):
                a1: ℝ[n_spatial] = mv6(X[i], a[parent[i]]) + cc[i]
                Ui: ℝ[n_spatial] = mv6(IA[i], S[i])
                qi: ℝ = (τ[i] - S[i] @ pA[i] - Ui @ a1) / (S[i] @ Ui)
                q_dd[i] = qi
                a = for k:ℕ(n_frames) → a[k] + δ(i, k) * (a1 + qi * S[i])
            return q_dd
        def frames(q: ℝ[n_joints]) → ℝ[n_frames, n_space + 1, n_space]:
            F: ℝ[n_frames, n_space + 1, n_space] = zeros(n_frames, n_space + 1, n_space)
            F[n_joints, 0:n_space] = I3
            for i:ℕ(n_joints):
                Rp: ℝ[n_space, n_space] = rot(F, parent[i])
                Ri: ℝ[n_space, n_space] = Rp @ ET[i] @ rot_axis(axis[i], q[i] * (1.0 - jt[i]))
                ri: ℝ[n_space] = org(F, parent[i]) + mv3(Rp, rT[i] + mv3(ET[i], axis[i] * (q[i] * jt[i])))
                F[i, 0:n_space] = Ri
                F[i, n_space] = ri
            return F
        def point_jacobian(F: ℝ[n_frames, n_space + 1, n_space], link: ℝ, c: ℝ[n_space]) → ℝ[n_joints, n_space]:
            Jc: ℝ[n_joints, n_space] = zeros(n_joints, n_space)
            k: ℝ = link
            for t:ℕ(n_joints):
                if k > -0.5:
                    zk: ℝ[n_space] = mv3(rot(F, k), axis[k])
                    col: ℝ[n_space] = (1.0 - jt[k]) * cross3(zk, c - org(F, k)) + jt[k] * zk
                    Jc = for j:ℕ(n_joints) → Jc[j] + δ(k, j) * col
                    k = parent[k]
            return Jc
        def Minv(q: ℝ[n_joints], v: ℝ[n_joints]) → ℝ[n_joints]:
            z9: ℝ[n_joints] = zeros(n_joints)
            z3: ℝ[n_space] = zeros(n_space)
            s: ℝ = ∑(for i:ℕ(n_joints) → |v[i]|)
            res: ℝ[n_joints] = zeros(n_joints)
            if s > 0.0:
                res = q_ddot(q, z9, v, z3)
            return res
    panda: Panda = Panda(parent, jt, axis, ET, rT, Is)

    r_ball: ℝ, m_ball: ℝ, I_ball: ℝ = 0.01, 0.05, 1.0
    box_h: ℝ[n_space] = [0.01, 0.01, 0.05]
    μ: ℝ, erp: ℝ, cfm: ℝ, slide_tol: ℝ = 2.0, 0.01, 0.00001, 0.0001
    n_sweeps: ℕ = 50
    normal_cap: ℝ, joint_limit: ℝ = 1000.0, 0.1
    eps_dir: ℝ, eps_len: ℝ = 1e-10, 1e-13
    clampable: ℝ[n_joints] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]

    def clipv(x: ℝ, h: ℝ): ℝ:
        return (abs(x + h) - abs(x - h)) / 2.0

    def box_contact(F: ℝ[n_frames, n_space + 1, n_space], k: ℕ, pb: ℝ[n_space]): ℝ[n_cd]:
        Rm: ℝ[n_space, n_space] = rot(F, k)
        c: ℝ[n_space] = org(F, k)
        rel: ℝ[n_space] = mv3(Rmᵀ, pb - c)
        cp: ℝ[n_space] = for i:ℕ(n_space) → clipv(rel[i], box_h[i])
        diff: ℝ[n_space] = rel - cp
        ln: ℝ = sqrt((diff @ diff))
        Rd: ℝ[n_space] = mv3(Rm, diff)
        nbx: ℝ[n_space] = -Rd / ln
        pa: ℝ[n_space] = mv3(Rm, cp) + c
        dist: ℝ = ln - r_ball
        pbw: ℝ[n_space] = pa - dist * nbx
        out: ℝ[n_cd] = zeros(n_cd)
        out[0] = dist
        out[1:1 + n_space] = nbx
        out[1 + n_space:1 + 2 * n_space] = pa
        out[1 + 2 * n_space:n_cd] = pbw
        return out

    def friction_dir(nb: ℝ[n_space], lat: ℝ[n_space], ll: ℝ, tol: ℝ): ℝ[n_space]:
        fr: ℝ[n_space] = for i:ℕ(n_space) → lat[i] / (ll + eps_dir)
        if ll < tol:
            if nb[2] * nb[2] > 0.5:
                a: ℝ = nb[1] * nb[1] + nb[2] * nb[2]
                kk: ℝ = 1.0 / sqrt(a)
                fr = for i:ℕ(n_space) → δ(i, 1) * (-nb[2] * kk) + δ(i, 2) * (nb[1] * kk)
            else:
                a2: ℝ = nb[0] * nb[0] + nb[1] * nb[1]
                k2: ℝ = 1.0 / sqrt(a2)
                fr = for i:ℕ(n_space) → δ(i, 0) * (-nb[1] * k2) + δ(i, 1) * (nb[0] * k2)
        return fr

    def pgs(A: ℝ[n_rows, n_rows], b: ℝ[n_rows]): ℝ[n_rows]:
        x: ℝ[n_rows] = zeros(n_rows)
        for it:ℕ(n_sweeps):
            for i:ℕ(n_rows):
                d: ℝ = ∑(for j:ℕ(n_rows) → (1.0 - δ(i, j)) * A[i, j] * x[j])
                xi: ℝ = (b[i] - d) / A[i, i]
                lo: ℝ = 0.0
                hi: ℝ = normal_cap
                if i >= n_fingers:
                    s: ℝ = ∑(for j:ℕ(n_rows) → δ(j, i - n_fingers) * x[j])
                    if s <= 0.0:
                        s = 1.0
                    lo = -μ * s
                    hi = μ * s
                if xi < lo:
                    xi = lo
                if xi > hi:
                    xi = hi
                x = for j:ℕ(n_rows) → x[j] + δ(i, j) * (xi - x[j])
        return x

    Mb_inv: ℝ[n_ball] = [1.0 / I_ball, 1.0 / I_ball, 1.0 / I_ball, 1.0 / m_ball, 1.0 / m_ball, 1.0 / m_ball]

    def delassus(ra: ℝ[n_rows, n_joints], rb: ℝ[n_rows, n_ball], W: ℝ[n_rows, n_joints]): ℝ[n_rows, n_rows]:
        return for r:ℕ(n_rows) → for s:ℕ(n_rows) → ∑(for j:ℕ(n_joints) → ra[r, j] * W[s, j]) + ∑(for j:ℕ(n_ball) → rb[r, j] * Mb_inv[j] * rb[s, j]) + cfm * δ(r, s)

    n_h: ℕ = 6
    target: ℝ[n_space] = [0.2679, 0.2135, 0.6616]

    class Throw(arm: Panda):
        def contact_rows(F: ℝ[n_frames, n_space + 1, n_space], link: ℕ, cd: ℝ[n_cd], qd: ℝ[n_joints], pb: ℝ[n_space], vb: ℝ[n_space], wb: ℝ[n_space]) → ℝ[2, n_cols]:
            out: ℝ[2, n_cols] = zeros(2, n_cols)
            if cd[0] < 0.0:
                nb: ℝ[n_space] = cd[1:1 + n_space]
                Jc: ℝ[n_joints, n_space] = arm.point_jacobian(F, link, cd[1 + n_space:1 + 2 * n_space])
                va: ℝ[n_space] = for a:ℕ(n_space) → ∑(for j:ℕ(n_joints) → Jc[j, a] * qd[j])
                rb: ℝ[n_space] = cd[1 + 2 * n_space:n_cd] - pb
                rel: ℝ[n_space] = va - vb - cross3(wb, rb)
                nrv: ℝ = (nb @ rel)
                lat: ℝ[n_space] = rel - nrv * nb
                fr: ℝ[n_space] = friction_dir(nb, lat, sqrt((lat @ lat) + eps_len), slide_tol)
                b_n: ℝ = -nrv - erp * cd[0] / Δt
                b_f: ℝ = -(fr @ rel)
                out[0, 0:n_joints] = for j:ℕ(n_joints) → ∑(for a:ℕ(n_space) → Jc[j, a] * nb[a])
                out[1, 0:n_joints] = for j:ℕ(n_joints) → ∑(for a:ℕ(n_space) → Jc[j, a] * fr[a])
                out[0, n_joints:n_joints + n_space] = cross3(rb, nb)
                out[0, n_joints + n_space:n_joints + n_ball] = nb
                out[1, n_joints:n_joints + n_space] = cross3(rb, fr)
                out[1, n_joints + n_space:n_joints + n_ball] = fr
                out[0, n_cols - 1] = b_n
                out[1, n_cols - 1] = b_f
            return out
        def contact_delta(q: ℝ[n_joints], qd: ℝ[n_joints], pb: ℝ[n_space], vb: ℝ[n_space], wb: ℝ[n_space]) → ℝ[n_joints + n_ball]:
            res: ℝ[n_joints + n_ball] = zeros(n_joints + n_ball)
            F: ℝ[n_frames, n_space + 1, n_space] = arm.frames(q)
            touching: ℝ = 0.0
            c: ℝ[n_fingers, n_cd] = zeros(n_fingers, n_cd)
            for f:ℕ(n_fingers):
                c[f] = box_contact(F, fingers + f, pb)
                if c[f, 0] < 0.0:
                    touching = 1.0
            if touching > 0.5:
                ra: ℝ[n_rows, n_joints] = zeros(n_rows, n_joints)
                rb: ℝ[n_rows, n_ball] = zeros(n_rows, n_ball)
                bv: ℝ[n_rows] = zeros(n_rows)
                for f:ℕ(n_fingers):
                    r: ℝ[2, n_cols] = contact_rows(F, fingers + f, c[f], qd, pb, vb, wb)
                    ra[f] = r[0, 0:n_joints]
                    ra[n_fingers + f] = r[1, 0:n_joints]
                    rb[f] = r[0, n_joints:n_cols - 1]
                    rb[n_fingers + f] = r[1, n_joints:n_cols - 1]
                    bv[f] = r[0, n_cols - 1]
                    bv[n_fingers + f] = r[1, n_cols - 1]
                W: ℝ[n_rows, n_joints] = for r:ℕ(n_rows) → arm.Minv(q, ra[r])
                A: ℝ[n_rows, n_rows] = delassus(ra, rb, W)
                x: ℝ[n_rows] = pgs(A, bv)
                cf: ℝ[n_rows] = zeros(n_rows)
                cf[0:n_fingers] = x[0:n_fingers]
                cf[n_fingers:n_rows] = x[0:n_fingers]
                res[0:n_joints] = for j:ℕ(n_joints) → ∑(for r:ℕ(n_rows) → W[r, j] * cf[r])
                res[n_joints:n_joints + n_ball] = for k:ℕ(n_ball) → -Mb_inv[k] * ∑(for r:ℕ(n_rows) → rb[r, k] * x[r])
            return res
        def step(z: ℝ[n_z], τ: ℝ[n_joints]) → ℝ[n_z]:
            q: ℝ[n_joints] = z[0:n_joints]
            q_dot: ℝ[n_joints] = z[n_joints:z_ball]
            p: ℝ[n_space] = z[z_ball:z_ball + n_space]
            v: ℝ[n_space] = z[z_ball + n_space:z_ball + 2 * n_space]
            ω: ℝ[n_space] = z[z_ball + 2 * n_space:z_ball + 3 * n_space]
            gv: ℝ[n_space] = g
            q_dot_free: ℝ[n_joints] = q_dot + Δt * arm.q_ddot(q, q_dot, τ, gv)
            v_free: ℝ[n_space] = v + Δt * g
            dl: ℝ[n_joints + n_ball] = contact_delta(q, q_dot_free, p, v_free, ω)
            q_dot_new: ℝ[n_joints] = q_dot_free + dl[0:n_joints]
            v_new: ℝ[n_space] = v_free + dl[n_joints + n_space:n_joints + n_ball]
            q_new: ℝ[n_joints] = q + Δt * q_dot_new
            z_new: ℝ[n_z] = zeros(n_z)
            z_new[0:n_joints] = for i:ℕ(n_joints) → q_new[i] + clampable[i] * (clipv(q_new[i], joint_limit) - q_new[i])
            z_new[n_joints:z_ball] = q_dot_new
            z_new[z_ball:z_ball + n_space] = p + Δt * v_new
            z_new[z_ball + n_space:z_ball + 2 * n_space] = v_new
            z_new[z_ball + 2 * n_space:z_ball + 3 * n_space] = ω + dl[n_joints:n_joints + n_space]
            return z_new
        def end_position(z: ℝ[n_z]) → ℝ[n_space]:
            return z[z_ball:z_ball + n_space]
        def loss(z: ℝ[n_z]) → ℝ:
            d: ℝ[n_space] = end_position(z) - target
            return sqrt((d @ d) / 3.0)
        def rollout(z0: ℝ[n_z], T: ℝ[n_h, n_joints]) → ℝ[n_z]:
            z: ℝ[n_z] = z0
            for k:ℕ(n_h):
                z = step(z, T[k])
            return z
    sim: Throw = Throw(panda)

    lr: ℝ, β_1: ℝ, β_2: ℝ, ε: ℝ = 0.001, 0.9, 0.999, 1e-8
    epochs: ℕ = 3

    z0: ℝ[n_z] = zeros(n_z)
    z0[0:n_joints] = q_0
    z0[z_ball:z_ball + n_space] = p_0
    F0: ℝ[n_frames, n_space + 1, n_space] = panda.frames(q_0)
    print(org(F0, 6))
    c_1: ℝ[n_cd] = box_contact(F0, fingers, p_0)
    c_2: ℝ[n_cd] = box_contact(F0, fingers + 1, p_0)
    print(c_1[0])
    print(c_2[0])
    T: ℝ[n_h, n_joints] = zeros(n_h, n_joints)
    print(sim.end_position(sim.rollout(z0, T)))
    def L(T: ℝ[n_h, n_joints]): ℝ:
        return sim.loss(sim.rollout(z0, T))
    m_adam, v_adam: ℝ[n_h, n_joints] = zeros(n_h, n_joints), zeros(n_h, n_joints)
    t_adam: ℝ = 1.0
    for epoch:ℕ(epochs):
        G: ℝ[n_h, n_joints] = ∇(L, T)
        G[:, fingers:n_joints] = 0.0
        m_adam = β_1 * m_adam + (1.0 - β_1) * G
        v_adam = β_2 * v_adam + (1.0 - β_2) * G**2
        m_hat: ℝ[n_h, n_joints] = m_adam / (1.0 - β_1**t_adam)
        v_hat: ℝ[n_h, n_joints] = v_adam / (1.0 - β_2**t_adam)
        T = T - lr * m_hat / (sqrt(v_hat) + ε)
        t_adam = t_adam + 1.0
        print(sim.loss(sim.rollout(z0, T)))

Output::

    [0.08799999952316284, 0.0, 1.0329999923706055] ∈ ℝ[3]
    -0.007998088374733925 ∈ ℝ
    0.007998084649443626 ∈ ℝ
    [0.09031111747026443, -0.008332357741892338, 0.8242278695106506] ∈ ℝ[3]
    0.18902763724327087 ∈ ℝ
    0.1890268474817276 ∈ ℝ
    0.18902605772018433 ∈ ℝ

References
----------

.. [Qiao2021] Y\.-L. Qiao, J. Liang, V. Koltun, and M. C. Lin, "Efficient Differentiable Simulation of Articulated Bodies," in *Proceedings of the 38th International Conference on Machine Learning*, PMLR 139, 8661–8671, 2021. https://proceedings.mlr.press/v139/qiao21a.html

.. [DiffArticulated] Y\.-L. Qiao, J. Liang, V. Koltun, and M. C. Lin, *diffarticulated*, code released with [Qiao2021]_. https://github.com/YilingQiao/diffarticulated

.. [FrankaDocs] Franka Robotics, "Robot and interface specifications," Denavit–Hartenberg parameters of the Panda. https://frankaemika.github.io/docs/control_parameters.html

.. [Featherstone2008] R\. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, New York, 2008. https://doi.org/10.1007/978-1-4899-7560-7

.. [Pinocchio] J\. Carpentier, G. Saurel, G. Buondonno, J. Mirabel, F. Lamiraux, O. Stasse, and N. Mansard, "The Pinocchio C++ library: A fast and flexible implementation of rigid body dynamics algorithms and their analytical derivatives," in *IEEE/SICE International Symposium on System Integration (SII)*, 2019. https://github.com/stack-of-tasks/pinocchio

.. [Kingma2015] D\. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in *3rd International Conference on Learning Representations (ICLR)*, San Diego, 2015. https://arxiv.org/abs/1412.6980