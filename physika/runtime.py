import re
import copy
import inspect
from typing import Any, List, Sequence, Union, Callable, cast

import torch
import torch.nn as nn
import torch.optim as optim

from physika.utils.print_utils import _from_torch, _infer_type
import builtins

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def print(value: Any, unit_str: str = "") -> None:
    """Pretty-print a Physika value with its inferred type annotation.

    Converts PyTorch tensors, complex numbers, and Python scalars into a
    readable display form, infers the Physika type (e.g. ``ℝ``,
    ``ℝ[3]``, ``ℂ``), and prints ``<value> ∈ <type>``.

    Parameters
    ----------
    value : Any
        The value to print.  Supported types include ``torch.Tensor``,
        ``int``, ``float``, ``complex``, ``list`` (nested), and
        ``nn.Module`` subclasses.
    unit_str : str, default ""
        Display for dimensional unit (e.g. ``"kg·m·s⁻²"``), computed before
        runtime from the declared or inferred unit.

    Examples
    --------
    >>> print(3.0)
    3.0 ∈ ℝ
    >>> print(torch.tensor([1.0, 2.0, 3.0]))
    [1.0, 2.0, 3.0] ∈ ℝ[3]
    >>> print(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    [[1.0, 2.0], [3.0, 4.0]] ∈ ℝ[2,2]
    >>> print(10.0, unit_str="kg·m·s⁻²")
    10.0 kg·m·s⁻² ∈ ℝ
    """
    # avoid printing NoneType in terminal when value is None
    # (for example void methods)
    if value is None:
        return
    display = _from_torch(value)
    type_str = _infer_type(value)
    unit_suffix = f" {unit_str}" if unit_str else ""
    builtins.print(f"{display}{unit_suffix} ∈ {type_str}")


def solve(*equations: str, **known_vars: float) -> tuple[torch.Tensor, ...]:
    """Solve a system of linear equations for unknown variables.

    Parses string equations of the form ``"var = expr"`` where ``expr``
    is a linear combination of unknowns and known variables.  Builds the
    coefficient matrix **A** and constant vector **b**, then solves
    ``Ax = b`` using ``torch.linalg.solve``.

    Unknowns are automatically detected: any variable on the right-hand
    side that is not in ``known_vars`` and is not a built-in (``exp``,
    ``sin``, ``cos``, ``sqrt``, ``i``) is treated as an unknown.

    Parameters
    ----------
    *equations : str
        One or more equation strings, each containing exactly one ``=``.
        Example: ``"F1 = m * a1 + m * a2"``.
    **known_vars : float
        Named values for known variables.  Example: ``m=2.0, F1=10.0``.

    Returns
    -------
    tuple[torch.Tensor, ...]
        A tuple of solved values, one per unknown, in sorted alphabetical
        order of the unknown variable names.

    Examples
    --------
    >>> from physika.runtime import solve
    >>> x, = solve("y = 2 * x", y=6.0)
    >>> float(x)
    3.0
    """
    parsed = []
    for eq in equations:
        lhs, rhs = eq.split('=')
        parsed.append((lhs.strip(), rhs.strip()))

    all_rhs_vars = set()
    for lhs, rhs in parsed:
        tokens = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', rhs)
        all_rhs_vars.update(tokens)

    special = {'i', 'exp', 'sin', 'cos', 'sqrt'}
    unknowns = sorted(
        [v for v in all_rhs_vars if v not in special and v not in known_vars])

    n = len(unknowns)
    use_complex = any('i' in rhs for _, rhs in parsed)

    dtype = torch.complex64 if use_complex else torch.float32
    A = torch.zeros((n, n), dtype=dtype)
    b = torch.zeros(n, dtype=dtype)

    for i, (lhs, rhs) in enumerate(parsed):
        b[i] = known_vars[lhs]

        for j, u in enumerate(unknowns):
            coeff = 0
            pattern = rf'([+-]?\s*(?:[\d.]*\s*\*\s*)?(?:i\s*\*\s*)?(?:[a-zA-Z_][a-zA-Z0-9_]*\s*\*\s*)*)\b{u}\b'  # noqa: E501
            matches = re.finditer(pattern, rhs)
            for m in matches:
                coeff_str = m.group(1).strip()
                if not coeff_str or coeff_str == '+':
                    coeff += 1
                elif coeff_str == '-':
                    coeff += -1
                else:
                    coeff_str = coeff_str.rstrip('* ')
                    coeff_str = coeff_str.replace('i', '1j')
                    for var, val in known_vars.items():
                        coeff_str = re.sub(
                            rf'\b{var}\b',
                            str(complex(val) if use_complex else float(val)),
                            coeff_str)
                    try:
                        coeff += eval(coeff_str)
                    except Exception:
                        coeff += 1
            A[i, j] = coeff

    solution = torch.linalg.solve(A, b)
    return tuple(solution[i] for i in range(n))


def train(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    epochs: Union[int, float],
    lr: float,
) -> nn.Module:
    """Train a Physika model using SGD on per-sample loss.

    Creates a deep copy of ``model`` so the original is not mutated,
    enables gradients on all parameters, then runs ``epochs`` of SGD.
    For each epoch every sample ``(X[i], y[i])`` is passed through the
    model; if the model defines a ``loss(pred, target[, input])`` method
    it is used, otherwise MSE ``(pred - y_i)**2`` is the default.

    Training progress is printed every ``epochs // 10`` epochs and on
    the final epoch.

    Parameters
    ----------
    model : nn.Module
        The Physika ``nn.Module`` to train (will be deep-copied).
    X : torch.Tensor
        Input data of shape ``(n_samples, ...)``.
    y : torch.Tensor
        Target data of shape ``(n_samples, ...)``.
    epochs : int or float
        Number of training epochs (cast to ``int`` internally).
    lr : float
        Learning rate for ``optim.SGD``.

    Returns
    -------
    nn.Module
        A new, trained copy of the model.

    Example
    --------
    >>> from physika.runtime import train
    >>> trained = train(model, X, y, 100, 0.01)
    """
    trained_model = copy.deepcopy(model)

    # Promote plain float tensor attributes to nn.Parameter so the optimizer
    # can track and update them (e.g. when weights were passed as tensors).
    for attr_name in list(vars(trained_model).keys()):
        attr_val = getattr(trained_model, attr_name, None)
        if (isinstance(attr_val, torch.Tensor)
                and not isinstance(attr_val, nn.Parameter)
                and attr_val.is_floating_point()):
            setattr(trained_model, attr_name, nn.Parameter(attr_val.detach()))
    for param in trained_model.parameters():
        param.requires_grad_(True)

    optimizer = optim.SGD(trained_model.parameters(), lr=lr)

    loss_takes_input = False
    if hasattr(trained_model, 'loss'):
        sig = inspect.signature(cast(Callable[..., Any], trained_model.loss))
        loss_takes_input = len(sig.parameters) == 3

    epochs = int(epochs)
    for epoch in range(epochs):
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0, requires_grad=True)

        for i in range(X.shape[0]):
            x_i = X[i].clone().requires_grad_(True)
            y_i = y[i]
            pred = trained_model(x_i)

            if hasattr(trained_model, 'loss'):
                _loss_fn = cast(Callable[..., Any], trained_model.loss)
                if loss_takes_input:
                    loss_i = _loss_fn(pred, y_i, x_i)
                else:
                    loss_i = _loss_fn(pred, y_i)
            else:
                loss_i = (pred - y_i)**2

            total_loss = total_loss + loss_i

        total_loss.backward()
        optimizer.step()

        if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch}: Loss = {total_loss.item():.6f}")

    return trained_model


def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Evaluate a trained model and return the mean per-sample loss.

    Iterates over every sample ``(X[i], y[i])``, computes the loss
    using the model's ``loss()`` method (if defined) or MSE, and
    returns the average.

    Parameters
    ----------
    model : nn.Module
        The Physika ``nn.Module`` to evaluate.
    X : torch.Tensor
        Input data of shape ``(n_samples, ...)``.
    y : torch.Tensor
        Target data of shape ``(n_samples, ...)``.

    Returns
    -------
    float
        The mean loss across all samples.

    Examples
    --------
    >>> from physika.runtime import evaluate
    >>> avg_loss = evaluate(trained_model, X_test, y_test)
    """
    loss_takes_input = False
    if hasattr(model, 'loss'):
        sig = inspect.signature(cast(Callable[..., Any], model.loss))
        loss_takes_input = len(sig.parameters) == 3

    total_loss = 0.0
    n_samples = X.shape[0]

    for i in range(n_samples):
        x_i = X[i].clone().requires_grad_(True)
        y_i = y[i]
        pred = model(x_i)

        if hasattr(model, 'loss'):
            _loss_fn = cast(Callable[..., Any], model.loss)
            if loss_takes_input:
                loss_i = _loss_fn(pred, y_i, x_i)
            else:
                loss_i = _loss_fn(pred, y_i)
        else:
            loss_i = (pred - y_i)**2

        if isinstance(loss_i, torch.Tensor):
            loss_i = loss_i.item()
        total_loss += loss_i

    return total_loss / n_samples


class _GradFrame:
    """
    What happened while a ``compute_grad`` call evaluated its function.

    Attributes
    ----------
    inner : bool
        Whether the function itself used ``compute_grad``.
    linked : bool
        Whether a result of those inner calls carries an autograd graph, i.e.
        depends on the variable of an enclosing ``compute_grad``.
    """

    def __init__(self) -> None:
        self.inner = False
        self.linked = False

    def add(self, result: Any) -> None:
        """Record the result of an inner ``compute_grad`` call."""
        self.inner = True
        for t in result if isinstance(result, list) else [result]:
            self.linked = self.linked or t.requires_grad


# One frame per compute_grad call that is evaluating its function. While there
# is one, the result of a compute_grad call is itself being differentiated and
# must stay attached to the autograd graph.
_grad_frames: List[_GradFrame] = []


def _grad_of_derivative(out: torch.Tensor, x: torch.Tensor,
                        frame: _GradFrame,
                        create_graph: bool) -> torch.Tensor:
    """
    Gradient of a scalar that was itself computed with ``compute_grad``.

    A derivative can be independent of ``x`` (the derivative of ``3x`` is 3),
    in which case it carries no autograd graph and its gradient is zero.

    Parameters
    ----------
    out : torch.Tensor
        Scalar to differentiate.
    x : torch.Tensor
        Variable to differentiate with respect to.
    frame : _GradFrame
        Record of the ``compute_grad`` calls made while computing *out*.
    create_graph : bool
        Whether the result will be differentiated again.

    Raises
    ------
    RuntimeError
        If an inner derivative does depend on ``x`` but *out* lost its
        autograd graph, so the gradient is unknown rather than zero.

    Examples
    --------
    >>> import torch
    >>> from physika.runtime import _GradFrame, _grad_of_derivative
    >>> x = torch.tensor(2.0, requires_grad=True)
    >>> _grad_of_derivative(x**2, x, _GradFrame(), False)
    tensor(4.)
    >>> _grad_of_derivative(torch.tensor(3.0), x, _GradFrame(), False)
    tensor(0.)
    """
    if not out.requires_grad:
        if frame.linked:
            raise RuntimeError(
                "nested ∇: the result no longer depends on an inner ∇ that "
                "depends on the variable, e.g. because it was copied into a "
                "nested array literal")
        return torch.zeros_like(x)
    (grad, ) = torch.autograd.grad(out,
                                   x,
                                   retain_graph=True,
                                   create_graph=create_graph,
                                   allow_unused=True)
    return torch.zeros_like(x) if grad is None else grad


def compute_grad(
    f: Union[Callable, torch.Tensor],
    x: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Compute the scalar gradient of a Physika expression with respect to *x*,
    where x is the function's argument.

    The first argument is overloaded: pass a **callable** when Physika
    uses a simple ``grad(f(x), x)`` pattern, or a **pre-evaluated
    tensor** that was computed from *x*.

    Calls can be nested, as in ``grad(grad(f(x), x), x)`` or
    ``grad(df(x), x)`` where ``df`` itself returns a gradient. A call made
    while another one is evaluating its function returns a result that stays
    attached to the autograd graph, so the outer call can differentiate it.
    The outermost call returns a detached result.

    Parameters
    ----------
    f_or_output : callable or torch.Tensor
        A Physika function ``f`` or a computed output tensor
        ``f(x)`` whose gradient is requested.
    x : float or torch.Tensor
        The scalar point at which to differentiate ``f``.  When ``f`` is
        a tensor, *x* must be a leaf with ``requires_grad=True`` that was
        used when the output was computed.

    Returns
    -------
    torch.Tensor
        ``df/dx`` evaluated at *x*: a scalar or gradient vector when ``f`` is
        scalar, and a Jacobian of shape ``(*f.shape, *x.shape)`` otherwise.

    Examples
    --------
    >>> from physika.runtime import compute_grad
    >>> # callable form for grad(f(x), x)
    >>> compute_grad(lambda t: t * t, torch.tensor(3.0))
    tensor(6.)
    >>> # pre-evaluated form for grad(real(U(..., t, ...)), t)
    >>> x = torch.tensor(3.0, requires_grad=True)
    >>> compute_grad(x * x, x)
    tensor(6.)
    >>> # nested form for grad(grad(f(x), x), x)
    >>> df = lambda t: compute_grad(lambda s: s**3, t)
    >>> compute_grad(df, torch.tensor(2.0))
    tensor(12.)
    """
    nested = bool(_grad_frames)
    result = _compute_grad(f, x, nested)
    if nested:
        _grad_frames[-1].add(result)
    return result


def _compute_grad(
    f: Union[Callable, torch.Tensor],
    x: Union[float, torch.Tensor],
    nested: bool,
) -> Any:
    """
    Compute ``df/dx`` for ``compute_grad``.

    Parameters
    ----------
    f : callable or torch.Tensor
        See ``compute_grad``.
    x : float or torch.Tensor
        See ``compute_grad``.
    nested : bool
        Whether the result will be differentiated by an enclosing
        ``compute_grad``. If so it stays attached to the autograd graph,
        otherwise it is detached.

    Examples
    --------
    >>> import torch
    >>> from physika.runtime import _compute_grad
    >>> _compute_grad(lambda t: t * t, torch.tensor(3.0), False)
    tensor(6.)
    """
    if isinstance(x, list):
        # x is a list of parameters (from this.params).
        # Compute gradients w.r.t. all params
        if isinstance(f, torch.Tensor):
            out = f
        else:
            out = torch.tensor(float(f))
        grads = torch.autograd.grad(out,
                                    x,
                                    create_graph=nested,
                                    retain_graph=True,
                                    allow_unused=True)
        result = []
        for g, p in zip(grads, x):
            if g is not None:
                result.append(g)
            else:
                result.append(torch.zeros_like(p))
        return result

    if callable(f):
        if nested and isinstance(x, torch.Tensor) and x.requires_grad:
            # x depends on the variable of an enclosing compute_grad. A copy
            # of x stays linked to it, and keeps this derivative separate from
            # other uses of x inside f.
            x_leaf = x.clone()
        # Evaluate f on a fresh leaf so the tape is always clean.
        elif isinstance(x, torch.Tensor) and x.dim() > 0:
            x_leaf = x.detach().clone().float().requires_grad_(True)
        else:
            x_val = x.item() if isinstance(x, torch.Tensor) else float(x)
            x_leaf = torch.tensor(x_val, requires_grad=True)
        frame = _GradFrame()
        _grad_frames.append(frame)
        try:
            out = f(x_leaf)
        finally:
            _grad_frames.pop()
        if not isinstance(out, torch.Tensor):
            out = torch.tensor(float(out))
        if out.dim() == 0 or out.numel() == 1:
            # Scalar output
            if frame.inner:
                grad = _grad_of_derivative(out,
                                           x_leaf,
                                           frame,
                                           create_graph=nested)
            else:
                (grad, ) = torch.autograd.grad(out,
                                               x_leaf,
                                               create_graph=nested)
            return grad if nested else grad.detach()
        elif nested or frame.inner:
            # Vector/tensor output of a nested derivative: Jacobian by rows
            # from the graph of out (jacrev cannot run compute_grad inside f)
            rows = [
                _grad_of_derivative(out_i, x_leaf, frame, create_graph=nested)
                if frame.inner else torch.autograd.grad(out_i,
                                                        x_leaf,
                                                        retain_graph=True,
                                                        create_graph=True)[0]
                for out_i in out.reshape(-1)
            ]
            jac = torch.stack(rows).reshape(*out.shape, *x_leaf.shape)
            return jac if nested else jac.detach()
        else:
            # Vector/tensor output (f: ℝ -> ℝ[n,...])
            # return Jacobian df/dx
            x_tensor = x_leaf.detach().float()
            jac = torch.func.jacrev(f)(
                x_tensor
            )  # jacrev allows one backward pass per output row, vectorised over rows (vmap)  # noqa
            return jac.detach()
    else:
        # f(x) was already evaluated with x as a requires_grad leaf.
        # Call autograd.grad directly on the pre-built graph.
        out = f
        if not isinstance(out, torch.Tensor):
            out = torch.tensor(float(out))
        if out.dim() == 0 or out.numel() == 1:
            # Scalar output
            (grad, ) = torch.autograd.grad(out,
                                           cast(torch.Tensor, x),
                                           retain_graph=True,
                                           create_graph=True)
            return grad
        else:
            # Tensor output
            # compute Jacobian by rows from pre built graph
            x_t = cast(torch.Tensor, x)
            rows = [
                torch.autograd.grad(out.reshape(-1)[i],
                                    x_t,
                                    retain_graph=True,
                                    create_graph=nested)[0]
                for i in range(out.numel())
            ]
            jac = torch.stack(rows).reshape(*out.shape, *x_t.shape)
            return jac if nested else jac.detach()


def simulate(
    model: nn.Module,
    x0: Union[Sequence[float], torch.Tensor],
    nsteps: Union[int, float],
    dt: Union[float, torch.Tensor],
) -> None:
    """Simulate a dynamical system and visualise the trajectory.

    Rolls out ``model`` for ``nsteps`` discrete time-steps starting from
    initial state ``x0`` with step size ``dt``:

    .. code-block:: text

        x_{k+1} = model(x_k)

    The resulting trajectory is plotted with **matplotlib** (time
    evolution and, for multi-dimensional states, a phase-space plot).

    Parameters
    ----------
    model : nn.Module
        A Physika ``nn.Module`` whose ``forward`` maps a state vector to
        the next state vector.
    x0 : Sequence[float] or torch.Tensor
        The initial state, e.g. ``[theta_0, omega_0]``.
    nsteps : int or float
        Number of simulation steps (cast to ``int`` internally).
    dt : float or torch.Tensor
        Time-step size.

    Examples
    --------
    >>> from physika.runtime import simulate
    >>> simulate(pendulum_model, [0.5, 0.0], 1000, 0.01)
    """
    import matplotlib.pyplot as plt
    x = torch.as_tensor(x0).float()
    nsteps = int(nsteps)
    dt_val = float(dt) if isinstance(dt, torch.Tensor) else float(dt)
    trajectory = [x.detach().clone()]
    with torch.no_grad():
        for i in range(nsteps):
            x = model(x)
            trajectory.append(x.detach().clone())
    states = torch.stack(trajectory)
    t = torch.arange(states.shape[0]).float() * dt_val
    if states.dim() == 1 or states.shape[-1] == 1:
        plt.figure(figsize=(10, 6))
        plt.plot(t.numpy(), states.squeeze().numpy())
        plt.ylabel("x")
        plt.xlabel("Time (s)")
        plt.title("Physika")
        plt.grid(True)
        plt.show()
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        labels = [f"x[{j}]" for j in range(states.shape[1])]
        for j in range(states.shape[1]):
            ax1.plot(t.numpy(), states[:, j].numpy(), label=labels[j])
        ax1.legend()
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("State")
        ax1.set_title("Time Evolution")
        ax1.grid(True)
        ax2.plot(states[:, 1].numpy(), states[:, 0].numpy(), linewidth=0.8)
        ax2.plot(states[0, 1].item(),
                 states[0, 0].item(),
                 'ro',
                 markersize=6,
                 label='Start')
        ax2.set_xlabel("x[1]")
        ax2.set_ylabel("x[0]")
        ax2.set_title("Phase Space")
        ax2.legend()
        ax2.grid(True)
        ax2.set_aspect('equal', adjustable='datalim')
        fig.suptitle("Physika", fontsize=14)
        plt.tight_layout()
        plt.show()

    state_dim = states.shape[-1] if states.dim() > 1 else 1
    if state_dim in (2, 4):
        try:
            import pyvista as pv
            import numpy as np
            import time as time_module

            total_frames = states.shape[0]
            step_size = max(1, total_frames // 2000)
            idx = list(range(0, total_frames, step_size))
            sub_states = states[idx].numpy()
            sub_t = t[idx].numpy()

            if state_dim == 2:
                L = 1.0
                theta_vals = sub_states[:, 0]
                xs = L * np.sin(theta_vals)
                ys = -L * np.cos(theta_vals)
                title_str = "Physika \n\nSimple Pendulum Animation"
                rod_color = "black"
                bob_radius = 0.06
            else:
                r_vals = sub_states[:, 0]
                theta_vals = sub_states[:, 1]
                xs = r_vals * np.sin(theta_vals)
                ys = -r_vals * np.cos(theta_vals)
                title_str = "Physika \n\nSpring Pendulum Animation"
                rod_color = "black"
                bob_radius = 0.07

            pad = 0.3
            x_range = float(np.max(np.abs(xs))) + pad
            y_min = float(np.min(ys)) - pad
            y_max = max(float(np.max(ys)) + pad, pad)
            scene_range = max(x_range, abs(y_min), abs(y_max))

            plotter = pv.Plotter()
            plotter.add_title(title_str,
                              font_size=20,
                              font="times",
                              shadow=True)

            axis_len = scene_range * 1.2
            for axis_pt in [((axis_len, 0, 0), "X"), ((0, axis_len, 0), "Y"),
                            ((0, 0, axis_len), "Z")]:
                end, label = axis_pt
                neg = tuple(-c for c in end)
                line = pv.Line(neg, end, resolution=60)
                plotter.add_mesh(line,
                                 color="gray",
                                 style="wireframe",
                                 line_width=1,
                                 opacity=0.5)
                plotter.add_point_labels([end], [label],
                                         font_size=14,
                                         text_color="gray",
                                         shadow=False,
                                         shape=None)

            pivot = pv.Sphere(radius=0.025, center=(0, 0, 0))
            plotter.add_mesh(pivot, color="red")

            bob = pv.Sphere(radius=bob_radius, center=(xs[0], ys[0], 0))
            plotter.add_mesh(bob, color="blue")

            rod = pv.Line((0, 0, 0), (xs[0], ys[0], 0))
            rod_actor = plotter.add_mesh(rod, color=rod_color, line_width=3)

            trail_len = 80
            trail_pts = np.zeros((trail_len, 3))
            trail_pts[:, 0] = xs[0]
            trail_pts[:, 1] = ys[0]
            trail_line = pv.Spline(
                trail_pts, n_points=trail_len)  # type: ignore[arg-type]
            trail_actor = plotter.add_mesh(trail_line,
                                           color="brown",
                                           line_width=2,
                                           opacity=0.6)

            plotter.camera_position = [
                (0, 0, 3 * scene_range),  # type: ignore[assignment]
                (0, (y_min + y_max) / 2, 0),
                (0, 1, 0)
            ]

            anim_state: dict[str, Any] = {
                "paused": False,
                "running": True,
                "recording": False,
                "request_record": False,
                "frames": []
            }
            gif_name = "physika_pendulum.gif" if state_dim == 2 else "physika_spring_pendulum.gif"  # noqa: E501

            def on_space():
                anim_state["paused"] = not anim_state["paused"]

            def on_quit():
                anim_state["running"] = False

            def on_save():
                if not anim_state["recording"]:
                    anim_state["request_record"] = True

            plotter.add_key_event("space", on_space)  # type: ignore[arg-type]
            plotter.add_key_event("q", on_quit)  # type: ignore[arg-type]
            plotter.add_key_event("s", on_save)  # type: ignore[arg-type]

            if state_dim == 2:
                info = (f"t = {sub_t[0]:.3f}\n"
                        f"\u03b8 = {sub_states[0, 0]:.4f}\n"
                        f"\u03c9 = {sub_states[0, 1]:.4f}\n"
                        f"[SPACE: pause | S: save GIF | Q: quit]")
            else:
                info = (
                    f"t = {sub_t[0]:.3f}\n"
                    f"r = {sub_states[0, 0]:.4f}  \u03b8 = {sub_states[0, 1]:.4f}\n"  # noqa: E501
                    f"dr = {sub_states[0, 2]:.4f}  d\u03b8 = {sub_states[0, 3]:.4f}\n"  # noqa: E501
                    f"[SPACE: pause | S: save GIF | Q: quit]")

            text_actor = plotter.add_text(info,
                                          position=(10, 10),
                                          font_size=13,
                                          font="times")

            plotter.show(auto_close=False, interactive_update=True)

            trail_history: list[list[float]] = []
            while anim_state["running"]:
                if anim_state["request_record"]:
                    anim_state["request_record"] = False
                    anim_state["recording"] = True
                    anim_state["frames"].clear()
                    print(f"[simulate] Recording GIF to {gif_name} ...")

                trail_history.clear()
                for i in range(len(xs)):
                    if not anim_state["running"]:
                        break
                    while anim_state["paused"] and anim_state["running"]:
                        plotter.update()
                        time_module.sleep(0.05)
                    if not anim_state["running"]:
                        break

                    bx, by = float(xs[i]), float(ys[i])
                    bob.points = pv.Sphere(radius=bob_radius,
                                           center=(bx, by, 0)).points

                    new_rod = pv.Line((0, 0, 0), (bx, by, 0))
                    plotter.remove_actor(rod_actor)  # type: ignore[arg-type]
                    rod_actor = plotter.add_mesh(new_rod,
                                                 color=rod_color,
                                                 line_width=3)

                    trail_history.append([bx, by, 0.0])
                    if len(trail_history) > trail_len:
                        trail_history.pop(0)
                    if len(trail_history) >= 2:
                        tp = np.array(trail_history)
                        new_trail = pv.Spline(
                            tp, n_points=len(tp))  # type: ignore[arg-type]
                        plotter.remove_actor(
                            trail_actor)  # type: ignore[arg-type]
                        trail_actor = plotter.add_mesh(new_trail,
                                                       color="brown",
                                                       line_width=2,
                                                       opacity=0.6)

                    if anim_state["recording"]:
                        pause_status = f"[RECORDING {gif_name} ...]"
                    elif anim_state["paused"]:
                        pause_status = "[PAUSED]"
                    else:
                        pause_status = "[SPACE: pause | S: save GIF | Q: quit]"
                    if state_dim == 2:
                        info = (f"t = {sub_t[i]:.3f}\n"
                                f"\u03b8 = {sub_states[i, 0]:.4f}\n"
                                f"\u03c9 = {sub_states[i, 1]:.4f}\n"
                                f"{pause_status}")
                    else:
                        info = (
                            f"t = {sub_t[i]:.3f}\n"
                            f"r = {sub_states[i, 0]:.4f}  \u03b8 = {sub_states[i, 1]:.4f}\n"  # noqa: E501
                            f"dr = {sub_states[i, 2]:.4f}  d\u03b8 = {sub_states[i, 3]:.4f}\n"  # noqa: E501
                            f"{pause_status}")
                    text_actor.SetInput(info)

                    plotter.update()
                    if anim_state["recording"]:
                        anim_state["frames"].append(
                            plotter.screenshot(return_img=True))
                    time_module.sleep(0.02)

                if anim_state["recording"]:
                    anim_state["recording"] = False
                    try:
                        import imageio
                        imageio.mimsave(gif_name,
                                        anim_state["frames"],
                                        fps=30,
                                        loop=0)
                        print(f"[simulate] GIF saved: {gif_name}")
                    except ImportError:
                        print(
                            "[simulate] Install imageio to save GIFs: pip install imageio"  # noqa: E501
                        )
                    anim_state["frames"].clear()

            plotter.close()
        except ImportError:
            pass
        except Exception as e:
            print(f"[simulate] PyVista animation error: {e}")


def animate(func: Any, *args: Any) -> None:
    """Animate a scalar function over a time range.

    Evaluates ``func`` at ``n_points`` evenly-spaced time values between
    ``time_min`` and ``time_max``, numerically differentiates to obtain
    velocity, and displays an interactive animation.

    If **PyVista** is installed an interactive 3-D scene is used
    (``SPACE`` to pause, ``Q`` to quit).  Otherwise falls back to a
    **matplotlib** ``FuncAnimation``.

    The last two (or three) positional ``args`` are interpreted as
    ``(time_min, time_max)`` or ``(time_min, time_max, n_points)``;
    everything before them is forwarded as extra arguments to ``func``.

    Parameters
    ----------
    func : callable
        A callable ``(*extra_args, t) -> scalar`` where ``t`` is the
        time parameter and ``extra_args`` are any fixed arguments.
    *args : Any
        Positional arguments laid out as
        ``[*extra_args, time_min, time_max]`` or
        ``[*extra_args, time_min, time_max, n_points]``.
        ``n_points`` defaults to ``200`` when omitted.

    Examples
    --------
    >>> from physika.runtime import animate
    >>> animate(harmonic_oscillator, 1.0, 0.0, 0.0, 10.0)
    """
    import numpy as np
    import time as time_module

    if len(args) < 2:
        print("[animate] Need at least time_min and time_max")
        return

    last_arg = args[-1]
    if isinstance(last_arg, torch.Tensor):
        last_arg_val = last_arg.item()
    else:
        last_arg_val = last_arg

    def is_integer_like(val):
        if isinstance(val, int):
            return True
        if isinstance(val, float):
            return val == int(val)
        return False

    is_n_points_provided = is_integer_like(last_arg_val) and last_arg_val >= 10

    if is_n_points_provided:
        time_min = args[-3]
        time_max = args[-2]
        n_points = int(last_arg_val)
        fixed_args = list(args[:-3])
    else:
        time_min = args[-2]
        time_max = args[-1]
        n_points = 200
        fixed_args = list(args[:-2])

    if isinstance(time_min, torch.Tensor):
        time_min = time_min.item()
    if isinstance(time_max, torch.Tensor):
        time_max = time_max.item()

    time_vals = np.linspace(float(time_min), float(time_max), n_points)
    x_list: list[float] = []

    for t in time_vals:
        call_args = []
        for a in fixed_args[:2]:
            if isinstance(a, torch.Tensor):
                call_args.append(a)
            else:
                call_args.append(torch.tensor(float(a), requires_grad=True))
        call_args.append(torch.tensor(float(t), requires_grad=True))
        for a in fixed_args[2:]:
            if isinstance(a, torch.Tensor):
                call_args.append(a)
            else:
                call_args.append(torch.tensor(float(a), requires_grad=True))

        result = func(*call_args)

        if isinstance(result, torch.Tensor):
            if result.is_complex():
                result = result.real
            x_list.append(result.item())
        elif isinstance(result, complex):
            x_list.append(result.real)
        else:
            x_list.append(float(result))

    x_values = np.array(x_list)

    dt = (float(time_max) - float(time_min)) / (n_points - 1)
    v_values = np.gradient(x_values, dt)

    try:
        import pyvista as pv
        HAS_PYVISTA = True
    except ImportError:
        HAS_PYVISTA = False

    try:
        import matplotlib.pyplot as plt
        HAS_MATPLOTLIB = True
    except ImportError:
        HAS_MATPLOTLIB = False

    if HAS_PYVISTA:
        plotter = pv.Plotter()
        plotter.add_title("Physika \n\nHarmonic Oscillator Animation",
                          font_size=24,
                          font="times",
                          shadow=True)

        sphere = pv.Sphere(radius=0.1, center=(x_values[0], 0, 0))
        plotter.add_mesh(sphere, color='blue')
        plotter.add_mesh(pv.Line((-2, 0, 0), (2, 0, 0)),
                         color='black',
                         line_width=3)

        x0_marker = pv.Sphere(radius=0.03, center=(x_values[0], 0, 0))
        plotter.add_mesh(x0_marker, color='red')

        plotter.camera_position = [(0, 5, 0), (0, 0, 0),
                                   (0, 0, 1)]  # type: ignore[assignment]

        anim_state: dict[str, Any] = {"paused": False, "running": True}

        def on_key_press(key):
            if key == "space":
                anim_state["paused"] = not anim_state["paused"]
            elif key == "q" or key == "Escape":
                anim_state["running"] = False

        plotter.add_key_event(
            "space", lambda: on_key_press("space"))  # type: ignore[arg-type]
        plotter.add_key_event(
            "q", lambda: on_key_press("q"))  # type: ignore[arg-type]

        text_actor = plotter.add_text(
            f"t = {time_vals[0]:.3f}\nx = {x_values[0]:.4f}\nv = {v_values[0]:.4f}\n[SPACE: pause | Q: quit]",  # noqa: E501
            position=(10, 10),
            font_size=15,
            font="times")

        plotter.show(auto_close=False, interactive_update=True)

        while anim_state["running"]:
            for i, x in enumerate(x_values):
                if not anim_state["running"]:
                    break
                while anim_state["paused"] and anim_state["running"]:
                    plotter.update()
                    time_module.sleep(0.05)
                if not anim_state["running"]:
                    break
                sphere.points = pv.Sphere(radius=0.1, center=(x, 0, 0)).points
                pause_status = "[PAUSED]" if anim_state[
                    "paused"] else "[SPACE: pause | Q: quit]"
                text_actor.SetInput(
                    f"t = {time_vals[i]:.3f}\nx = {x_values[i]:.4f}\nv = {v_values[i]:.4f}\n{pause_status}"  # noqa: E501
                )
                plotter.update()
                time_module.sleep(0.03)

        plotter.close()

    elif HAS_MATPLOTLIB:
        from matplotlib.animation import FuncAnimation

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.set_xlim(-2, 2)
        ax.set_ylim(-0.5, 0.5)
        ax.set_aspect('equal')
        ax.axhline(y=0, color='black', linewidth=2)
        ax.set_title(
            "Harmonic Oscillator Animation [SPACE: pause/resume | R: reset]")

        mass, = ax.plot([], [], 'bo', markersize=20)
        spring, = ax.plot([], [], 'gray', linewidth=2)

        ax.plot([x_values[0]], [0],
                'ro',
                markersize=8,
                label=f'x0 = {x_values[0]:.2f}')

        info_text = ax.text(0.02,
                            0.98,
                            '',
                            transform=ax.transAxes,
                            verticalalignment='top',
                            fontfamily='monospace',
                            fontsize=10,
                            bbox=dict(boxstyle='round',
                                      facecolor='wheat',
                                      alpha=0.8))

        anim_state = {"paused": False, "frame": 0}
        ani_ref: list[Any] = [None]

        def init():
            mass.set_data([], [])
            spring.set_data([], [])
            info_text.set_text('')
            return mass, spring, info_text

        def anim(i):
            if anim_state["paused"]:
                i = anim_state["frame"]
            else:
                anim_state["frame"] = i
            mass.set_data([x_values[i]], [0])
            spring.set_data([0, x_values[i]], [0, 0])
            pause_str = " [PAUSED]" if anim_state["paused"] else ""
            info_text.set_text(
                f't = {time_vals[i]:.3f}{pause_str}\nx = {x_values[i]:.4f}\nv = {v_values[i]:.4f}'  # noqa: E501
            )
            return mass, spring, info_text

        def on_key(event):
            if event.key == ' ':
                anim_state["paused"] = not anim_state["paused"]
                if not anim_state["paused"] and ani_ref[0] is not None:
                    ani_ref[0].frame_seq = ani_ref[0].new_frame_seq()
            elif event.key == 'r':
                anim_state["frame"] = 0
                anim_state["paused"] = False
                if ani_ref[0] is not None:
                    ani_ref[0].frame_seq = ani_ref[0].new_frame_seq()

        fig.canvas.mpl_connect('key_press_event', on_key)

        ani = FuncAnimation(fig,
                            anim,
                            init_func=init,
                            frames=len(x_values),
                            interval=30,
                            blit=True,
                            repeat=True)
        ani_ref[0] = ani
        plt.show()
    else:
        print(
            "[animate] No visualization backend available (install pyvista or matplotlib)"  # noqa: E501
        )


def random_complex(*shape, scale=0.1):
    """
    Generate a random complex-valued tensor real and imaginary parts.

    Parameters
    ----------
    *shape : int
        Shape of the tensor to generate, passed as separate integer
        arguments (e.g. ``random_complex(3, 4)`` creates a tensor of
        shape ``(3, 4)``).
    scale : float, optional
        Standard deviation used to scale the real and imaginary parts.
        Default is 0.1.

    Returns
    -------
    torch.Tensor
        A complex-valued tensor of the given shape, where both the real
        and imaginary parts are drawn from a normal distribution scaled
        by `scale`.

    Examples
    --------
    >>> x = random_complex(2, 3, scale=0.5)
    >>> x.shape
    torch.Size([2, 3])
    >>> x.dtype
    torch.complex64
    """
    real = torch.randn(*shape) * scale
    imag = torch.randn(*shape) * scale
    return torch.complex(real, imag)


def compl_mul1d(x_ft, weights1):
    """
    Perform 1D complex multiplication between input and weight tensors
    using Einstein summation. (used in FNO SpectralConv block)

    Parameters
    ----------
    x_ft : torch.Tensor
        Input tensor in the frequency domain, of shape ``(i, x)`` where
        ``i`` is the number of input channels and ``x`` is the number of
        frequency modes.
    weights1 : torch.Tensor
        Weight tensor of shape ``(i, o, x)`` where ``i`` is the number of
        input channels, ``o`` is the number of output channels, and ``x``
        is the number of frequency modes.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``(o, x)``, obtained by contracting the
        input channel dimension between `x_ft` and `weights1`.

    Examples
    --------
    >>> x_ft = random_complex(4, 16)
    >>> weights1 = random_complex(4, 8, 16)
    >>> out = compl_mul1d(x_ft, weights1)
    >>> out.shape
    torch.Size([8, 16])
    """
    return torch.einsum("ix,iox->ox", x_ft, weights1)


def detach(x):
    """
    Detach a tensor from current computation graph.

    Parameters
    ----------
    x: torch.Tensor
        Input tensor

    Returns
    -------
    torch.Tensor
        A tensor sharing same data as ``x`` but detached from
        its computation graph.

    Examples
    --------
    >>> import torch
    >>> from physika.runtime import detach
    >>> x = torch.tensor([1.0, 2.0], requires_grad=True)
    >>> y = x * 2
    >>> y.requires_grad
    >>> True
    >>> z = detach(y)
    >>> z.requires_grad
    >>> False
    """
    return x.detach()


def detach_grad(x):
    """
    Detach a tensor from current computation graph and
    enable gradient computation.

    Parameters
    ----------
    x: torch.Tensor
        Input tensor

    Returns
    -------
    torch.Tensor
        A detached leaf tensor containing the same data as ``x`` with
        ``requires_grad=True``.

    Examples
    --------
    >>> x = tensor([1.0, 2.0], requires_grad=True)
    >>> y = x * 2
    >>> z = detach_grad(y)
    >>> z.requires_grad
    True
    >>> z.is_leaf
    True
    """
    return x.detach().requires_grad_(True)
