import pytest

from physika.core.elab.elab import (
    Elab,
    ElabError,
    ElabState,
    find_synthetic_hole_names,
    open_telescope,
    resolve_binder_names,
)
from physika.core.environment import Environment, ConstantInfo
from physika.core.expr import (App, BVar, Const, ForallE, FVar, FVarId, Lam,
                               LetE, Lit, MData, MVar, NatLit, Proj, Sort,
                               BinderInfo)
from physika.core.inductive import mk_builtin_env
from tests.test_codegen import parse_source_to_ast
from physika.core.level import LMVar, LSucc, LZero
from physika.core.local_context import LocalContext
from physika.core.metavar import MetaVarContext, MetaVarKind

APPEND_TWO = """
def append(u : ℝ[n], v : ℝ): ℝ[n+1]:
    return u + [v]

def two(k: ℕ): ℝ[2, k+1]:
    X: ℝ[1] = [0.0]
    S: ℝ[1] = [5.0]
    for i:ℕ(k):
        X = append(X, 1.0)
        S = append(S, 2.0)
    return [X, S]
"""


class TestOpenTelescope:
    """
    Tests for ``open_telescope``.
    """

    def test_opens_forall_chain_into_fvars(self):
        """
        ``ForallE`` binders becomes FVar, ``current`` ends at
        the chain's final body.
        """
        elab = Elab(Environment())
        real = Const("Real", ())
        pi = ForallE("x", real, real, BinderInfo.DEFAULT)
        inner, fvar_env, _, current = open_telescope(pi, elab)
        assert list(fvar_env) == ["x"]
        assert current == real
        assert inner is not elab

    def test_non_pi_type_opens_nothing(self):
        """
        A non-``ForallE`` type opens zero binders, ``current`` is itself.
        """
        elab = Elab(Environment())
        real = Const("Real", ())
        inner, fvar_env, binder_order, current = open_telescope(real, elab)
        assert fvar_env == {}
        assert binder_order == []
        assert current == real
        assert inner is elab


class TestResolveBinderNames:
    """
    Tests for ``resolve_binder_names``.
    """

    def test_renames_conflict_dim_var(self):
        """
        A dimension variable binder where its display name is same as a non
        dim var binder is renamed to ``__dim_<name>``.
        """
        n_dim_fv = FVar(FVarId("n.0"))
        n_param_fv = FVar(FVarId("n.1"))
        binder_order = [("n", n_dim_fv), ("n", n_param_fv)]
        is_dim_var = [True, False]
        compiled_names, param_order = resolve_binder_names(
            binder_order, is_dim_var)
        assert compiled_names == {n_dim_fv.id: "__dim_n", n_param_fv.id: "n"}
        assert param_order == ["__dim_n", "n"]

    def test_original_name(self):
        """
        A dim var with conflict binder keeps its name.
        """
        m_fv = FVar(FVarId("m.0"))
        compiled_names, param_order = resolve_binder_names([("m", m_fv)],
                                                           [True])
        assert compiled_names == {m_fv.id: "m"}
        assert param_order == ["m"]


class TestFindSyntheticHoleNames:
    """
    Tests for ``find_synthetic_holew_names``.
    """

    def test_finds_unassigned_synthetic_mvar(self):
        """
        An unassigned ``SYNTHETIC`` mvar referenced in ``exprs`` is named.
        """
        elab = Elab(Environment())
        mv = elab.new_mvar("_hole",
                           Const("Real", ()),
                           kind=MetaVarKind.SYNTHETIC)
        assert find_synthetic_hole_names(elab.state.mctx, mv) == ["_hole"]

    def test_ignores_natural_mvar(self):
        """
        A ``NATURAL`` (ordinary) mvar isn't reported as a synthetic hole.
        """
        elab = Elab(Environment())
        mv = elab.new_mvar("_hole", Const("Real", ()))
        assert find_synthetic_hole_names(elab.state.mctx, mv) == []


class TestElabState:
    """
    Tests for ``ElabState``.
    """

    def test_errors_empty_list(self):
        """
        ``errors`` defaults to a fresh empty list when omitted.
        """
        state = ElabState(Environment(), LocalContext(), MetaVarContext())
        assert state.errors == []

        # errors are stored
        errs = ["boom"]
        state = ElabState(Environment(), LocalContext(), MetaVarContext(),
                          errs)
        assert state.errors is errs

    def test_function_reads_top_level_variables(self):
        """
        A function body reads a top level variable declared after it, a
        constant of its declared type. One declared once has its value,
        one reassigned later is opaque.
        """
        src = """
def step(state: ℝ[2]): ℝ[2]:
    return state + 0.5 * dt * state

dt: ℝ = 0.1
lr: ℝ = 0.5
lr = lr * 2.0
step([1.0, 2.0])
"""
        elab = Elab(mk_builtin_env())
        result = elab.elaborate(parse_source_to_ast(src))
        assert result["errors"] == []
        assert "step" in result["resolved_bodies"]
        env = elab.state.env
        assert {"dt", "lr"} <= env.program_vars
        assert env.constants["dt"].value == Lit(0.1)
        assert env.constants["lr"].value is None

    def test_return_dim_named_like_top_level_nat(self):
        """
        A return dim named like a top level ``ℕ`` variable is that
        variable (``ℝ[2, timesteps + 1]``).
        """
        src = APPEND_TWO.replace("def two(k: ℕ): ℝ[2, k+1]:",
                                     "def two(): ℝ[2, timesteps + 1]:")
        src = src.replace("for i:ℕ(k):", "for i:ℕ(timesteps):")
        src += "timesteps: ℕ = 3\n"
        result = Elab(mk_builtin_env()).elaborate(parse_source_to_ast(src))
        assert result["errors"] == []
        assert "two" in result["resolved_bodies"]

    def test_new_dim_solved_from_value(self):
        """
        ``states: ℝ[2, m] = two(k)`` introduces ``m``, solved to ``k + 1``
        from ``two``'s type, then used in types and values.
        """
        src = APPEND_TWO + """
def last_mean(k: ℕ): ℝ:
    states: ℝ[2, m] = two(k)
    X: ℝ[m] = states[0]
    return X[m - 1] / m

r: ℝ[2, p] = two(3)
first: ℝ[p] = r[0]
"""
        elab = Elab(mk_builtin_env())
        result = elab.elaborate(parse_source_to_ast(src))
        assert result["errors"] == []
        _, _, local_decls, _, _ = result["resolved_bodies"]["last_mean"]
        m_value = dict(local_decls)["m"]
        assert m_value.func.func == Const("Nat.add", ())
        # ``first``'s type, solved by the program pass, is registered
        assert "first" in elab.state.env.program_vars

    def test_class_size_fields_and_mutating_methods(self):
        """
        A body field's dim ``n`` is a stored field read as ``this.n``,
        methods changing ``this`` return the updated object and nested
        loops verify.
        """
        src = """
class Graph():
    adjacency: ℝ[n, n]
    def num_vertices() → ℝ:
        return n * 1.0
    def degree_sq_sum(s: ℝ) → ℝ:
        m: ℝ[n, n] = this.adjacency
        acc: ℝ = 0
        for i : ℕ(n):
            d: ℝ = 0
            for j : ℕ(n):
                d += s * m[i, j]
            acc += d * d
        return acc
    def set_edge(u: ℕ, v: ℕ, w: ℝ):
        m: ℝ[n, n] = this.adjacency
        new_adj: ℝ[n, n] = for a : ℕ(n) → for b : ℕ(n) → m[a, b]
        new_adj[u, v] = w
        this.adjacency = new_adj
    def add_edge(u: ℕ, v: ℕ):
        this.set_edge(u, v, 1.0)
    def grow(new_n: ℕ) → ℝ[new_n, new_n]:
        old: ℝ[n, n] = this.adjacency
        result: ℝ[new_n, new_n] = for a : ℕ(new_n) → for b : ℕ(new_n) → a * 0.0
        for a : ℕ(n):
            for b : ℕ(n):
                result[a, b] = old[a, b]
        return result
    def add_vertex(new_n: ℕ):
        this.adjacency = this.grow(new_n)
"""
        elab = Elab(mk_builtin_env())
        result = elab.elaborate(parse_source_to_ast(src))
        assert result["errors"] == []
        assert set(result["resolved_methods"]) == {
            "Graph.num_vertices", "Graph.degree_sq_sum", "Graph.set_edge",
            "Graph.add_edge", "Graph.grow", "Graph.add_vertex"
        }
        assert elab.state.env.struct_size_fields["Graph"] == {
            "n": ("adjacency", 0)
        }
        assert elab.state.env.mutating_methods == {
            "Graph.set_edge", "Graph.add_edge", "Graph.add_vertex"
        }
        ret = elab.state.env.constants["Graph.add_vertex"].type
        while isinstance(ret, ForallE):
            ret = ret.body
        assert ret == Const("Graph", ())

    def test_unsolved_new_dim_is_an_error(self):
        """
        A new dim the value's type doesn't determine is reported.
        """
        src = """
def f(x: ℝ): ℝ:
    y: ℝ[m] = x
    return x
"""
        errors = Elab(mk_builtin_env()).elaborate(
            parse_source_to_ast(src))["errors"]
        assert any("cannot determine dimension 'm' of 'y'" in e
                   for e in errors)


class TestElab:
    """
    Tests for ``Elab``.
    """

    def test_binds_fresh_lctx_and_mctx(self):
        """
        Starts with tenv and an empty local/metavariable context.
        """
        env = Environment()
        elab = Elab(env)
        assert elab.state.env is env
        assert elab.infer_type(Lit(1.0)) == Const("Real", ())

    def test_returns_child_elab_with_fresh_fvar(self):
        """
        Returns a new ``Elab`` (not the same instance) where local context
        have FVars bound ta the given type
        """
        elab = Elab(Environment())
        child, x_fv = elab.with_local("x", Const("Real", ()))
        assert child is not elab
        assert child.state.lctx.find(x_fv.id).type == Const("Real", ())

    # tests let binding
    def test_pushes_let_binding(self):
        """
        Test for verifying corrent let binding declaration have type and
        value.
        """
        elab = Elab(Environment())
        real = Const("Real", ())
        child, x_fv = elab.with_let("x", real, Lit(1.0))
        decl = child.state.lctx.find(x_fv.id)
        assert decl.type == real
        assert decl.value == Lit(1.0)

    def test_creates_and_registers_mvar(self):
        """
        Returns a ``MVar`` registered in ``mctx`` at the given type.
        """
        elab = Elab(Environment())
        mv = elab.new_mvar("_hole", Const("Real", ()))
        assert isinstance(mv, MVar)
        assert elab.state.mctx.find_decl(mv.id).type == Const("Real", ())

    def test_creates_lmvar(self):
        """
        Returns a universe level metavariable not registered in metavar context
        """
        elab = Elab(Environment())
        lv = elab.new_level_mvar()
        assert isinstance(lv, LMVar)

    # test unifiy method
    def test_equal_consts_unify(self):
        """
        Two structurally equal terms unify.
        """
        elab = Elab(Environment())
        assert elab.unify(Const("Real", ()), Const("Real", ())) is True
        # Two different consts fail to unify, no mctx mutation on failure.

        elab = Elab(Environment())
        assert elab.unify(Const("Real", ()), Const("Nat", ())) is False

        # A unify against a MVar solves in ``mctx``.

        elab = Elab(Environment())
        mv = elab.new_mvar("_h", Const("Real", ()))
        assert elab.unify(mv, Lit(1.0)) is True

        assert elab.state.mctx.instantiate_mvars(mv) == Lit(1.0)

    # tests infer_type method
    def test_literal_types(self):
        """
        A float ``Lit`` infers ``Real``, an int ``Lit`` infers ``Nat``.
        """
        elab = Elab(Environment())
        assert elab.infer_type(Lit(1.0)) == Const("Real", ())
        assert elab.infer_type(Lit(1)) == Const("Nat", ())
        # reduction makes ``NatLit`` literals, typed ``Nat`` as the kernel
        assert elab.infer_type(Lit(NatLit(1))) == Const("Nat", ())

    def test_sort_bumps_universe_level(self):
        """
        ``Sort(l)``'s type is ``Sort(l + 1)``.
        """
        elab = Elab(Environment())
        assert elab.infer_type(Sort(LZero())) == Sort(LSucc(LZero()))

    def test_bvar_raises(self):
        """
        A loose ``BVar`` (an unopened binder reference) raises.
        """
        elab = Elab(Environment())
        with pytest.raises(ElabError):
            elab.infer_type(BVar(0))

    def test_fvar_returns_its_declared_type(self):
        """
        A bound FVar's type is looked up from the local context.
        """
        elab = Elab(Environment())
        elab, x_fv = elab.with_local("x", Const("Real", ()))
        assert elab.infer_type(x_fv) == Const("Real", ())

    def test_unbound_fvar_raises(self):
        """
        A FVar not present in the local context raises.
        """
        elab = Elab(Environment())
        with pytest.raises(ElabError):
            elab.infer_type(FVar(FVarId("missing.0")))

    def test_mvar_from_a_different_mctx_raises(self):
        """
        A MVar minted by one Elab isn't declared in another's ``mctx``.
        """
        elab_a = Elab(Environment())
        mv = elab_a.new_mvar("_h", Const("Real", ()))
        elab_b = Elab(Environment())
        with pytest.raises(ElabError):
            elab_b.infer_type(mv)

    def test_unregistered_const_raises(self):
        """
        A ``Const`` naming an unregistered constant raises.
        """
        elab = Elab(Environment())
        with pytest.raises(ElabError):
            elab.infer_type(Const("Undefined", ()))

    def test_registered_const_returns_its_type(self):
        """
        A registered constant's type is accessed fro m evironment.
        """
        env = Environment()
        env.add_constant(ConstantInfo("pi", (), Const("Real", ()), None))
        elab = Elab(env)
        assert elab.infer_type(Const("pi", ())) == Const("Real", ())

    def test_app_instantiates_pi_body_with_argument(self):
        """
        An application's type is the Pi's body, with argument substituted.
        """
        env = Environment()
        real = Const("Real", ())
        env.add_constant(
            ConstantInfo("double", (), ForallE("x", real, real), None))
        elab = Elab(env)
        result = elab.infer_type(App(Const("double", ()), Lit(1.0)))
        assert result == real

    def test_lam_infers_forall_type(self):
        """
        A lambda's type is a ``ForallE`` whose codomain is the body's
        inferred type.
        """
        elab = Elab(Environment())
        real = Const("Real", ())
        identity = Lam("x", real, BVar(0), BinderInfo.DEFAULT)
        result = elab.infer_type(identity)
        assert isinstance(result, ForallE)
        assert result.binder_type == real
        assert result.body == real

    def test_lete_reduces_before_inferring(self):
        """
        A ``LetE``'s type is its body's type after substituting the value.
        """
        elab = Elab(Environment())
        let_expr = LetE("x", Const("Real", ()), Lit(1.0), BVar(0))
        assert elab.infer_type(let_expr) == Const("Real", ())

    def test_mdata_infers(self):
        """
        ``MData`` is transparent to type inference.
        """
        elab = Elab(Environment())
        assert elab.infer_type(MData((("line", 1), ),
                                     Lit(1.0))) == Const("Real", ())

    def test_proj_on_unregistered_struct_raises(self):
        """
        A ``Proj`` on a struct type not registered in the environment
        raises.
        """
        elab = Elab(Environment())
        with pytest.raises(ElabError):
            elab.infer_type(Proj("Ray", 0, Const("ray", ())))

    # tests Elab.check emthod
    def test_matching_type(self):
        """
        A well typed expr against its inferred type is silent.
        """
        elab = Elab(Environment())
        assert elab.check(Lit(1.0), Const("Real", ())) is None

        # a type mismatch shoud raise an error
        elab = Elab(Environment())
        with pytest.raises(ElabError):
            elab.check(Lit(1.0), Const("Nat", ()))

    # tests Elab.elaborate() emthod
    def test_elaborates_function_signature_and_body(self):
        """
        A single parameter identity function's Pi-type and body are
        elaborated and verified wit kernel.
        """
        elab = Elab(Environment())
        func_def = {
            "params": [("x", "ℝ")],
            "return_type": "ℝ",
            "body": ("var", "x"),
            "statements": []
        }
        result = elab.elaborate({
            "functions": {
                "id_real": func_def
            },
            "classes": {},
            "program": []
        })
        assert result["errors"] == []
        pi = result["functions"]["id_real"]
        assert isinstance(pi, ForallE)
        assert pi.binder_name == "x"
        assert pi.binder_type == Const("Real", ())
        assert pi.body == Const("Real", ())
        assert "id_real" in result["resolved_bodies"]

    # tests save and restore methods
    def test_restore_undoes_a_solved_mvar(self):
        """
        Restoring an earlier snapshot undoes an mvar solved after it.
        """
        elab = Elab(Environment())
        mv = elab.new_mvar("_h", Const("Real", ()))
        snap = elab.save()
        assert elab.unify(mv, Lit(1.0)) is True
        assert elab.state.mctx.instantiate_mvars(mv) == Lit(1.0)
        elab.restore(snap)
        assert elab.state.mctx.instantiate_mvars(mv) == mv
