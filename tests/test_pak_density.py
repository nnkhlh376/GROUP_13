"""Numerical and integration tests for PAk, with no reference package imports."""

from dataclasses import fields
from decimal import Decimal, localcontext
import math

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2

from src import density
from src.density import DensityResult, NeighborGraph, compute_neighbors, knn_density, pak_density


def log_shells(shells):
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(shells, dtype=np.float64))


def decimal_oracle(log_v, *, split=True, precision=50, digits=42):
    """O1 bisects the split balance. O2 bisects the original normalized score."""
    k = len(log_v)
    with localcontext() as ctx:
        ctx.prec = precision
        center = Decimal(k + 1) / 2
        pairs = [(Decimal(l), Decimal.from_float(float(v)))
                 for l, v in enumerate(log_v, 1) if np.isfinite(v)]
        if split:
            plus = [(l, v + (l - center).ln()) for l, v in pairs if l > center]
            minus = [(l, v + (center - l).ln()) for l, v in pairs if l < center]

            def score(a):
                return sum((v + l * a).exp() for l, v in plus) - sum((v + l * a).exp() for l, v in minus)
        else:
            def score(a):
                weights = [(l, (v + a * l).exp()) for l, v in pairs]
                return sum(l * w for l, w in weights) / sum(w for _, w in weights) - center

        lo, hi = Decimal(-1), Decimal(1)
        while score(lo) > 0:
            lo *= 2
        while score(hi) < 0:
            hi *= 2
        limit = Decimal(10) ** -digits
        while hi - lo > limit:
            mid = (lo + hi) / 2
            h = score(mid)
            if h == 0:
                lo = hi = mid
            elif h < 0:
                lo = mid
            else:
                hi = mid
        a = (lo + hi) / 2
        return Decimal(k).ln() - sum((v + a * l).exp() for l, v in pairs).ln(), a


FIXTURES = [
    ("H4", [1, 1, 1, 2, 2, 2], 0.26401898929968703, -0.1783681717212548),
    ("H5", [1, 0, 1, 1], 0.5589683946403615, -0.10499400058619165),
    ("N1", [1, 1, 1, 0, 0, 1e-12], -24.412886191271237, 8.674032041054344),
    ("N2", [1, 0, 0, 0, 0, 1e-6], -1.6644898229247451, 2.763102111592855),
    ("N3", [1, 0, 0, 0, 1e-3, 0, 0], -1.441976103977139, 2.0015918919125615),
    ("E1", [1e-300, 2e-300, 3e-300, 4e-300, 5e-300], 690.9764984855194, -0.38895491862378256),
    ("E2", [1e-200, 1, 1e200, 1, 1], -457.64872781140174, -0.41961762499109790),
    ("CS1-20", [1e-20, 1, 1e20, 1, 1], -43.18341107247352, -0.41961762499109790),
    ("CS1-100", [1e-100, 1, 1e100, 1, 1], -227.39021851199717, -0.41961762499109790),
    ("CS1-300", [1e-300, 1, 1e300, 1, 1], -687.90723711080631, -0.41961762499109790),
    ("CS2-even", [1, 1, 1e200, 1, 1, 1], -917.81516137275007, 152.96919356212501),
    ("CS2-odd", [1, 1e200, 1, 1, 1], -765.86229340664933, 153.27462380608306),
    ("CS3-even", [1, 1, 1e200, 1e200, 1, 1], -459.41840631014103, 0),
    ("CS3-odd", [1e-100, 1, 1, 1e150, 1, 1, 1e-100], -343.44185380005154, 0),
    ("CS4-101", [1] * 50 + [1e250] + [1] * 50, -571.03115273167016, 0),
    ("CS4-1000", [1] * 499 + [1e280] * 2 + [1] * 499, -638.5092179399106, 0),
]


def check_diagnostics(log_v, fit, oracle_value):
    k = len(log_v)
    ranks = np.arange(1, k + 1, dtype=float)
    center = ranks.mean()
    positive = (ranks > center) & np.isfinite(log_v)
    negative = (ranks < center) & np.isfinite(log_v)
    terms = (log_v - np.max(log_v)) + fit.a * ranks
    p = logsumexp(terms[positive], b=ranks[positive] - center)
    n = logsumexp(terms[negative], b=center - ranks[negative])
    assert fit.h == pytest.approx(p - n, abs=fit.tau)
    assert fit.tau == pytest.approx(1e-13 + 16 * np.finfo(float).eps * (abs(p) + abs(n) + 1), rel=1e-12)
    assert abs(fit.h) <= fit.tau
    s_min = ranks[positive].min() - ranks[negative].max()
    assert fit.err_bound == pytest.approx(ranks[np.isfinite(log_v)].max() * (abs(fit.h) + fit.tau) / s_min)
    weights = np.exp(log_v + fit.log_rho + fit.a * ranks)
    grad = max(abs(weights.sum() / k - 1), abs(np.dot(ranks, weights) / ranks.sum() - 1))
    assert fit.grad_resid == pytest.approx(grad, abs=1e-12)
    assert np.isfinite(fit.grad_resid) and fit.grad_resid <= 1e-8
    assert abs(Decimal.from_float(float(fit.log_rho)) - oracle_value) <= Decimal.from_float(float(fit.err_bound))


@pytest.mark.parametrize("name,shells,rho,a", FIXTURES, ids=[row[0] for row in FIXTURES])
def test_solver_fixtures(name, shells, rho, a):
    log_v = log_shells(shells)
    fit = density._fit_pak_point(log_v)
    assert fit.log_rho == pytest.approx(rho, abs=1e-10, rel=0)
    assert fit.a == pytest.approx(a, abs=1e-10, rel=0)
    oracle = decimal_oracle(log_v)
    check_diagnostics(log_v, fit, oracle[0])
    assert fit.a == pytest.approx(float(oracle[1]), abs=1e-9, rel=0)
    if name != "CS4-1000":
        finite = log_v[np.isfinite(log_v)]
        dps = math.ceil(float(np.ptp(finite) / math.log(10))) + 80
        original = decimal_oracle(log_v, split=False, precision=dps)
        assert max(abs(x - y) for x, y in zip(oracle, original)) <= Decimal("1e-30")
    if name == "E2" or name.startswith("CS1"):
        ranks = np.arange(1., 6.)
        assert abs(np.dot(ranks, np.exp(log_v - logsumexp(log_v))) - 3) <= 3e-12
        assert math.log(3 / (1 + 2 * shells[0])) > 1
        assert fit.a != 0
    if name.startswith(("CS3", "CS4")):
        assert fit.a == fit.h == fit.n_iter == 0


def test_original_oracle_requires_precision_for_e2():
    log_v = log_shells(FIXTURES[6][1])
    slope = decimal_oracle(log_v)[1]
    for precision in (60, 150):
        assert abs(decimal_oracle(log_v, split=False, precision=precision)[1] - slope) > Decimal("0.1")
    accurate = decimal_oracle(log_v, split=False, precision=480)
    assert abs(accurate[1] - slope) <= Decimal("1e-30")


def test_random_oracle_and_iteration_distribution(record_property):
    rng = np.random.default_rng(94173)
    iterations = []
    for trial in range(304):
        k = int(rng.integers(3, 61)) if trial < 300 else (100, 257, 701, 1000)[trial - 300]
        log_v = rng.uniform(-rng.uniform(1, 700), 0, k)
        log_v[1:-1][rng.random(k - 2) < .10] = -np.inf
        fit = density._fit_pak_point(log_v)
        expected, a = decimal_oracle(log_v, digits=19)
        assert fit.log_rho == pytest.approx(float(expected), abs=1e-9, rel=0)
        assert fit.a == pytest.approx(float(a), abs=1e-9, rel=0)
        check_diagnostics(log_v, fit, expected)
        iterations.append(fit.n_iter)
    assert max(iterations) < 100
    record_property("pak_iterations_histogram", np.bincount(iterations).tolist())


@pytest.mark.parametrize("radii,d,a,rho", [
    (np.sqrt(np.arange(1, 11)), 2, 0, -math.log(math.pi)),
    (np.cumsum(.5 * np.exp(-.2 * np.arange(1, 9))) / 2, 1, .2, math.log(2)),
    (np.arange(1, 6), 1, 0, -math.log(2)),
    (np.arange(1, 13)**(2/3), 1.5, 0, -(0.75 * math.log(math.pi) - gammaln(1.75))),
])
def test_closed_form_solutions(radii, d, a, rho):
    fit = density._fit_pak_point(density._log_shell_volumes(radii, d, density._log_unit_ball_volume(d)))
    assert fit.log_rho == pytest.approx(rho, abs=1e-12)
    assert fit.a == pytest.approx(a, abs=1e-12)


@pytest.mark.parametrize("shells", [[1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0]])
def test_no_finite_fit(shells):
    with pytest.raises(ValueError, match="No finite"):
        density._fit_pak_point(log_shells(shells))


def test_fisher_and_derivatives():
    rng = np.random.default_rng(39)
    for k in (3, 4, 10, 100, 1000):
        ranks = np.arange(1, k + 1, dtype=float)
        fisher = np.array([[k, -ranks.sum()], [-ranks.sum(), ranks @ ranks]])
        np.testing.assert_allclose(np.linalg.inv(fisher), [[(4*k+2)/(k*(k-1)), 6/(k*(k-1))],
                                                          [6/(k*(k-1)), 12/(k*(k*k-1))]], rtol=1e-12)
    ranks = np.arange(1., 8.)
    for _ in range(100):
        shells = rng.lognormal(size=ranks.size)
        params = rng.uniform(-.5, .5, 2)

        def likelihood(x):
            log_rate = -x[0] + x[1] * ranks
            return np.sum(log_rate - shells * np.exp(log_rate))

        def gradient(x):
            w = shells * np.exp(-x[0] + x[1] * ranks)
            return np.array([w.sum() - len(ranks), ranks.sum() - ranks @ w])

        w = shells * np.exp(-params[0] + params[1] * ranks)
        hessian = np.array([[-w.sum(), w @ ranks], [w @ ranks, -w @ ranks**2]])
        step = np.eye(2) * 1e-6
        g_num = [(likelihood(params + s) - likelihood(params - s)) / 2e-6 for s in step]
        h_num = np.column_stack([(gradient(params + s) - gradient(params - s)) / 2e-6 for s in step])
        np.testing.assert_allclose(gradient(params), g_num, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(hessian, h_num, rtol=1e-5)
        assert hessian[0, 1] > 0 > hessian[1, 1]
        assert np.all(np.linalg.eigvalsh(hessian) < 0)


def test_solver_failure_paths_and_bisection(monkeypatch):
    cs2 = log_shells(FIXTURES[10][1])
    e2 = log_shells(FIXTURES[6][1])
    with pytest.raises(RuntimeError, match=r"iteration budget.*point 9.*k_hat=6.*tau=.*bracket"):
        density._fit_pak_point(cs2, point=9, max_iter=1)
    dot = np.dot

    def disable_newton(a, b):
        # Both split moments have rank vectors first. The gradient uses the full vector.
        return np.nan if len(a) < 5 else dot(a, b)

    with monkeypatch.context() as patch:
        patch.setattr(density.np, "dot", disable_newton)
        for log_v, fixture in ((cs2, FIXTURES[10]), (e2, FIXTURES[6])):
            fit = density._fit_pak_point(log_v)
            assert fit.log_rho == pytest.approx(fixture[2], abs=1e-10, rel=0)
            assert fit.a == pytest.approx(fixture[3], abs=1e-10, rel=0)
            assert fit.n_iter > 10
    with monkeypatch.context() as patch:
        patch.setattr(density, "logsumexp", lambda _: np.inf)
        with pytest.raises(RuntimeError, match="non-finite P/N"):
            density._fit_pak_point(e2)
    with monkeypatch.context() as patch:
        patch.setattr(density, "_scaled_pak_gradient", lambda *args: np.array([0, np.nan]))
        with pytest.raises(RuntimeError, match="gradient inconsistency"):
            density._fit_pak_point(e2)
    for bad in (np.nan, np.inf):
        corrupted = e2.copy()
        corrupted[0] = bad
        with pytest.raises(RuntimeError, match="Log shell volumes non-finite"):
            density._fit_pak_point(corrupted)


@pytest.mark.parametrize("path,scores", [
    ("initial", [0, 0]),
    ("endpoint", [1, 0, 0]),
    ("newton", [1, -1, 1, 1, 0, 0]),
    ("collapse", [1, -1, 1, 1, 0, 0]),
])
@pytest.mark.parametrize("finalize_fails", [False, True])
def test_every_solver_exit_recomputes_residual(monkeypatch, path, scores, finalize_fails):
    # Control just the split log-sums. The final likelihood and gradient have separate tests.
    if path == "collapse":
        monkeypatch.setattr(density, "_EPS", .01)
    calls = iter(v for h in [*scores[:-1], 1 if finalize_fails else scores[-1]] for v in (h, 0))
    real_lse = density.logsumexp

    def fake_lse(values):
        return next(calls) if values.size < 3 else real_lse(values)

    monkeypatch.setattr(density, "logsumexp", fake_lse)
    monkeypatch.setattr(density, "_scaled_pak_gradient", lambda *args: np.zeros(2))
    log_v = log_shells([1, 1, 1])
    if finalize_fails:
        with pytest.raises(RuntimeError, match="residual"):
            density._fit_pak_point(log_v)
    else:
        fit = density._fit_pak_point(log_v)
        assert fit.h == 0 and fit.n_iter == (0 if path in ("initial", "endpoint") else 1 + (path == "newton"))


@pytest.mark.parametrize("scores,reason,collapse", [
    ([(1, 0), (2, 0), (3, 0)], "invalid bracket", False),
    ([(1, 0), (0, 1), (1, 0), (1, 0), (1, 0)], "collapsed bracket", True),
    ([(0, 0), (1e308, 1e308)], "residual", False),
    ([(0, 0), (1e308, -1e308)], "residual", False),
    ([(0, 0), (0, 0), (np.inf, 0)], "non-finite result", False),
])
def test_solver_rejects_invalid_brackets_residuals_and_results(monkeypatch, scores, reason, collapse):
    if collapse:
        monkeypatch.setattr(density, "_EPS", .01)
    values = iter(v for pair in scores for v in pair)
    monkeypatch.setattr(density, "logsumexp", lambda _: np.float64(next(values)))
    with np.errstate(over="ignore"), pytest.raises(RuntimeError, match=reason):
        density._fit_pak_point(log_shells([1, 1, 1]), point=12)


def test_translation_of_log_shells():
    logs = log_shells([.1, 2, 3, 4, 5, 6, 7])
    original = density._fit_pak_point(logs)
    for shift in (-700, 700):
        moved = density._fit_pak_point(logs + shift)
        assert moved.a == pytest.approx(original.a, abs=1e-12)
        assert moved.log_rho == pytest.approx(original.log_rho - shift, rel=1e-12)


def test_lrt_selection_indexing_boundaries_and_censoring(monkeypatch):
    radii = np.tile(np.arange(1., 11.), (12, 1))
    radii[6:] *= 100
    indices = (np.arange(12)[:, None] + np.arange(1, 11)) % 12
    select = density._select_k_hat
    assert select(radii, indices, 1, 23.928)[0] == 5
    assert np.all(select(radii[:1].repeat(12, axis=0), indices, 1, 23.928) == 10)
    indices[0] = [1, 7, 8, 2, 3, 4, 5, 9, 10, 6]
    radii[7:11] = radii[0]
    assert select(radii, indices, 1, 23.928)[0] == 9
    indices[0, 3], indices[0, -1] = indices[0, -1], indices[0, 3]
    assert select(radii, indices, 2, 23.928)[0] == 3
    threshold = 23.928
    for stat, expected in ((threshold, 3), (np.nextafter(threshold, 0), 4), (np.nextafter(threshold, np.inf), 3)):
        monkeypatch.setattr(density, "_lrt_statistic", lambda *args: np.full(12, stat))
        assert np.all(select(radii[:, :4], indices[:, :4], 1, threshold) == expected)
    assert .99e-6 <= chi2.sf(threshold, 1) <= 1.01e-6
    assert chi2.isf(1e-6, 1) == pytest.approx(23.928126976934827, rel=1e-9)


def decimal_lrt(ri, rj, k, d):
    with localcontext() as ctx:
        ctx.prec = 75
        r = Decimal(float(ri))
        s = Decimal(float(rj))
        t = d * (r / s).ln() / 2
        return float(4 * (k - 1) * ((t.exp() + (-t).exp()) / 2).ln())


@pytest.mark.parametrize("k,d", [(4, 2), (1000, 2), (4, 50), (1000, 50)])
def test_lrt_near_equal_and_extreme_radii(k, d):
    base = 1e-5
    nearby = [np.nextafter(base, np.inf), *(base * (1 + g) for g in (1e-15, 1e-12, 1e-8))]
    smallest = np.nextafter(0., 1.)
    pairs = [(base, base), *((base, b) for b in nearby), (1e300, 1e-300),
             (1e-200, 3e-200), (4 * smallest, 8 * smallest)]
    r, s = np.array(pairs).T
    result = density._lrt_statistic(r, s, k, d)
    np.testing.assert_allclose(result, [decimal_lrt(a, b, k, d) for a, b in pairs], rtol=1e-14)
    np.testing.assert_array_equal(result, density._lrt_statistic(s, r, k, d))
    assert result[0] == 0 and not np.signbit(result[0])
    assert np.all(np.diff(result[:5]) > 0)
    assert density._lrt_statistic(np.array([1.]), np.array([2.]), 4, 2)[0] == pytest.approx(12 * math.log(1.25))


def test_logcosh_and_log1mexp_branches():
    x = np.array([0, 1e-12, 1e-8, 1e-4, 1 - 2**-52, 1, 1 + 2**-52, 20, 400])
    with localcontext() as ctx:
        ctx.prec = 80
        expected = [float(((Decimal(float(y)).exp() + Decimal(float(-y)).exp()) / 2).ln()) for y in x]
    np.testing.assert_allclose(density._logcosh(x), expected, rtol=2e-16)
    x = np.array([np.nextafter(0., 1.), 1e-300, 1e-20, 1e-8, np.nextafter(math.log(2), 0),
                  math.log(2), np.nextafter(math.log(2), np.inf), 1, 40, 800])
    with localcontext() as ctx:
        ctx.prec = 420
        expected = [float((1 - Decimal(float(-y)).exp()).ln()) for y in x]
    actual = density._log1mexp(x)
    np.testing.assert_allclose(actual[:8], expected[:8], rtol=4e-16)
    np.testing.assert_allclose(actual[8:], expected[8:], atol=1e-16, rtol=0)
    assert actual[-1] == 0 and np.signbit(actual[-1])


def test_shell_volumes_near_ties_and_telescoping():
    base = 1e-5
    radii = np.array([base, base, np.nextafter(base, np.inf), *(base * (1 + g)
                                                             for g in (1e-15, 1e-14, 1e-12, 1e-8, 1e-3))])
    shells = density._log_shell_volumes(radii, 2, math.log(math.pi))
    assert shells[1] == -np.inf
    with localcontext() as ctx:
        ctx.prec = 60
        expected = [math.log(math.pi) + float((Decimal(float(b))**2 - Decimal(float(a))**2).ln())
                    for a, b in zip(radii[1:], radii[2:])]
    np.testing.assert_allclose(shells[2:], expected, atol=1e-14, rtol=0)
    for k, r in enumerate(radii, 1):
        assert logsumexp(shells[:k]) == pytest.approx(math.log(math.pi) + 2 * math.log(r), rel=1e-13)
    assert np.isfinite(density._log_shell_volumes(radii, np.nextafter(0., 1.), 0)[2])


@pytest.fixture
def uniform():
    return np.random.default_rng(1103).random((64, 2))


def test_result_contract_and_graph_reuse(uniform, monkeypatch):
    graph = compute_neighbors(uniform, 25)
    prefix = NeighborGraph(graph.distances[:, :20], graph.indices[:, :20])
    independent = pak_density(uniform, k_max=20)
    supplied = pak_density(uniform, k_max=20, neighbors=graph)
    sliced = pak_density(uniform, k_max=20, neighbors=prefix)
    assert supplied.neighbors is graph
    assert [field.name for field in fields(DensityResult)] == [
        "log_rho", "log_rho_err", "k_hat", "neighbors", "intrinsic_dim", "method"]
    assert supplied.method == "pak" and type(supplied.intrinsic_dim) is float
    assert np.all(graph.indices != np.arange(len(uniform))[:, None])
    assert supplied.k_hat.dtype == np.dtype(int)
    assert np.all((3 <= supplied.k_hat) & (supplied.k_hat <= 20))
    for default in (independent, sliced, pak_density(uniform, k_max=20)):
        for name in ("log_rho", "log_rho_err", "k_hat"):
            np.testing.assert_array_equal(getattr(default, name), getattr(supplied, name))
    for x in (supplied.log_rho, supplied.log_rho_err):
        assert x.shape == (len(uniform),) and x.dtype == np.float64
    k = supplied.k_hat
    np.testing.assert_array_equal(supplied.log_rho_err, np.sqrt((4*k+2)/((k-1)*k)))
    monkeypatch.setattr(density, "compute_neighbors", lambda *_: pytest.fail("graph rebuilt"))
    pak_density(uniform, k_max=20, neighbors=graph)
    with pytest.raises(ValueError, match="intrinsic_dim"):
        pak_density(uniform, k_max=20, intrinsic_dim=True)


def test_default_k_max_and_sample_count_boundary():
    X = np.random.default_rng(1103).random((1001, 2))
    with pytest.raises(ValueError, match=r"k_max.*1000.*N=1000"):
        pak_density(X[:1000], intrinsic_dim=2)

    default = pak_density(X, intrinsic_dim=2)
    explicit = pak_density(X, intrinsic_dim=2, k_max=1000, neighbors=default.neighbors)
    assert default.neighbors.k_max == 1000
    np.testing.assert_array_equal(default.k_hat, explicit.k_hat)
    np.testing.assert_array_equal(default.log_rho, explicit.log_rho)
    np.testing.assert_array_equal(default.log_rho_err, explicit.log_rho_err)


def test_coordinates_with_closed_form_estimates():
    x = np.arange(41.)[:, None] ** (2/3)
    assert pak_density(x, 1.5, 20).log_rho[0] == pytest.approx(-0.9429485354075358, abs=1e-10)
    ranks = np.arange(61.)
    theta = ranks * 2.399963
    x = np.sqrt(ranks)[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
    fit = pak_density(x, 2, 30)
    fixed = knn_density(x, fit.k_hat[0], 2, fit.neighbors)
    assert fit.log_rho[0] == pytest.approx(-math.log(math.pi), abs=1e-10)
    assert fit.log_rho[0] == pytest.approx(fixed.log_rho[0], abs=1e-10)


@pytest.mark.parametrize("scale", [10., 1e-150, 1e150])
def test_scale_and_fractional_dimension(uniform, scale):
    base, scaled = pak_density(uniform, 2, 20), pak_density(uniform * scale, 2, 20)
    np.testing.assert_array_equal(base.k_hat, scaled.k_hat)
    np.testing.assert_allclose(scaled.log_rho, base.log_rho - 2 * math.log(scale), atol=1e-10, rtol=0)
    x = np.column_stack((uniform, uniform[:, 0]**2))
    assert np.isfinite(pak_density(x, 50, 20).log_rho).all()


def test_motion_and_permutation_invariance(uniform):
    original = pak_density(uniform, 2, 20)
    permutation = np.random.default_rng(9).permutation(len(uniform))
    rotated = uniform @ np.array([[.6, -.8], [.8, .6]]) + [2, -5]
    moved = pak_density(rotated[permutation], 2, 20)
    np.testing.assert_array_equal(moved.k_hat, original.k_hat[permutation])
    np.testing.assert_allclose(moved.log_rho, original.log_rho[permutation], atol=1e-9, rtol=0)


def test_duplicate_and_no_finite_mle_errors(uniform):
    with pytest.raises(ValueError, match=r"2 points have duplicates"):
        pak_density(np.vstack([uniform, uniform[0]]), 2, 20)
    X = np.vstack(([0, 0], [[1, 0], [-1, 0], [0, 1], [0, -1]]))
    with pytest.raises(ValueError, match=r"1 points \(first index 0\).*tied outer"):
        pak_density(X, 2, 4)


def test_exact_and_near_ties():
    rng = np.random.default_rng(77)
    x = np.rint(rng.uniform(-800, 800, size=(200, 2))) / 1024
    offsets = np.array([1 / 512, 0])
    x = np.vstack((x, x[:10] + offsets, x[:10] - offsets))
    perturbed = x.copy()
    perturbed[200, 0] = np.nextafter(perturbed[200, 0], np.inf)
    a, b = pak_density(x, 2, 20), pak_density(perturbed, 2, 20)
    assert np.any(np.diff(a.neighbors.distances[:10], axis=1) == 0)
    np.testing.assert_allclose(a.log_rho, b.log_rho, atol=1e-6, rtol=0)
    assert not np.array_equal(a.log_rho, b.log_rho)


def test_geometric_minimum_and_censoring():
    sparse = np.arange(5.) * 100
    X = np.r_[np.arange(12.) / 100, sparse[1:] + 1].reshape(-1, 1)
    result = pak_density(X, 1, 4, D_thr=1)
    assert 3 in result.k_hat and 4 in result.k_hat
    assert result.log_rho_err[result.k_hat == 3][0] == pytest.approx(math.sqrt(14/6), abs=1e-15)


@pytest.mark.parametrize("key,value", [
    ("k_max", 3), ("k_max", 64), ("k_max", 2.5), ("k_max", True),
    ("D_thr", 0), ("D_thr", -1), ("D_thr", np.nan), ("D_thr", True), ("D_thr", np.inf),
    ("intrinsic_dim", 0), ("intrinsic_dim", -1), ("intrinsic_dim", np.nan),
    ("intrinsic_dim", np.inf), ("intrinsic_dim", True),
    ("X", [[np.nan, 0]]), ("X", [[np.inf, 0]]), ("X", [1, 2]), ("X", []),
])
def test_invalid_arguments(uniform, key, value):
    kwargs = {"X": uniform, "k_max": 20, "intrinsic_dim": 2}
    kwargs[key] = value
    with pytest.raises(ValueError):
        pak_density(**kwargs)


@pytest.mark.parametrize("kind", ["shape", "duplicate", "self", "unsorted", "rows", "few", "nan", "range"])
def test_invalid_graph(uniform, kind):
    graph = compute_neighbors(uniform, 20)
    d, i = graph.distances.copy(), graph.indices.copy()
    if kind == "shape":
        d = d.ravel()
    elif kind == "duplicate":
        i[0, 0] = i[0, 1]
    elif kind == "self":
        i[0, 0] = 0
    elif kind == "unsorted":
        d[0, 0] = d[0, -1]
    elif kind == "rows":
        d, i = d[:-1], i[:-1]
    elif kind == "few":
        d, i = d[:, :-1], i[:, :-1]
    elif kind == "nan":
        d[0, 0] = np.nan
    elif kind == "range":
        i[0, 0] = len(uniform)
    with pytest.raises(ValueError, match="neighbors"):
        pak_density(uniform, 2, 20, neighbors=NeighborGraph(d, i))


def test_statistical_calibration(record_property):
    rng = np.random.default_rng(12345)
    X = rng.standard_normal((5000, 2))
    result = pak_density(X, 2, 200)
    error = result.log_rho - (math.log(len(X) / (2 * math.pi)) - .5 * np.sum(X**2, axis=1))
    z = error / result.log_rho_err
    assert abs(z.mean()) <= .1
    assert .8 <= z.std() <= 1.2
    assert np.mean(np.abs(z) > 3) <= .01
    assert np.median(np.abs(error)) <= .15
    record_property("gaussian_mean_z", float(z.mean()))
    record_property("gaussian_sd_z", float(z.std()))
    record_property("gaussian_fraction_abs_z_over_3", float(np.mean(np.abs(z) > 3)))
    record_property("gaussian_median_absolute_error", float(np.median(np.abs(error))))
    uniform = pak_density(rng.random((5000, 2)), 2, 200)
    record_property("uniform_fraction_censored", float(np.mean(uniform.k_hat == 200)))
