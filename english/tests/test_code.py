"""Tests of the book's code. Run with: python -m pytest tests"""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from parallel_analysis import parallel_analysis
from auc import auc
from autocorrelation import autocorrelation
from dependence import dependence
from direction import barycenter, layer_crossings, direction_levels
from missing import missing
from splat import splat
from cluster_names import cluster_names
from shapley import shapley
from velocity import velocity
from bisection import bisection
from layered_tree import layered_tree
from bradley import bradley
from active_cells import active_cells, pyramid
from classifier import classifier
from cielab import cielab, srgb
from composite import composite
from components import components as principal
from affinities import affinities
from anisotropy import anisotropy
from compress import compress, decompress
from critical_points import critical_points
from crossings import crossings
from cube import cube, brush
from cubic import cubic
from degenerate_points import degenerate_points, direction
from spectral import spectral
from spectrogram import spectrogram
from graph_stress import graph_stress
from structure_tensor import structure_tensor
from lineup import lineup
from stream import stream
from forces import forces
from ftle import ftle
from dredge import apply_filter, dredge
from geodesics import geodesics
from ray_gradient import ray_gradient
from poincare_index import poincare_index
from calibration import calibration
from quantile_distance import quantile_distance
from histogram import histogram
from bin_width import bin_width
from kernel_density import kernel_density
from alignment import alignment
from exponential import exponential
from moving_average import moving_average
from thin_series import thin_series
from classes import classes
from map_scales import map_scales
from moran import moran_null, moran
from andrews import andrews
from best_order import best_order
from axis_orders import axis_orders
from seriation import seriation
from swaps import swaps
from nice_ticks import nice_ticks
from clusters import clusters
from place_labels import place_labels
from guttman import stress, guttman
from integrate import integrate
from kriging import kriging
from loops import loops
from kmeans import kmeans
from fisheye import fisheye
from lic import lic
from mesh import vertex_type, neighbors
from marching_cubes import TABLE, marching_cubes
from marching_squares import links, marching_squares
from marching_tetrahedra import marching_tetrahedra
from mesh_measures import mesh_measures
from blend import blend
from multilinear import multilinear
from levels import levels
from occupancy import occupancy
from order import observed_order
from palette import palette
from persistence import persistence
from positions import positions
from preintegrate import preintegrate
from procrustes import procrustes
from project import project
from squarified import slices, squarified
from permutation_test import permutation_test
from sparse_weights import sparse_weights
from tfidf import tfidf
from upper_hull import upper_hull
from roc import roc
from tutte import tutte
from ultrametric import ultrametric
from word_vectors import word_vectors
from williams import williams
from quality import quality
from rk4 import rk4
from random_projection import random_projection
from tsne import gradient, tsne
from umap import umap
from shared_neighbors import shared_neighbors
from seed_streamlines import seed_streamlines
from transport import transport
from uniformize import uniformize
from zbuffer import zbuffer
import check_figure as tf


def noise(n, dim, seed=3):
    f = np.random.default_rng(seed).random((n,) * dim)
    border = np.ones_like(f, bool)
    border[(slice(1, -1),) * dim] = False
    f[border] = 0
    return f


def test_auc_only_sees_the_order():
    g = np.random.default_rng(0)
    s, y = g.random(300), g.integers(0, 2, 300)
    assert auc(s, y) == auc(s**3, y) == pytest.approx(1 - auc(-s, y))
    assert auc(np.zeros(4), np.array([0, 1, 0, 1])) == 0.5


def test_occupancy():
    n, hidden = occupancy(np.array([[.1, .1], [.2, .2], [.9, .1]]), (2, 2))
    assert n.tolist() == [[2, 0], [1, 0]] and hidden == pytest.approx(1 / 3)


def test_check_figure():
    ex = [("a", "b"), ("b", "a"), ("a", "c")]
    assert tf.check_figure(ex, frozenset, lambda t: t) == (0, 1)
    assert tf.check_figure(ex, frozenset, len) == (2, 0)


def test_classifier_between_zero_and_one():
    X = np.array([[0., 0.], [1., 0.]])
    p = classifier(X, np.array([0, 1]), np.array([[0., 0.], [.5, 3.], [99., 0.]]))
    assert p[0] < .5 and p[1] == pytest.approx(.5) and p[2] > .5


def test_decider():
    g = np.array([1., -.6, .7, -.8])           # positive saddle: joins
    assert links(g) != links(g, False)
    g = np.array([.1, -.6, .1, -.8])           # negative saddle: separates
    assert links(g) == links(g, False)


@pytest.mark.parametrize("decide", [True, False])
def test_closed_isolines(decide):
    S = marching_squares(noise(20, 2), .5, decide)
    _, counts = np.unique(S.reshape(-1, 2).round(9), axis=0, return_counts=True)
    assert (counts == 2).all()


def test_table():
    assert sum(map(len, TABLE)) == 820 and max(map(len, TABLE)) == 5
    assert {len(q) for k in range(256) for q in loops(k)} == {3, 4, 5, 6, 7}


@pytest.mark.parametrize("method", [marching_cubes, marching_tetrahedra])
def test_no_holes(method):
    P, T = method(noise(9, 3), .5)
    L = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    assert (np.unique(L, axis=0, return_counts=True)[1] == 2).all()


def test_sphere():
    errors = []
    for n in (10, 20):
        x = np.linspace(-1.3, 1.31, n + 1)
        f = 1 - sum(a**2 for a in np.meshgrid(x, x, x, indexing="ij"))
        chi, boundary, area, vol = mesh_measures(*marching_cubes(f, 0))
        h = x[1] - x[0]
        assert chi == 2 and boundary == 0
        errors.append((abs(area * h**2 / (4 * np.pi) - 1), abs(abs(vol) * h**3 / (4 * np.pi / 3) - 1)))
    ratio = np.divide(*errors)
    assert (ratio > 3.5).all() and (ratio < 4.6).all()


def test_pyramid_finds_all_active_cells():
    f = noise(12, 3)
    cells, visits = active_cells(pyramid(f), .9)
    v = np.stack([f[i:i + 11, j:j + 11, k:k + 11] for i, j, k in np.ndindex(2, 2, 2)])
    expected = np.argwhere((v.min(0) <= .9) & (v.max(0) > .9))
    assert sorted(map(tuple, cells)) == sorted(map(tuple, expected))
    P, T = marching_cubes(f, .9)
    Q, U = marching_cubes(f, .9, expected)
    assert len(T) == len(U)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_reconstructions_reproduce_polynomials(d):
    g = np.random.default_rng(d)
    e = np.stack(np.meshgrid(*[np.arange(7.)] * d, indexing="ij"), -1)
    x = g.uniform(1, 5, (50, d))
    a = g.normal(size=d)
    assert multilinear(e @ a, x) == pytest.approx(x @ a)
    assert cubic((e @ a)**2 + 1, x) == pytest.approx((x @ a)**2 + 1)


def test_cubic_overshoot():
    f = np.array([0., 1., 1., 0.])
    assert cubic(f, np.array([[1.5]]))[0] == pytest.approx(9 / 8)


def test_kriging():
    g = np.random.default_rng(0)
    X = g.random((12, 2))
    f = np.sin(3 * X[:, 0]) + X[:, 1]
    p, s = kriging(X, f, X, np.array([.2, .2]), 1e-5)
    assert p == pytest.approx(f, abs=1e-5) and s.max() < 1e-3
    p, s = kriging(X, f, np.array([[50., 50.]]), np.array([.2, .2]))
    assert p[0] == pytest.approx(f.mean()) and s[0] == pytest.approx(f.std())


def test_cielab_white_red_and_back():
    lab = cielab(np.array([[1., 1, 1], [0, 0, 0], [1, 0, 0]]))
    assert np.allclose(lab, [[100, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20]], atol=.05)
    s = np.random.default_rng(0).random((50, 3))
    assert np.allclose(srgb(cielab(s)), s, atol=1e-3)


def test_uniformize_gives_constant_speed():
    t = np.linspace(0, 1, 4000)[:, None]
    c = uniformize(np.hstack([t**3, t**2, t]))
    v = np.linalg.norm(np.diff(cielab(c), axis=0), axis=1)
    assert v.max() / v.min() < 1.02


def test_palette_guarantees_half_the_optimum():
    from itertools import combinations
    g = np.random.default_rng(1).random((12, 3))
    d = np.linalg.norm(g[:, None] - g, axis=-1)
    optimum = max(min(d[i, j] for i, j in combinations(e, 2)) for e in combinations(range(12), 4))
    for k in range(12):
        e, smallest = palette(g, 4, k)
        assert smallest >= optimum / 2
        assert smallest == pytest.approx(min(d[i, j] for i, j in combinations(e, 2)))


def test_project_midpoint():
    q, z = project(np.array([[1., 2, 1], [1, -2, 1]]), (0, -10, 0), (0, 0, 0), 10)
    assert np.allclose(z, [12, 8]) and np.allclose(q, [[10 / 12] * 2, [1.25] * 2])


def test_zbuffer_is_order_independent():
    g = np.random.default_rng(5)
    q, z = g.random((60, 2)) * 50, 1 + g.random(60)
    T = np.arange(60).reshape(-1, 3)
    who, depth = zbuffer(q, z, T, 50, 50)
    o = g.permutation(20)
    who2, depth2 = zbuffer(q, z, T[o], 50, 50)
    assert np.allclose(depth[who >= 0], depth2[who >= 0])
    assert (np.where(who2 >= 0, o[who2], -1) == who).all()


def test_zbuffer_interpolates_inverse_depth():
    q = np.array([[0., 0], [40, 0], [0, 40]])
    P = np.array([1., 4, 2])
    _, depth = zbuffer(q, P, np.array([[0, 1, 2]]), 40, 40)
    assert depth[0, 19] == pytest.approx(1 / (1 - .75 * 19.5 / 40 - .5 * .5 / 40))


def test_composite_is_associative():
    g = np.random.default_rng(0)
    c, a = g.random((4, 3)), g.random(4)
    C, A = composite(c, a)
    C1, A1 = composite(c[:2], a[:2])
    C2, A2 = composite(c[2:], a[2:])
    assert np.allclose(C, C1 + (1 - A1) * C2) and A == pytest.approx(A1 + (1 - A1) * A2)


def test_integrate_homogeneous_medium_is_step_independent():
    for n in (1, 7, 100):
        L, A = integrate(np.full(n, 2.), np.full(n, .6), 1 / n)
        assert A == pytest.approx(1 - np.exp(-2)) and L == pytest.approx(.6 * (1 - np.exp(-2)))


def test_preintegrate_constant_segment_and_mean_opacity():
    v = np.linspace(0, 1, 5)
    L, A = preintegrate(lambda f: 3 * f, lambda f: 0 * f + .5, v, .2)
    m = 1.5 * (v[:, None] + v)
    assert np.allclose(A, 1 - np.exp(-.2 * m)) and np.allclose(L, .5 * A)


def test_ray_gradient_by_differences():
    g = np.random.default_rng(3)
    tau, c, p, B = 3 * g.random(12), g.random(12), .1, .7
    L, dc, dt = ray_gradient(tau, c, p, B)
    L0, A0 = integrate(tau, c, p)
    assert L == pytest.approx(L0 + (1 - A0) * B)
    for k in range(12):
        e = np.zeros(12)
        e[k] = 1e-6
        f = lambda t, q: ray_gradient(t, q, p, B)[0]
        assert dc[k] == pytest.approx((f(tau, c + e) - f(tau, c - e)) / 2e-6, abs=1e-7)
        assert dt[k] == pytest.approx((f(tau + e, c) - f(tau - e, c)) / 2e-6, abs=1e-7)


def test_rk4_factor_on_the_rotation_field():
    X = rk4(lambda x, t: np.array([-x[1], x[0]]), [1., 0], .5, 10)
    assert np.linalg.norm(X[-1]) == pytest.approx((1 - .5**6 / 72 + .5**8 / 576)**5)


def test_lic_horizontal_field():
    r = np.random.default_rng(0).random((200, 60))
    V = np.zeros((200, 60, 2))
    V[..., 0] = 1
    I = lic(V, r, 20)[30:170]
    assert np.allclose(I, lic(-V, r, 20)[30:170])
    along = np.corrcoef(I[1:].ravel(), I[:-1].ravel())[0, 1]
    across = np.corrcoef(I[:, 1:].ravel(), I[:, :-1].ravel())[0, 1]
    assert along > .9 and abs(across) < .1


def test_transport_gaussian():
    x = np.random.default_rng(0).standard_normal((20, 2))
    lp = -(x**2).sum(1) / 2 - np.log(2 * np.pi)
    y, l = transport(lambda z, t: -z / 2, lambda z, t: -np.ones(len(z)), x, lp, 1., 50)
    s2 = np.exp(-1)
    assert np.allclose(l, -(y**2).sum(1) / 2 / s2 - np.log(2 * np.pi * s2), atol=1e-6)


def test_seed_streamlines_respects_the_distance():
    L = seed_streamlines(lambda x: np.stack([1 + 0 * x[:, 0], x[:, 0]], -1), (0, 0), (4, 4), .5, attempts=200)
    d = min(np.linalg.norm(a[:, None] - b, axis=-1).min() for i, a in enumerate(L) for b in L[:i])
    assert len(L) > 3 and d >= .25


def field_z(n=33):
    e = np.linspace(-1.5, 1.5, n) + .01
    x, y = np.meshgrid(e, e, indexing="ij")
    z = x + 1j * y
    w = (z - .7) * (z + .7) * z.conj()
    return e, np.stack([w.real, w.imag], -1)


def test_index_sum_and_noise():
    _, V = field_z()
    I = poincare_index(V)
    assert (I > 0).sum() == 2 and (I < 0).sum() == 1
    assert poincare_index(V + .2 * np.random.default_rng(0).standard_normal(V.shape)).sum() == 1


def test_critical_points_position_and_type():
    e, V = field_z(65)
    P, J = critical_points(V)
    P = e[0] + P * (e[1] - e[0])
    o = P[:, 0].argsort()
    assert np.allclose(P[o], [[-.7, 0], [0, 0], [.7, 0]], atol=.01)
    assert np.sign(np.linalg.det(J[o])).tolist() == [1, -1, 1]


def test_ftle_saddle():
    X, Y = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9), indexing="ij")
    s = ftle(lambda x, t: x * [.7, -.7], X, Y, 0., 2., 100)
    assert np.allclose(s, .7, atol=1e-6)


def test_anisotropy_limits():
    _, fa, w = anisotropy(np.array([np.eye(3), np.diag([1., 0, 0]), np.diag([1., 1, 0])]))
    assert np.allclose(fa, [0, 1, .5**.5]) and np.allclose(w, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def test_blend_determinant():
    g = np.random.default_rng(0)
    A, B = (M @ M.T + .1 * np.eye(3) for M in g.standard_normal((2, 3, 3)))
    det = np.linalg.det
    assert np.isclose(det(blend(A, B, .3)), det(A)**.7 * det(B)**.3)
    assert det(.7 * A + .3 * B) > det(blend(A, B, .3))
    assert np.allclose(blend(A, B, 0.), A) and np.allclose(blend(A, B, 1.), B)


def test_degenerate_points_index():
    e = np.linspace(-1, 1, 20)
    x, y = np.meshgrid(e, e, indexing="ij")
    for s in (1, -1):
        D = np.stack([np.stack([x - .3, s * y], -1), np.stack([s * y, .3 - x], -1)], -2)
        P, k = degenerate_points(D)
        assert k.tolist() == [s / 2] and np.allclose(e[0] + P * (e[1] - e[0]), [[.3, 0]])


def test_structure_tensor_stripes():
    x, y = np.indices((80, 80))
    a = .4
    S = structure_tensor(np.sin(.6 * (x * np.cos(a) + y * np.sin(a))))
    assert abs(direction(S)[40, 40] - a) < .02


def components(f, nbrs, a, b):
    """Components of {f >= b} with some point of {f >= a}, by search."""
    seen, n = set(), 0
    for i in np.nonzero(f >= a)[0]:
        if i in seen:
            continue
        n, stack = n + 1, [i]
        while stack:
            k = stack.pop()
            if k not in seen:
                seen.add(k)
                stack += [j for j in nbrs[k] if f[j] >= b]
    return n


def test_persistence_counts_components():
    f = np.random.default_rng(1).random(15 * 12)
    V = neighbors(15, 12)
    P = persistence(f, V)
    for a, b in ((.9, .7), (.8, .8), (.7, .5), (.95, .3)):
        count = sum(f[m] >= a and f[s] < b for m, s in P) + 1
        assert count == components(f, V, a, b)


def test_persistence_stability_and_clusters():
    g = np.random.default_rng(2)
    f = g.random(400)
    V = neighbors(20, 20)
    p = np.array([f[m] - f[s] for m, s in persistence(f, V)])
    for tau in (.2, .4, .6):
        assert len(set(clusters(f, V, tau))) == (p >= tau).sum() + 1
    h = f + g.uniform(-.05, .05, 400)
    q = np.array([h[m] - h[s] for m, s in persistence(h, V)])
    assert (q > .4).sum() <= (p > .3).sum() and (p > .4).sum() <= (q > .3).sum()


def test_vertex_type_euler_sum():
    f = np.random.default_rng(3).random((12, 12))
    f[[0, -1]] = f[:, [0, -1]] = -1.
    assert vertex_type(f, 12, 12).sum() == 1


def test_levels_mean():
    f = np.random.default_rng(0).random((16, 8, 8))
    N = levels(f)
    assert [n.shape for n in N] == [(16, 8, 8), (8, 4, 4), (4, 2, 2), (2, 1, 1)]
    assert np.allclose([n.mean() for n in N], f.mean())


def test_compress_maximum_error():
    f = np.cumsum(np.random.default_rng(0).standard_normal((9, 10, 11)), 0)
    for eps in (.001, .1, 1.):
        g = decompress(compress(f, eps), f.shape, eps)
        assert abs(g - f).max() <= eps * (1 + 1e-9)
    assert len(compress(f, 1.)) < len(compress(f, .001))


def test_observed_order():
    h = .1 / 2.**np.arange(4)
    p, x, e = observed_order(3 + 5 * h**2)
    assert np.allclose(p, 2) and np.allclose(x, 3) and np.isclose(e[-1], 5 * h[-1]**2)


def test_components_optimal_projection():
    g = np.random.default_rng(0)
    X = g.standard_normal((50, 6)) @ g.standard_normal((6, 6)) + 3
    Y, V, l = principal(X, 2)
    Z = X - X.mean(0)
    assert np.allclose(Y.var(0, ddof=1), l[:2]) and np.allclose(V.T @ V, np.eye(2))
    assert np.isclose(((Z - Y @ V.T)**2).sum(), 49 * l[2:].sum())
    for _ in range(50):
        W = np.linalg.qr(g.standard_normal((6, 2)))[0]
        assert (Z @ W).var(0, ddof=1).sum() <= l[:2].sum() + 1e-9


def test_positions_duality_and_star():
    X = np.random.default_rng(1).standard_normal((20, 3)) * [3, 2, 1]
    D = np.linalg.norm(X[:, None] - X, axis=-1)
    Y, a = positions(D, 3)
    assert np.allclose(np.linalg.norm(Y[:, None] - Y, axis=-1), D)
    P, _, l = principal(X, 3)
    assert np.allclose(abs(Y), abs(P)) and np.allclose(a[:3], 19 * l)
    E = 2. * (1 - np.eye(4))
    E[0, 1:] = E[1:, 0] = 1
    assert np.allclose(positions(E, 2)[1], [2, 2, 0, -.25])


def test_procrustes_recovers():
    g = np.random.default_rng(2)
    Z = g.standard_normal((15, 2))
    Q = np.linalg.qr(g.standard_normal((2, 2)))[0]
    assert np.allclose(procrustes(Z @ Q + 5, Z), Z)


def test_parallel_analysis_keeps_total_variance():
    X = np.random.default_rng(3).standard_normal((40, 5))
    X[:, 1] = X[:, 0]
    assert np.isclose(parallel_analysis(X, 1, .5).sum(), X.var(0, ddof=1).sum())
    assert principal(X, 1)[2][0] > parallel_analysis(X)[0]


def test_random_projection_and_neighbors():
    X = np.random.default_rng(4).standard_normal((60, 300))
    n = lambda Z: np.linalg.norm(Z[:, None] - Z, axis=-1)[np.triu_indices(60, 1)]
    r = (n(random_projection(X, 2000)) / n(X))**2
    assert .8 < r.min() and r.max() < 1.2
    assert shared_neighbors(X, X).min() == 1 and shared_neighbors(X, 2 * X + 1).min() == 1


def distances(X):
    return np.linalg.norm(X[:, None] - X, axis=-1)


def test_guttman_majorizes():
    g = np.random.default_rng(0)
    D, Y = distances(g.standard_normal((30, 5))), g.standard_normal((30, 2))
    Y -= Y.mean(0)
    for _ in range(40):
        Z = guttman(D, Y)
        assert stress(D, Z) <= stress(D, Y) - 30 * ((Z - Y)**2).sum() + 1e-9
        Y = Z


def test_geodesics_semicircle():
    t = np.linspace(0, np.pi, 200)
    G = geodesics(distances(np.c_[np.cos(t), np.sin(t)]), 2)
    assert np.isclose(G[0, -1], np.pi, rtol=1e-3)


def test_affinity_invariants():
    X = np.random.default_rng(1).standard_normal((40, 4))
    P = affinities(distances(X), 7)
    H = -(P * np.log(np.where(P > 0, P, 1))).sum(1)
    assert np.allclose(np.exp(H), 7) and np.allclose(P.sum(1), 1)
    # the items of the theorem on almost equidistant data
    c = 1e4
    E = distances(np.c_[X, np.sqrt(c / 2) * np.eye(40)] / np.sqrt(c))
    e = E[np.triu_indices(40, 1)]
    assert e.min() >= 1 and e.max() < 1.01
    assert np.allclose(affinities(E, 7), P, atol=1e-6)


def test_tsne_gradient():
    g = np.random.default_rng(2)
    P = affinities(distances(g.standard_normal((12, 3))), 4)
    P, Y = (P + P.T) / 24, g.standard_normal((12, 2))
    outside = ~np.eye(12, dtype=bool)
    C = lambda Y: (P * np.log(np.where(outside, P, 1) / np.where(outside, gradient(P, Y)[1], 1))).sum()
    G, h = gradient(P, Y)[0], 1e-5
    for i, a in ((0, 0), (3, 1), (11, 0)):
        E = np.zeros_like(Y)
        E[i, a] = h
        assert np.isclose((C(Y + E) - C(Y - E)) / 2 / h, G[i, a], rtol=1e-4)


def test_maps_separate_clusters():
    g = np.random.default_rng(3)
    X = g.standard_normal((90, 10)) + 12 * np.repeat(np.eye(3, 10), 30, 0)
    D, r = distances(X), np.repeat([0, 1, 2], 30)
    for Y in (tsne(D, 10, X[:, 3:5])[0], umap(D, 10, X[:, :2])):
        E = distances(Y) + np.diag(np.full(90, np.inf))
        assert (r[E.argmin(1)] == r).all()


def test_quality_extremes():
    x = np.arange(20.)[:, None]
    D = distances(x)
    assert all(np.allclose(q, 1) for q in quality(D, D, 3))
    v, T, K = quality(D, D.max() - D + 100 * (D > 0), 3)
    # item 0 has in the figure the most distant neighbors
    assert v[0] == 0 and np.isclose(T[0], 0) and np.isclose(K[0], 0)


def random_tree(n, g):
    children = [[] for _ in range(n)]
    for v in range(1, n):
        children[g.integers(v)].append(v)
    return children


def test_layered_tree_rules():
    g = np.random.default_rng(4)
    for n in (2, 9, 40, 120):
        children = random_tree(n, g)
        P = layered_tree(children)
        assert len(P) == n
        for v, f in enumerate(children):
            if f:
                assert np.isclose(P[v][0], (P[f[0]][0] + P[f[-1]][0]) / 2)
                assert all(P[c][1] == P[v][1] + 1 for c in f)
        queue, levels = [0], []
        while queue:                       # nodes of each level, in tree order
            levels.append([P[v][0] for v in queue])
            queue = [c for v in queue for c in children[v]]
        assert all((np.diff(x) >= 1 - 1e-9).all() for x in levels)


def test_layered_tree_equal_subtrees():
    # nodes 1 and 3 have equal subtrees
    P = layered_tree([[1, 2, 3], [4, 5], [], [6, 7], [8], [], [9], [], [], []])
    for a, b in ((4, 6), (5, 7), (8, 9)):
        assert np.isclose(P[a][0] - P[1][0], P[b][0] - P[3][0])


def test_treemaps():
    g = np.random.default_rng(5)
    for n in (1, 2, 5, 30):
        for _ in range(20):
            a = np.sort(np.exp(g.standard_normal(n)))[::-1]
            for method in (bisection, squarified, slices):
                R = np.array(method(a, 0, 0, 2., 1.))
                assert np.allclose(R[:, 2] * R[:, 3], 2 * a / a.sum())
                assert (R[:, :2] > -1e-9).all() and (R[:, 0] + R[:, 2] < 2 + 1e-9).all()
                assert (R[:, 1] + R[:, 3] < 1 + 1e-9).all()
            w, h = np.array(bisection(a, 0, 0, 2., 1.))[:, 2:].T
            assert np.maximum(w / h, h / w).max() <= max(3, 1 + a[0] / a[-1]) + 1e-9


def test_ultrametric():
    g = np.random.default_rng(6)
    D = distances(g.standard_normal((25, 3)))
    U = ultrametric(D)
    assert (U <= D + 1e-12).all()
    assert (U[:, None] <= np.maximum(U[:, :, None], U[None]) + 1e-12).all()
    R = g.uniform(-.1, .1, D.shape)
    R = np.triu(R, 1) + np.triu(R, 1).T
    assert abs(ultrametric(D + R) - U).max() <= abs(R).max() + 1e-12


def random_graph(n, p, g):
    A = np.triu(g.random((n, n)) < p, 1) * 1.
    i = np.arange(n - 1)
    A[i, i + 1] = 1                       # a path guarantees that the graph is connected
    return A + A.T


def test_crossings():
    complete = np.argwhere(np.triu(np.ones((5, 5)), 1))
    t = 2 * np.pi * np.arange(5) / 5
    Y = np.c_[np.cos(t), np.sin(t)]
    assert crossings(Y, complete) == 5  # the diagonals of the pentagon
    assert crossings(np.array([[0, 0], [4, 0], [0, 4], [1, 1.1], [1.5, 1]]), complete) == 1  # four in convex position and one inside


def test_random_drawing():
    g = np.random.default_rng(7)
    E = np.argwhere(np.triu(np.ones((8, 8)), 1))
    c = [crossings(g.random((8, 2)), E) for _ in range(3000)]
    assert np.isclose(np.mean(c), 25 / 36 * 70, rtol=.02)


def test_forces_scale():
    g = np.random.default_rng(8)
    A = random_graph(20, .2, g)
    for a in (1, 2, 3):
        Y = forces(A, g.standard_normal((20, 2)), a)
        d = distances(Y)
        assert np.isclose((A * d**(a + 1)).sum() / 2, 190, rtol=1e-3)


def test_spectral():
    n = 12
    A = np.diag(np.ones(n - 1), 1)
    lam, Y = spectral(A + A.T)
    assert np.isclose(lam[0], 2 - 2 * np.cos(np.pi / n))
    x = np.cos(np.pi * (np.arange(n) + .5) / n)
    assert np.isclose(abs(Y[:, 0] @ x), np.linalg.norm(x))
    z = 2 * x**2 - 1
    assert np.isclose(abs(Y[:, 1] @ z), np.linalg.norm(z))
    B = random_graph(15, .3, np.random.default_rng(9))
    lam, Y = spectral(B)
    assert np.isclose((B * distances(Y)**2).sum() / 2, lam.sum())


def test_graph_stress():
    n = 7
    A = np.diag(np.ones(n - 1), 1)
    Y, e = graph_stress(A + A.T, np.c_[np.arange(n) * 1.3, np.sin(np.arange(n))], 2000)
    assert e < 1e-5                       # a path has no error
    B = random_graph(15, .2, np.random.default_rng(10))
    Y = np.random.default_rng(1).standard_normal((15, 2))
    s = [graph_stress(B, Y, k)[1] for k in (0, 1, 2, 5, 20)]
    assert all(b <= a + 1e-9 for a, b in zip(s, s[1:])) and s[-1] > 0


def test_tutte():
    # prism: two faces of 5 nodes linked to each other
    i = np.arange(5)
    A = np.zeros((10, 10))
    for a, b in ((i, (i + 1) % 5), (i + 5, (i + 1) % 5 + 5), (i, i + 5)):
        A[a, b] = A[b, a] = 1
    Y = tutte(A, i)
    assert np.allclose(Y[5:], (A @ Y)[5:] / 3)
    assert crossings(Y, np.argwhere(np.triu(A))) == 0


def test_tfidf():
    C = np.array([[2, 1, 0, 3], [4, 0, 1, 3], [1, 0, 0, 9.]])
    X = tfidf(np.vstack([C, [1, 1, 1, 0]]))
    assert np.allclose(np.linalg.norm(X, axis=1), 1)
    assert np.allclose(X[:, 0], 0)        # the word is in all the texts


def test_distance_between_counts():
    g = np.random.default_rng(11)
    p = np.array([.5, .3, .2])
    x, y = g.multinomial(40, p, 40000), g.multinomial(100, p, 40000)
    q = p @ p
    assert np.isclose(((x - y)**2).sum(1).mean(), 60**2 * q + 140 * (1 - q), rtol=.01)


def test_word_vectors():
    g = np.random.default_rng(12)
    t = np.concatenate([g.permutation(5) + 5 * (k % 2) for k in np.repeat(np.arange(200), 10)])
    U, s, V = word_vectors(t, 10, 3, 2)
    assert (np.diff(s) <= 0).all()
    W = U * s
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    c = W @ W.T                           # the two topics separate
    assert c[:5, :5].min() > .9 and abs(c[:5, 5:]).max() < .2


def test_sparse_weights():
    g = np.random.default_rng(13)
    V, a = g.standard_normal((12, 3)), g.dirichlet(np.ones(12))
    b = sparse_weights(a, V, a)
    assert np.allclose(b @ V, a @ V) and np.isclose(b.sum(), 1)
    assert (b >= 0).all() and (b > 1e-9).sum() <= 4 and abs(a - b).max() > .05


def test_stream():
    F = np.random.default_rng(14).random((4, 50))
    G = {m: stream(F, m) for m in ("zero", "symmetric", "calm")}
    assert all(np.allclose(np.diff(g, axis=0), F) for g in G.values())
    assert np.allclose(G["symmetric"][0], -G["symmetric"][-1])
    c = {m: (np.diff(g)**2).sum() for m, g in G.items()}
    assert c["calm"] < c["symmetric"] and c["calm"] < c["zero"]
    assert np.allclose(np.diff(G["calm"]).sum(0), 0)


def test_spectrogram():
    R, m = 1000, 100
    t = np.arange(R) / R
    S = spectrogram(np.sin(2 * np.pi * 120 * t), m, 50)
    assert (S.argmax(0) == 12).all()      # 120 Hz, in steps of 10 Hz
    x = np.random.default_rng(15).standard_normal(200000)
    assert np.allclose(spectrogram(x, m, 50)[5:45].mean(), 1, rtol=.02)


def test_fisheye():
    c, M = np.array([.2, -.1]), 5
    t = np.linspace(0, 2 * np.pi, 9)
    rim = c + np.c_[np.cos(t), np.sin(t)]
    assert np.allclose(fisheye(rim, c, M), rim)
    assert np.allclose(fisheye(c + [1e-6, 0], c, M) - c, [M * 1e-6, 0], atol=1e-10)
    outside = c + 1.5 * np.c_[np.cos(t), np.sin(t)]
    assert np.allclose(fisheye(outside, c, M), outside)


def test_cube():
    g = np.random.default_rng(16)
    x, y = g.integers(8, size=(2, 500))
    S = cube(x, y, 8)
    for j, k in ((0, 8), (2, 5), (7, 8)):
        assert (brush(S, j, k) == np.bincount(x[(y >= j) & (y < k)], minlength=8)).all()


def test_dredge():
    g = np.random.default_rng(17)
    K, y = g.integers(5, size=(400, 3)), g.integers(2, size=400)
    z, f, m = dredge(K, y, 5, 30)
    d = apply_filter(K, f)
    p = y.mean()
    assert d.sum() >= 30 and m > 100
    assert np.isclose(z, (y[d].sum() - d.sum() * p) / np.sqrt(d.sum() * p * (1 - p)))
    y = ((K[:, 0] >= 3) & (K[:, 2] < 2)) * 1          # a real subgroup
    assert dredge(K, y, 5, 30)[1] == (0, 3, 5, 2, 0, 2)


def test_kmeans():
    X = np.array([[0, 0], [0, 1], [3, 0], [3, 1.]])
    assert np.isclose(kmeans(X, np.array([[1.5, 0], [1.5, 1]]))[2], 9)
    assert np.isclose(kmeans(X, X[[0, 2]])[2], 1)
    g = np.random.default_rng(18)
    X = g.random((200, 2))
    e = [kmeans(X, X[:6], p)[2] for p in (1, 2, 3, 5, 50)]
    assert all(b <= a + 1e-12 for a, b in zip(e, e[1:]))


def test_roc():
    g = np.random.default_rng(19)
    y = g.integers(2, size=300)
    s = np.round(y + g.standard_normal(300), 1)       # with ties
    f, v = roc(s, y)
    assert np.isclose(((f[1:] - f[:-1]) * (v[1:] + v[:-1]) / 2).sum(), auc(s, y))
    h = upper_hull(f, v)
    for k in (.1, .7, 1, 4):
        assert np.isclose((v - k * f).max(), (v - k * f)[h].max())


def test_lineup():
    g = np.random.default_rng(20)
    x, y = g.standard_normal((2, 30))
    positions_seen = []
    for _ in range(400):
        F, k = lineup(x, y, 5, g)
        assert len(F) == 5 and (F[k][1] == y).all()
        assert all(np.allclose(np.sort(v), np.sort(y)) for _, v in F)
        positions_seen.append(k)
    assert np.bincount(positions_seen, minlength=5).min() > 50


def test_williams():
    for n in (2, 4, 6, 10):
        W = williams(n)
        assert (np.sort(W, 0) == np.arange(n)[:, None]).all()
        assert (np.sort(W, 1) == np.arange(n)).all()
        pairs = {(a, b) for l in W for a, b in zip(l, l[1:])}
        assert len(pairs) == n * (n - 1)


def test_permutation():
    g = np.random.default_rng(21)
    # six differences of the same sign: the exact value is 2 / 64
    assert np.isclose(permutation_test(np.arange(1., 7), 40000, g), 2 / 64, rtol=.1)
    p = np.array([permutation_test(g.standard_exponential(8) * g.choice([-1, 1], 8), 99, g) for _ in range(2000)])
    assert (p <= .05).mean() < .065 and (p <= .2).mean() < .23


def test_bradley():
    assert np.isclose(np.diff(bradley(np.array([[0, 10.], [30, 0]])))[0], np.log(3))
    c = np.array([[0, 8, 2], [2, 0, 8], [8, 2, 0.]])
    assert np.allclose(bradley(c), 0)
    t = np.array([.8, .1, -.9])
    V = 1000 / (1 + np.exp(t - t[:, None]))
    np.fill_diagonal(V, 0)
    assert np.allclose(bradley(V), t)


def test_nice_ticks():
    assert np.allclose(nice_ticks(13.2, 87.9, 10), np.arange(20, 81, 10))
    assert np.allclose(nice_ticks(0, 1, 5), np.arange(0, 1.1, .2))
    g = np.random.default_rng(22)
    for _ in range(300):
        a, L, m = g.normal(0, 50), np.exp(g.normal(0, 4)), int(g.integers(4, 15))
        t = nice_ticks(a, a + L, m)
        q = t[1] - t[0] if len(t) > 1 else L
        assert t.min() >= a - 1e-6 * L and t.max() <= a + L * (1 + 1e-6)
        assert len(t) in (int(L / q), int(L / q) + 1) or np.isclose(L / q, round(L / q))
        assert len(t) < 2 or m / 2.5 - 1e-9 < L / q <= m + 1e-9


def test_place_labels():
    g = np.random.default_rng(23)
    P, w, h = g.random((60, 2)), .15, .06
    R = place_labels(P, w, h)
    q = np.array(list(R.values()))
    d = abs(q[:, None] - q) + 9 * np.eye(len(q))[:, :, None]
    assert ((d[..., 0] > w) | (d[..., 1] > h)).all()
    for i, (x, y) in R.items():           # one corner of the label is at the point
        assert min(abs(P[i, 0] - x), abs(P[i, 0] - x - w)) < 1e-12
        assert min(abs(P[i, 1] - y), abs(P[i, 1] - y - h)) < 1e-12
    assert 10 < len(R) < 60


def test_histogram_and_kernel():
    x = np.random.default_rng(24).normal(size=300)
    e, d = histogram(x, .4, .1)
    c, _ = np.histogram(x, e)
    assert np.allclose(d, c / (300 * .4)) and np.isclose((d * .4).sum(), 1)
    t = np.linspace(-9, 9, 4001)
    f = kernel_density(x, t, .5)
    assert np.isclose(f.sum() * (t[1] - t[0]), 1)
    assert np.isclose((f * t**2).sum() * (t[1] - t[0]) - x.mean()**2, x.var() + .25)
    # mean of the histograms over all origins: a sum of triangles
    m = np.mean([d[np.searchsorted(e, .3, "right") - 1] for e, d in
                 (histogram(x, .4, o) for o in (np.arange(2000) + .5) * .4 / 2000)])
    assert np.isclose(m, np.maximum(1 - abs(.3 - x) / .4, 0).mean() / .4, atol=1e-3)
    assert np.isclose(bin_width(np.arange(1001.)), 1000 / 1001 ** (1 / 3))


def test_quantile_distance():
    g = np.random.default_rng(25)
    x, y = g.normal(size=40), g.normal(1, 2, 40)
    w = quantile_distance(x, y)
    assert np.isclose(w, abs(np.sort(x) - np.sort(y)).mean())
    assert all(abs(x - g.permutation(y)).mean() >= w for _ in range(50))
    assert np.isclose(quantile_distance(x, x + .7), .7)
    assert np.isclose(quantile_distance(np.array([1., 4, 6]), np.array([5., 2, 2])), 4 / 3)


def test_calibration():
    p = np.tile([.4, .6], 50)
    y = np.tile([1., 0.], 50)
    assert np.isclose(calibration(p, y, 1)[3], 0) and np.isclose(calibration(p, y, 2)[3], .6)
    g = np.random.default_rng(26)
    E = []
    for _ in range(200):
        p = g.random(400)
        y = (g.random(400) < p) * 1.
        E.append(calibration(p, y, 16)[3])
        assert calibration(p, y, 8)[3] <= E[-1] + 1e-12
    assert np.mean(E) < .5 * np.sqrt(16 / 400)


def test_moving_averages():
    y = np.random.default_rng(27).normal(size=50)
    m = moving_average(y, 3)
    assert np.isclose(m[10], y[7:14].mean()) and np.isclose(m[0], y[:4].mean())
    s = exponential(y, .8)
    p = .8 ** np.arange(20)[::-1]
    assert np.isclose(s[19], (p * y[:20]).sum() / p.sum())
    r = exponential(np.arange(2000.), .9)      # lag of 9 steps on a straight line
    assert np.isclose(r[-1], 1999 - 9)


def test_thin_series():
    g = np.random.default_rng(28)
    t, y, w = np.sort(g.random(3000)), g.normal(size=3000).cumsum(), 40
    k = thin_series(t, y, w)
    assert len(k) <= 4 * w and (np.diff(k) > 0).all()

    def heights(t, y):                       # smallest and largest height in each column
        b = np.linspace(t[0], t[-1], w + 1)
        v = np.interp(b, t, y)
        c = np.minimum(((t - t[0]) / (t[-1] - t[0]) * w).astype(int), w - 1)
        return np.array([[min(v[j], v[j + 1], *y[c == j]), max(v[j], v[j + 1], *y[c == j])]
                         for j in range(w)])
    assert np.allclose(heights(t, y), heights(t[k], y[k]))


def test_alignment():
    assert alignment([1, 1, 1], [1]) == 0 and alignment([1, 1, 1], [0]) == 3
    g = np.random.default_rng(29)
    x, y = g.normal(size=4), g.normal(size=5)

    def enumerate_all(i, j):                 # enumeration of all alignments
        c = abs(x[i] - y[j])
        before = [enumerate_all(a, b) for a, b in ((i-1, j-1), (i-1, j), (i, j-1)) if min(a, b) >= 0]
        return c + min(before, default=0)
    assert np.isclose(alignment(x, y), enumerate_all(3, 4))


def test_map_scales():
    p = .8
    assert np.allclose(map_scales(lambda l, q: (l, np.arctanh(np.sin(q))), .3, p), 1 / np.cos(p))
    assert np.isclose(map_scales(lambda l, q: (l, np.sin(q)), .3, p).prod(), 1)

    def azimuthal(l, q):                     # centered at the north pole
        r = np.pi / 2 - q
        return r * np.cos(l), r * np.sin(l)
    r = np.pi / 2 - p
    assert np.allclose(map_scales(azimuthal, .3, p), [r / np.sin(r), 1])


def test_classes():
    from itertools import combinations
    assert np.allclose(classes(np.array([1., 2, 3, 10, 11, 20]), 3), [3, 11, 20])
    g = np.random.default_rng(30)
    for k in (1, 2, 4):
        x = np.sort(np.exp(g.normal(size=10)))

        def cost(c):
            return sum(((v - v.mean())**2).sum() for v in np.split(x, c))
        c = np.searchsorted(x, classes(x, k)[:-1]) + 1
        assert np.isclose(cost(c), min(cost(list(q)) for q in combinations(range(1, 10), k - 1)))


def test_moran():
    n = 12
    W = np.eye(n, k=1) + np.eye(n, k=-1)
    g = np.random.default_rng(31)
    assert moran(np.arange(n), W) > .6 and np.isclose(moran(np.arange(n) % 2, W), -1)
    R = moran_null(np.exp(g.normal(size=n)), W, 20000, g)
    assert abs(R.mean() + 1 / (n - 1)) < 5 * R.std() / np.sqrt(20000)


def test_swaps():
    from scipy.stats import kendalltau
    g = np.random.default_rng(32)
    x, y = g.random((2, 40))
    assert np.isclose(kendalltau(x, y).statistic, 1 - 4 * swaps(x, y) / (40 * 39))


def test_axis_orders():
    for d in (2, 6, 14):
        O = axis_orders(d)
        assert len(O) == d // 2 and all(sorted(o) == list(range(d)) for o in O)
        pairs = [frozenset(p) for o in O for p in zip(o, o[1:])]
        assert len(set(pairs)) == len(pairs) == d * (d - 1) // 2


def test_best_order():
    from itertools import permutations
    C = np.random.default_rng(33).random((6, 6))
    C += C.T

    def f(o):
        return sum(C[a, b] for a, b in zip(o, o[1:]))
    o = best_order(C)
    assert sorted(o) == list(range(6)) and np.isclose(f(o), min(map(f, permutations(range(6)))))


def test_andrews():
    X = np.random.default_rng(34).normal(size=(2, 6))
    t = np.linspace(-np.pi, np.pi, 4000, endpoint=False)
    a, b = andrews(X, t)
    assert np.isclose(((a - b)**2).mean() * 2, ((X[0] - X[1])**2).sum())


def test_seriation():
    x = np.random.default_rng(35).random(40)
    d = np.diff(x[seriation(np.exp(-abs(x[:, None] - x)))])
    assert (d > 0).all() or (d < 0).all()


def test_missing():
    g = np.random.default_rng(41)
    x = g.uniform(0, 1, 200000)
    y = x + g.normal(size=len(x))
    m = y.mean()
    y[g.random(len(x)) < x] = np.nan
    observed, corrected = missing(x, y, 50)
    assert observed < m - .1 and abs(corrected - m) < .02
    # the bias formula holds exactly for the complete table
    z = np.arange(10.)
    r = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 0])
    p = r.mean()
    assert np.isclose(z[r == 1].mean() - z.mean(), np.corrcoef(z, r)[0, 1] * z.std() * np.sqrt((1 - p) / p))


def test_dependence():
    X = np.random.default_rng(42).normal(size=(30, 3))
    t = np.linspace(-1, 1, 7)
    C, m = dependence(lambda Z: Z[:, 0]**2 + Z[:, 1] * Z[:, 2], X, 0, t)
    assert np.allclose(C - C[:, :1], t**2 - t[0]**2)
    assert np.allclose(m - m[0], t**2 - t[0]**2)
    C, m = dependence(lambda Z: Z[:, 0] * Z[:, 1], X, 0, t)
    assert np.allclose(m, t * X[:, 1].mean())


def test_shapley():
    v = {(): 0, (0,): 80, (1,): 60, (2,): 0, (0, 1): 90, (0, 2): 80, (1, 2): 60, (0, 1, 2): 90}
    assert np.allclose(shapley(lambda S: v[tuple(sorted(S))], 3), [55, 35, 0])
    # linear model: w (x - m), even with dependent columns
    g = np.random.default_rng(43)
    X = g.normal(size=(50, 4)) @ g.normal(size=(4, 4))
    w, x = g.normal(size=(2, 4))

    def score(S):
        Z = X.copy()
        Z[:, list(S)] = x[list(S)]
        return (Z @ w).mean()
    assert np.allclose(shapley(score, 4), w * (x - X.mean(0)))


def test_cluster_names():
    N = np.array([[9, 0, 5, 1], [8, 1, 5, 0], [0, 7, 5, 0], [0, 9, 5, 0]])
    r = np.array([0, 0, 1, 1])
    N[1, 1] = 0
    assert cluster_names(N, r, 1).ravel().tolist() == [0, 1]


def test_direction():
    A = np.zeros((5, 5), int)
    for i, j in ((1, 2), (1, 3), (2, 4), (3, 4), (1, 4), (4, 5)):
        A[i - 1, j - 1] = 1
    assert direction_levels(A).tolist() == [0, 1, 1, 2, 3]
    A[4, 0] = 1
    with pytest.raises(ValueError):
        direction_levels(A)
    # there is an order with no crossings, and the barycenter finds it
    g = np.random.default_rng(44)
    for _ in range(20):
        A = np.zeros((14, 14), int)
        lower = 7 + g.permutation(7)
        for k in range(7):
            A[k, lower[k]] = 1
            A[k, lower[min(k + 1, 6)]] = 1
        c = np.repeat([0, 1], 7)
        assert layer_crossings(A, barycenter(A, c, 1)) == 0
    A = np.zeros((4, 4), int)
    A[0, 3] = A[1, 2] = 1
    assert layer_crossings(A, [np.array([0, 1]), np.array([2, 3])]) == 1


def test_velocity():
    g = np.random.default_rng(45)
    data = g.normal(size=(5, 2))
    x = g.normal(size=(6, 2))
    assert np.allclose(velocity(x, 0., data), data.mean(0) - x)
    # v = (x + (1 - t) grad ln rho) / t, with the gradient by differences
    t, h = .6, 1e-5

    def lnrho(x):
        return np.log(np.exp(-((x[:, None] - t * data)**2).sum(-1) / (2 * (1 - t)**2)).sum(1))
    G = np.stack([(lnrho(x + h * e) - lnrho(x - h * e)) / (2 * h) for e in np.eye(2)], 1)
    assert np.allclose(velocity(x, t, data), (x + (1 - t) * G) / t, atol=1e-6)
    x = g.normal(size=(40, 2))
    for k in range(2000):
        x = x + velocity(x, k / 2000, data) / 2000
    assert np.sqrt(((x[:, None] - data)**2).sum(-1)).min(1).max() < 1e-2


def test_splat():
    c, S = splat([0, 0, 4.], .01 * np.eye(3), 2.)
    assert np.allclose(c, 0) and np.allclose(S, .01 * (2 / 4)**2 * np.eye(2))
    g = np.random.default_rng(46)
    M = g.normal(size=(3, 3)) * .01
    p0 = np.array([.5, -.3, 5.])
    P = p0 + g.normal(size=(200000, 3)) @ M.T
    c, S = splat(p0, M @ M.T, 1.5)
    q = 1.5 * P[:, :2] / P[:, 2:]
    assert np.allclose(q.mean(0), c, atol=1e-4) and np.allclose(np.cov(q.T), S, rtol=.03, atol=1e-7)


def test_autocorrelation():
    t = np.arange(2400)
    r = autocorrelation(np.cos(2 * np.pi * t / 24), 24)
    assert np.isclose(r[0], 1) and r[24] > .98 and r[12] < -.98
    r = autocorrelation(np.random.default_rng(47).normal(size=4000), 200)[1:]
    assert .9 < (abs(r) < 1.96 / np.sqrt(4000)).mean() < .99
