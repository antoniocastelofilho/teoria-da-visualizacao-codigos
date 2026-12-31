"""Testes dos códigos do livro. Rode com: python -m pytest testes"""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from auc import auc
from celulas_ativas import celulas_ativas, piramide
from classificador import classificador
from cielab import cielab, srgb
from compoe import compoe
from anisotropia import anisotropia
from comprime import comprime, expande
from criticos import criticos
from cubica import cubica
from degenerados import degenerados, direcao
from estrutura import estrutura
from ftle import ftle
from gradiente_raio import gradiente_raio
from indice import indice
from grupos import grupos
from integra import integra
from krigagem import krigagem
from lacos import lacos
from lic import lic
from malha import tipo, vizinhos
from marching_cubes import TABELA, marching_cubes
from marching_squares import ligacoes, marching_squares
from marching_tetraedros import marching_tetraedros
from medidas_malha import medidas_malha
from mistura import mistura
from multilinear import multilinear
from niveis import niveis
from ocupacao import ocupacao
from ordem import ordem_observada
from paleta import paleta
from persistencia import persistencia
from preintegra import preintegra
from projeta import projeta
from rk4 import rk4
from semeia import semeia
from transporta import transporta
from uniformiza import uniformiza
from zbuffer import zbuffer
import testa_figura as tf


def ruido(n, dim, semente=3):
    f = np.random.default_rng(semente).random((n,) * dim)
    borda = np.ones_like(f, bool)
    borda[(slice(1, -1),) * dim] = False
    f[borda] = 0
    return f


def test_auc_so_ve_a_ordem():
    g = np.random.default_rng(0)
    s, y = g.random(300), g.integers(0, 2, 300)
    assert auc(s, y) == auc(s**3, y) == pytest.approx(1 - auc(-s, y))
    assert auc(np.zeros(4), np.array([0, 1, 0, 1])) == 0.5


def test_ocupacao():
    n, enc = ocupacao(np.array([[.1, .1], [.2, .2], [.9, .1]]), (2, 2))
    assert n.tolist() == [[2, 0], [1, 0]] and enc == pytest.approx(1 / 3)


def test_testa_figura():
    ex = [("a", "b"), ("b", "a"), ("a", "c")]
    assert tf.testa_figura(ex, frozenset, lambda t: t) == (0, 1)
    assert tf.testa_figura(ex, frozenset, len) == (2, 0)


def test_classificador_entre_zero_e_um():
    X = np.array([[0., 0.], [1., 0.]])
    p = classificador(X, np.array([0, 1]), np.array([[0., 0.], [.5, 3.], [99., 0.]]))
    assert p[0] < .5 and p[1] == pytest.approx(.5) and p[2] > .5


def test_decisor():
    g = np.array([1., -.6, .7, -.8])           # sela positiva: une
    assert ligacoes(g) != ligacoes(g, False)
    g = np.array([.1, -.6, .1, -.8])           # sela negativa: separa
    assert ligacoes(g) == ligacoes(g, False)


@pytest.mark.parametrize("decide", [True, False])
def test_isolinhas_fechadas(decide):
    S = marching_squares(ruido(20, 2), .5, decide)
    _, vezes = np.unique(S.reshape(-1, 2).round(9), axis=0, return_counts=True)
    assert (vezes == 2).all()


def test_tabela():
    assert sum(map(len, TABELA)) == 820 and max(map(len, TABELA)) == 5
    assert {len(q) for k in range(256) for q in lacos(k)} == {3, 4, 5, 6, 7}


@pytest.mark.parametrize("metodo", [marching_cubes, marching_tetraedros])
def test_sem_buracos(metodo):
    P, T = metodo(ruido(9, 3), .5)
    L = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    assert (np.unique(L, axis=0, return_counts=True)[1] == 2).all()


def test_esfera():
    erros = []
    for n in (10, 20):
        x = np.linspace(-1.3, 1.31, n + 1)
        f = 1 - sum(a**2 for a in np.meshgrid(x, x, x, indexing="ij"))
        chi, bordo, area, vol = medidas_malha(*marching_cubes(f, 0))
        h = x[1] - x[0]
        assert chi == 2 and bordo == 0
        erros.append((abs(area * h**2 / (4 * np.pi) - 1), abs(abs(vol) * h**3 / (4 * np.pi / 3) - 1)))
    razao = np.divide(*erros)
    assert (razao > 3.5).all() and (razao < 4.6).all()


def test_piramide_acha_todas_as_ativas():
    f = ruido(12, 3)
    cel, visitas = celulas_ativas(piramide(f), .9)
    v = np.stack([f[i:i + 11, j:j + 11, k:k + 11] for i, j, k in np.ndindex(2, 2, 2)])
    certas = np.argwhere((v.min(0) <= .9) & (v.max(0) > .9))
    assert sorted(map(tuple, cel)) == sorted(map(tuple, certas))
    P, T = marching_cubes(f, .9)
    Q, U = marching_cubes(f, .9, certas)
    assert len(T) == len(U)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_reconstrucoes_reproduzem_polinomios(d):
    g = np.random.default_rng(d)
    e = np.stack(np.meshgrid(*[np.arange(7.)] * d, indexing="ij"), -1)
    x = g.uniform(1, 5, (50, d))
    a = g.normal(size=d)
    assert multilinear(e @ a, x) == pytest.approx(x @ a)
    assert cubica((e @ a)**2 + 1, x) == pytest.approx((x @ a)**2 + 1)


def test_excesso_da_cubica():
    f = np.array([0., 1., 1., 0.])
    assert cubica(f, np.array([[1.5]]))[0] == pytest.approx(9 / 8)


def test_krigagem():
    g = np.random.default_rng(0)
    X = g.random((12, 2))
    f = np.sin(3 * X[:, 0]) + X[:, 1]
    p, s = krigagem(X, f, X, np.array([.2, .2]), 1e-5)
    assert p == pytest.approx(f, abs=1e-5) and s.max() < 1e-3
    p, s = krigagem(X, f, np.array([[50., 50.]]), np.array([.2, .2]))
    assert p[0] == pytest.approx(f.mean()) and s[0] == pytest.approx(f.std())


def test_cielab_branco_vermelho_e_volta():
    lab = cielab(np.array([[1., 1, 1], [0, 0, 0], [1, 0, 0]]))
    assert np.allclose(lab, [[100, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20]], atol=.05)
    s = np.random.default_rng(0).random((50, 3))
    assert np.allclose(srgb(cielab(s)), s, atol=1e-3)


def test_uniformiza_da_velocidade_constante():
    t = np.linspace(0, 1, 4000)[:, None]
    c = uniformiza(np.hstack([t**3, t**2, t]))
    v = np.linalg.norm(np.diff(cielab(c), axis=0), axis=1)
    assert v.max() / v.min() < 1.02


def test_paleta_garante_metade_do_otimo():
    from itertools import combinations
    g = np.random.default_rng(1).random((12, 3))
    d = np.linalg.norm(g[:, None] - g, axis=-1)
    otimo = max(min(d[i, j] for i, j in combinations(e, 2)) for e in combinations(range(12), 4))
    for k in range(12):
        e, menor = paleta(g, 4, k)
        assert menor >= otimo / 2
        assert menor == pytest.approx(min(d[i, j] for i, j in combinations(e, 2)))


def test_projeta_ponto_medio():
    q, z = projeta(np.array([[1., 2, 1], [1, -2, 1]]), (0, -10, 0), (0, 0, 0), 10)
    assert np.allclose(z, [12, 8]) and np.allclose(q, [[10 / 12] * 2, [1.25] * 2])


def test_zbuffer_nao_depende_da_ordem():
    g = np.random.default_rng(5)
    q, z = g.random((60, 2)) * 50, 1 + g.random(60)
    T = np.arange(60).reshape(-1, 3)
    quem, prof = zbuffer(q, z, T, 50, 50)
    o = g.permutation(20)
    quem2, prof2 = zbuffer(q, z, T[o], 50, 50)
    assert np.allclose(prof[quem >= 0], prof2[quem >= 0])
    assert (np.where(quem2 >= 0, o[quem2], -1) == quem).all()


def test_zbuffer_interpola_o_inverso_da_profundidade():
    q = np.array([[0., 0], [40, 0], [0, 40]])
    P = np.array([1., 4, 2])
    _, prof = zbuffer(q, P, np.array([[0, 1, 2]]), 40, 40)
    assert prof[0, 19] == pytest.approx(1 / (1 - .75 * 19.5 / 40 - .5 * .5 / 40))


def test_compoe_e_associativa():
    g = np.random.default_rng(0)
    c, a = g.random((4, 3)), g.random(4)
    C, A = compoe(c, a)
    C1, A1 = compoe(c[:2], a[:2])
    C2, A2 = compoe(c[2:], a[2:])
    assert np.allclose(C, C1 + (1 - A1) * C2) and A == pytest.approx(A1 + (1 - A1) * A2)


def test_integra_meio_homogeneo_nao_depende_do_passo():
    for n in (1, 7, 100):
        L, A = integra(np.full(n, 2.), np.full(n, .6), 1 / n)
        assert A == pytest.approx(1 - np.exp(-2)) and L == pytest.approx(.6 * (1 - np.exp(-2)))


def test_preintegra_trecho_constante_e_opacidade_media():
    v = np.linspace(0, 1, 5)
    L, A = preintegra(lambda f: 3 * f, lambda f: 0 * f + .5, v, .2)
    m = 1.5 * (v[:, None] + v)
    assert np.allclose(A, 1 - np.exp(-.2 * m)) and np.allclose(L, .5 * A)


def test_gradiente_do_raio_por_diferencas():
    g = np.random.default_rng(3)
    tau, c, p, B = 3 * g.random(12), g.random(12), .1, .7
    L, dc, dt = gradiente_raio(tau, c, p, B)
    L0, A0 = integra(tau, c, p)
    assert L == pytest.approx(L0 + (1 - A0) * B)
    for k in range(12):
        e = np.zeros(12)
        e[k] = 1e-6
        f = lambda t, q: gradiente_raio(t, q, p, B)[0]
        assert dc[k] == pytest.approx((f(tau, c + e) - f(tau, c - e)) / 2e-6, abs=1e-7)
        assert dt[k] == pytest.approx((f(tau + e, c) - f(tau - e, c)) / 2e-6, abs=1e-7)


def test_rk4_fator_no_campo_de_rotacao():
    X = rk4(lambda x, t: np.array([-x[1], x[0]]), [1., 0], .5, 10)
    assert np.linalg.norm(X[-1]) == pytest.approx((1 - .5**6 / 72 + .5**8 / 576)**5)


def test_lic_campo_horizontal():
    r = np.random.default_rng(0).random((200, 60))
    V = np.zeros((200, 60, 2))
    V[..., 0] = 1
    I = lic(V, r, 20)[30:170]
    assert np.allclose(I, lic(-V, r, 20)[30:170])
    ao_longo = np.corrcoef(I[1:].ravel(), I[:-1].ravel())[0, 1]
    atraves = np.corrcoef(I[:, 1:].ravel(), I[:, :-1].ravel())[0, 1]
    assert ao_longo > .9 and abs(atraves) < .1


def test_transporta_gaussiana():
    x = np.random.default_rng(0).standard_normal((20, 2))
    lp = -(x**2).sum(1) / 2 - np.log(2 * np.pi)
    y, l = transporta(lambda z, t: -z / 2, lambda z, t: -np.ones(len(z)), x, lp, 1., 50)
    s2 = np.exp(-1)
    assert np.allclose(l, -(y**2).sum(1) / 2 / s2 - np.log(2 * np.pi * s2), atol=1e-6)


def test_semeia_respeita_a_distancia():
    L = semeia(lambda x: np.stack([1 + 0 * x[:, 0], x[:, 0]], -1), (0, 0), (4, 4), .5, tentativas=200)
    d = min(np.linalg.norm(a[:, None] - b, axis=-1).min() for i, a in enumerate(L) for b in L[:i])
    assert len(L) > 3 and d >= .25


def campo_z(n=33):
    e = np.linspace(-1.5, 1.5, n) + .01
    x, y = np.meshgrid(e, e, indexing="ij")
    z = x + 1j * y
    w = (z - .7) * (z + .7) * z.conj()
    return e, np.stack([w.real, w.imag], -1)


def test_indice_soma_e_ruido():
    _, V = campo_z()
    I = indice(V)
    assert (I > 0).sum() == 2 and (I < 0).sum() == 1
    assert indice(V + .2 * np.random.default_rng(0).standard_normal(V.shape)).sum() == 1


def test_criticos_posicao_e_tipo():
    e, V = campo_z(65)
    P, J = criticos(V)
    P = e[0] + P * (e[1] - e[0])
    o = P[:, 0].argsort()
    assert np.allclose(P[o], [[-.7, 0], [0, 0], [.7, 0]], atol=.01)
    assert np.sign(np.linalg.det(J[o])).tolist() == [1, -1, 1]


def test_ftle_sela():
    X, Y = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9), indexing="ij")
    s = ftle(lambda x, t: x * [.7, -.7], X, Y, 0., 2., 100)
    assert np.allclose(s, .7, atol=1e-6)


def test_anisotropia_limites():
    _, fa, w = anisotropia(np.array([np.eye(3), np.diag([1., 0, 0]), np.diag([1., 1, 0])]))
    assert np.allclose(fa, [0, 1, .5**.5]) and np.allclose(w, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def test_mistura_determinante():
    g = np.random.default_rng(0)
    A, B = (M @ M.T + .1 * np.eye(3) for M in g.standard_normal((2, 3, 3)))
    det = np.linalg.det
    assert np.isclose(det(mistura(A, B, .3)), det(A)**.7 * det(B)**.3)
    assert det(.7 * A + .3 * B) > det(mistura(A, B, .3))
    assert np.allclose(mistura(A, B, 0.), A) and np.allclose(mistura(A, B, 1.), B)


def test_degenerados_indice():
    e = np.linspace(-1, 1, 20)
    x, y = np.meshgrid(e, e, indexing="ij")
    for s in (1, -1):
        D = np.stack([np.stack([x - .3, s * y], -1), np.stack([s * y, .3 - x], -1)], -2)
        P, k = degenerados(D)
        assert k.tolist() == [s / 2] and np.allclose(e[0] + P * (e[1] - e[0]), [[.3, 0]])


def test_estrutura_listras():
    x, y = np.indices((80, 80))
    a = .4
    S = estrutura(np.sin(.6 * (x * np.cos(a) + y * np.sin(a))))
    assert abs(direcao(S)[40, 40] - a) < .02


def componentes(f, viz, a, b):
    """Componentes de {f >= b} com algum ponto de {f >= a}, por busca."""
    visto, n = set(), 0
    for i in np.nonzero(f >= a)[0]:
        if i in visto:
            continue
        n, pilha = n + 1, [i]
        while pilha:
            k = pilha.pop()
            if k not in visto:
                visto.add(k)
                pilha += [j for j in viz[k] if f[j] >= b]
    return n


def test_persistencia_conta_componentes():
    f = np.random.default_rng(1).random(15 * 12)
    V = vizinhos(15, 12)
    P = persistencia(f, V)
    for a, b in ((.9, .7), (.8, .8), (.7, .5), (.95, .3)):
        conta = sum(f[m] >= a and f[s] < b for m, s in P) + 1
        assert conta == componentes(f, V, a, b)


def test_persistencia_estavel_e_grupos():
    g = np.random.default_rng(2)
    f = g.random(400)
    V = vizinhos(20, 20)
    p = np.array([f[m] - f[s] for m, s in persistencia(f, V)])
    for tau in (.2, .4, .6):
        assert len(set(grupos(f, V, tau))) == (p >= tau).sum() + 1
    h = f + g.uniform(-.05, .05, 400)
    q = np.array([h[m] - h[s] for m, s in persistencia(h, V)])
    assert (q > .4).sum() <= (p > .3).sum() and (p > .4).sum() <= (q > .3).sum()


def test_tipo_soma_euler():
    f = np.random.default_rng(3).random((12, 12))
    f[[0, -1]] = f[:, [0, -1]] = -1.
    assert tipo(f, 12, 12).sum() == 1


def test_niveis_media():
    f = np.random.default_rng(0).random((16, 8, 8))
    N = niveis(f)
    assert [n.shape for n in N] == [(16, 8, 8), (8, 4, 4), (4, 2, 2), (2, 1, 1)]
    assert np.allclose([n.mean() for n in N], f.mean())


def test_comprime_erro_maximo():
    f = np.cumsum(np.random.default_rng(0).standard_normal((9, 10, 11)), 0)
    for eps in (.001, .1, 1.):
        g = expande(comprime(f, eps), f.shape, eps)
        assert abs(g - f).max() <= eps * (1 + 1e-9)
    assert len(comprime(f, 1.)) < len(comprime(f, .001))


def test_ordem_observada():
    h = .1 / 2.**np.arange(4)
    p, x, e = ordem_observada(3 + 5 * h**2)
    assert np.allclose(p, 2) and np.allclose(x, 3) and np.isclose(e[-1], 5 * h[-1]**2)
