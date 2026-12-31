"""Testes dos códigos do livro. Rode com: python -m pytest testes"""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from acaso import acaso
from auc import auc
from autocorrelacao import autocorrelacao
from dependencia import dependencia
from direcao import baricentro, cruzamentos_camadas, niveis_direcao
from falta import falta
from mancha import mancha
from nomes_grupos import nomes_grupos
from shapley import shapley
from velocidade import velocidade
from bissecao import bissecao
from camadas import camadas
from bradley import bradley
from celulas_ativas import celulas_ativas, piramide
from classificador import classificador
from cielab import cielab, srgb
from compoe import compoe
from componentes import componentes as principais
from afinidades import afinidades
from anisotropia import anisotropia
from comprime import comprime, expande
from criticos import criticos
from cruzamentos import cruzamentos
from cubo import cubo, escova
from cubica import cubica
from degenerados import degenerados, direcao
from espectral import espectral
from espectrograma import espectrograma
from estresse_rede import estresse_rede
from estrutura import estrutura
from fila import fila
from fluxo import fluxo
from forcas import forcas
from ftle import ftle
from garimpo import aplica, garimpo
from geodesicas import geodesicas
from gradiente_raio import gradiente_raio
from indice import indice
from calibracao import calibracao
from distancia_quantis import distancia_quantis
from histograma import histograma
from largura import largura
from nucleo import nucleo
from alinhamento import alinhamento
from exponencial import exponencial
from movel import movel
from reducao import reducao
from classes import classes
from escalas_mapa import escalas_mapa
from moran import acaso_moran, moran
from andrews import andrews
from melhor_ordem import melhor_ordem
from ordens_eixos import ordens_eixos
from seriacao import seriacao
from trocas import trocas
from graduacao import graduacao
from grupos import grupos
from rotulos import rotulos
from guttman import estresse, guttman
from integra import integra
from krigagem import krigagem
from lacos import lacos
from kmedias import kmedias
from lupa import lupa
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
from posicoes import posicoes
from preintegra import preintegra
from procrustes import procrustes
from projeta import projeta
from quadrificado import fatias, quadrificado
from permutacao import permutacao
from poucos import poucos
from tfidf import tfidf
from envoltoria import envoltoria
from roc import roc
from tutte import tutte
from ultrametrica import ultrametrica
from vetores_palavras import vetores_palavras
from williams import williams
from qualidade import qualidade
from rk4 import rk4
from sorteia import sorteia
from tsne import gradiente, tsne
from umap import umap
from vizinhos_comuns import vizinhos_comuns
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


def test_componentes_projecao_otima():
    g = np.random.default_rng(0)
    X = g.standard_normal((50, 6)) @ g.standard_normal((6, 6)) + 3
    Y, V, l = principais(X, 2)
    Z = X - X.mean(0)
    assert np.allclose(Y.var(0, ddof=1), l[:2]) and np.allclose(V.T @ V, np.eye(2))
    assert np.isclose(((Z - Y @ V.T)**2).sum(), 49 * l[2:].sum())
    for _ in range(50):
        W = np.linalg.qr(g.standard_normal((6, 2)))[0]
        assert (Z @ W).var(0, ddof=1).sum() <= l[:2].sum() + 1e-9


def test_posicoes_dualidade_e_estrela():
    X = np.random.default_rng(1).standard_normal((20, 3)) * [3, 2, 1]
    D = np.linalg.norm(X[:, None] - X, axis=-1)
    Y, a = posicoes(D, 3)
    assert np.allclose(np.linalg.norm(Y[:, None] - Y, axis=-1), D)
    P, _, l = principais(X, 3)
    assert np.allclose(abs(Y), abs(P)) and np.allclose(a[:3], 19 * l)
    E = 2. * (1 - np.eye(4))
    E[0, 1:] = E[1:, 0] = 1
    assert np.allclose(posicoes(E, 2)[1], [2, 2, 0, -.25])


def test_procrustes_recupera():
    g = np.random.default_rng(2)
    Z = g.standard_normal((15, 2))
    Q = np.linalg.qr(g.standard_normal((2, 2)))[0]
    assert np.allclose(procrustes(Z @ Q + 5, Z), Z)


def test_acaso_conserva_variancia_total():
    X = np.random.default_rng(3).standard_normal((40, 5))
    X[:, 1] = X[:, 0]
    assert np.isclose(acaso(X, 1, .5).sum(), X.var(0, ddof=1).sum())
    assert principais(X, 1)[2][0] > acaso(X)[0]


def test_sorteia_e_vizinhos():
    X = np.random.default_rng(4).standard_normal((60, 300))
    n = lambda Z: np.linalg.norm(Z[:, None] - Z, axis=-1)[np.triu_indices(60, 1)]
    r = (n(sorteia(X, 2000)) / n(X))**2
    assert .8 < r.min() and r.max() < 1.2
    assert vizinhos_comuns(X, X).min() == 1 and vizinhos_comuns(X, 2 * X + 1).min() == 1


def distancias(X):
    return np.linalg.norm(X[:, None] - X, axis=-1)


def test_guttman_majora():
    g = np.random.default_rng(0)
    D, Y = distancias(g.standard_normal((30, 5))), g.standard_normal((30, 2))
    Y -= Y.mean(0)
    for _ in range(40):
        Z = guttman(D, Y)
        assert estresse(D, Z) <= estresse(D, Y) - 30 * ((Z - Y)**2).sum() + 1e-9
        Y = Z


def test_geodesicas_semicirculo():
    t = np.linspace(0, np.pi, 200)
    G = geodesicas(distancias(np.c_[np.cos(t), np.sin(t)]), 2)
    assert np.isclose(G[0, -1], np.pi, rtol=1e-3)


def test_afinidades_invariantes():
    X = np.random.default_rng(1).standard_normal((40, 4))
    P = afinidades(distancias(X), 7)
    H = -(P * np.log(np.where(P > 0, P, 1))).sum(1)
    assert np.allclose(np.exp(H), 7) and np.allclose(P.sum(1), 1)
    # os itens do teorema dos dados quase equidistantes
    c = 1e4
    E = distancias(np.c_[X, np.sqrt(c / 2) * np.eye(40)] / np.sqrt(c))
    e = E[np.triu_indices(40, 1)]
    assert e.min() >= 1 and e.max() < 1.01
    assert np.allclose(afinidades(E, 7), P, atol=1e-6)


def test_gradiente_tsne():
    g = np.random.default_rng(2)
    P = afinidades(distancias(g.standard_normal((12, 3))), 4)
    P, Y = (P + P.T) / 24, g.standard_normal((12, 2))
    fora = ~np.eye(12, dtype=bool)
    C = lambda Y: (P * np.log(np.where(fora, P, 1) / np.where(fora, gradiente(P, Y)[1], 1))).sum()
    G, h = gradiente(P, Y)[0], 1e-5
    for i, a in ((0, 0), (3, 1), (11, 0)):
        E = np.zeros_like(Y)
        E[i, a] = h
        assert np.isclose((C(Y + E) - C(Y - E)) / 2 / h, G[i, a], rtol=1e-4)


def test_mapas_separam_grupos():
    g = np.random.default_rng(3)
    X = g.standard_normal((90, 10)) + 12 * np.repeat(np.eye(3, 10), 30, 0)
    D, r = distancias(X), np.repeat([0, 1, 2], 30)
    for Y in (tsne(D, 10, X[:, 3:5])[0], umap(D, 10, X[:, :2])):
        E = distancias(Y) + np.diag(np.full(90, np.inf))
        assert (r[E.argmin(1)] == r).all()


def test_qualidade_extremos():
    x = np.arange(20.)[:, None]
    D = distancias(x)
    assert all(np.allclose(q, 1) for q in qualidade(D, D, 3))
    v, T, K = qualidade(D, D.max() - D + 100 * (D > 0), 3)
    # o item 0 tem na figura os vizinhos mais distantes
    assert v[0] == 0 and np.isclose(T[0], 0) and np.isclose(K[0], 0)


def arvore_ao_acaso(n, g):
    filhos = [[] for _ in range(n)]
    for v in range(1, n):
        filhos[g.integers(v)].append(v)
    return filhos


def test_camadas_regras():
    g = np.random.default_rng(4)
    for n in (2, 9, 40, 120):
        filhos = arvore_ao_acaso(n, g)
        P = camadas(filhos)
        assert len(P) == n
        for v, f in enumerate(filhos):
            if f:
                assert np.isclose(P[v][0], (P[f[0]][0] + P[f[-1]][0]) / 2)
                assert all(P[c][1] == P[v][1] + 1 for c in f)
        fila, niveis = [0], []
        while fila:                       # nós de cada nível, na ordem da árvore
            niveis.append([P[v][0] for v in fila])
            fila = [c for v in fila for c in filhos[v]]
        assert all((np.diff(x) >= 1 - 1e-9).all() for x in niveis)


def test_camadas_subarvores_iguais():
    # os nós 1 e 3 têm subárvores iguais
    P = camadas([[1, 2, 3], [4, 5], [], [6, 7], [8], [], [9], [], [], []])
    for a, b in ((4, 6), (5, 7), (8, 9)):
        assert np.isclose(P[a][0] - P[1][0], P[b][0] - P[3][0])


def test_treemaps():
    g = np.random.default_rng(5)
    for n in (1, 2, 5, 30):
        for _ in range(20):
            a = np.sort(np.exp(g.standard_normal(n)))[::-1]
            for metodo in (bissecao, quadrificado, fatias):
                R = np.array(metodo(a, 0, 0, 2., 1.))
                assert np.allclose(R[:, 2] * R[:, 3], 2 * a / a.sum())
                assert (R[:, :2] > -1e-9).all() and (R[:, 0] + R[:, 2] < 2 + 1e-9).all()
                assert (R[:, 1] + R[:, 3] < 1 + 1e-9).all()
            w, h = np.array(bissecao(a, 0, 0, 2., 1.))[:, 2:].T
            assert np.maximum(w / h, h / w).max() <= max(3, 1 + a[0] / a[-1]) + 1e-9


def test_ultrametrica():
    g = np.random.default_rng(6)
    D = distancias(g.standard_normal((25, 3)))
    U = ultrametrica(D)
    assert (U <= D + 1e-12).all()
    assert (U[:, None] <= np.maximum(U[:, :, None], U[None]) + 1e-12).all()
    R = g.uniform(-.1, .1, D.shape)
    R = np.triu(R, 1) + np.triu(R, 1).T
    assert abs(ultrametrica(D + R) - U).max() <= abs(R).max() + 1e-12


def rede_ao_acaso(n, p, g):
    A = np.triu(g.random((n, n)) < p, 1) * 1.
    i = np.arange(n - 1)
    A[i, i + 1] = 1                       # um caminho garante a conexão
    return A + A.T


def test_cruzamentos():
    completa = np.argwhere(np.triu(np.ones((5, 5)), 1))
    t = 2 * np.pi * np.arange(5) / 5
    Y = np.c_[np.cos(t), np.sin(t)]
    assert cruzamentos(Y, completa) == 5  # as diagonais do pentágono
    assert cruzamentos(np.array([[0, 0], [4, 0], [0, 4], [1, 1.1], [1.5, 1]]), completa) == 1  # quatro convexos e um dentro


def test_desenho_ao_acaso():
    g = np.random.default_rng(7)
    E = np.argwhere(np.triu(np.ones((8, 8)), 1))
    c = [cruzamentos(g.random((8, 2)), E) for _ in range(3000)]
    assert np.isclose(np.mean(c), 25 / 36 * 70, rtol=.02)


def test_forcas_escala():
    g = np.random.default_rng(8)
    A = rede_ao_acaso(20, .2, g)
    for a in (1, 2, 3):
        Y = forcas(A, g.standard_normal((20, 2)), a)
        d = distancias(Y)
        assert np.isclose((A * d**(a + 1)).sum() / 2, 190, rtol=1e-3)


def test_espectral():
    n = 12
    A = np.diag(np.ones(n - 1), 1)
    lam, Y = espectral(A + A.T)
    assert np.isclose(lam[0], 2 - 2 * np.cos(np.pi / n))
    x = np.cos(np.pi * (np.arange(n) + .5) / n)
    assert np.isclose(abs(Y[:, 0] @ x), np.linalg.norm(x))
    z = 2 * x**2 - 1
    assert np.isclose(abs(Y[:, 1] @ z), np.linalg.norm(z))
    B = rede_ao_acaso(15, .3, np.random.default_rng(9))
    lam, Y = espectral(B)
    assert np.isclose((B * distancias(Y)**2).sum() / 2, lam.sum())


def test_estresse_rede():
    n = 7
    A = np.diag(np.ones(n - 1), 1)
    Y, e = estresse_rede(A + A.T, np.c_[np.arange(n) * 1.3, np.sin(np.arange(n))], 2000)
    assert e < 1e-5                       # um caminho não tem erro
    B = rede_ao_acaso(15, .2, np.random.default_rng(10))
    Y = np.random.default_rng(1).standard_normal((15, 2))
    s = [estresse_rede(B, Y, k)[1] for k in (0, 1, 2, 5, 20)]
    assert all(b <= a + 1e-9 for a, b in zip(s, s[1:])) and s[-1] > 0


def test_tutte():
    # prisma: duas faces de 5 nós ligadas uma à outra
    i = np.arange(5)
    A = np.zeros((10, 10))
    for a, b in ((i, (i + 1) % 5), (i + 5, (i + 1) % 5 + 5), (i, i + 5)):
        A[a, b] = A[b, a] = 1
    Y = tutte(A, i)
    assert np.allclose(Y[5:], (A @ Y)[5:] / 3)
    assert cruzamentos(Y, np.argwhere(np.triu(A))) == 0


def test_tfidf():
    C = np.array([[2, 1, 0, 3], [4, 0, 1, 3], [1, 0, 0, 9.]])
    X = tfidf(np.vstack([C, [1, 1, 1, 0]]))
    assert np.allclose(np.linalg.norm(X, axis=1), 1)
    assert np.allclose(X[:, 0], 0)        # a palavra está em todos os textos


def test_distancia_de_contagens():
    g = np.random.default_rng(11)
    p = np.array([.5, .3, .2])
    x, y = g.multinomial(40, p, 40000), g.multinomial(100, p, 40000)
    q = p @ p
    assert np.isclose(((x - y)**2).sum(1).mean(), 60**2 * q + 140 * (1 - q), rtol=.01)


def test_vetores_palavras():
    g = np.random.default_rng(12)
    t = np.concatenate([g.permutation(5) + 5 * (k % 2) for k in np.repeat(np.arange(200), 10)])
    U, s, V = vetores_palavras(t, 10, 3, 2)
    assert (np.diff(s) <= 0).all()
    W = U * s
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    c = W @ W.T                           # os dois assuntos se separam
    assert c[:5, :5].min() > .9 and abs(c[:5, 5:]).max() < .2


def test_poucos():
    g = np.random.default_rng(13)
    V, a = g.standard_normal((12, 3)), g.dirichlet(np.ones(12))
    b = poucos(a, V, a)
    assert np.allclose(b @ V, a @ V) and np.isclose(b.sum(), 1)
    assert (b >= 0).all() and (b > 1e-9).sum() <= 4 and abs(a - b).max() > .05


def test_fluxo():
    F = np.random.default_rng(14).random((4, 50))
    G = {m: fluxo(F, m) for m in ("zero", "simetrico", "calmo")}
    assert all(np.allclose(np.diff(g, axis=0), F) for g in G.values())
    assert np.allclose(G["simetrico"][0], -G["simetrico"][-1])
    c = {m: (np.diff(g)**2).sum() for m, g in G.items()}
    assert c["calmo"] < c["simetrico"] and c["calmo"] < c["zero"]
    assert np.allclose(np.diff(G["calmo"]).sum(0), 0)


def test_espectrograma():
    R, m = 1000, 100
    t = np.arange(R) / R
    S = espectrograma(np.sin(2 * np.pi * 120 * t), m, 50)
    assert (S.argmax(0) == 12).all()      # 120 Hz, em passos de 10 Hz
    x = np.random.default_rng(15).standard_normal(200000)
    assert np.allclose(espectrograma(x, m, 50)[5:45].mean(), 1, rtol=.02)


def test_lupa():
    c, M = np.array([.2, -.1]), 5
    t = np.linspace(0, 2 * np.pi, 9)
    borda = c + np.c_[np.cos(t), np.sin(t)]
    assert np.allclose(lupa(borda, c, M), borda)
    assert np.allclose(lupa(c + [1e-6, 0], c, M) - c, [M * 1e-6, 0], atol=1e-10)
    fora = c + 1.5 * np.c_[np.cos(t), np.sin(t)]
    assert np.allclose(lupa(fora, c, M), fora)


def test_cubo():
    g = np.random.default_rng(16)
    x, y = g.integers(8, size=(2, 500))
    S = cubo(x, y, 8)
    for j, k in ((0, 8), (2, 5), (7, 8)):
        assert (escova(S, j, k) == np.bincount(x[(y >= j) & (y < k)], minlength=8)).all()


def test_garimpo():
    g = np.random.default_rng(17)
    K, y = g.integers(5, size=(400, 3)), g.integers(2, size=400)
    z, f, m = garimpo(K, y, 5, 30)
    d = aplica(K, f)
    p = y.mean()
    assert d.sum() >= 30 and m > 100
    assert np.isclose(z, (y[d].sum() - d.sum() * p) / np.sqrt(d.sum() * p * (1 - p)))
    y = ((K[:, 0] >= 3) & (K[:, 2] < 2)) * 1          # um subgrupo de verdade
    assert garimpo(K, y, 5, 30)[1] == (0, 3, 5, 2, 0, 2)


def test_kmedias():
    X = np.array([[0, 0], [0, 1], [3, 0], [3, 1.]])
    assert np.isclose(kmedias(X, np.array([[1.5, 0], [1.5, 1]]))[2], 9)
    assert np.isclose(kmedias(X, X[[0, 2]])[2], 1)
    g = np.random.default_rng(18)
    X = g.random((200, 2))
    e = [kmedias(X, X[:6], p)[2] for p in (1, 2, 3, 5, 50)]
    assert all(b <= a + 1e-12 for a, b in zip(e, e[1:]))


def test_roc():
    g = np.random.default_rng(19)
    y = g.integers(2, size=300)
    s = np.round(y + g.standard_normal(300), 1)       # com empates
    f, v = roc(s, y)
    assert np.isclose(((f[1:] - f[:-1]) * (v[1:] + v[:-1]) / 2).sum(), auc(s, y))
    h = envoltoria(f, v)
    for k in (.1, .7, 1, 4):
        assert np.isclose((v - k * f).max(), (v - k * f)[h].max())


def test_fila():
    g = np.random.default_rng(20)
    x, y = g.standard_normal((2, 30))
    lugares = []
    for _ in range(400):
        F, k = fila(x, y, 5, g)
        assert len(F) == 5 and (F[k][1] == y).all()
        assert all(np.allclose(np.sort(v), np.sort(y)) for _, v in F)
        lugares.append(k)
    assert np.bincount(lugares, minlength=5).min() > 50


def test_williams():
    for n in (2, 4, 6, 10):
        W = williams(n)
        assert (np.sort(W, 0) == np.arange(n)[:, None]).all()
        assert (np.sort(W, 1) == np.arange(n)).all()
        pares = {(a, b) for l in W for a, b in zip(l, l[1:])}
        assert len(pares) == n * (n - 1)


def test_permutacao():
    g = np.random.default_rng(21)
    # seis diferenças de mesmo sinal: o valor exato é 2 / 64
    assert np.isclose(permutacao(np.arange(1., 7), 40000, g), 2 / 64, rtol=.1)
    p = np.array([permutacao(g.standard_exponential(8) * g.choice([-1, 1], 8), 99, g) for _ in range(2000)])
    assert (p <= .05).mean() < .065 and (p <= .2).mean() < .23


def test_bradley():
    assert np.isclose(np.diff(bradley(np.array([[0, 10.], [30, 0]])))[0], np.log(3))
    c = np.array([[0, 8, 2], [2, 0, 8], [8, 2, 0.]])
    assert np.allclose(bradley(c), 0)
    t = np.array([.8, .1, -.9])
    V = 1000 / (1 + np.exp(t - t[:, None]))
    np.fill_diagonal(V, 0)
    assert np.allclose(bradley(V), t)


def test_graduacao():
    assert np.allclose(graduacao(13.2, 87.9, 10), np.arange(20, 81, 10))
    assert np.allclose(graduacao(0, 1, 5), np.arange(0, 1.1, .2))
    g = np.random.default_rng(22)
    for _ in range(300):
        a, L, m = g.normal(0, 50), np.exp(g.normal(0, 4)), int(g.integers(4, 15))
        t = graduacao(a, a + L, m)
        q = t[1] - t[0] if len(t) > 1 else L
        assert t.min() >= a - 1e-6 * L and t.max() <= a + L * (1 + 1e-6)
        assert len(t) in (int(L / q), int(L / q) + 1) or np.isclose(L / q, round(L / q))
        assert len(t) < 2 or m / 2.5 - 1e-9 < L / q <= m + 1e-9


def test_rotulos():
    g = np.random.default_rng(23)
    P, w, h = g.random((60, 2)), .15, .06
    R = rotulos(P, w, h)
    q = np.array(list(R.values()))
    d = abs(q[:, None] - q) + 9 * np.eye(len(q))[:, :, None]
    assert ((d[..., 0] > w) | (d[..., 1] > h)).all()
    for i, (x, y) in R.items():           # um canto do rótulo está no ponto
        assert min(abs(P[i, 0] - x), abs(P[i, 0] - x - w)) < 1e-12
        assert min(abs(P[i, 1] - y), abs(P[i, 1] - y - h)) < 1e-12
    assert 10 < len(R) < 60


def test_histograma_e_nucleo():
    x = np.random.default_rng(24).normal(size=300)
    e, d = histograma(x, .4, .1)
    c, _ = np.histogram(x, e)
    assert np.allclose(d, c / (300 * .4)) and np.isclose((d * .4).sum(), 1)
    t = np.linspace(-9, 9, 4001)
    f = nucleo(x, t, .5)
    assert np.isclose(f.sum() * (t[1] - t[0]), 1)
    assert np.isclose((f * t**2).sum() * (t[1] - t[0]) - x.mean()**2, x.var() + .25)
    # média dos histogramas em todas as origens: soma de triângulos
    m = np.mean([d[np.searchsorted(e, .3, "right") - 1] for e, d in
                 (histograma(x, .4, o) for o in (np.arange(2000) + .5) * .4 / 2000)])
    assert np.isclose(m, np.maximum(1 - abs(.3 - x) / .4, 0).mean() / .4, atol=1e-3)
    assert np.isclose(largura(np.arange(1001.)), 1000 / 1001 ** (1 / 3))


def test_distancia_quantis():
    g = np.random.default_rng(25)
    x, y = g.normal(size=40), g.normal(1, 2, 40)
    w = distancia_quantis(x, y)
    assert np.isclose(w, abs(np.sort(x) - np.sort(y)).mean())
    assert all(abs(x - g.permutation(y)).mean() >= w for _ in range(50))
    assert np.isclose(distancia_quantis(x, x + .7), .7)
    assert np.isclose(distancia_quantis(np.array([1., 4, 6]), np.array([5., 2, 2])), 4 / 3)


def test_calibracao():
    p = np.tile([.4, .6], 50)
    y = np.tile([1., 0.], 50)
    assert np.isclose(calibracao(p, y, 1)[3], 0) and np.isclose(calibracao(p, y, 2)[3], .6)
    g = np.random.default_rng(26)
    E = []
    for _ in range(200):
        p = g.random(400)
        y = (g.random(400) < p) * 1.
        E.append(calibracao(p, y, 16)[3])
        assert calibracao(p, y, 8)[3] <= E[-1] + 1e-12
    assert np.mean(E) < .5 * np.sqrt(16 / 400)


def test_medias_moveis():
    y = np.random.default_rng(27).normal(size=50)
    m = movel(y, 3)
    assert np.isclose(m[10], y[7:14].mean()) and np.isclose(m[0], y[:4].mean())
    s = exponencial(y, .8)
    p = .8 ** np.arange(20)[::-1]
    assert np.isclose(s[19], (p * y[:20]).sum() / p.sum())
    r = exponencial(np.arange(2000.), .9)      # atraso de 9 passos em uma reta
    assert np.isclose(r[-1], 1999 - 9)


def test_reducao():
    g = np.random.default_rng(28)
    t, y, w = np.sort(g.random(3000)), g.normal(size=3000).cumsum(), 40
    k = reducao(t, y, w)
    assert len(k) <= 4 * w and (np.diff(k) > 0).all()

    def alturas(t, y):                       # menor e maior altura em cada coluna
        b = np.linspace(t[0], t[-1], w + 1)
        v = np.interp(b, t, y)
        c = np.minimum(((t - t[0]) / (t[-1] - t[0]) * w).astype(int), w - 1)
        return np.array([[min(v[j], v[j + 1], *y[c == j]), max(v[j], v[j + 1], *y[c == j])]
                         for j in range(w)])
    assert np.allclose(alturas(t, y), alturas(t[k], y[k]))


def test_alinhamento():
    assert alinhamento([1, 1, 1], [1]) == 0 and alinhamento([1, 1, 1], [0]) == 3
    g = np.random.default_rng(29)
    x, y = g.normal(size=4), g.normal(size=5)

    def todos(i, j):                         # enumeração de todos os alinhamentos
        c = abs(x[i] - y[j])
        antes = [todos(a, b) for a, b in ((i-1, j-1), (i-1, j), (i, j-1)) if min(a, b) >= 0]
        return c + min(antes, default=0)
    assert np.isclose(alinhamento(x, y), todos(3, 4))


def test_escalas_mapa():
    p = .8
    assert np.allclose(escalas_mapa(lambda l, q: (l, np.arctanh(np.sin(q))), .3, p), 1 / np.cos(p))
    assert np.isclose(escalas_mapa(lambda l, q: (l, np.sin(q)), .3, p).prod(), 1)

    def azimutal(l, q):                      # centrado no polo norte
        r = np.pi / 2 - q
        return r * np.cos(l), r * np.sin(l)
    r = np.pi / 2 - p
    assert np.allclose(escalas_mapa(azimutal, .3, p), [r / np.sin(r), 1])


def test_classes():
    from itertools import combinations
    assert np.allclose(classes(np.array([1., 2, 3, 10, 11, 20]), 3), [3, 11, 20])
    g = np.random.default_rng(30)
    for k in (1, 2, 4):
        x = np.sort(np.exp(g.normal(size=10)))

        def soma(c):
            return sum(((v - v.mean())**2).sum() for v in np.split(x, c))
        c = np.searchsorted(x, classes(x, k)[:-1]) + 1
        assert np.isclose(soma(c), min(soma(list(q)) for q in combinations(range(1, 10), k - 1)))


def test_moran():
    n = 12
    W = np.eye(n, k=1) + np.eye(n, k=-1)
    g = np.random.default_rng(31)
    assert moran(np.arange(n), W) > .6 and np.isclose(moran(np.arange(n) % 2, W), -1)
    R = acaso_moran(np.exp(g.normal(size=n)), W, 20000, g)
    assert abs(R.mean() + 1 / (n - 1)) < 5 * R.std() / np.sqrt(20000)


def test_trocas():
    from scipy.stats import kendalltau
    g = np.random.default_rng(32)
    x, y = g.random((2, 40))
    assert np.isclose(kendalltau(x, y).statistic, 1 - 4 * trocas(x, y) / (40 * 39))


def test_ordens_eixos():
    for d in (2, 6, 14):
        O = ordens_eixos(d)
        assert len(O) == d // 2 and all(sorted(o) == list(range(d)) for o in O)
        pares = [frozenset(p) for o in O for p in zip(o, o[1:])]
        assert len(set(pares)) == len(pares) == d * (d - 1) // 2


def test_melhor_ordem():
    from itertools import permutations
    C = np.random.default_rng(33).random((6, 6))
    C += C.T

    def f(o):
        return sum(C[a, b] for a, b in zip(o, o[1:]))
    o = melhor_ordem(C)
    assert sorted(o) == list(range(6)) and np.isclose(f(o), min(map(f, permutations(range(6)))))


def test_andrews():
    X = np.random.default_rng(34).normal(size=(2, 6))
    t = np.linspace(-np.pi, np.pi, 4000, endpoint=False)
    a, b = andrews(X, t)
    assert np.isclose(((a - b)**2).mean() * 2, ((X[0] - X[1])**2).sum())


def test_seriacao():
    x = np.random.default_rng(35).random(40)
    d = np.diff(x[seriacao(np.exp(-abs(x[:, None] - x)))])
    assert (d > 0).all() or (d < 0).all()


def test_falta():
    g = np.random.default_rng(41)
    x = g.uniform(0, 1, 200000)
    y = x + g.normal(size=len(x))
    m = y.mean()
    y[g.random(len(x)) < x] = np.nan
    vista, certa = falta(x, y, 50)
    assert vista < m - .1 and abs(certa - m) < .02
    # a fórmula do viés vale exatamente na tabela completa
    z = np.arange(10.)
    r = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 0])
    p = r.mean()
    assert np.isclose(z[r == 1].mean() - z.mean(), np.corrcoef(z, r)[0, 1] * z.std() * np.sqrt((1 - p) / p))


def test_dependencia():
    X = np.random.default_rng(42).normal(size=(30, 3))
    t = np.linspace(-1, 1, 7)
    C, m = dependencia(lambda Z: Z[:, 0]**2 + Z[:, 1] * Z[:, 2], X, 0, t)
    assert np.allclose(C - C[:, :1], t**2 - t[0]**2)
    assert np.allclose(m - m[0], t**2 - t[0]**2)
    C, m = dependencia(lambda Z: Z[:, 0] * Z[:, 1], X, 0, t)
    assert np.allclose(m, t * X[:, 1].mean())


def test_shapley():
    v = {(): 0, (0,): 80, (1,): 60, (2,): 0, (0, 1): 90, (0, 2): 80, (1, 2): 60, (0, 1, 2): 90}
    assert np.allclose(shapley(lambda S: v[tuple(sorted(S))], 3), [55, 35, 0])
    # modelo linear: w (x - m), mesmo com colunas dependentes
    g = np.random.default_rng(43)
    X = g.normal(size=(50, 4)) @ g.normal(size=(4, 4))
    w, x = g.normal(size=(2, 4))

    def nota(S):
        Z = X.copy()
        Z[:, list(S)] = x[list(S)]
        return (Z @ w).mean()
    assert np.allclose(shapley(nota, 4), w * (x - X.mean(0)))


def test_nomes_grupos():
    N = np.array([[9, 0, 5, 1], [8, 1, 5, 0], [0, 7, 5, 0], [0, 9, 5, 0]])
    r = np.array([0, 0, 1, 1])
    N[1, 1] = 0
    assert nomes_grupos(N, r, 1).ravel().tolist() == [0, 1]


def test_direcao():
    A = np.zeros((5, 5), int)
    for i, j in ((1, 2), (1, 3), (2, 4), (3, 4), (1, 4), (4, 5)):
        A[i - 1, j - 1] = 1
    assert niveis_direcao(A).tolist() == [0, 1, 1, 2, 3]
    A[4, 0] = 1
    with pytest.raises(ValueError):
        niveis_direcao(A)
    # há uma ordem sem cruzamentos, e o baricentro a acha
    g = np.random.default_rng(44)
    for _ in range(20):
        A = np.zeros((14, 14), int)
        baixo = 7 + g.permutation(7)
        for k in range(7):
            A[k, baixo[k]] = 1
            A[k, baixo[min(k + 1, 6)]] = 1
        c = np.repeat([0, 1], 7)
        assert cruzamentos_camadas(A, baricentro(A, c, 1)) == 0
    A = np.zeros((4, 4), int)
    A[0, 3] = A[1, 2] = 1
    assert cruzamentos_camadas(A, [np.array([0, 1]), np.array([2, 3])]) == 1


def test_velocidade():
    g = np.random.default_rng(45)
    dados = g.normal(size=(5, 2))
    x = g.normal(size=(6, 2))
    assert np.allclose(velocidade(x, 0., dados), dados.mean(0) - x)
    # v = (x + (1 - t) grad ln rho) / t, com o gradiente por diferenças
    t, h = .6, 1e-5

    def lnrho(x):
        return np.log(np.exp(-((x[:, None] - t * dados)**2).sum(-1) / (2 * (1 - t)**2)).sum(1))
    G = np.stack([(lnrho(x + h * e) - lnrho(x - h * e)) / (2 * h) for e in np.eye(2)], 1)
    assert np.allclose(velocidade(x, t, dados), (x + (1 - t) * G) / t, atol=1e-6)
    x = g.normal(size=(40, 2))
    for k in range(2000):
        x = x + velocidade(x, k / 2000, dados) / 2000
    assert np.sqrt(((x[:, None] - dados)**2).sum(-1)).min(1).max() < 1e-2


def test_mancha():
    c, S = mancha([0, 0, 4.], .01 * np.eye(3), 2.)
    assert np.allclose(c, 0) and np.allclose(S, .01 * (2 / 4)**2 * np.eye(2))
    g = np.random.default_rng(46)
    M = g.normal(size=(3, 3)) * .01
    p0 = np.array([.5, -.3, 5.])
    P = p0 + g.normal(size=(200000, 3)) @ M.T
    c, S = mancha(p0, M @ M.T, 1.5)
    q = 1.5 * P[:, :2] / P[:, 2:]
    assert np.allclose(q.mean(0), c, atol=1e-4) and np.allclose(np.cov(q.T), S, rtol=.03, atol=1e-7)


def test_autocorrelacao():
    t = np.arange(2400)
    r = autocorrelacao(np.cos(2 * np.pi * t / 24), 24)
    assert np.isclose(r[0], 1) and r[24] > .98 and r[12] < -.98
    r = autocorrelacao(np.random.default_rng(47).normal(size=4000), 200)[1:]
    assert .9 < (abs(r) < 1.96 / np.sqrt(4000)).mean() < .99
