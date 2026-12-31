"""Estilo comum e funções de apoio das figuras."""
from pathlib import Path
import logging
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
codigos = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(codigos / "python"), str(codigos / "figuras")]
# dentro da pasta do livro, as figuras vão para Figuras/; fora dela, para saida/
livro = codigos.parent
saida = livro / "Figuras" if (livro / "livro.tex").exists() else codigos / "saida"

logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 300, "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
LARG = 4.95


def salva(fig, nome):
    saida.mkdir(exist_ok=True)
    fig.savefig(saida / f"{nome}.pdf")
    plt.close(fig)


def limpa(a, titulo=None):
    a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    if titulo:
        a.set_title(titulo)


def principal(nomes, funcoes):
    """Roda as funções pedidas na linha de comando, ou todas."""
    for f in [nomes[k] for k in sys.argv[1:]] or funcoes:
        print("--", f.__name__)
        f()
