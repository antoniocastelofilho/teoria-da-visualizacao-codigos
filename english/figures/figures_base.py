"""Common style, data loading and helper functions for the figures."""
from pathlib import Path
import logging
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
code_dir = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(code_dir / "python"), str(code_dir / "figures")]
# inside the book folder the figures go to Figures/; elsewhere, to output/
book = code_dir.parent
output = book / "Figures" if (book / "book.tex").exists() else code_dir / "output"
# the data files are shared with the Portuguese version, in dados/ (see DATA.md)
data_dir = code_dir / "data" if (code_dir / "data").exists() else code_dir.parent / "dados"
FILES = {"knee": "joelho.npz", "catarina": "catarina.npz", "maps": "mapas.npz", "machado": "machado.npz"}
CSV = {"wines": "vinhos.csv", "digits": "digitos.csv"}
KEYS = {"nivel": "level", "costa": "coast", "terra": "land", "contornos": "outlines", "inicio": "start",
        "uf": "state", "palavras": "words", "texto": "text", "titulos": "titles", "anos": "years"}
COLUMNS = {"alcool": "alcohol", "ac_malico": "malic_acid", "cinzas": "ash", "alcalinidade": "alcalinity",
           "magnesio": "magnesium", "fenois": "phenols", "flavonoides": "flavanoids", "nao_flav": "nonflav",
           "proantoc": "proanth", "cor": "color", "matiz": "hue", "prolina": "proline"}

logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 300, "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
WIDTH = 4.95


def load(name):
    """Arrays of a data file, with their names in English."""
    with np.load(data_dir / FILES[name]) as d:
        return {KEYS.get(k, k): d[k] for k in d}


def save(fig, name):
    output.mkdir(exist_ok=True)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def bare(a, title=None):
    a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    if title:
        a.set_title(title)


def main(names, functions):
    """Runs the functions named on the command line, or all of them."""
    for f in [names[k] for k in sys.argv[1:]] or functions:
        print("--", f.__name__)
        f()
