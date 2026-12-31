# Data

The data files are in the folder `dados/` of the parent folder and are shared with the Portuguese version, so they keep their Portuguese names. The function `load` of `figures/figures_base.py` reads the `.npz` files and gives the arrays English names, which are the ones used below. The names of the columns of `vinhos.csv` are translated by the table `COLUMNS` of the same file. If you copy only the folder `english/`, copy the data files to `english/data/`.

| Name in the code | File |
| --- | --- |
| `knee` | `joelho.npz` |
| `catarina` | `catarina.npz` |
| `wines` | `vinhos.csv` |
| `digits` | `digitos.csv` |
| `machado` | `machado.npz` |
| `maps` | `mapas.npz` |

## `joelho.npz`: knee

Part of a computed tomography scan of the male body of the Visible Human Project (National Library of Medicine, USA). Source: https://doi.org/10.5281/zenodo.24544425. License CC BY 4.0, which differs from the license of the code. The part was converted to the NumPy format: `f` holds the values in Hounsfield units, and `h`, the voxel size in millimeters.

## `catarina.npz`: Hurricane Catarina, March 2004

- Contents, from 55 to 35 degrees west and from 36 to 20 degrees south, on a grid of 0.25 degree: `p`, pressure at sea level, 120 hours from March 24, 00 UTC; `u`, `v` (m/s), `w` (Pa/s) and `z` (m) on March 27, 12 UTC, at 23 levels from 1000 to 200 hPa, listed in `level`; `coast`, the coastline. They are 16-bit integers: divide `p` by 20, `u` and `v` by 100 and `w` by 1000.
- Source: ERA5 reanalysis, ECMWF, Copernicus Climate Change Service (Hersbach et al., 2020, doi 10.1002/qj.3803). Changes: cropping and rounding (0.05 hPa in the pressure and 0.01 m/s in the wind).
- Notice required by the Copernicus license: contains modified Copernicus Climate Change Service information 2004. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. Text of the license: https://apps.ecmwf.int/datasets/licences/copernicus/
- Coastline: Natural Earth, 1:50 million, public domain.

## `vinhos.csv` and `digitos.csv`: wines and digits

- `vinhos.csv`: 178 wines, 13 chemical measurements and the cultivar. Wine, by S. Aeberhard and M. Forina (1992), UCI Machine Learning Repository, https://doi.org/10.24432/C5PC7J
- `digitos.csv`: 1797 handwritten digits of 8 x 8 points and the numeral. Optical Recognition of Handwritten Digits (test set), by E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, https://doi.org/10.24432/C50P49
- License of both: CC BY 4.0. Changes: names of the columns and file format.

## `machado.npz`

- The ten novels of Machado de Assis (1839 to 1908), in the public domain, in the original Portuguese, as a sequence of lowercase words, without punctuation or numbers: `words` (vocabulary in alphabetical order), `text` (index of each word), `start` (where each novel begins), `titles` and `years`.
- Source: Obra Completa, electronic edition of the Brazilian Ministry of Education, through the `machado` corpus of NLTK. Changes: splitting into words and removal of the header.

## `mapas.npz`: maps

- `land`: outlines of the continents, 1:110 million. `outlines`, `start`, `state`: outlines of the 27 federative units of Brazil, 1:50 million, where each one begins and its abbreviation. Longitude and latitude in degrees, with `nan` between the parts. Source: Natural Earth, public domain, https://www.naturalearthdata.com
- `pop`: population of each unit in 2020, the sum of the IBGE estimates for the municipalities.
