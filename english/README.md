# Code of the book Theory of Visualization

Python programs of the book *Theory of Visualization: mathematical foundations for Data Science and Artificial Intelligence*. The book shows only short excerpts. Here are the complete functions and the programs that generate the figures and the numbers in the tables.

This folder is the English version of the code in the parent folder, which goes with the Portuguese edition, *Teoria da Visualização*. The two versions do the same computations; only the names, the comments and the text in the figures change.

Volume 1, Fields: Chapters 1 to 11. Volume 2, Information: Chapters 12 to 23.

## How to use

```
cd english
python -m pip install -r requirements.txt
python figures/figures_ch1.py              # all the figures and tables of Chapter 1
python figures/figures_ch5.py tab_torus    # only the torus table, of Chapter 5
python -m pytest tests
```

The figures are written to `output/`, and the numbers in the tables, to the screen. In Chapter 5, `fig_knee` is the slowest part.

## What is in each folder

| Folder | Contents |
| --- | --- |
| `python/` | one function per file, with the name used in the book |
| `figures/` | programs for the figures and the tables, one per chapter |
| `tests/` | automatic tests of the functions |
| `../dados/` | real data, shared with the Portuguese version; see [DATA.md](DATA.md) |

| Chapter | Functions |
| --- | --- |
| 1. The figure as a map | `auc`, `occupancy`, `check_figure` |
| 2. Data, grids and reconstruction | `multilinear`, `cubic`, `kriging` |
| 3. Perception and color | `cielab`, `uniformize`, `palette` |
| 4. From the scene to the image | `project`, `zbuffer`, `composite` |
| 5. Isolines and isosurfaces | `marching_squares`, `loops`, `marching_cubes`, `marching_tetrahedra`, `active_cells`, `mesh_measures`, `classifier` |
| 6. Volumes | `integrate`, `preintegrate`, `ray_gradient`, `splat` |
| 7. Vector fields and lines | `rk4`, `seed_streamlines`, `lic`, `transport`, `velocity` |
| 8. Vector field topology | `poincare_index`, `critical_points`, `ftle` |
| 9. Tensors | `anisotropy`, `blend`, `structure_tensor`, `degenerate_points` |
| 10. Scalar field topology | `persistence`, `clusters`, `mesh`, `tree` |
| 11. Large data and trust | `levels`, `compress`, `order` |
| 12. Marks, channels and scales | `nice_ticks`, `place_labels` |
| 13. Distributions | `histogram`, `bin_width`, `kernel_density`, `quantile_distance`, `calibration`, `missing`, `example_shift` |
| 14. Time series | `moving_average`, `exponential`, `thin_series`, `alignment`, `autocorrelation`, `example_losses` |
| 15. Maps | `map_scales`, `classes`, `moran`, `example_maps` |
| 16. Multivariate data | `swaps`, `axis_orders`, `best_order`, `andrews`, `seriation`, `example_parity` |
| 17. Linear projections and distances | `components`, `parallel_analysis`, `positions`, `procrustes`, `random_projection`, `shared_neighbors` |
| 18. Nonlinear projections | `guttman`, `geodesics`, `affinities`, `tsne`, `umap`, `quality` |
| 19. Trees and hierarchies | `layered_tree`, `bisection`, `squarified`, `ultrametric` |
| 20. Networks and graphs | `crossings`, `forces`, `spectral`, `tutte`, `graph_stress`, `direction` |
| 21. Text and multimedia | `tfidf`, `word_vectors`, `sparse_weights`, `cluster_names`, `stream`, `spectrogram` |
| 22. Interaction and visual data mining | `fisheye`, `cube`, `dredge`, `kmeans`, `roc`, `upper_hull`, `dependence`, `shapley` |
| 23. Evaluation of figures | `lineup`, `williams`, `permutation_test`, `bradley` |

The marks `# book` and `# end` delimit the excerpt printed in the book.

## License

The code is under the MIT license, in `../LICENSE`. The data have their own licenses: see [DATA.md](DATA.md).

`figures/draw3d.py` and `python/tree.py` come from the package `visci`, by Afonso Paiva Neto and Antonio Castelo Filho (2026), also under the MIT license, and were translated here: https://github.com/antoniocastelofilho/softwares-livros-visualizacao
