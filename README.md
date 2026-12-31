# Códigos do livro Teoria da Visualização

Programas em Python do livro *Teoria da Visualização: fundamentos matemáticos para Ciência de Dados e Inteligência Artificial*. O livro mostra só trechos curtos. Aqui estão as funções completas e os programas que geram as figuras e os números das tabelas.

Volume 1, Campos: capítulos 1 a 11. Volume 2, Informação: capítulos 12 a 23.

English version: [english/](english/README.md)

## Como usar

```
python -m pip install -r requirements.txt
python figuras/figuras_cap1.py             # todas as figuras e tabelas do capítulo 1
python figuras/figuras_cap5.py tab_toro    # só a tabela do toro, do capítulo 5
python -m pytest testes
```

As figuras saem em `saida/`, e os números das tabelas, na tela. No capítulo 5, `fig_joelho` é a parte mais demorada.

## O que há em cada pasta

| Pasta | Conteúdo |
| --- | --- |
| `python/` | uma função por arquivo, com o nome usado no livro |
| `figuras/` | programas das figuras e das tabelas, um por capítulo |
| `dados/` | dados reais, com origem e licença |
| `testes/` | testes automáticos das funções |

| Capítulo | Funções |
| --- | --- |
| 1. A figura como aplicação | `auc`, `ocupacao`, `testa_figura` |
| 2. Dados, grades e reconstrução | `multilinear`, `cubica`, `krigagem` |
| 3. Percepção e cor | `cielab`, `uniformiza`, `paleta` |
| 4. Da cena à imagem | `projeta`, `zbuffer`, `compoe` |
| 5. Isolinhas e isossuperfícies | `marching_squares`, `lacos`, `marching_cubes`, `marching_tetraedros`, `celulas_ativas`, `medidas_malha`, `classificador` |
| 6. Volumes | `integra`, `preintegra`, `gradiente_raio`, `mancha` |
| 7. Campos vetoriais e linhas | `rk4`, `semeia`, `lic`, `transporta`, `velocidade` |
| 8. Topologia de campos vetoriais | `indice`, `criticos`, `ftle` |
| 9. Tensores | `anisotropia`, `mistura`, `estrutura`, `degenerados` |
| 10. Topologia de campos escalares | `persistencia`, `grupos`, `malha`, `arvore` |
| 11. Dados grandes e confiança | `niveis`, `comprime`, `ordem` |
| 12. Marcas, canais e escalas | `graduacao`, `rotulos` |
| 13. Distribuições | `histograma`, `largura`, `nucleo`, `distancia_quantis`, `calibracao`, `falta`, `exemplo_mudanca` |
| 14. Séries temporais | `movel`, `exponencial`, `reducao`, `alinhamento`, `autocorrelacao`, `exemplo_perdas` |
| 15. Mapas | `escalas_mapa`, `classes`, `moran`, `exemplo_mapas` |
| 16. Dados multivariados | `trocas`, `ordens_eixos`, `melhor_ordem`, `andrews`, `seriacao`, `exemplo_paridade` |
| 17. Projeções lineares e distâncias | `componentes`, `acaso`, `posicoes`, `procrustes`, `sorteia`, `vizinhos_comuns` |
| 18. Projeções não lineares | `guttman`, `geodesicas`, `afinidades`, `tsne`, `umap`, `qualidade` |
| 19. Árvores e hierarquias | `camadas`, `bissecao`, `quadrificado`, `ultrametrica` |
| 20. Redes e grafos | `cruzamentos`, `forcas`, `espectral`, `tutte`, `estresse_rede`, `direcao` |
| 21. Texto e multimídia | `tfidf`, `vetores_palavras`, `poucos`, `nomes_grupos`, `fluxo`, `espectrograma` |
| 22. Interação e mineração visual | `lupa`, `cubo`, `garimpo`, `kmedias`, `roc`, `envoltoria`, `dependencia`, `shapley` |
| 23. Avaliação de figuras | `fila`, `williams`, `permutacao`, `bradley` |

As marcas `# livro` e `# fim` delimitam o trecho impresso no livro.

## Licença

O código tem licença MIT. Os dados têm licença própria: veja `dados/LEIAME.md`.

`figuras/desenho3d.py` e `python/arvore.py` vêm do pacote `visci`, de Afonso Paiva Neto e Antonio Castelo Filho (2026), também com licença MIT: https://github.com/antoniocastelofilho/softwares-livros-visualizacao
