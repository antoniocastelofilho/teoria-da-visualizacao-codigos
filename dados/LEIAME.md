# Dados

`joelho.npz`: recorte de uma tomografia do corpo masculino do Visible Human Project (National Library of Medicine, EUA). Fonte: https://doi.org/10.5281/zenodo.24544425. Licença CC BY 4.0, diferente da licença dos códigos. O recorte foi convertido para o formato do NumPy: `f` traz os valores em unidades Hounsfield, e `h`, o tamanho do voxel em milímetros.

## `catarina.npz`: furacão Catarina, março de 2004

- Conteúdo, de 55 a 35 graus oeste e de 36 a 20 graus sul, em grade de 0,25 grau: `p`, pressão ao nível do mar, 120 horas a partir de 24 de março, 00 UTC; `u`, `v` (m/s), `w` (Pa/s) e `z` (m) em 27 de março, 12 UTC, em 23 níveis de 1000 a 200 hPa; `costa`, linha de costa. São inteiros de 16 bits: divida `p` por 20, `u` e `v` por 100 e `w` por 1000.
- Origem: reanálise ERA5, ECMWF, Copernicus Climate Change Service (Hersbach e outros, 2020, doi 10.1002/qj.3803). Mudanças: recorte e arredondamento (0,05 hPa na pressão e 0,01 m/s no vento).
- Aviso exigido pela licença Copernicus: contains modified Copernicus Climate Change Service information 2004. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. Texto da licença: https://apps.ecmwf.int/datasets/licences/copernicus/
- Linha de costa: Natural Earth, 1:50 milhões, domínio público.


## `vinhos.csv` e `digitos.csv`

- `vinhos.csv`: 178 vinhos, 13 medidas químicas e o cultivar. Wine, de S. Aeberhard e M. Forina (1992), UCI Machine Learning Repository, https://doi.org/10.24432/C5PC7J
- `digitos.csv`: 1797 dígitos manuscritos de 8 x 8 pontos e o algarismo. Optical Recognition of Handwritten Digits (conjunto de teste), de E. Alpaydin e C. Kaynak (1998), UCI Machine Learning Repository, https://doi.org/10.24432/C50P49
- Licença dos dois: CC BY 4.0. Mudanças: nomes das colunas e formato do arquivo.

## `machado.npz`

- Os dez romances de Machado de Assis (1839 a 1908), em domínio público, como sequência de palavras em minúsculas, sem pontuação nem números: `palavras` (vocabulário em ordem alfabética), `texto` (índice de cada palavra), `inicio` (onde começa cada romance), `titulos` e `anos`.
- Origem: Obra Completa, edição eletrônica do Ministério da Educação, pelo corpus `machado` do NLTK. Mudanças: separação em palavras e retirada do cabeçalho.

## `mapas.npz`

- `terra`: contornos dos continentes, 1:110 milhões. `contornos`, `inicio`, `uf`: contornos das 27 unidades da federação, 1:50 milhões, onde começa cada uma e a sigla. Longitude e latitude em graus, com `nan` entre as partes. Origem: Natural Earth, domínio público, https://www.naturalearthdata.com
- `pop`: população de cada unidade em 2020, soma das estimativas do IBGE para os municípios.
