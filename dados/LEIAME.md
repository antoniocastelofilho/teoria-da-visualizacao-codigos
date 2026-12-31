# Dados

`joelho.npz`: recorte de uma tomografia do corpo masculino do Visible Human Project (National Library of Medicine, EUA). Fonte: https://doi.org/10.5281/zenodo.24544425. Licença CC BY 4.0, diferente da licença dos códigos. O recorte foi convertido para o formato do NumPy: `f` traz os valores em unidades Hounsfield, e `h`, o tamanho do voxel em milímetros.

## `catarina.npz`: furacão Catarina, março de 2004

- Conteúdo, de 55 a 35 graus oeste e de 36 a 20 graus sul, em grade de 0,25 grau: `p`, pressão ao nível do mar, 120 horas a partir de 24 de março, 00 UTC; `u`, `v` (m/s), `w` (Pa/s) e `z` (m) em 27 de março, 12 UTC, em 23 níveis de 1000 a 200 hPa; `costa`, linha de costa. São inteiros de 16 bits: divida `p` por 20, `u` e `v` por 100 e `w` por 1000.
- Origem: reanálise ERA5, ECMWF, Copernicus Climate Change Service (Hersbach e outros, 2020, doi 10.1002/qj.3803). Mudanças: recorte e arredondamento (0,05 hPa na pressão e 0,01 m/s no vento).
- Aviso exigido pela licença Copernicus: contains modified Copernicus Climate Change Service information 2004. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. Texto da licença: https://apps.ecmwf.int/datasets/licences/copernicus/
- Linha de costa: Natural Earth, 1:50 milhões, domínio público.

