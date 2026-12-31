from itertools import combinations


def testa_figura(exemplos, objeto, figura):
    """Conta os pares que a figura confunde e os pares em
    que ela alucina, em uma lista de representações."""
    confunde = alucina = 0
    for a, b in combinations(exemplos, 2):
        mesmo_dado = objeto(a) == objeto(b)
        mesma_figura = figura(a) == figura(b)
        confunde += mesma_figura and not mesmo_dado
        alucina += mesmo_dado and not mesma_figura
    return confunde, alucina
