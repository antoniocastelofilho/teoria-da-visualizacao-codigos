from itertools import combinations


def check_figure(examples, object_of, figure_of):
    """Counts the pairs that the figure confuses and those
    that it hallucinates, in a list of representations."""
    confused = hallucinated = 0
    for a, b in combinations(examples, 2):
        same_data = object_of(a) == object_of(b)
        same_figure = figure_of(a) == figure_of(b)
        confused += same_figure and not same_data
        hallucinated += same_data and not same_figure
    return confused, hallucinated
