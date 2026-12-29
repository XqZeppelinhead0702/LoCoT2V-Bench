from utils.common import heatmap
from utils.scores import samples


def run():
    heatmap("figure_03", samples()[["PQ", "TVA", "DQ", "TQ", "HERD"]].corr(method="spearman"))
