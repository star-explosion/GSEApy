import pandas as pd
import pytest

from gseapy import enrichment_map


@pytest.mark.parametrize("column", ["Genes", "Lead_genes"])
def test_enrichment_map_splits_categorical_gene_lists(column):
    df = pd.DataFrame(
        {
            "Term": ["left", "right", "isolated"],
            "Adjusted P-value": [0.01, 0.02, 0.03],
            column: pd.Categorical(["CCL2;CD40;THBS4", "CD44;CD40;IL10RB", "EGFR"]),
        }
    )
    _, edges = enrichment_map(df)

    assert edges["overlap_genes"].tolist() == ["CD40"]
    assert edges.iloc[0].jaccard_coef == pytest.approx(1 / 5)
    assert edges.iloc[0].overlap_coef == pytest.approx(1 / 3)
