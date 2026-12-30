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


@pytest.mark.parametrize("column", ["Genes", "Lead_genes"])
def test_enrichment_map_counts_shared_genes_once(column):
    df = pd.DataFrame(
        {
            "Term": pd.Categorical(["left", "right", "isolated", "third"]),
            "Adjusted P-value": [0.01, 0.02, 0.03, 0.04],
            column: ["A;B;B;C", "B;D;C", "E", "C"],
        },
        index=[2, 2, 8, 4],
    )
    nodes, edges = enrichment_map(df)

    assert nodes["Term"].tolist() == ["third", "isolated", "right", "left"]
    pairs = edges[["src_idx", "targ_idx"]].values.tolist()
    assert pairs == [[0, 2], [0, 3], [2, 3]]
    for row in edges.itertuples():
        assert nodes.loc[row.src_idx, "Term"] == row.src_name
        assert nodes.loc[row.targ_idx, "Term"] == row.targ_name

    edge = edges.iloc[-1]
    assert edge.jaccard_coef == pytest.approx(2 / 4)
    assert edge.overlap_coef == pytest.approx(2 / 3)
    assert set(edge.overlap_genes.split(",")) == {"B", "C"}
