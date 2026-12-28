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
            "Term": ["left", "right", "isolated"],
            "Adjusted P-value": [0.01, 0.02, 0.03],
            column: ["A;B;B;C", "B;D;C", "E"],
        },
        index=[2, 8, 4],
    )
    nodes, edges = enrichment_map(df)

    assert set(nodes["Term"]) == {"left", "right", "isolated"}
    assert len(edges) == 1
    edge = edges.iloc[0]
    assert {edge.src_name, edge.targ_name} == {"left", "right"}
    assert nodes.loc[edge.src_idx, "Term"] == edge.src_name
    assert nodes.loc[edge.targ_idx, "Term"] == edge.targ_name
    assert edge.jaccard_coef == pytest.approx(2 / 4)
    assert edge.overlap_coef == pytest.approx(2 / 3)
    assert set(edge.overlap_genes.split(",")) == {"B", "C"}
