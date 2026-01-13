# Replication package: Measuring Perceptions of Personhood with Semantic Proto-role Properties

This repo contains the code to replicate the results in the paper Measuring Perceptions of Personhood with Semantic Proto-role Properties.

## Data

There are several data sources: [SPR1 and SPR2](https://decomp.io/projects/semantic-proto-roles/), [COHA](https://www.english-corpora.org/coha/), the [ACL anthology](https://aclanthology.org/) (collected in 2025), and Reddit. Since the files are very large, a sample of the silver-labeled COHA and ACL data are made available in `data/acl-with-silver-sprl` and `data/coha-with-silver-sprl`, and the full silver-labeled data can be made available on request. The full data used in the pilot analysis for gold SPRL annotations is available in `data/gold-sprl`. The raw text from Reddit is not made available, but all of the entity scores are available in `grouped-and-labeled-data/<category>_entity_scores.csv`.

## Instructions

Get the entity scores from the silver data by running `python get_means.py`. Reproduce the correlations by running `python get_corr.py`. Reproduce the charts in the paper by running `python plot_regressions.py`, for the regressions/entity scatter plots, and `python plot_bar_and_dot.py` for the Reddit plots.