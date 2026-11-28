Input data is not committed. Download the pinned releases with

    phenorank fetch-data --dest data
    phenorank verify-data --dest data   # checks SHA-256 against manifest.json

`manifest.json` records the exact files the published benchmark was run on. HPO data is provided by the
Human Phenotype Ontology project (https://hpo.jax.org, see their license and citation requirements);
phenopacket-store by the Monarch Initiative (https://github.com/monarch-initiative/phenopacket-store).
