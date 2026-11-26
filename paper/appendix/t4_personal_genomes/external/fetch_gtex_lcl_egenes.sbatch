#!/bin/bash
#SBATCH --job-name=gtex_lcl_fetch
#SBATCH --account=ACCOUNT
#SBATCH --qos=QOS
#SBATCH --partition=PARTITION
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=logs/gtex_fetch_%j.log
# Stream the public GTEx v8 single-tissue cis-eQTL archive and keep only the LCL eGene table (independent cohort).
set -euo pipefail
mkdir -p "${PREDICTION_TABLES}/t4_personal_genomes/external/gtex_v8" && cd "${PREDICTION_TABLES}/t4_personal_genomes/external/gtex_v8"
URL=https://storage.googleapis.com/adult-gtex/bulk-qtl/v8/single-tissue-cis-qtl/GTEx_Analysis_v8_eQTL.tar
curl -sS --fail "$URL" | tar -x --wildcards '*Cells_EBV-transformed_lymphocytes.v8.egenes.txt.gz'
find . -name '*.egenes.txt.gz' -exec mv {} . \; ; find . -mindepth 1 -type d -empty -delete
printf "source\t%s\nretrieved_utc\t%s\n" "$URL" "$(date -u +%FT%TZ)" > PROVENANCE.tsv
sha256sum *.egenes.txt.gz >> PROVENANCE.tsv; ls -la
