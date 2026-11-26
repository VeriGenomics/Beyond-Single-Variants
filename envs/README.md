# Environments

The benchmark package (`epistasis_bench`) needs only numpy, pandas, scipy and scikit-learn
(`pip install -e .` from the repo root). The environments below are for the paper pipeline.

Pinned package lists exported from the environments that produced the results
(`conda env create -f <name>.yml`). CUDA builds of PyTorch are pulled from the
PyTorch wheel index given in each file.

| Environment | Python | Used for |
|---|---|---|
| `borzoi_pt` | 3.10 | S2F zero-shot scoring (Borzoi, AlphaGenome; also Enformer single-variant runs), S2F embedding extraction for Borzoi/AlphaGenome, personal-genome scoring (Borzoi, AlphaGenome) |
| `enformer_smoke` | 3.11 | Enformer embedding extraction for linear probing (`enformer-pytorch` 0.8.12) |
| `chorus-enformer` | 3.10 | Personal-genome Enformer scoring (TF-Hub `deepmind/enformer/1`) |
| `nt_v2` | 3.11 | NT zero-shot scoring and NT personal-genome scoring |
| `evo2` | 3.12 | Evo 2 zero-shot scoring and Evo 2 personal-genome scoring (`evo2==0.6.0`) |
| `probing_bench` | 3.11 | Ridge probes, splits, pair transfer (`paper/linear_probing/scripts/run_linear_probe.py`) |
| `analysis` | 3.10 | Common sets, all figures and tables (`paper/analysis/`), appendix analyses (`paper/appendix/`); the export also carries packages not used here |
| `genotype_prep` | 3.9 | Personal-genome data preparation (VCF subsetting, manifests) |

The NT and Evo 2 representation-extraction runs for the linear probes used separate environments that
are not exported here; `nt_v2.yml` and `evo2.yml` are the zero-shot scoring environments.

## Code installed from source (not on PyPI at the pinned version)

Add these to `PYTHONPATH` (paths are read from the `EXTERNAL_DIR` variable in the scripts):

- **AlphaGenome (PyTorch port)**: `github.com/genomicsxai/alphagenome-pytorch`, commit `3631dcc`;
  weights `model_all_folds.safetensors` from Hugging Face `gtca/alphagenome_pytorch`.
  Track metadata: `alphagenome_tracks.json` from `github.com/pinellolab/chorus`, commit `091d5b5`.
- **Enformer (PyTorch)**: `github.com/lucidrains/enformer-pytorch`, commit `29cd252` (v0.8.12);
  weights `EleutherAI/enformer-official-rough`.

## Model checkpoints

| Model | Checkpoint |
|---|---|
| Enformer | `EleutherAI/enformer-official-rough` (PyTorch); TF-Hub `deepmind/enformer/1` for personal genomes |
| Borzoi | `johahi/borzoi-replicate-0` (Kircher: replicates 0-3) |
| AlphaGenome | `gtca/alphagenome_pytorch` (`model_all_folds.safetensors`) |
| Nucleotide Transformer | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species`, revision `06615c1660c892fc199840c18123f8385b3542a8` |
| Evo 2 | `arcinstitute/evo2_7b`, revision `bda0089f92582d5baabf0f22d9fc85f3588f6b58` |
