# G×E-REML

**G×E-REML** is a command-line tool for modelling quantitative gene–environment (G×E) interactions with multiple moderators, using a genetic relatedness matrix (GRM) derived from SNP data on unrelated individuals.

Standard GREML assumes that the genetic and environmental variance of a trait are the same for everyone. G×E-REML relaxes this: it lets the genetic and environmental standard deviations of each individual depend on a set of moderators (e.g. age, socioeconomic status, or other environmental exposures). This makes it possible to test whether, and how, SNP-based heritability varies across environments.

## Features

- **Multiple moderators** that can simultaneously moderate the genetic and/or the environmental variance.
- **Two specifications** for how the moderators affect the variance components: additive and multiplicative.
- **Nested model comparisons** via likelihood-ratio tests, including models without moderation of the genetic variance, without moderation of the environmental variance, without any moderation, and with equal heritability across environments.
- **Fast and efficient estimation**: Haseman–Elston regression provides consistent starting values, followed by a single average-information REML step that yields statistically efficient estimates and standard errors.
- **Interpretable output**, such as average partial effects of the moderators on the genetic and environmental variance, with standard errors.
- **Built-in simulation options** to generate data with or without G×E (including designs with equal heritability across environments), either fully simulated, based on an existing GRM, or based on existing moderators and covariates.

## Recommended use

G×E-REML is designed for large samples of unrelated individuals. We caution against using it when the sample size is considerably smaller than 10,000 participants.

## Installation

### Prerequisites

To use G×E-REML, you need:

- [Git](https://git-scm.com/downloads), to download and update the tool; and
- [Anaconda](https://www.anaconda.com/download) (or Miniconda) with Python 3.x, to manage the required Python packages.

### Step 1: Clone the repository

Open a terminal (on Windows, the Anaconda Prompt), go to the directory where you want to install G×E-REML, and run:

```
git clone https://github.com/eawslob/gxereml.git
```

### Step 2: Go to the G×E-REML directory

```
cd gxereml
```

### Step 3: Create and activate the environment

The repository includes an environment file that installs all dependencies of G×E-REML. To create and activate this environment, run:

```
conda env create --file gxereml.yml
conda activate gxereml
```

On some systems, you may need to use `activate gxereml` instead of `conda activate gxereml`.

**Installing without a dedicated environment.** If you cannot create a new conda environment (e.g. because of limited user rights), you can instead install the required packages in an existing Python 3.x environment. G×E-REML requires the following packages: numpy, scipy, pandas, networkx and psutil. For example, using pip:

```
pip install numpy scipy pandas networkx psutil
```

### Step 4: Verify the installation

To check that everything works, print the list of available options:

```
python ./gxereml.py -h
```

If this command produces an error, something went wrong during installation.

On Windows, use backslashes instead of forward slashes in file paths, e.g.:

```
python .\gxereml.py -h
```


## Overview of commands

### Input and output

| Command | Usage | Description |
|---|---|---|
| `-h`, `--help` | `--help` | Prints all available commands and exits. |
| `--grm` | `--grm PREFIX` | Prefix of the binary GRM files (GCTA format: `PREFIX.grm.bin` and `PREFIX.grm.id`). Required unless all data are simulated (`--simul-mode 1`). |
| `--grm-cutoff` | `--grm-cutoff FLOAT` | Relatedness cutoff (between 0 and 1): removes individuals such that no pair has a relatedness above the cutoff. Requires `--random-seed`. |
| `--pheno` | `--pheno FILE` | Name of the phenotype file. Required unless phenotypes are simulated. |
| `--covar` | `--covar FILE` | Name of the file with covariates (fixed effects). An intercept is added automatically. |
| `--moderator` | `--moderator FILE` | Name of the file with moderators of the genetic and environmental variance. Required unless moderators are simulated (`--simul-mode 1` or `2`). An intercept is added automatically. |
| `--out` | `--out PREFIX` | Prefix of the output files. Default: `output`. |

### Model specification

| Command | Usage | Description |
|---|---|---|
| `--multiplicative` | `--multiplicative` | Estimates the multiplicative instead of the additive specification (default). |
| `--no-intercept` | `--no-intercept` | Does not add an intercept to the moderators and covariates (advanced). Can only be combined with `--test-equal-h2` among the testing options. |

### Hypothesis testing

Each `--test-*` option estimates the corresponding constrained model and the fully moderated model, and compares them using a likelihood-ratio test. Use one `--test-*` option at a time, or `--test-all` to run all tests.

| Command | Usage | Description |
|---|---|---|
| `--test-constant-vg` | `--test-constant-vg` | Tests the hypothesis of no moderation of the genetic variance. |
| `--test-constant-ve` | `--test-constant-ve` | Tests the hypothesis of no moderation of the environmental variance. |
| `--test-no-moderation` | `--test-no-moderation` | Tests the hypothesis of no moderation at all. |
| `--test-equal-h2` | `--test-equal-h2` | Tests the hypothesis of equal heritability across environments. |
| `--test-all` | `--test-all` | Estimates all five models (constant V<sub>G</sub>; constant V<sub>E</sub>; constant V<sub>G</sub> and V<sub>E</sub>; equal heritability; full model) and tests the four nested models against the full model. Cannot be combined with other `--test-*` options. |
| `--test-constr` | `--test-constr FILE` | Name of a file with user-specified linear constraints to test (advanced). |

### Prediction

| Command | Usage | Description |
|---|---|---|
| `--profile` | `--profile FILE` | Name of a file with moderator profiles, for which the genetic variance, environmental variance and heritability are predicted. The first two columns (`FID`, `IID`) serve as labels for the profiles; the remaining columns must include every moderator used in the analysis, with the same names. The intercept is added automatically, and extra columns are ignored with a warning. |

### Starting values

| Command | Usage | Description |
|---|---|---|
| `--warmstart` | `--warmstart FILE` | Name of a file with starting values for the parameters, e.g. a `*_parameters.csv` file from an earlier run. The file needs the columns `phenotype`, `parameter` and `estimate`, with parameter names such as `gamma[INTERCEPT]`, `eta[AGE]` or `s`; a `gamma` value is needed for every moderator, plus either all `eta` values or `s`. If the file has a `model` column (output of a `--test-*` run), only the rows of the full model are used. The starting values are used for the first model estimated: the full model in a plain run, the nested model with a single `--test-*` option, and the no-moderation model with `--test-all`. Phenotypes not in the file use the default starting values. Use a file from the same specification (additive or multiplicative). |

### Simulation

| Command | Usage | Description |
|---|---|---|
| `--simul-mode` | `--simul-mode INT` | Simulates data: `1` = all data (genotypes, GRM, moderators and phenotypes); `2` = all data except the GRM (requires `--grm`); `3` = phenotypes only (requires `--grm` and `--moderator`). Requires `--random-seed` and `--simul-r`, and cannot be combined with `--pheno`. |
| `--random-seed` | `--random-seed INT` | Seed for the random-number generator. Required with `--simul-mode` or `--grm-cutoff`. |
| `--simul-r` | `--simul-r INT` | Number of replicates of the phenotype to simulate. |
| `--simul-store` | `--simul-store` | Stores the simulated data. |
| `--simul-no-analysis` | `--simul-no-analysis` | Skips the analysis of the simulated data. Requires `--simul-store`. |
| `--simul-n` | `--simul-n INT` | Number of individuals to simulate (at least 100). Mode 1 only. |
| `--simul-s` | `--simul-s INT` | Number of SNPs to simulate. Mode 1 only. |
| `--simul-m` | `--simul-m INT` | Number of moderators to simulate, including the intercept (at least 2). Modes 1 and 2. |
| `--simul-multiplicative` | `--simul-multiplicative` | Simulates under the multiplicative instead of the additive specification (default). |
| `--simul-h2` | `--simul-h2 FLOAT` | SNP-based heritability for an individual with average moderator values (between 0 and 1). Modes 1 and 2. |
| `--simul-pi-g` | `--simul-pi-g FLOAT` | Degree of moderation of the genetic variance (between 0 and 1). Modes 1 and 2, unless `--simul-equal-h2` is used. |
| `--simul-pi-e` | `--simul-pi-e FLOAT` | Degree of moderation of the environmental variance (between 0 and 1). Modes 1 and 2, unless `--simul-equal-h2` is used. |
| `--simul-equal-h2` | `--simul-equal-h2` | Simulates moderation such that heritability is equal across environments. Requires `--simul-pi` instead of `--simul-pi-g` and `--simul-pi-e`. Modes 1 and 2. |
| `--simul-pi` | `--simul-pi FLOAT` | Degree of moderation of the overall variance (between 0 and 1). Requires `--simul-equal-h2`. |
| `--simul-beta` | `--simul-beta FILE` | Name of the file with the effects of the covariates. Required in mode 3. |
| `--simul-theta` | `--simul-theta FILE` | Name of the file with the effects of the moderators on the genetic and environmental standard deviations. Required in mode 3. |

### Advanced options

| Command | Usage | Description |
|---|---|---|
| `--extra-ai` | `--extra-ai INT` | Number of extra average-information REML steps after the one-step update (advanced; leave out to use none). |
| `--ignore-cond-num` | `--ignore-cond-num` | Skips the checks on the condition number of the moderators and covariates (advanced; not recommended). |

### Exit status

GxE-REML returns exit code `0` when the run finishes and `1` when it stops with an error (details are written to the log file), so failed runs can be detected by scripts and job schedulers. If a single phenotype fails (e.g. because a variance collapses to zero), this is reported in the log and the remaining phenotypes are still analysed.

## Updating

To update G×E-REML to the latest version, go to the `gxereml` directory and run:

```
git pull
```

If you already have the latest version, Git will tell you so. Otherwise, it lists the files that have changed. Note that `git pull` may fail if you have made local changes to the source code.

If the dependencies of G×E-REML have changed, also update the environment:

```
conda env update --file gxereml.yml
```

## Support

Before contacting us, please try the following:

1. Go over the [Overview of commands](#overview-of-commands) in this README.
2. Go over the method, which is described in detail in the supplementary information of the paper (see [Citation](#citation)).

## License

G×E-REML is free software, distributed under the [GNU General Public License v3](LICENSE).

### Contact

If your question is not resolved by these steps, or if you have encountered a bug, please send an e-mail to e[dot]slob[at]essb[dot]eur[dot]nl.

## Citation

If you use G×E-REML, please cite:

> Slob, E. A. W., de Vlaming, R., van Alten, S. J. D., Tahmasbi, R., Keller, M. C., & Rietveld, C. A. *G×E-REML: Modelling quantitative gene–environment interactions with multiple moderators in unrelated individuals.* (in preparation)

## Authors

Ronald de Vlaming (Vrije Universiteit Amsterdam)

Eric Slob (Erasmus University Rotterdam)
