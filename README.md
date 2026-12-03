# G×E-REML

**G×E-REML** is a command line tool for modelling quantitative gene–environment (G×E) interactions with multiple moderators, using a genomic-relatedness matrix (GRM) derived from SNP data on unrelated individuals.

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

**Installing without a dedicated environment.** If you cannot create a new conda environment (e.g. because of limited user rights), you can instead install the required packages in an existing Python 3.x environment. G×E-REML requires the following packages: numpy, scipy and pandas. For example, using pip:

```
pip install numpy scipy pandas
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


## Citation

If you use G×E-REML, please cite:

> Slob, E. A. W., de Vlaming, R., van Alten, S. J. D., Tahmasbi, R., Keller, M. C., & Rietveld, C. A. *G×E-REML: Modelling quantitative gene–environment interactions with multiple moderators in unrelated individuals.* (in preparation)
