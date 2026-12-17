# G×E-REML

**G×E-REML** is a command-line tool for modelling quantitative gene–environment (G×E) interactions with multiple moderators, using a genetic relatedness matrix (GRM) derived from SNP data on unrelated individuals.

Standard GREML assumes that the genetic and environmental variance of a trait are the same for everyone. G×E-REML relaxes this: it lets the genetic and environmental standard deviations of each individual depend on a set of moderators (e.g. age, socioeconomic status, or other environmental exposures). This makes it possible to test whether, and how, SNP-based heritability varies across environments.

## Features

- **Multiple moderators** that can simultaneously moderate the genetic and/or the environmental variance.
- **Two specifications** for how the moderators affect the variance components: additive and multiplicative.
- **Nested model comparisons** via likelihood-ratio tests, including models without moderation of the genetic variance, without moderation of the environmental variance, without any moderation, and with equal heritability across environments.
- **Fast and efficient estimation**: Haseman–Elston regression provides consistent starting values, followed by a single average-information REML step that yields statistically efficient estimates and standard errors.
- **Interpretable output**, such as average partial effects of the moderators on the genetic and environmental variance, with standard errors.
- **Built-in simulation options**, to generate data with or without G×E (including designs with equal heritability across environments), either fully simulated, based on an existing GRM, or based on existing moderators and covariates.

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

## Tutorial

This tutorial shows how to use G×E-REML from start to finish: estimating a model, reading the output, testing hypotheses, predicting heritability for chosen environments, and preparing your own data. You need no data of your own to follow it, because the first step simulates a small dataset with known true effects that the later steps use. Run all commands from the G×E-REML directory.

> **Multi-line commands.** The `\` at the end of a line continues the command on the next line. This works on Linux and macOS. In the Anaconda Prompt on Windows, use `^` instead, or put the command on one line.

1. [The model in brief](#the-model-in-brief)
2. [Tutorial data](#tutorial-data)
3. [Basic estimation](#basic-estimation)
4. [Understanding the output](#understanding-the-output)
5. [Why you should control for main effects](#why-you-should-control-for-main-effects)
6. [Additive and multiplicative models](#additive-and-multiplicative-models)
7. [Testing hypotheses](#testing-hypotheses)
8. [Testing for equal heritability](#testing-for-equal-heritability)
9. [Predicting heritability for specific environments](#predicting-heritability-for-specific-environments)
10. [Testing your own constraints](#testing-your-own-constraints)
11. [Using your own data](#using-your-own-data)
12. [Relatedness cutoff](#relatedness-cutoff)
13. [Simulating your own designs](#simulating-your-own-designs)
14. [Convergence, starting values and extra steps](#convergence-starting-values-and-extra-steps)
15. [Troubleshooting](#troubleshooting)

### The model in brief

For individual *i* with covariates *X* and moderators *Z*, G×E-REML models the phenotype as

```
y_i = X_i'beta + sdG_i * g_i + sdE_i * e_i
```

where `g` has the GRM as its covariance matrix and `e` is independent noise. The moderators change the two standard deviations:

| Specification | Genetic SD | Environmental SD | Option |
|---|---|---|---|
| Additive (default) | `sdG_i = Z_i'gamma` | `sdE_i = Z_i'eta` | none |
| Multiplicative | `sdG_i = exp(Z_i'gamma)` | `sdE_i = exp(Z_i'eta)` | `--multiplicative` |

So `gamma` describes moderation of the genetic variance and `eta` moderation of the environmental variance. The SNP-based heritability of individual *i* is `sdG_i^2 / (sdG_i^2 + sdE_i^2)`, which can differ across environments.

### Tutorial data

Run the following command from the G×E-REML directory to generate data

```bash
python ./gxereml.py \
    --simul-mode 1 --random-seed 12345 \
    --simul-n 5000 --simul-s 5000 --simul-m 3 --simul-r 2 \
    --simul-h2 0.4 --simul-pi-g 0.2 --simul-pi-e 0.1 \
    --simul-store --simul-no-analysis \
    --out tutorial
```

This simulates 5,000 individuals, 5,000 SNPs, two phenotypes, and three moderators *including the intercept*, so two actual moderators. An average individual has a heritability of 40%. `--simul-store` saves the data and `--simul-no-analysis` stops before estimation.

| File | Contents |
|---|---|
| `tutorial.grm.bin`, `tutorial.grm.id`, `tutorial.grm.N.bin` | GRM in binary GCTA format |
| `tutorial.phe` | Phenotypes `Y1` and `Y2` |
| `tutorial.mod` | Moderators `MODERATOR2` and `MODERATOR3` |
| `tutorial.cov` | Covariates (here the same variables as the moderators) |
| `tutorial.eff` | True values of `gamma` and `eta` |
| `tutorial.log` | Log file |

The first lines of `tutorial.mod` look like this:

```
FID,IID,MODERATOR2,MODERATOR3
1,1,0.6606631944038255,2.014688553334912
2,2,-1.3318493533971534,0.9592107221013868
```

> **Note that this dataset is unrealistically informative.** It has only 5,000 independent SNPs and strong moderation, so standard errors are much smaller than you would get from real data of this size. For real analyses, we caution against samples considerably smaller than 10,000 individuals.

### Basic estimation

```bash
python ./gxereml.py \
    --grm tutorial \
    --pheno tutorial.phe \
    --covar tutorial.cov \
    --moderator tutorial.mod \
    --out basic
```

`--grm` takes the *prefix* of the GRM files; the other inputs are full file names. Each phenotype in the phenotype file is analysed separately. Intercepts are added automatically to both the covariates and the moderators. Do not include one yourself.

For each phenotype, the log shows two stages: Haseman–Elston iterations (`Iteration t=1`, `t=2`, ...), which provide starting values, followed by a single REML step (`REML lagrangian before update` and `after final update`). The following message is common, and is not by itself a problem:

```
HEC terminated because of small relative change (...)
```

### Understanding the output

Without a `--test-*` option, file names have the form `PREFIX_full_model_*.csv`.

| File | Contents |
|---|---|
| `basic.log` | Full log of the run |
| `basic_full_model_summary.csv` | Sample size, log-likelihood, AIC, BIC and convergence, per phenotype |
| `basic_full_model_parameters.csv` | Estimates and standard errors of `gamma` and `eta` |
| `basic_full_model_Y1_vcov.csv` | Covariance matrix of those estimates |
| `basic_full_model_Y1_APE_G.csv`, `..._APE_E.csv` | Average partial effects on the genetic and environmental variance |
| `basic_full_model_Y1_BLUE.csv` | Estimated covariate effects |
| `basic_full_model_Y1_BLUE_vcov.csv` | Their covariance matrix; standard errors are the square roots of its diagonal |
| `basic_full_model_Y1_BLUP.csv` | Predicted genetic and environmental components per individual |

#### Parameters

For `Y1`, `basic_full_model_parameters.csv` contains the parameter estimates below; the true values come from `tutorial.eff`.

| Parameter | Estimate | SE | True value |
|---|---|---|---|
| `gamma[INTERCEPT]` | 0.625 | 0.021 | 0.632 |
| `gamma[MODERATOR2]` | −0.073 | 0.018 | −0.101 |
| `gamma[MODERATOR3]` | −0.288 | 0.019 | −0.300 |
| `eta[INTERCEPT]` | 0.775 | 0.015 | −0.775 |
| `eta[MODERATOR2]` | 0.016 | 0.015 | −0.041 |
| `eta[MODERATOR3]` | 0.247 | 0.017 | −0.255 |

**The signs of `eta` are reversed, and that is correct.** In the additive model the variance is the *square* of `Z'eta`, so flipping the sign of the whole `eta` vector changes nothing. The same holds for `gamma`. Only signs *relative to the intercept* have meaning: a slope with the same sign as its intercept increases the variance (around average moderator values), and a slope with the opposite sign decreases it. With the signs of `eta` flipped, every estimate is close to its true value.

With moderators centred at zero, the intercepts give the variances for an average individual: `0.625^2 = 0.39` genetic and `0.775^2 = 0.60` environmental, so a heritability of 39%, which is quite close to the true heritability of 40%.

#### Average partial effects

The average partial effects (APEs) are usually easier to interpret, because they are expressed as changes in variance and do not depend on the arbitrary sign. For `Y1`, they can be found in `basic_full_model_Y1_APE_G.csv` and `basic_full_model_Y1_APE_E.csv`:

| Moderator | `APE_G` | SE | `APE_E` | SE |
|---|---|---|---|---|
| `MODERATOR2` | −0.091 | 0.023 | 0.025 | 0.023 |
| `MODERATOR3` | −0.359 | 0.024 | 0.383 | 0.025 |

A one-unit increase in `MODERATOR3` (here one standard deviation) is associated with a genetic variance that is 0.36 lower and an environmental variance that is 0.38 higher.

- In these files, ignore the `INTERCEPT` row: an intercept cannot change, so its "effect" has no interpretation.
- In the multiplicative model, the software evaluates these effects at the mean of the moderators.

#### Summary

| phenotype | n | loglik | AIC | BIC | converged | iterations |
|---|---|---|---|---|---|---|
| Y1 | 5000 | −1.4347 | 14359.03 | 14398.13 | True | 4 |
| Y2 | 5000 | −1.4452 | 14463.97 | 14503.08 | True | 4 |

> **`loglik` is the log-likelihood divided by *n*.** To compute a likelihood-ratio statistic by hand, use `2 * n * (loglik_full - loglik_nested)`. AIC and BIC are already based on the total log-likelihood.

`converged` and `iterations` refer to the Haseman–Elston stage, not to the REML step.

### Why you should control for main effects

**The software does not add the moderators as covariates automatically.** Without `--covar`, the only covariate is the intercept. If a moderator affects the *mean* of the phenotype and you leave it out, that effect ends up in the variance and looks like moderation.

In the tutorial data, both moderators have a main effect of 1. This is what happens without `--covar`:

```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe --moderator tutorial.mod \
    --out nocovar
```

| Parameter (`Y1`) | With `--covar` | Without `--covar` | True value (sign-aligned) |
|---|---|---|---|
| `gamma[INTERCEPT]` | 0.625 | 0.927 | 0.632 |
| `gamma[MODERATOR3]` | −0.288 | −0.053 | −0.300 |
| `eta[INTERCEPT]` | 0.775 | 0.027 | 0.775 |
| `eta[MODERATOR2]` | 0.016 | 1.140 | 0.041 |
| `eta[MODERATOR3]` | 0.247 | 1.226 | 0.255 |

The results are badly wrong, yet the run finishes without an error or warning. **Always include every moderator in your covariate file**, next to your usual controls such as age, sex and genetic principal components.

### Additive and multiplicative models

To estimate the multiplicative specification, add `--multiplicative`:

```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe \
    --covar tutorial.cov --moderator tutorial.mod \
    --multiplicative \
    --out multiplicative
```

Parameters are now on the log-SD scale and their signs are meaningful. For `Y1`, `gamma[MODERATOR3] = -0.342` means that a one-unit increase multiplies the genetic variance by `exp(2 * -0.342) = 0.50`.

Neither model is nested in the other, so they cannot be compared with a likelihood-ratio test. Use AIC or BIC; lower is better:

| Model (`Y1`) | AIC | BIC |
|---|---|---|
| Additive | 14359.03 | 14398.13 |
| Multiplicative | 14358.03 | 14397.13 |

The two are practically tied, even though the data were simulated under the additive model. See section A.1.2. of the Supplementary Material, where we explain that for reasonable parameters and moderators, the multiplicative specification can be linearised to give a similar fit as the additive model. So do not interpret this 1 unit difference too much.  The two specifications can differ for more extreme moderator values. 

In the additive model, `Z'gamma` can cross zero. Beyond that point the variance *increases* again, because it is a square. For `Y1` the genetic SD crosses zero at `MODERATOR3 ≈ 0.625 / 0.288 = 2.2`. Check whether such a crossing falls inside the range of your data before interpreting extreme values. The multiplicative model does not have this issue.

### Testing hypotheses

Each `--test-*` option estimates a constrained model and the full model, and compares them with a likelihood-ratio test (LRT).

| Option | Null hypothesis | Constraint |
|---|---|---|
| `--test-constant-vg` | No moderation of the genetic variance | `gamma` is zero apart from intercept |
| `--test-constant-ve` | No moderation of the environmental variance | `eta` is zero apart from intercept |
| `--test-no-moderation` | No moderation at all | `gamma` and `eta` are zero apart from intercepts |
| `--test-equal-h2` | Heritability is the same in every environment | `sdE_i = s * sdG_i` |

Use one at a time, or use `--test-all` to estimate all five models in one run:

```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe \
    --covar tutorial.cov --moderator tutorial.mod \
    --test-all \
    --out testall
```

This took four to five minutes: five models for each of the two phenotypes. The tests are in `testall_lrt.csv`; for `Y1`:

| model | LRT | df | p |
|---|---|---|---|
| no_moderation | 205.76 | 4 | 2.2e-43 |
| constant_vg | 184.41 | 2 | 9.0e-41 |
| constant_ve | 199.66 | 2 | 4.4e-44 |
| equal_h2 | 197.77 | 2 | 1.1e-43 |

Every restriction is rejected, as it should be: both variances are moderated in these data. Read the next section before relying on the `equal_h2` row in the additive model.

With any `--test-*` option, the summary, parameter, BLUE, APE and LRT results of all models are combined in single files (`testall_summary.csv`, `testall_parameters.csv`, and so on) with a `model` column. Covariance matrices, BLUPs and profiles remain separate per model, for example `testall_full_model_Y1_vcov.csv` and `testall_nested_model_constant_vg_Y1_vcov.csv`.

In constrained models, fixed parameters appear as values such as `3.5e-18` with a standard error of about zero. Read these as exactly zero.

Each option tests all moderators jointly. To test a single moderator, see [Testing your own constraints](#testing-your-own-constraints).

### Testing for equal heritability

Environments can scale the genetic and environmental variance by the same factor. This changes the total variance but not the heritability. `--test-equal-h2` tests for this by imposing `sdE_i = s * sdG_i`, with one constant `s` for everyone.

> **Warning: do not use this test with the additive model if the genetic variance can reach zero.** Use `--multiplicative` instead. If the variances stay well away from zero, the additive test can be used, but add `--extra-ai 5`: with the default single REML step it can reject too often as the two models use a different parametrization (one optimizes over `gamma` and `eta`, whereas the other one optimizes over `gammma` and scaling parameter `s`).

#### Why this goes wrong

In the additive model, `sdG_i = Z_i'gamma` is a straight line, so it can cross zero within the range of your moderators. In the full model, that only means that the genetic variance, and with it the heritability, touches zero at that point; the environmental variance remains.

Under equal heritability, `sdE_i = s * sdG_i` is zero at the same point. The model then says that individuals around that point have *no variance at all*, so even a small deviation from their predicted phenotype is nearly impossible under the model. A few such individuals can dominate the likelihood, and the test then rejects equal heritability even when it is true.

In the multiplicative model, both SDs are exponentials and therefore always positive, so this cannot happen.

The following example simulates data with equal heritability under the multiplicative model, and tests the hypothesis in the same run:
```bash
python ./gxereml.py \
    --simul-mode 2 --random-seed 777 --grm tutorial \
    --simul-m 3 --simul-r 1 --simul-h2 0.4 \
    --simul-equal-h2 --simul-pi 0.2 --simul-multiplicative \
    --multiplicative --test-equal-h2 --extra-ai 3 \
    --out equalh2
```

The test gives LRT = 0.26 with df = 2 and p = 0.88, so equal heritability is correctly not rejected. The estimated common heritability is 0.43; the true value is 0.40.

The `h2_0` column in the summary file is the estimated common heritability. `--extra-ai` is explained [below](#convergence-starting-values-and-extra-steps).


### Predicting heritability for specific environments

With `--profile`, G×E-REML predicts the variances and the heritability for moderator values that you choose. This can be more insightful than the raw parameters. Create a file `profiles.txt`:

```text
FID IID MODERATOR2 MODERATOR3
low low 0 -2
medlow medlow 0 -1
average average 0 0
medhigh medhigh 0 1
high high 0 2
```

`FID` and `IID` are only labels here. All moderators must be present, with the same names as in the moderator file and *on the same scale*. If you standardised your moderators, the profile values are in standard deviations.

```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe \
    --covar tutorial.cov --moderator tutorial.mod \
    --profile profiles.txt \
    --out profile
```

`profile_full_model_Y1_profile.csv` then contains (true heritability under the data generating process added for comparison):

| Profile | vG | vE | h2 | SE of h2 | True h2 |
|---|---|---|---|---|---|
| low | 1.444 | 0.079 | 0.948 | 0.017 | 0.956 |
| medlow | 0.834 | 0.279 | 0.749 | 0.026 | 0.763 |
| average | 0.390 | 0.600 | 0.394 | 0.022 | 0.400 |
| medhigh | 0.113 | 1.043 | 0.098 | 0.018 | 0.095 |
| high | 0.002 | 1.608 | 0.001 | 0.003 | 0.001 |

Heritability falls from 95% to almost zero as `MODERATOR3` increases. Only use profiles within the range of your data. `--profile` can be combined with the `--test-*` options, in which case you get predictions for each model. Files for the equal-heritability model have no `h2` columns, because heritability is constant there.

### Testing your own constraints

`--test-constr` tests any set of linear constraints on `gamma` and `eta`. Each row in the file is one constraint. Columns are named after the parameters, and the column `value` holds the right-hand side. Parameters that you leave out get a coefficient of zero.

**Example 1: are the two moderators equally important for the genetic variance?** This imposes `gamma[MODERATOR2] - gamma[MODERATOR3] = 0`. Create `constraints.txt`:

```text
gamma[MODERATOR2] gamma[MODERATOR3] value
1 -1 0
```


```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe \
    --covar tutorial.cov --moderator tutorial.mod \
    --test-constr constraints.txt \
    --out constr
```
Save this as constraints2.txt and run the same command with that file and a different --out.

This gives LRT = 64.19 with df = 1 and p = 1.1e-15 for `Y1`.

**Example 2: testing a single moderator.** To test whether one moderator has any moderating effect, constrain both its `gamma` and its `eta` to zero, using one row for each. For `MODERATOR2`, the file looks like this:

```text
gamma[MODERATOR2] eta[MODERATOR2] value
1 0 0
0 1 0
```

For `Y1`, this gives LRT = 19.09 with df = 2 and p = 7.1e-05, so `MODERATOR2` does moderate the variance.

### Using your own data

#### GRM

Compute a GRM with e.g. [GCTA](https://yanglab.westlake.edu.cn/software/gcta/) (`--make-grm`). G×E-REML reads `PREFIX.grm.bin` and `PREFIX.grm.id`.

#### Phenotype, covariate and moderator files

- The first two columns must be named `FID` and `IID`, in that specific order.
- The header row is required, and column names must be unique.
- There is one row per individual; the order does not matter.
- Values can be separated by commas, tabs or spaces.
- All variables must be numeric. Turn categories into 0/1 dummies and leave out one to serve as the reference category.

#### Missing values

Use `NA` or an empty field in a comma- or tab-separated file. Any other text is also treated as missing, so a column coded `male`/`female` is lost entirely.

> **Numeric codes such as `-9` are not recognised as missing.** They are analysed as real values, without a warning, so recode them first.

Individuals with a missing covariate or moderator are dropped from all analyses. Individuals with a missing phenotype are dropped only for that phenotype.

#### Standardise your moderators

Moderators on their raw scale often fail. Standardising often solves this and makes the intercepts interpretable as "for an average individual". It is also sensible to standardise phenotypes and continuous covariates.

#### Check the log

Before you interpret any results, compare these lines in the log with what you expect:

```
Encountered 0 missing values
Matched 5000 observations to GRM
Result: 5000 individuals left
```

If far fewer individuals are matched than expected, the IDs in your files probably do not correspond to those in `PREFIX.grm.id`.

#### Memory and time

With 5,000 individuals and two moderators, one model for one phenotype took about 30 seconds on two CPU cores, with peak memory of about 2 to 2.7 GB. Memory grows with the square of the sample size and time roughly with its cube. By extrapolation, 10,000 individuals need around 10 GB and 20,000 around 40 GB. 

### Relatedness cutoff

The method is intended for unrelated individuals. `--grm-cutoff` removes individuals until no pair has a relatedness above the cutoff. It requires a random seed, so that the selection can be reproduced.

```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe \
    --covar tutorial.cov --moderator tutorial.mod \
    --grm-cutoff 0.06 --random-seed 1 \
    --out cutoff
```

In this run, 179 individuals are removed and 4,821 remain. The value 0.06 was chosen only to suit the tutorial data, where relatedness is noisy because of the small number of SNPs. Cutoffs of 0.025 or 0.05 are common with real genotype data.

### Simulating your own designs

There are three simulation modes. All require `--random-seed` and `--simul-r` (the number of phenotypes).

| Mode | Simulates | You provide |
|---|---|---|
| 1 | Everything | Nothing; see [Tutorial data](#tutorial-data) |
| 2 | Moderators and phenotypes | `--grm`; see [Testing for equal heritability](#testing-for-equal-heritability) |
| 3 | Phenotypes only | `--grm`, `--moderator`, `--simul-beta`, `--simul-theta`, and optionally `--covar` |

Mode 3 gives you full control over the true effects, which is useful for power calculations in your own sample. For example, let `MODERATOR2` moderate only the environmental variance. Create `beta.txt` with the covariate effects:

```text
COVARIATE BETA
INTERCEPT 1
MODERATOR2 0.5
MODERATOR3 0
```

and `theta.txt` with the moderator effects:

```text
MODERATOR GAMMA ETA
INTERCEPT 0.6 0.8
MODERATOR2 0 0.2
MODERATOR3 0 0
```

Both files must include a row for `INTERCEPT` and for every covariate or moderator. The analysis can be done in the same run:

```bash
python ./gxereml.py \
    --simul-mode 3 --random-seed 99 --simul-r 1 \
    --grm tutorial --covar tutorial.cov --moderator tutorial.mod \
    --simul-beta beta.txt --simul-theta theta.txt \
    --simul-store --test-constant-vg \
    --out mode3
```

The test gives LRT = 3.12 with df = 2 and p = 0.21, so we correctly do not reject that the genetic variance is constant. 

With a larger `--simul-r`, the share of replicates with `p < 0.05` in `mode3_lrt.csv` can be used to estimate power, or the false-positive rate if the null is true.

### Convergence, starting values and extra steps

By default, estimation ends after a single REML step, using the One-Step Efficient (OSE) estimator. This is efficient in large samples, but the likelihood may not be exactly at its maximum. You can see this in the log as a `RMSD gradient` that is not close to zero, or as a negative LRT statistic.

`--extra-ai` adds REML steps:

```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe \
    --covar tutorial.cov --moderator tutorial.mod \
    --extra-ai 2 \
    --out extra
```

For `Y1`, the final `RMSD gradient` falls from 0.0015 to 0.00005, while `gamma[MODERATOR3]` changes only from −0.288 to −0.293. x

`--warmstart` takes starting values from an earlier run, which can save iterations:

```bash
python ./gxereml.py \
    --grm tutorial --pheno tutorial.phe \
    --covar tutorial.cov --moderator tutorial.mod \
    --warmstart basic_full_model_parameters.csv \
    --out warm
```

Only use a file from the same specification (additive or multiplicative). The file must contain all moderators in the current analysis.

### Troubleshooting

| Message or symptom | Likely cause and solution |
|---|---|
| `Too much multicollinearity in moderators` | Standardise the moderators. If that does not help, use fewer of them, or check for a missing reference category among dummies. Prefer this over `--ignore-cond-num`. |
| `Control variables have too much multicollinearity` | The same, for the covariates. |
| `the data in your ... is rank deficient` | A variable is constant or an exact combination of others. Do not include your own intercept. |
| `a parameter reached ...`, `variance collapses to zero` | The multiplicative model is not identified for this phenotype. Use fewer moderators or a more constrained model. |
| `the first two columns ... should have FID and IID in header` | Rename the first two columns. |
| `No individuals overlapping between GRM and covariate/moderator data` | The IDs differ between your files and the GRM. |
| `GRM file size mismatch` | `.grm.bin` and `.grm.id` do not belong together, or a file is incomplete. |
| `prefix specified using --out may start with a directory name, provided it exists` | Create the output directory first. |
| `LRT-statistic (...) not positive` | Add `--extra-ai`, for example `--extra-ai 3`. |
| Implausibly large `eta` slopes | Check that all moderators are in the covariate file, and that no missing values are coded as `-9`. |
| Output files are missing or empty | Search the log for `Model failed`. |

**Note, a finished run is not always a successful one.** If estimation fails for a phenotype, the error is written to the log, the remaining phenotypes are analysed, and the exit code is still `0`, even if *all* phenotypes failed. In scripts, search the log for `Model failed`.

**Be careful with `--no-intercept`.** In the additive model, removing the intercept forces both variances to zero for anyone whose moderators are all zero. With standardised moderators this gives meaningless results. The option is meant for moderators that replace the intercept, such as a complete set of group dummies.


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

G×E-REML returns exit code 0 when it runs to the end, and a non-zero exit code when it stops with an error, such as a missing input file or an invalid option. Details are written to the log file or, if the run stops before the log file is created, only to the screen.

**Exit code `0` does not mean that every phenotype was estimated.** If estimation fails for a phenotype (e.g. because a variance collapses to zero), this is reported in the log and the remaining phenotypes are still analysed. The exit code is `0` even if all phenotypes fail. In scripts and job schedulers, therefore also search the log file for `Model failed`.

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

1. Go over the [Tutorial](#tutorial), in particular [Troubleshooting](#troubleshooting), and the [Overview of commands](#overview-of-commands) in this README.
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
