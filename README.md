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

## Citation

If you use G×E-REML, please cite:

> Slob, E. A. W., de Vlaming, R., van Alten, S. J. D., Tahmasbi, R., Keller, M. C., & Rietveld, C. A. *G×E-REML: Modelling quantitative gene–environment interactions with multiple moderators in unrelated individuals.* (in preparation)
