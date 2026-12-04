# IMPORTS
import argparse
import logging
import time
import traceback
import os, psutil
import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
import sys

## CONSTANTS ##

# numerical methods
MAXITER_HEC=300             # max no. of HEC iterations
MAXITER_BISECTION=20        # max no. of iterations for bisection
TOL_HEC=1E-8                  # threshold for HEC convergence
MINEVAL=1E-3                # lower bound for eigenvalues of Hessian etc
NEG_VAR_TOL=1E-12            # variances between 0 and this value are flagged as floating-point noise around zero
MAXPARAM_MULT=20            # max absolute value of gamma/eta in multiplicative
                            # model; beyond this a variance has collapsed to
                            # (nearly) zero or exploded, as exp(2*20)~2E17


# thresholds for warning condition number of covariates and moderators
MAXCOND_COV=1000
MAXCOND_MOD=500

# separator and end-of-line character
TAB='\t'
EOL='\n'

# parameters DGP genotypes
AF_BETA1=0.35
AF_BETA2=0.35
MAF_MIN=0.05
EMAF_MIN=0.01

# identifiers across --pheno, --covar, --moderator, --profile files
IDENTIFIER=['FID','IID']
IDENTIFIER_COLS=[0,1]

# identifiers and column names across effects files
IDENTIFIER_BETA=['COVARIATE'] 
IDENTIFIER_THETA=['MODERATOR']
LABEL_BETA=['BETA']
LABELS_THETA=['GAMMA','ETA']

# column label for intercept
LABEL1=['INTERCEPT']

# constants for binary GRM files
extGRM_DATA='.grm.bin'      # extension GRM data (binary)
extGRM_N_DATA='.grm.N.bin'  # extension GRM data SNP counts (binary)
extGRM_ID='.grm.id'         # extension GRM IDs

# other extensions, prefixes, headers
outDEFAULT='output'         # prefix output files when --out not used
extLOG='.log'               # extension log file
extPHE='.phe'               # extension phenotype file (simulation)
extCOV='.cov'               # extension covariate file (simulation)
extMOD='.mod'               # extension moderator file (simulation)
extEFF='.eff'               # extension true effects (simulation)

# help string per input arguments of tool
help_out='prefix of output files'
help_grm='prefix of binary GRM files'
help_grm_cutoff='GRM cutoff threshold (between 0 and 1)'
help_pheno='name of phenotype file'
help_covar='name of covariate file'
help_moderator='name of moderator file'
help_profile='name of file with moderator profiles for prediction'
help_multiplicative='estimate multiplicative instead of additive model'
help_no_intercept='do not add intercept to moderators '+\
                  'and covariates when analysing data (advanced!)'
help_test_constant_vg='test hypothesis of no moderation of '+\
                          'genetic variance'
help_test_constant_ve='test hypothesis of no moderation of '+\
                          'environmental variance'
help_test_no_moderation='test hypothesis of no moderation at all'
help_test_equal_h2='test hypothesis of equal heritability '+\
                   'across environments'
help_test_all='test all 5 models (constant V_g, constant V_e, constant V_g and V_e, '+\
                    'V_g and V_e free, and proportional heritability)'
help_test_constr='name of file with linear constraints to test (advanced!)'
help_warmstart='name of file with starting values for the parameters, '+\
               'e.g. a *_parameters.csv file from an earlier run'
help_random_seed='seed for random-number generator'
help_simul_mode='1=simulate all data; '+\
                '2=simulate all data except GRM; '+\
                '3=simulate only phenotypes'
help_simul_store='store simulated data'
help_simul_no_analysis='skip analysis of simulated data'
help_simul_n='number of observations to simulate (at least 100)'
help_simul_s='number of SNPs to simulate'
help_simul_r='number of replicates of phenotype to simulate'
help_simul_m='number of moderators to simulate, including intercept '+\
                     '(at least two)'
help_simul_multiplicative='simulate under multiplicative instead of '+\
                            'additive specification'
help_simul_h2='heritability for average individual (between 0 and 1) '
help_simul_pi_g='degree of moderation of genetic variance '+\
                '(between 0 and 1)'
help_simul_pi_e='degree of moderation of environmental variance '+\
                '(between 0 and 1)'
help_simul_equal_h2='simulate with equal heritability across environments'
help_simul_pi='degree of moderation for overall variance '+\
                '(between 0 and 1)'
help_simul_beta='name of file with effects of covariates' 
help_simul_theta='name of file with effects of moderators'
help_extra_ai='number of extra AI steps after the one-step REML update '+\
              '(advanced; leave out to use none)'
              help_ignore_cond_num='skip the checks on the condition number of the '+\
                     'moderators and covariates (advanced; not recommended)'

# text for welcome screen
__version__ = 'v0.1'
HEADER=EOL
HEADER+='-------------------------------------------------------'+EOL
HEADER+='| GxE-REML (GREML with Quantitative GxE)              |'+EOL
HEADER+='-------------------------------------------------------'+EOL
HEADER+='| BETA {V}, (C) 2026 Ronald de Vlaming and Eric Slob |'.\
    format(V=__version__)+EOL
HEADER+='| Vrije Universiteit Amsterdam                        |'+EOL
HEADER+='| GNU General Public License v3                       |'+EOL
HEADER+='-------------------------------------------------------'+EOL

# main function
def main():
    # set objects used throughout code as globals
    global parser,logger,process,rng
    # get start time
    t0=time.time()
    # initialise parser
    parser=argparse.ArgumentParser()
    # initialise logger
    logger=logging.getLogger(__name__)
    # initialise memory tracker
    process=psutil.Process(os.getpid())
    # try gxe-reml
    try:
        # parse input arguments
        ParseInputArguments()
        # initialise logger
        InitialiseLogger()
        # print welcome screen
        ShowWelcome()
        # perform basic checks on input arguments
        CheckInputArgs()
        # log update
        logger.info('Finished reading input arguments')
        ReportMemoryUsage()
        # initialise random-number generator if simulating data or pruning GRM
        if args.simul_mode is not None or args.grm_cutoff is not None:
            rng=np.random.default_rng(args.random_seed)
        # simulate genotypes and GRM if necessary, 
        if args.grm is None:
            SimulateGenotypes()
        else:
            # else read GRM
            ReadGRM()
        # simulate moderators if necessary, else read moderators
        if args.moderator is None:
            SimulateModerators()
        else:
            ReadModeratorsAndCovars()
        # simulate phenotype if necessary, else read phenotypes
        if args.pheno is None:
            SimulatePhenotypes()
        else:
            ReadData('pheno')
        # read profile file if provied
        if args.profile is not None:
            ReadData('profile')
        # apply relatedness cutoff if necessary
        if args.grm_cutoff is not None:
            RelCutoff()
        # perform analyses if necessary
        if not(args.simul_no_analysis):
            # if we do not want an intercept
            if args.no_intercept:
                # and if we carried out a simulation
                if args.simul_mode is not None:
                    # get globals X and Z
                    global X,Z
                    # remove intercept that was added during simulation
                    logger.info('Removing intercept from moderators and '+\
                                'covariates (included in simulation)')
                    # drop intercept from covariates, unless it is the
                    # only covariate (X would otherwise be empty)
                    if X.shape[1]>1:
                        X=X.drop(LABEL1,axis=1)
                    Z=Z.drop(LABEL1,axis=1)   
            # read starting values if provided
            if args.warmstart is not None:
                warm_input=ReadWarmStart()
            else:
                warm_input=None
            # determine whether profile-based prediction is requested
            global W, v, proportionalVeVg
            if args.profile is not None:
                AlignProfile()
                predict=True
            else:
                predict=False
            # perform main analysis/analyses
            if args.test_all:
                # run all 5 models (baseline, only-environmental,
                # only-genetic, proportional heritability, and finally
                # the full model), each warm-started using a previously
                # estimated, more-constrained model, then test the 4
                # nested models against the full model via separate LRTs
                results_main=RunTestAll(predict,warm_input)
            elif args.test_constant_vg or args.test_constant_ve or \
                args.test_equal_h2 or args.test_no_moderation or\
                args.test_constr is not None:
                    # a single --test-* flag: run the constrained model
                    # first, then the full model warm-started from it,
                    # and write combined output across the two models
                    if args.test_constant_vg:
                        mode='constant_vg'
                    elif args.test_constant_ve:
                        mode='constant_ve'
                    elif args.test_no_moderation:
                        mode='no_moderation'
                    elif args.test_equal_h2:
                        mode='equal_h2'
                    else:
                        mode='constr'
                    results_main=RunSingleTest(mode,predict,warm_input)
            else:
                # perform main unconstrained analysis (no testing
                # option specified): just the full model, cold-started
                proportionalVeVg = False
                #initialize ParameterIndex
                param_index, p, struct_index, p_struct=BuildParameterIndex()
                W=np.zeros((0,p))
                v=np.zeros((0,1))
                if warm_input is not None:
                    warm=BuildWarmStart(warm_input,
                                        target_proportionalVeVg=False)
                else:
                    warm=None
                results_main=PerformAnalysis(predict=predict,warm_start=warm,
                                             label=ModelLabel('full'))
                ReportOutput(results_main,"full_model")
    except Exception:
        # report the traceback
        logger.error(traceback.format_exc())
        # wrap up with final error message
        logger.error('Error: GxE-REML did not exit properly.'+\
                     ' Please inspect the log file.')
        logger.info('Run `python ./gxereml.py -h` to show all options')
        # tell the operating system that the run failed
        sys.exit(1)
    finally:
        # report total time elapsed and memory usage
        logger.info('Total time elapsed: '+ConvertSecToStr(time.time()-t0))
        ReportMemoryUsage()

def ReportMemoryUsage():
    logger.info('Current memory usage is '+\
                    str(int((process.memory_info().rss)/(1024**2)))+'MB'+EOL)

def ParseInputArguments():
    # set arguments as global
    global args
    # define input arguments
    parser.add_argument('--out',metavar='PREFIX',default=None,
                    type=str,
                    help=help_out)
    parser.add_argument('--grm',metavar='PREFIX',default=None,
                    type=str,
                    help=help_grm)
    parser.add_argument('--grm-cutoff',metavar='FLOAT',default=None,
                    type=number_between_0_1,
                    help=help_grm_cutoff)
    parser.add_argument('--pheno',metavar='FILE',default=None,
                    type=str,
                    help=help_pheno)
    parser.add_argument('--covar',metavar='FILE',default=None,
                    type=str,
                    help=help_covar)
    parser.add_argument('--moderator',metavar='FILE',default=None,
                    type=str,
                    help=help_moderator)
    parser.add_argument('--profile',metavar='FILE',default=None,
                    type=str,
                    help=help_profile)
    parser.add_argument('--multiplicative',dest='additive',action='store_false',
                default=True,
                help=help_multiplicative)
    parser.add_argument('--no-intercept',action='store_true',
                    help=help_no_intercept)
    parser.add_argument('--test-constant-vg',action='store_true',
                    help=help_test_constant_vg)
    parser.add_argument('--test-constant-ve',action='store_true',
                    help=help_test_constant_ve)
    parser.add_argument('--test-no-moderation',action='store_true',
                    help=help_test_no_moderation)
    parser.add_argument('--test-equal-h2',action='store_true',
                    help=help_test_equal_h2)
    parser.add_argument('--test-constr',metavar='FILE',default=None,
                    help=help_test_constr)
    parser.add_argument('--test-all',action='store_true',
                    help=help_test_all)
    parser.add_argument('--random-seed',metavar='INT',default=None,
                    type=positive_int, 
                    help=help_random_seed)
    parser.add_argument('--simul-mode',metavar='INT',default=None,
                    type=positive_int, 
                    help=help_simul_mode)
    parser.add_argument('--simul-store',action='store_true',
                    help=help_simul_store)
    parser.add_argument('--simul-no-analysis',action='store_true',
                    help=help_simul_no_analysis)
    parser.add_argument('--simul-n',metavar='INT',default=None,
                    type=positive_int, 
                    help=help_simul_n)
    parser.add_argument('--simul-s',metavar='INT',default=None,
                    type=positive_int, 
                    help=help_simul_s)
    parser.add_argument('--simul-r',metavar='INT',default=None,
                    type=positive_int, 
                    help=help_simul_r)
    parser.add_argument('--simul-m',metavar='INT',default=None,
                    type=positive_int, 
                    help=help_simul_m)
    parser.add_argument('--simul-multiplicative',dest='simul_additive',action='store_false',
                default=True,
                help=help_simul_multiplicative)
    parser.add_argument('--simul-h2',metavar='FLOAT',default=None,
                    type=number_between_0_1,
                    help=help_simul_h2)
    parser.add_argument('--simul-pi-g',metavar='FLOAT',default=None,
                    type=number_between_c0_1,
                    help=help_simul_pi_g)
    parser.add_argument('--simul-pi-e',metavar='FLOAT',default=None,
                    type=number_between_c0_1,
                    help=help_simul_pi_e)
    parser.add_argument('--simul-equal-h2',action='store_true',
                    help=help_simul_equal_h2)
    parser.add_argument('--simul-pi',metavar='FLOAT',default=None,
                    type=number_between_c0_1,
                    help=help_simul_pi)
    parser.add_argument('--simul-beta',metavar='FILE',default=None,
                    type=str,
                    help=help_simul_beta)
    parser.add_argument('--simul-theta',metavar='FILE',
                    default=None,
                    type=str,
                    help=help_simul_theta)
    parser.add_argument('--warmstart',metavar='FILE',default=None,
                    type=str,
                    help=help_warmstart)
    parser.add_argument('--extra-ai',metavar='INT',default=None,
                    type=positive_int, 
                    help=help_extra_ai)
    parser.add_argument('--ignore-cond-num',action='store_true',
                    help=help_ignore_cond_num)
    try:
        # parse input arguments
        args=parser.parse_args()
    except Exception:
        raise SyntaxError('you specified incorrect input options')

def InitialiseLogger():
    if logger.hasHandlers():
        logger.handlers.clear()
    # customise the logger using the prefix for output-files
    c_handler = logging.StreamHandler()
    # if no --out option has not been specified, use generic output prefix
    if args.out is not None:
        # get directory name if present within prefix
        sDir = os.path.dirname(args.out)
        # check if output holds directory name and, if so, if it exists
        if not(sDir == '') and not(os.path.isdir(sDir)):
            # if so, raise an error
            raise ValueError('prefix specified using --out may start with a '+\
                             'directory name, provided it exists; ' +\
                                sDir + ' does not exist')
        # set up log file handler with using provided output prefix
        f_handler=logging.FileHandler(args.out+extLOG,'w+',encoding="utf-8")
    else:
        # set up log file handler with using default output prefix
        f_handler=logging.FileHandler(outDEFAULT+extLOG,'w+',encoding="utf-8")
    # finish configuration logger
    c_handler.setLevel(logging.DEBUG)
    f_handler.setLevel(logging.DEBUG)
    logger.setLevel(logging.DEBUG)
    # for output to the console, just print warnings, info, errors, etc.
    c_format=logging.Formatter('%(message)s')
    # for output to the log file also add timestamps
    f_format = logging.Formatter('%(asctime)s: %(message)s')
    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)
    # add handlers to the logger
    logger.addHandler(c_handler)
    logger.addHandler(f_handler)

def ShowWelcome():
    try:
        defaults=vars(parser.parse_args(''))
        opts=vars(args)
        non_defaults=[x for x in opts.keys() if opts[x] != defaults[x]]
        dest_to_flag={a.dest:(a.option_strings[-1] if a.option_strings \
                              else '--'+a.dest.replace('_','-')) \
                     for a in parser._actions}
        header = HEADER
        header += EOL+'Your call:'+EOL
        header += './gxereml.py \\'+EOL
        options = [dest_to_flag.get(x,'--'+x.replace('_','-'))+' '+str(opts[x])+\
                   ' \\' for x in non_defaults]
        header += EOL.join(options).replace('True','').replace('False','').\
            replace("', \'", ' ').replace("']", '').replace("['", '').\
                replace('[', '').replace(']', '').replace(', ', ' ').\
                    replace('  ', ' ')
        header = header[0:-1]+EOL
        logger.info(header)
        if args.out is None:
            args.out=outDEFAULT
    except Exception:
        raise SyntaxError('you specified incorrect input options')

def CheckInputArgs():
    # A. CHECKS ON SIMULATION SETTINGS (IF ANY)
    # if there is no simulation mode specified (i.e. no simulation)
    if args.simul_mode is None:
        # refuse other inputs that start with --simul
        if args.simul_store:
            raise SyntaxError('--simul-store has to be combined with '+\
                              '--simul-mode')
        if args.simul_no_analysis:
            raise SyntaxError('--simul-no-analysis has to be combined with '+\
                              '--simul-mode')
        if args.simul_n is not None:
            raise SyntaxError('--simul-n has to be combined with '+\
                              '--simul-mode 1')
        if args.simul_s is not None:
            raise SyntaxError('--simul-s has to be combined with '+\
                              '--simul-mode 1')
        if args.simul_r is not None:
            raise SyntaxError('--simul-r has to be combined with '+\
                              '--simul-mode')
        if args.simul_m is not None:
            raise SyntaxError('--simul-m has to be combined with '+\
                              '--simul-mode')
        if not(args.simul_additive):
            raise SyntaxError('--simul-multiplicative has to be combined with '+\
                              '--simul-mode')
        if args.simul_h2 is not None:
            raise SyntaxError('--simul-h2 has to be combined with '+\
                              '--simul-mode')
        if args.simul_pi_g is not None:
            raise SyntaxError('--simul-pi-g has to be combined with '+\
                              '--simul-mode')
        if args.simul_pi_e is not None:
            raise SyntaxError('--simul-pi-e has to be combined with '+\
                              '--simul-mode')
        if args.simul_equal_h2:
            raise SyntaxError('--simul-equal-h2 has to be combined with '+\
                              '--simul-mode')
        if args.simul_pi is not None:
            raise SyntaxError('--simul-pi has to be combined with '+\
                              '--simul-mode')
        if args.simul_beta is not None:
            raise SyntaxError('--simul-beta has to be combined with '+\
                              '--simul-mode 3')
        if args.simul_theta is not None:
            raise SyntaxError('--simul-theta has to be combined with '+\
                              '--simul-mode 3')
        if args.grm_cutoff is None and args.random_seed is not None:
            raise SyntaxError('--random-seed has to be combined with '+\
                              '--simul-mode or --grm-cutoff')
        # require grm, phenotype, moderator file
        if args.grm is None:
            raise SyntaxError('require --grm when no data is simulated')
        if args.pheno is None:
            raise SyntaxError('require --pheno when no data is simulated')
        if args.moderator is None:
            raise SyntaxError('require --moderator when no data is simulated')
    # GRM-cutoff always requires a seed
    if args.grm_cutoff is not None and args.random_seed is None:
        raise SyntaxError('--grm-cutoff requires --random-seed')
    # if simulating data
    if args.simul_mode is not None:
        # store simulation mode if specified
        mode=args.simul_mode
        # check if simulation mode is 1, 2, or 3
        if mode not in (1,2,3):
            raise SyntaxError('simulation mode has to be 1, 2, or 3')
        # simulation always requires a seed
        if args.random_seed is None:
            raise SyntaxError('--simul-mode requires --random-seed')
        # simulation can never be combined with input phenotype
        if args.pheno is not None:
            raise SyntaxError('cannot combine --simul-mode and --pheno')
        # simulation always requires a number of replicates
        if args.simul_r is None:
            raise SyntaxError('--simul-mode requires --simul-r')
        # for each mode, check if combined with wrong inputs
        if mode==1:
            # mode 1 simulates genotypes, so cannot be combined with GRM
            if args.grm is not None:
                raise SyntaxError('cannot combine simulation mode 1 and --grm')
            # mode 1 requires sample size and number of SNPs
            if args.simul_n is None:
                raise SyntaxError('simulation mode 1 requires --simul-n')
            if args.simul_s is None:
                raise SyntaxError('simulation mode 1 requires --simul-s')
            # refuse if sample size is too low
            if args.simul_n < 100:
                raise ValueError('give --simul-n value of at least 100')
        if mode in (1,2):
            # modes 1 and 2 cannot be combined with given covars or moderators
            if args.covar is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --covar')
            if args.moderator is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --moderator')
            # modes 1 and 2 have to be combined with number of moderators
            if args.simul_m is None:
                raise SyntaxError('simulation mode '+str(mode)+\
                                  ' requires --simul-m')
            # refuse if fewer than two moderatos
            if args.simul_m<2:
                raise ValueError('give --simul-m value of at least 2, so '+\
                                  'model has at least an intercept plus one '+\
                                  'more moderator')
            # modes 1 and 2 have to be combined with baseline h2
            if args.simul_h2 is None:
                raise SyntaxError('simulation mode '+str(mode)+\
                                  ' requires --simul-h2')
            # if equal heritability is enorced: need pi, not pi_g and pi_e
            if args.simul_equal_h2:
                if args.simul_pi is None:
                    raise SyntaxError('--simul-equal-h2 requires --simul-pi')
                if args.simul_pi_g is not None:
                    raise SyntaxError('cannot combine --simul-equal-h2 and '+\
                                      '--simul-pi-g')
                if args.simul_pi_e is not None:
                    raise SyntaxError('cannot combine --simul-equal-h2 and '+\
                                      '--simul-pi-e')
            else: # if no equal h2: need pi_g and pi_e, not pi
                if args.simul_pi is not None:
                    raise SyntaxError('cannot use --simul-pi without '+\
                                      '--simul-equal-h2')
                if args.simul_pi_g is None:
                    raise SyntaxError('--simul-pi-g is required in '+\
                                      'simulation mode '+str(mode)+\
                                      ' unless --simul-equal-h2 is used')
                if args.simul_pi_e is None:
                    raise SyntaxError('--simul-pi-e is required in '+\
                                      'simulation mode '+str(mode)+\
                                      ' unless --simul-equal-h2 is used')
            # modes 1 and 2 cannot be combined with given effects
            if args.simul_beta is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-beta')
            if args.simul_theta is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-theta')
        if mode in (2,3):
            # modes 2 and 3 require input GRM
            if args.grm is None:
                raise SyntaxError('simulation mode '+str(mode)+\
                                  ' requires --grm')
            # moder 2 and 3 cannot be combined with n and s
            if args.simul_n is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-n')
            if args.simul_s is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-s')
        if mode==3:
            # mode 3 requires moderators
            if args.moderator is None:
                raise SyntaxError('simulation mode 3 requires --moderator')
            # mode 3 cannot be combined with number of moderators to simulate
            if args.simul_m is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-m')
            # mode 3 cannot be combined with baseline h2 and so on
            if args.simul_h2 is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-h2')
            if args.simul_pi_g is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-pi-g')
            if args.simul_pi_e is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-pi-e')
            if args.simul_equal_h2:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-equal-h2')
            if args.simul_pi is not None:
                raise SyntaxError('cannot combine simulation mode '+str(mode)+\
                                  ' and --simul-pi')
            # mode 3 requires effect of at least an intercept
            if args.simul_beta is None:
                raise SyntaxError('simulation mode 3 requires --simul-beta')
            if args.simul_theta is None:
                raise SyntaxError('simulation mode 3 requires --simul-theta')
        # in case only simulating data (i.e. no simulation)
        if args.simul_no_analysis:
            # at least make sure to store simulation data
            if not(args.simul_store):
                raise SyntaxError('--simul-no-analysis has to be combined '+\
                                  'with --simul-store')
            # cannot have analysis-specific settings
            if not(args.additive):
                raise SyntaxError('--simul-no-analysis cannot be combined '+\
                                  'with --multiplicative')
            if args.no_intercept:
                raise SyntaxError('--simul-no-analysis cannot be combined '+\
                                  'with --no-intercept')
            if args.profile is not None:
                raise SyntaxError('--simul-no-analysis cannot be combined '+\
                                  'with --profile')
    # B. CHEKS ON INPUT FILES
    # try to find if input files exist
    if args.grm is not None:
        if not(os.path.isfile(args.grm+extGRM_DATA)):
            raise OSError('cannot find GRM binary data file')
        if not(os.path.isfile(args.grm+extGRM_ID)):
            raise OSError('cannot find GRM ID file')
    if args.pheno is not None:
        if not(os.path.isfile(args.pheno)):
            raise OSError('specified phenotype file cannot be found')
    if args.covar is not None:
        if not(os.path.isfile(args.covar)):
            raise OSError('specified covariate file cannot be found')
    if args.moderator is not None:
        if not(os.path.isfile(args.moderator)):
            raise OSError('specified moderator file cannot be found')
    if args.profile is not None:
        if not(os.path.isfile(args.profile)):
            raise OSError('specified profile file cannot be found')
    if args.simul_beta is not None:
        if not(os.path.isfile(args.simul_beta)):
            raise OSError('simulation coefficients file '+args.simul_beta+\
                             ' cannot be found')
    if args.simul_theta is not None:
        if not(os.path.isfile(args.simul_theta)):
            raise OSError('simulation coefficients file '+args.simul_theta+\
                             ' cannot be found')
    if args.test_constr is not None:
        if not(os.path.isfile(args.test_constr)):
            raise OSError('linear constraints file '+args.test_constr+\
                             ' cannot be found')
    if args.warmstart is not None:
        if not(os.path.isfile(args.warmstart)):
            raise OSError('warm-start file '+args.warmstart+\
                             ' cannot be found')
        if args.simul_no_analysis:
            raise SyntaxError('--warmstart cannot be combined '+\
                              'with --simul-no-analysis')
    # C. CHECKS ON TESTING OPTIONS
    # --test-all runs all 4 nested tests itself, so it cannot be combined
    # with any of the individual --test-* options
    if args.test_all:
        if args.test_constant_vg:
            raise SyntaxError('--test-constant-vg cannot be combined '+\
                                  'with --test-all')
        if args.test_constant_ve:
            raise SyntaxError('--test-constant-ve cannot be combined '+\
                                  'with --test-all')
        if args.test_no_moderation:
            raise SyntaxError('--test-no-moderation cannot be combined '+\
                                  'with --test-all')
        if args.test_equal_h2:
            raise SyntaxError('--test-equal-h2 cannot be combined '+\
                                  'with --test-all')
        if args.test_constr is not None:
            raise SyntaxError('--test-constr cannot be combined '+\
                                  'with --test-all')
    # --no-intercept cannot be combined with any of the testing,
    # except for --test-equal-h2
    if args.no_intercept:
        if args.test_constant_vg:
            raise SyntaxError('--test-constant-vg cannot be combined '+\
                                  'with --no-intercept')
        if args.test_constant_ve:
            raise SyntaxError('--test-constant-ve cannot be combined '+\
                                  'with --no-intercept')
        if args.test_no_moderation:
            raise SyntaxError('--test-no-moderation cannot be combined '+\
                                  'with --no-intercept')
        if args.test_constr is not None:
            raise SyntaxError('--test-constr cannot be combined '+\
                                  'with --no-intercept')
        if args.test_all:
            raise SyntaxError('--test-all cannot be combined '+\
                                  'with --no-intercept')
    # --simul-no-analysis cannot be combined with any of the testing options
    if args.simul_no_analysis:
        if args.test_constant_vg:
            raise SyntaxError('--test-constant-vg cannot be combined '+\
                                  'with --simul-no-analysis')
        if args.test_constant_ve:
            raise SyntaxError('--test-constant-ve cannot be combined '+\
                                  'with --simul-no-analysis')
        if args.test_no_moderation:
            raise SyntaxError('--test-no-moderation cannot be combined '+\
                                  'with --simul-no-analysis')
        if args.test_equal_h2:
            raise SyntaxError('--test-equal-h2 cannot be combined '+\
                                  'with --simul-no-analysis')
        if args.test_constr is not None:
            raise SyntaxError('--test-constr cannot be combined '+\
                                  'with --simul-no-analysis')
        if args.test_all:
            raise SyntaxError('--test-all cannot be combined '+\
                                  'with --simul-no-analysis')
    # none of the testing options can be combined
    if args.test_constr is not None:
        if args.test_constant_vg:
            raise SyntaxError('--test-constant-vg cannot be combined '+\
                                  'with --test-constr')
        if args.test_constant_ve:
            raise SyntaxError('--test-constant-ve cannot be combined '+\
                                  'with --test-constr')
        if args.test_no_moderation:
            raise SyntaxError('--test-no-moderation cannot be combined '+\
                                  'with --test-constr')
        if args.test_equal_h2:
            raise SyntaxError('--test-equal-h2 cannot be combined '+\
                                  'with --test-constr')
    if args.test_equal_h2:
        if args.test_constant_vg:
            raise SyntaxError('--test-constant-vg cannot be combined '+\
                                  'with --test-equal-h2')
        if args.test_constant_ve:
            raise SyntaxError('--test-constant-ve cannot be combined '+\
                                  'with --test-equal-h2')
        if args.test_no_moderation:
            raise SyntaxError('--test-no-moderation cannot be combined '+\
                                  'with --test-equal-h2')
    if args.test_no_moderation:
        if args.test_constant_vg:
            raise SyntaxError('--test-constant-vg cannot be combined '+\
                                  'with --test-no-moderation')
        if args.test_constant_ve:
            raise SyntaxError('--test-constant-ve cannot be combined '+\
                                  'with --test-no-moderation')
    if args.test_constant_ve:
        if args.test_constant_vg:
            raise SyntaxError('--test-constant-vg cannot be combined '+\
                                  'with --test-constant-ve')

def ConvertSecToStr(t):
    '''
    Convert number of seconds to string of the form '1d:3h:46m:40s'
    
    Args:
        t (float): runtime in seconds
    
    Returns:
        f (str): formatted time string
    '''
    # round to whole miliseconds
    r=int(1000*t)+(((1000*t)-int(1000*t))>=0.5)
    # get number of days, hours, minutes, seconds
    (d,r)=divmod(r,1000*60*60*24)
    (h,r)=divmod(r,1000*60*60)
    (m,r)=divmod(r,1000*60)
    (s,ms)=divmod(r,1000)
    # add rounded decimal part back to remaining seconds
    s+=(ms/1000)
    # begin with empty string, and append days, hours, minutes
    f = ''
    if d > 0:
        f += '{D}d:'.format(D=d)
    if h > 0:
        f += '{H}h:'.format(H=h)
    if m > 0:
        f += '{M}m:'.format(M=m)
    # wrap up string with number of seconds
    f += '{S}s'.format(S=s)
    return f

def positive_int(string):
    '''
    Try to parse input argument as positive integer
    '''
    try:
        val=int(string)
    except:
        raise argparse.ArgumentTypeError(string+" is not a positive integer")
    if val>0:
        return val
    else:
        raise argparse.ArgumentTypeError("%s is not a positive integer" % val)

def number_between_0_1(string):
    '''
    Try to parse input argument as number in (0,1)
    '''
    try:
        val=float(string)
    except:
        raise argparse.ArgumentTypeError(string+\
                                    " is not a number in the interval (0,1)")
    if val>0 and val<1:
        return val
    else:
        raise argparse.ArgumentTypeError("%s is not a number in the" % val +\
                                         " interval (0,1)")

def number_between_c0_1(string):
    '''
    Try to parse input argument as number in [0,1)
    '''
    try:
        val=float(string)
    except:
        raise argparse.ArgumentTypeError(string+\
                                    " is not a number in the interval [0,1)")
    if val>=0 and val<1:
        return val
    else:
        raise argparse.ArgumentTypeError("%s is not a number in the" % val +\
                                         " interval [0,1)")

def SimulateGenotypes():
    # set GRM and raw genotypes as global
    global A,G
    # get dimensionality
    n=args.simul_n
    s=args.simul_s
    # print update
    logger.info('Simulating genotypes for '+str(n)+\
                ' individuals on '+str(s)+' SNPs')
    logger.info('Sampling allele frequencies')
    # sample allele frequencies
    AF=rng.beta(AF_BETA1,AF_BETA2,size=args.simul_s)
    # keep sampling allele frequencies until all between 5% and 95%
    while AF.min()<MAF_MIN or AF.max()>(1-MAF_MIN):
        s_too_low=(AF<MAF_MIN).sum()
        AF[AF<MAF_MIN]=rng.beta(AF_BETA1,AF_BETA2,size=s_too_low)
        s_too_high=(AF>(1-MAF_MIN)).sum()
        AF[AF>(1-MAF_MIN)]=rng.beta(AF_BETA1,AF_BETA2,size=s_too_high)
    # print update
    logger.info('Drawing raw genotypes')
    # get NxS uniform draws
    U=rng.uniform(size=(args.simul_n,args.simul_s))
    # use inverse CDF method to draw raw genotypes
    G=np.ones((args.simul_n,args.simul_s),dtype='uint8')
    G[U<(((1-AF)**2)[None,:])]=0
    G[U>((1-(AF**2))[None,:])]=2
    # delete U to reduce memory usage
    del U
    # calculate empirical allele frequencies (EAFs)
    EAF=(G.mean(axis=0)/2)
    # keep sampling SNPs until all EAFs between 1% and 99%
    while EAF.min()<EMAF_MIN or EAF.max()>(1-EMAF_MIN):
        # do so for SNPs with EAF<1%
        s_too_low=(EAF<EMAF_MIN).sum()
        U=rng.uniform(size=(args.simul_n,s_too_low))
        Gnew=np.ones((args.simul_n,s_too_low),dtype='uint8')
        Gnew[U<(((1-AF)**2)[None,EAF<EMAF_MIN])]=0
        Gnew[U>((1-(AF**2))[None,EAF<EMAF_MIN])]=2
        G[:,EAF<EMAF_MIN]=Gnew
        # do so for SNPs with EAF>99%
        s_too_high=(EAF>(1-EMAF_MIN)).sum()
        U=rng.uniform(size=(args.simul_n,s_too_high))
        Gnew=np.ones((args.simul_n,s_too_high),dtype='uint8')
        Gnew[U<(((1-AF)**2)[None,EAF>(1-EMAF_MIN)])]=0
        Gnew[U>((1-(AF**2))[None,EAF>(1-EMAF_MIN)])]=2
        G[:,EAF>(1-EMAF_MIN)]=Gnew
        # recalculate EAFs
        EAF=(G.mean(axis=0)/2)
        # delete U and Gnew to reduce memory usage
        del U,Gnew
    # print update
    logger.info('Calculating standardised genotypes')
    # standardise genotypes
    GS=(G-((2*EAF)[None,:]))/(((2*EAF*(1-EAF))**0.5)[None,:])
    # print update
    logger.info('Calculating GRM; this may take a while')
    # get GRM
    A=(GS@GS.T)/s
    # delete standardised genotypes to reduce memory usage
    del GS
    # generate FIDs and IIDs and turn into MultiIndex
    IDs=np.empty((n,2),dtype='uint32')
    IDs[:,:]=np.arange(1,n+1)[:,None]
    index=ConvertIDsToMultiIndex(IDs)
    # turn GRM to dataframe
    A=pd.DataFrame(A,columns=index,index=index)
    # print update
    logger.info('Done simulating genetic data')
    ReportMemoryUsage()
    # if necessary, export GRM
    if args.simul_store:
        ExportGRM()

def SimulateModerators():
    # set control variables and moderators as globals
    global X,Z,A
    # get dimensionality
    n=A.shape[0]
    m=args.simul_m
    # print update
    logger.info('Simulating '+str(m)+' moderators and covariates for '\
                +str(n)+' individuals')
    # get moderators
    Z=np.hstack((np.ones((n,1)),rng.normal(size=(n,m-1))))
    # assign labels
    labels=LABEL1+['MODERATOR'+str(i) for i in range(2,m+1)]
    # store as DataFrame with indices from GRM
    Z=pd.DataFrame(Z,index=A.index,columns=labels)
    # set control variables as copy of moderators
    X=Z.copy()
    # print update
    logger.info('Done simulating moderators and covariates')
    ReportMemoryUsage()
    # if necessary, export moderators and covarates
    if args.simul_store:
        ExportModerators()

def ReadGRM():
    # set GRM as global
    global A
    # read FIDs and IIDs
    IDs=pd.read_csv(args.grm+extGRM_ID,sep=None,engine='python',header=None)
    # convert IDs to MultIndex
    index=ConvertIDsToMultiIndex(IDs)
    # get sample size
    n=len(index)
    # log status
    logger.info('Found {n} individuals in {f}'.format(n=n,\
                                                      f=args.grm+extGRM_ID))
    logger.info('Reading GRM data in {f}.*'.format(f=args.grm+extGRM_DATA))
    logger.info('This may take some time...')
    # read GRM from bin file and check if size matches with expectedd size based on sample size
    v=np.fromfile(args.grm+extGRM_DATA,dtype=np.dtype('f4'))   
    expected = n*(n+1)//2
    if len(v) != expected:
        raise ValueError(f"GRM file size mismatch: expected {expected}, got {len(v)}")

    # create GRM as 2D-array
    A=np.empty((n,n))
    # set counter for elements of GRM read thus far
    k=0
    # for each row in the GRM
    for i in range(0,n):
        # fill elements
        A[i,0:(i+1)]=v[k:(k+i+1)]
        A[0:i,i]=v[k:(k+i)]
        # update counter
        k+=(i+1)
    # convert to pd dataframe
    A=pd.DataFrame(A,columns=index,index=index)
    # clean up memory
    del IDs,index,v
    # print update
    logger.info('Finished reading in GRM')
    ReportMemoryUsage()

def ConvertIDsToMultiIndex(IDs):
    if not(isinstance(IDs,pd.DataFrame)):
        IDs=pd.DataFrame(IDs)
    IDs.columns=IDENTIFIER
    arrays=[IDs['FID'],IDs['IID']]
    tuples=list(zip(*arrays))
    return pd.MultiIndex.from_tuples(tuples,names=IDENTIFIER)

def ReadData(filetype):
    # get filenames, given type of data we want to read
    # and set appropriate arrays as global
    if filetype=='moderator':
        global Z
        filename=args.moderator
        typedesc='moderator'
    elif filetype=='covar':
        global X
        filename=args.covar
        typedesc='covariate'
    elif filetype=='pheno':
        global Y
        filename=args.pheno
        typedesc='phenotype'
    elif filetype=='profile':
        global Zprofile
        filename=args.profile
        typedesc='moderator profile'
    else:
        raise ValueError('specified incorrect filetype to read in')
    # indicate data is being read
    logger.info('Reading '+typedesc+' file '+filename)
    # read data
    data=pd.read_csv(filename,index_col=IDENTIFIER_COLS,header=0,\
                     sep=None,engine='python')
    # check if first two colums begin with FID IID: if not: raise error
    if not(data.index.names==IDENTIFIER):
        raise ValueError('the first two columns of your '+typedesc+' file '+\
                         'should have FID and IID in header (in that order!)')
    # force missings or non-numeric data to NaN
    data=data.apply(pd.to_numeric,errors='coerce')
    # get number of observations and columns, and report
    (n,r)=data.shape
    if filetype=='profile':
        logger.info(typedesc.capitalize()+' file contains data on '+\
                    '{N} profiles and {R} '.format(N=n,R=r)+'moderators')
    else:
        logger.info(typedesc.capitalize()+' file contains data on '+\
                    '{N} individuals and {R} '.format(N=n,R=r)+typedesc+'s')
    # throw error if no moderator/covariate/phenotype found
    if r<1:
        if filetype=='profile':
            raise ValueError('your '+typedesc+\
                             ' file does not contain any moderators')
        else:
            raise ValueError('your '+typedesc+\
                             ' file does not contain any '+typedesc+'s')
    # find number of NaNs and report
    m=data.isna().sum().sum()
    n_missing=(data.isna().sum(axis=1)>0).sum()
    logger.info('Encountered {M} missing values'.format(M=m))
    # indicate how many profiles/observations are going to be dropped
    if filetype=='profile':
        logger.info('... in {N} distinct profiles'.format(N=n_missing))
        logger.info('Droppping those {N} profiles'.format(N=n_missing))
    else:
        logger.info('... in {N} distinct observations'.format(N=n_missing))   
        if filetype!='pheno':
            logger.info('Droppping those {N} observations'.format(N=n_missing))
    # for all files other than phenotype file
    if filetype!='pheno':
        # retain only rows without missing data
        data=data[data.isna().sum(axis=1)==0]
        # get number of observations and columns left, and report n
        (n,r)=data.shape
        if filetype=='profile':
            logger.info('This leaves {N} profiles'.format(N=n))
        else:
            logger.info('This leaves {N} observations'.format(N=n))
    if filetype!='profile':
        # print next step
        logger.info('Retaining only observations that can be matched to GRM')
        # retain only observations that can be matched to GRM,
        # and order according to GRM
        idx_matched=A.index.intersection(data.index)
        n_matched=len(idx_matched)
        if filetype=='pheno':
            # keep one row per GRM individual, in GRM order, so that Y
            # stays row-aligned with A, X and Z; no phenotype -> NaN
            data=data.reindex(A.index)
        else:
            data=data.loc[idx_matched]
    # indicate how many profiles/observations left after GRM matching
        logger.info('Matched {N} observations to GRM'.format(N=n_matched))
    # if moderator or covariate file
    if filetype=='covar' or filetype=='moderator':
        # and if running a simulation and/or not having issued --no-intercept
        if not(args.no_intercept) or args.simul_mode is not None:
            logger.info('Adding intercept to '+typedesc+' file')
            if args.no_intercept:
                logger.info('No worries: the intercept is just added during '+\
                            'the simulation; it will be removed again '+\
                            'before any analysis starts')
                logger.info('Checking rank '+typedesc+\
                            ' file before addition of itercept')
                CheckRank(data.values,typedesc)
            intercept=pd.DataFrame(np.ones((len(data),1)),\
            index=data.index,columns=LABEL1)
            data=pd.concat([intercept,data],axis=1)
        if (args.no_intercept and args.simul_mode is None) or \
            not(args.no_intercept):
            logger.info('Checking rank of '+typedesc+' file')
            CheckRank(data.values,typedesc)
    # throw error if a label is not unique
    if not(data.columns.is_unique):
        raise ValueError('your '+typedesc+' file contains duplicate labels '+\
                         'in its header')
    # report reading data is done
    logger.info('Finished reading in '+typedesc+' data')
    # store data
    if filetype=='moderator':
        Z=data
    elif filetype=='covar':
        X=data
    elif filetype=='pheno':
        Y=data
    elif filetype=='profile':
        Zprofile=data
    ReportMemoryUsage()
    
    
def AlignProfile():
    '''
    Function to prepare the moderator profiles for prediction.
    To predict variances for a profile, the code multiplies the profile
    values by the estimated effects (gamma and eta). For this, the same columns are required 
    and need to be in the same order as in the moderator data Z.     '''
    global Zprofile
    intercept_name = LABEL1[0]

    #  add the intercept if needed
    # the model has an intercept column (a column of ones) in Z, unless
    # --no-intercept was used;
    model_has_intercept = intercept_name in Z.columns
    profile_has_intercept = intercept_name in Zprofile.columns
    if model_has_intercept and not profile_has_intercept:
        logger.info('Adding intercept to moderator profiles')
        Zprofile.insert(0, intercept_name, 1.0)
    # check that no moderator is missing from the profile file
    missing_columns = []
    for column in Z.columns:
        if column not in Zprofile.columns:
            missing_columns.append(column)
    if len(missing_columns) > 0:
        raise ValueError('your moderator profile file lacks the following '+\
                         'moderators: '+str(missing_columns))
    # warn about columns in the profile file that the model
    # does not use (e.g. a typo in a column name); these are ignored
    extra_columns = []
    for column in Zprofile.columns:
        if column not in Z.columns:
            extra_columns.append(column)
    if len(extra_columns) > 0:
        logger.warning('Ignoring columns in moderator profile file that '+\
                       'are not moderators in the analysis: '+\
                       str(extra_columns))
    # keep only the moderator columns, in the same order as in Z,
    # so profile values line up with the right gamma and eta estimates
    Zprofile = Zprofile[list(Z.columns)]

def ReadWarmStart():
    '''
    Read starting values from a --warmstart file and return them in the
    same form as the results of PerformAnalysis(), so that they can be
    passed to BuildWarmStart(). The file must have the columns phenotype,
    parameter and estimate (as in the *_parameters.csv output files),
    with parameter names like gamma[INTERCEPT], eta[AGE] or s. If the
    file has a model column (combined output of --test-*), only the rows
    of the full model are used.
    '''
    filename=args.warmstart
    logger.info('Reading starting values from '+filename)
    data=pd.read_csv(filename,sep=None,engine='python')
    # check that the required columns are there
    for column in ['phenotype','parameter','estimate']:
        if column not in data.columns:
            raise ValueError('your warm-start file should have a column '+\
                             'named '+column)
    # if output of a --test-* run: keep only the full model
    if 'model' in data.columns:
        if not((data['model']=='full').any()):
            raise ValueError('your warm-start file has a model column, '+\
                             'but no rows for the full model')
        logger.info('Using estimates of the full model as starting values')
        data=data[data['model']=='full']
    # build one pseudo-result per phenotype
    results=[]
    for pheno_name,rows in data.groupby('phenotype',sort=False):
        estimates=dict(zip(rows['parameter'],rows['estimate']))
        # gamma is required for every moderator in the analysis
        names_gamma=['gamma['+col+']' for col in Z.columns]
        missing=[name for name in names_gamma if name not in estimates]
        if len(missing)>0:
            raise ValueError('warm-start file lacks the following '+\
                             'parameters for phenotype '+str(pheno_name)+\
                             ': '+str(missing))
        gamma=np.array([estimates[name] for name in names_gamma])[:,None]
        # eta if all eta parameters are given, else s if given
        names_eta=['eta['+col+']' for col in Z.columns]
        if all(name in estimates for name in names_eta):
            eta=np.array([estimates[name] for name in names_eta])[:,None]
        else:
            eta=None
        s=float(estimates['s']) if 's' in estimates else None
        if eta is None and s is None:
            raise ValueError('warm-start file has neither all eta '+\
                             'parameters nor s for phenotype '+\
                             str(pheno_name))
        results.append({"phenotype":str(pheno_name),"gamma":gamma,
                        "eta":eta,"s":s,
                        "multiplicative":not args.additive})
    # report phenotypes without starting values
    found=[r["phenotype"] for r in results]
    for pheno_name in Y.columns:
        if pheno_name not in found:
            logger.warning('No starting values for phenotype '+\
                           str(pheno_name)+'; using default starting values')
    logger.info('Found starting values for '+str(len(found))+' phenotype(s)')
    return results



def ReadEffects(filetype):
    # get filenames, given type of effects we want to read
    # and set appropriate arrays as global
    if filetype=='beta':
        filename=args.simul_beta
        typedesc='covariate effects'
        identifier=IDENTIFIER_BETA
        labels=LABEL_BETA
        global beta
    elif filetype=='theta':
        filename=args.simul_theta
        typedesc='moderator effects'
        identifier=IDENTIFIER_THETA
        labels=LABELS_THETA
        global gamma,eta
    else:
        raise ValueError('specified incorrect filetype to read in')
    # indicate data is being read
    logger.info('Reading '+typedesc+' file '+filename)
    # read data
    data=pd.read_csv(filename,index_col=0,header=0,\
                     sep=None,engine='python')
    # force missings or non-numeric data to NaN
    data=data.apply(pd.to_numeric,errors='coerce')
    # get number of rows and columns, and perform basic checks
    (rows,cols)=data.shape
    if filetype=='beta':
        logger.info('Found effects for '+str(rows)+' covariates in '+filename)
        if rows!=X.shape[1]:
            raise ValueError('the number of effects in your '+typedesc+\
                             ' file is '+str(rows)+', which does not match'+\
                             ' the number of covariates = '+str(X.shape[1])+\
                             '; perhaps you have forgotten the INTERCEPT?')
        if cols!=1:
            raise ValueError('your '+typedesc+' file should contain only two'+\
                            ' columns, labelled COVARIATE and BETA')
        CovarsNotInEffects=X.columns.difference(data.index)
        if len(CovarsNotInEffects)>0:
            raise ValueError('cannot find effects of following covariates: '+\
                             str([i for i in CovarsNotInEffects]))
    else:
        logger.info('Found effects for '+str(rows)+' moderators in '+filename)
        if rows!=Z.shape[1]:
            raise ValueError('the number of effects in your '+typedesc+\
                             ' file is '+str(rows)+', which does not match'+\
                             ' the number of moderators = '+str(Z.shape[1])+\
                             '; perhaps you have forgotten the INTERCEPT?')
        if cols!=2:
            raise ValueError('your '+typedesc+' file should contain only'+\
                             ' three columns, labelled MODERATOR, GAMMA,'+\
                             ' and ETA')
        ModsNotInEffects=Z.columns.difference(data.index)
        if len(ModsNotInEffects)>0:
            raise ValueError('cannot find effects of following moderators: '+\
                             str([i for i in ModsNotInEffects]))
    # check if first column begin with right label: if not: raise error
    if not(data.index.names==identifier):
        raise ValueError('the first column of your '+typedesc+' file '+\
                         'should have '+str(identifier[0])+' in header')
    # check if remaining columns have right labels: if not: raise error
    if not((data.columns.values==labels).all()):
        if filetype=='beta':
            raise ValueError('the remaining column of your '+typedesc+\
                             ' file should have BETA in header')
        else:
            raise ValueError('the remaining columns of your '+typedesc+\
                             ' file should have GAMMA and ETA in the header'+\
                             ' (in that order!)')
    # find number of missings and raise error if any missingness
    m=data.isna().sum().sum()
    if m>0:
        raise ValueError('encountered {M} missing or NaN values'.format(M=m))
    # take relevant effects
    if filetype=='beta':
        beta=data.loc[X.columns,labels[0]].values
    else:
        gamma=data.loc[Z.columns,labels[0]].values
        eta=data.loc[Z.columns,labels[1]].values
    ReportMemoryUsage()

def CheckRank(values,typedesc):
    if np.linalg.matrix_rank(values)<values.shape[1]:
        raise ValueError('the data in your '+typedesc+' is rank deficient')
    cond=np.linalg.cond(values.T@values)
    if cond>MAXCOND_MOD and typedesc=='moderator':
        logger.warning('The data in your '+typedesc+' file has a condition '+\
                       'number larger than '+str(MAXCOND_MOD)+'; '+\
                       'moderation effects may be poorly identified at '+\
                       'such levels; consider standardising your moderators '+\
                       'and reduce number of moderators if that does not help')
    elif cond>MAXCOND_COV and typedesc=='covariate':
        logger.warning('The data in your '+typedesc+' file has a condition '+\
                       'number larger than '+str(MAXCOND_COV)+'; '+\
                       'covariate effects may be poorly identified at '+\
                       'such levels; consider standardising your covariates '+\
                       'and reduce number of covariates if that does not help')
    else:
        logger.info('The data in your '+typedesc+' file has full rank')

def ReadModeratorsAndCovars():
    # get/define X, Z, A, Y
    global X,Z,A,Y
    # read moderators
    ReadData('moderator')
    # if --covar option used
    if args.covar is not None:
        # read covariates
        ReadData('covar')
        # keep only observations for which we have both moderators and covars
        logger.info('Keeping individuals with both moderators and covariates')
        idx_shared=A.index.intersection(Z.index).intersection(X.index)       
        if len(idx_shared) == 0:
            raise ValueError('No individuals overlapping between GRM and covariate/moderator data')
        Z=Z.loc[idx_shared]
        X=X.loc[idx_shared]
        logger.info('Result: {N} individuals left'.format(N=len(idx_shared)))
        logger.info('Keeping only corresponding part of GRM')
    else:
        # and set intercept as only covariate in DataFrame X        
        idx_shared = A.index.intersection(Z.index)
        if len(idx_shared) == 0:
            raise ValueError('No individuals overlapping between GRM and covariate/moderator data')
        Z = Z.loc[idx_shared]
        X=pd.DataFrame(np.ones((len(idx_shared), 1)),index=idx_shared,columns=LABEL1)
        logger.info('Keeping part of GRM for individuals with moderators')
    logger.info(f'Result: {len(idx_shared)} individuals left')
    # get part of GRM that can be matched
    A = A.loc[idx_shared, idx_shared]
    
    # also align Y if present
    if 'Y' in globals():         
        Y = Y.loc[Y.index.intersection(idx_shared)]
        Y = Y.reindex(idx_shared)

    ReportMemoryUsage()

def ReadConstraints(struct_index,p_struct):
    #read linear constraints from file in the form of W theta= v
    filename=args.test_constr
    # indicate data is being read
    logger.info('Reading constraints file '+filename)
    # read data
    df = pd.read_csv(filename, sep=None, engine='python')    
    if df.shape[1] < 2:
        raise ValueError("Constraint file must have at least one parameter column and one value column")    
    # identify RHS column
    if 'value' in df.columns:
        v_col = 'value'
    elif 'V' in df.columns:
        v_col = 'V'
    else:
        raise ValueError("Constraint file must contain a column named 'value', or 'V'")    
    # parameter columns
    param_cols = [col for col in df.columns if col != v_col]
    k = df.shape[0]   
    W = np.zeros((k, p_struct))
    v = df[v_col].to_numpy().reshape(-1, 1)    
    # fill W
    for col in param_cols:
        if col not in struct_index:
            raise ValueError(f"Unknown parameter in constraints: {col}")
        idx=struct_index[col]
        W[:,idx]=df[col].to_numpy()
    #some basic checks to ensure W matches with v and constraint matrix is not rank deficient
    if v.shape[0]!=k:
        raise ValueError("Mismatch between W and v dimensions")       
    if np.linalg.matrix_rank(W)<W.shape[0]:
        raise ValueError("Constraint matrix is rank deficient")
    return W, v

def BuildParameterIndex(c=0):
    global Z, proportionalVeVg
    param_names = []
    # 1. GAMMA
    if Z is not None:
        for col in Z.columns:
            param_names.append(f'gamma[{col}]')
    else:
        for i in range(args.simul_m):
            param_names.append(f'gamma[MODERATOR{i+1}]')
    # 2. ETA or scaling parameter
    if proportionalVeVg:
        param_names.append('s')
    else:
        if Z is not None:
            for col in Z.columns:
                param_names.append(f'eta[{col}]')
        else:
            for i in range(args.simul_m):
                param_names.append(f'eta[MODERATOR{i+1}]')
    # 3. STRUCTURAL SPACE
    struct_names = list(param_names)
    struct_index = {name: i for i, name in enumerate(struct_names)}
    p_struct = len(struct_names)
    # 4. LAGRANGE MULTIPLIERS
    if c > 0:
        for j in range(c):
            param_names.append(f'LM{j+1}')
    # 5. FULL SPACE
    param_index = {name: i for i, name in enumerate(param_names)}
    p = len(param_names)
    return param_index, p, struct_index, p_struct


def BuildConstantConstraints(mode):
    #Builds W_struct and v for constant variance constraints 
    #0: constant Vg (constrain gamma)
    #1: constant Ve (constrain eta)
    #2: no moderation; constant Ve and Vg (constrain gamma and eta)
    global Z, proportionalVeVg
    # get structural parameter space (no LM)
    _, _, struct_index, p_struct = BuildParameterIndex(c=0)
    
    # select moderators (exclude intercept)
    mods=[m for m in Z.columns if m != 'INTERCEPT']
    n_mods=len(mods)    
    if n_mods==0:
        raise ValueError("No moderators to constrain")
    # choose parameter type
    if mode==0:
        prefixes=['gamma']                  
    elif mode==1:
        if proportionalVeVg:
            raise ValueError("Cannot constrain Ve when proportionalVeVg=True (no eta parameters)")
        prefixes =['eta']
    elif mode == 2:        
        if proportionalVeVg:
            raise ValueError("Mode 2 requires eta parameters (proportionalVeVg=False)")
        prefixes =['gamma', 'eta']       
    else:
        raise ValueError("mode must be 0 (Constant Vg) or 1 (Constant Ve) or 2 (No moderation)")
    k = len(prefixes)*n_mods    
    W_struct = np.zeros((k, p_struct))
    v = np.zeros((k,1))
    # build constraints
    row=0
    for var in prefixes:
        for mod in mods:
            name = f'{var}[{mod}]'
            if name not in struct_index:
                raise ValueError(f"Parameter {name} not found in model")
            W_struct[row, struct_index[name]] = 1
            # v[row] already 0
            row += 1
    return W_struct, v


def LiftConstraints(W_struct, v):
    c = W_struct.shape[0]
    param_index, p, struct_index, p_struct = BuildParameterIndex(c=c)
    W = np.zeros((c, p))
    for name, idx_struct in struct_index.items():
        W[:, param_index[name]] = W_struct[:, idx_struct]
    return W, v, param_index, p


def SetNestedModelConstraints(mode):
    '''
    Set the global W, v and proportionalVeVg for one model specification.
    Args:
        mode (str): which model to set up; one of
            'constant_vg'   - constant V_g (gamma constrained to 0)
            'constant_ve'   - constant V_e (eta constrained to 0)
            'no_moderation' - constant V_g and V_e (gamma and eta constrained to 0)
            'equal_h2'      - proportional heritability (V_e = s*V_g)
            'constr'        - user-supplied linear constraints (--test-constr)
            'full'          - fully unconstrained model (V_g and V_e both free)
    '''
    global W, v, proportionalVeVg
    proportionalVeVg = False
    if mode=='constant_vg':
        W_struct,v=BuildConstantConstraints(0)
        W, v, param_index, p = LiftConstraints(W_struct, v)
    elif mode=='constant_ve':
        W_struct,v=BuildConstantConstraints(1)
        W, v, param_index, p = LiftConstraints(W_struct, v)
    elif mode=='no_moderation':
        W_struct,v=BuildConstantConstraints(2)
        W, v, param_index, p = LiftConstraints(W_struct, v)
    elif mode=='equal_h2':
        proportionalVeVg = True
        param_index, p, struct_index, p_struct=BuildParameterIndex()
        W = np.zeros((0, p))
        v = np.zeros((0,1))
    elif mode=='constr':
        _, _, struct_index, p_struct = BuildParameterIndex(c=0)
        W_struct,v=ReadConstraints(struct_index, p_struct)
        W, v, param_index, p = LiftConstraints(W_struct, v)
    elif mode=='full':
        param_index, p, struct_index, p_struct=BuildParameterIndex()
        W = np.zeros((0, p))
        v = np.zeros((0,1))
    else:
        raise ValueError('unknown model mode: '+str(mode))


def ModelLabel(mode):
    '''
    Readable description of a model specification, for use in log
    messages. Falls back to the raw mode string for anything not listed.
    '''
    labels={
        'constant_vg':   'only environmental moderation (constant V_g)',
        'constant_ve':   'only genetic moderation (constant V_e)',
        'no_moderation': 'baseline (no moderation of V_g or V_e)',
        'equal_h2':      'proportional heritability (V_e = s*V_g)',
        'constr':        'user-specified linear constraints (--test-constr)',
        'full':          'full model (V_g and V_e free)',
    }
    return labels.get(mode,mode)


def RunSingleTest(mode,predict,warm_input=None):
    '''
    Run one nested (constrained) model together with the full
    (unconstrained) model, for a single --test-* flag (as opposed to
    --test-all, which runs all 5 models - see RunTestAll()). The
    nested model is estimated first (cold start or from --warmstart, if given), and the full model is
    then warm-started from its converged estimates - the same
    warm-starting idea RunTestAll() uses between successive models, just
    applied to this one pair. The two models are compared via a
    likelihood-ratio test, and all output
    (summary/parameters/LRT/BLUE/APE_G/APE_E) is written as one combined
    file across the two models (see
    CollectModelOutput()/WriteCombinedOutput()), with the usual
    per-model files for the large matrices/profile output kept separate
    (see WritePerModelOutput()), using the same "nested_model"/
    "full_model" file tags as a plain (untested) run uses for its
    "full_model" tag.

    Args:
        mode (str): which nested model to test; see
            SetNestedModelConstraints() for the list of valid modes
        predict (bool): whether to also generate predictions based on
            --profile

    Returns:
        results_full: results of the full model, as returned by
            PerformAnalysis() - equivalent to what a plain, untested run
            would produce as "results_main"
    '''
    logger.info('Testing '+ModelLabel(mode)+' against the full model '+\
                '(V_g and V_e free); the full model is warm-started '+\
                'from the constrained model')

    accum=NewOutputAccumulator()

    # constrained (nested) model, cold start unless --warmstart was used
    SetNestedModelConstraints(mode)
    if warm_input is not None:
        warm=BuildWarmStart(warm_input,
                            target_proportionalVeVg=proportionalVeVg)
    else:
        warm=None
    results_nested=PerformAnalysis(nested=True,predict=predict,
                                   warm_start=warm,label=ModelLabel(mode))
    WritePerModelOutput(results_nested,'nested_model')
    CollectModelOutput(results_nested,mode,accum)

    # full model, warm-started from the constrained model
    warm=BuildWarmStart(results_nested,target_proportionalVeVg=False)
    SetNestedModelConstraints('full')
    results_full=PerformAnalysis(predict=predict,warm_start=warm,
                                 label=ModelLabel('full'))
    WritePerModelOutput(results_full,'full_model')
    CollectModelOutput(results_full,'full',accum)

    # likelihood-ratio test: nested vs. full
    lrt_rows=[]
    lrt_results=PerformLRT(results_full,results_nested)
    if lrt_results:
        for row in lrt_results:
            row=dict(row)
            row['model']=mode
            lrt_rows.append(row)

    WriteCombinedOutput(accum,lrt_rows)

    return results_full


def BuildWarmStart(results,target_proportionalVeVg):
    '''
    Turn the results of one PerformAnalysis() call into per-phenotype
    starting values for the next, less constrained model to be
    estimated.

    Args:
        results: results of the model just estimated, as returned by
            PerformAnalysis()
        target_proportionalVeVg (bool): whether the next model to be
            estimated uses the scalar proportionality parameter s
            (True) or a free eta vector (False)

    Returns:
        warm_start (dict): keyed by phenotype name, each entry a dict
            with keys 'gamma', 'eta', 's' suitable for passing straight
            into PerformAnalysis(warm_start=...)

    gamma always carries over unchanged, since every model specification
    shares the same (m,1) gamma vector (some of its entries may be
    pinned to a constraint elsewhere, but the vector itself is always
    full length). Converting eta into s, or vice versa, uses:
      - multiplicative model: DE=exp(Z@eta) and DE=s*DG=s*exp(Z@gamma),
        so exp(Z@eta)=s*exp(Z@gamma) for every row of Z requires
        eta=gamma, except at the intercept, where
        eta_intercept=gamma_intercept+log(s); this is exact
      - additive model: DE=Z@eta and DE=s*DG=s*(Z@gamma), so eta=s*gamma
        exactly
    Going the other way (deriving s from a free eta vector) generally
    has no exact solution, since eta is free while s*gamma is not; s is
    instead derived from the ratio of the intercept coefficients of eta
    and gamma, the same way ModeratorModel derives its own default
    starting value for s.
    '''
    warm_start = {}
    for r in results:
        if r.get("failed", False):
            continue
        pheno_name = r["phenotype"]
        gamma = np.asarray(r["gamma"],dtype=float).reshape(-1,1)
        src_eta = r.get("eta")
        src_s = r.get("s")
        multiplicative = r.get("multiplicative", not args.additive)
        if target_proportionalVeVg:
            # next model uses scalar s
            if src_s is not None:
                s_init = src_s
            elif src_eta is not None:
                eta = np.asarray(src_eta,dtype=float).reshape(-1,1)
                if multiplicative:
                    s_init = float(np.exp(eta[0,0]-gamma[0,0]))
                else:
                    s_init = float(eta[0,0]/gamma[0,0])
            else:
                s_init = None
            warm_start[pheno_name] = {"gamma": gamma, "eta": None,
                                      "s": s_init}
        else:
            # next model uses a free eta vector
            if src_eta is not None:
                eta_init = np.asarray(src_eta,dtype=float).reshape(-1,1).copy()
            elif src_s is not None:
                if multiplicative:
                    eta_init = gamma.copy()
                    eta_init[0,0] += np.log(max(abs(src_s), 1e-8))
                else:
                    eta_init = src_s*gamma
            else:
                eta_init = None
            warm_start[pheno_name] = {"gamma": gamma, "eta": eta_init,
                                      "s": None}
    return warm_start


def RunTestAll(predict,warm_input=None):
    '''
    Run all 5 models described by --test-all, in an order chosen so that
    each subsequent, less-constrained model is warm-started using a
    previously estimated, more-constrained model:
      1. no moderation at all (constant V_g and V_e)  - cold start or from --warmstart, if given
      2. only environmental moderation (constant V_g) - warm-started from 1
      3. only genetic moderation (constant V_e)       - warm-started from 2
      4. proportional heritability (V_e = s*V_g)       - warm-started from 1
      5. full model (V_g and V_e free)                 - warm-started from 4

    Each of the 4 nested models (1-4) is then tested against the full
    model (5) via a likelihood-ratio test.

    Output is written as: one combined summary/parameters/LRT/BLUE/
    APE_G/APE_E file across all 5 models (each row tagged with a
    "model" column - see CollectModelOutput()/WriteCombinedOutput()),
    plus, kept separate per model since they're large matrices (or, for
    the prediction profile, keyed differently), one parameter var-cov,
    BLUE var-cov, BLUP, and (if --profile was used) profile file per
    phenotype per model (see WritePerModelOutput()).

    Args:
        predict (bool): whether to also generate predictions based on
            --profile

    Returns:
        results_full: results of the full model, as returned by
            PerformAnalysis() - equivalent to what a plain, untested run
            would produce as "results_main"
    '''
    logger.info('Running all 5 models: baseline (no moderation), only '+\
                'environmental moderation, only genetic moderation, '+\
                'proportional heritability, and finally the full model '+\
                '(V_g and V_e free); each is warm-started using the '+\
                'previous, more-constrained model')

    accum=NewOutputAccumulator()

    # 1. baseline: no moderation of V_g or V_e; cold start unless
    #    --warmstart was used
    SetNestedModelConstraints('no_moderation')
    if warm_input is not None:
        warm=BuildWarmStart(warm_input,target_proportionalVeVg=False)
    else:
        warm=None
    results_no_moderation=PerformAnalysis(nested=True,predict=predict,
                                          warm_start=warm,
                                          label=ModelLabel('no_moderation'))
    WritePerModelOutput(results_no_moderation,'nested_model_no_moderation')
    CollectModelOutput(results_no_moderation,'no_moderation',accum)
    warm=BuildWarmStart(results_no_moderation,target_proportionalVeVg=False)

    # 2. only environmental moderation (V_g held constant)
    SetNestedModelConstraints('constant_vg')
    results_constant_vg=PerformAnalysis(nested=True,predict=predict,
                                        warm_start=warm,
                                        label=ModelLabel('constant_vg'))
    WritePerModelOutput(results_constant_vg,'nested_model_constant_vg')
    CollectModelOutput(results_constant_vg,'constant_vg',accum)
    warm=BuildWarmStart(results_constant_vg,target_proportionalVeVg=False)

    # 3. only genetic moderation (V_e held constant)
    SetNestedModelConstraints('constant_ve')
    results_constant_ve=PerformAnalysis(nested=True,predict=predict,
                                        warm_start=warm,
                                        label=ModelLabel('constant_ve'))
    WritePerModelOutput(results_constant_ve,'nested_model_constant_ve')
    CollectModelOutput(results_constant_ve,'constant_ve',accum)

    # 4. proportional heritability (V_e = s*V_g), warm-started from the
    #    baseline model (1) rather than from step 3
    warm=BuildWarmStart(results_no_moderation,target_proportionalVeVg=True)
    SetNestedModelConstraints('equal_h2')
    results_equal_h2=PerformAnalysis(nested=True,predict=predict,
                                     warm_start=warm,
                                     label=ModelLabel('equal_h2'))
    WritePerModelOutput(results_equal_h2,'nested_model_equal_h2')
    CollectModelOutput(results_equal_h2,'equal_h2',accum)
    warm=BuildWarmStart(results_equal_h2,target_proportionalVeVg=False)

    # 5. full model (V_g and V_e free), warm-started from proportional model
    SetNestedModelConstraints('full')
    results_full=PerformAnalysis(predict=predict,warm_start=warm,
                                 label=ModelLabel('full'))
    WritePerModelOutput(results_full,'full_model')
    CollectModelOutput(results_full,'full',accum)

    # test each of the 4 nested models against the full model, collecting
    # all LRT rows (tagged with "model") into a single combined file
    lrt_rows=[]
    for results_nested,model_tag in (
            (results_no_moderation,'no_moderation'),
            (results_constant_vg,'constant_vg'),
            (results_constant_ve,'constant_ve'),
            (results_equal_h2,'equal_h2')):
        lrt_results=PerformLRT(results_full,results_nested)
        if lrt_results:
            for row in lrt_results:
                row=dict(row)
                row['model']=model_tag
                lrt_rows.append(row)

    WriteCombinedOutput(accum,lrt_rows)

    return results_full


def SimulatePhenotypes():
    # set Y as global
    global Y
    # if simulation mode is 3
    if args.simul_mode==3:
        # read betas (also if --covar not used; simply for intercept)
        ReadEffects('beta')
        # read gammas and ets
        ReadEffects('theta')
        # print update
        logger.info('Simulating phenotypes')
        # fetch global beta, gamma, and eta
        global beta,gamma,eta
    else: # else, set effects in accordance with DGP parameters
        # print updates
        logger.info('Simulating phenotypes')
        logger.info('Drawing true effects')
        # define beta
        beta=np.ones(args.simul_m)
        # initialise gamma
        gamma=np.empty(args.simul_m)
        # draw gamma_j for j=2,...,M from N(0,1)
        gamma[1:]=rng.normal(size=args.simul_m-1)
        # standardise that subvector to unit length
        gamma[1:]=gamma[1:]/(((gamma[1:]**2).sum())**0.5)
        # if equal heritability
        if args.simul_equal_h2:
            # define s
            s=((1-args.simul_h2)/args.simul_h2)**0.5
        else: # if not necessarily equal heritability
            # initialise eta
            eta=np.empty(args.simul_m)
            # draw eta_j for j=2,...,M from N(0,1)
            eta[1:]=rng.normal(size=args.simul_m-1)
            # standardise that subvector to unit length
            eta[1:]=eta[1:]/(((eta[1:]**2).sum())**0.5)
        # if additive simulation
        if args.simul_additive:
            # set intercept for gamma
            gamma[0]=rng.choice([-1,1])*(args.simul_h2**0.5)
            # if equal heritability
            if args.simul_equal_h2:    
                # rescale vector of remaining gammas based on pi and h2
                gamma[1:]=gamma[1:]*(((args.simul_pi*args.simul_h2)\
                                      /(1-args.simul_pi))**0.5)
            else: # if not necessarily equal heritability
                # rescale vector of remaining gammas based on pi_G and h2
                gamma[1:]=gamma[1:]*(((args.simul_pi_g*args.simul_h2)\
                                      /(1-args.simul_pi_g))**0.5)
                # set intercept for eta
                eta[0]=rng.choice([-1,1])*((1-args.simul_h2)**0.5)
                # rescale vector of remaining etas based on pi_E and h2
                eta[1:]=eta[1:]*(((args.simul_pi_e*(1-args.simul_h2))\
                                  /(1-args.simul_pi_e))**0.5)
        else: # if multiplicative simulation
            # set intercept for gamma
            gamma[0]=np.log(args.simul_h2)/2
            # if equal heritability
            if args.simul_equal_h2:
                # rescale vector of remaining gammas based on pi
                gamma[1:]=gamma[1:]*(((0.5*args.simul_pi)\
                                      /(1-args.simul_pi))**0.5)
            else: # if not necessarily equal heritability
                # rescale vector of remaining gammas based on pi_G
                gamma[1:]=gamma[1:]*(((0.5*args.simul_pi_g)\
                                      /(1-args.simul_pi_g))**0.5)
                # set intercept for eta
                eta[0]=np.log(1-args.simul_h2)/2
                # rescale vector of remaining etas based on pi_E
                eta[1:]=eta[1:]*(((0.5*args.simul_pi_e)\
                                  /(1-args.simul_pi_e))**0.5)
        # print update
        logger.info('Exporting true effects')
        # assign labels for true gammas
        labels=['gamma[INTERCEPT]']
        labels+=['gamma[MODERATOR'+str(i)+']' for i in range(2,args.simul_m+1)]
        # if equal heritability
        if args.simul_equal_h2:
            # add label for scaling parameter
            labels+=['s']
            # collect gamma and s
            effects=np.vstack((gamma[:,None],s))
        else: # if heritability not necessarily equal
            # add labels for true etas
            labels+=['eta[INTERCEPT]']
            labels+=['eta[MODERATOR'+str(i)+']' \
                     for i in range(2,args.simul_m+1)]
            # collect gamma and eta
            effects=np.vstack((gamma[:,None],eta[:,None]))
        # export true effects to csv
        pd.DataFrame(effects,index=labels).to_csv(args.out+extEFF,header=False)
    # print update
    logger.info('Drawing genetic and environmental values')
    # if simulation mode is 1
    if args.simul_mode==1:
        # fetch global G
        global G
        # calculate EAFs
        EAF=G.mean(axis=0)/2
        # draw gs using random SNP effects
        gs=G@(rng.normal(size=(args.simul_s,args.simul_r))\
              /(((2*EAF*(1-EAF)*args.simul_s)**0.5)[:,None]))
        # mean-centre gs per replicate, since gs=(MGD)W=M(G(DW))
        gs=gs-((gs.mean(axis=0))[None,:])
        # delete G to reduce memory usage
        del G
    else: # if simulation mode is 2 or 3
        # fetch global A
        global A
        # get EVD of GRM
        (D,P)=np.linalg.eigh(A)
        # since the GRM is PSD by definition, ignore negative eigenvalues
        # (since those only exist due to numerical imprecision)
        D[D<0]=0
        # draw gs using EVD of GRM
        gs=P@((D**0.5)[:,None]*rng.normal(size=(len(D),args.simul_r)))
        # delete EVD to reduce memory usage
        del D,P
    # draw es
    es=rng.normal(size=gs.shape)
    # get (linear part of) DG
    DG=Z.values@(gamma[:,None])
    # if multiplicative DGP
    if not(args.simul_additive):
        # apply appropriate transform to obtain DG
        DG=np.exp(DG)
    # if equal heritability
    if (args.simul_equal_h2):
        # get DE accordingly
        DE=s*DG
    else: # else
        # get (linear part of) DE
        DE=Z.values@(eta[:,None])
        # if multiplicative
        if not(args.simul_additive):
            # apply appropriate transform to obtain DE
            DE=np.exp(DE)
    # print update
    logger.info('Drawing phenotypes')
    # draw Y
    Y=(X.values@(beta[:,None]))+DG*gs+DE*es
    # get labels for phenotypes
    labels=['Y'+str(i) for i in range(1,args.simul_r+1)]
    # store as phenotypes as DataFrame with indices from GRM
    Y=pd.DataFrame(Y,index=A.index,columns=labels)
    # print update
    logger.info('Finished simulating phenotypes')
    ReportMemoryUsage()
    # if necessary, export Y
    if args.simul_store:
        # print update
        logger.info('Exporting simulated phenotypes to '+args.out+extPHE)
        # expore moderators without intercept
        Y.to_csv(args.out+extPHE)
        # print update
        logger.info('Finished exporting simulated phenotypes')
        # print update
        ReportMemoryUsage()

def PerformAnalysis(nested=False,predict=False,warm_start=None,label=None):
    '''
    Args:
        nested (bool): whether this call estimates a nested (constrained)
            model, for reporting purposes only
        predict (bool): whether to also generate predictions based on
            --profile
        warm_start (dict or None): optional per-phenotype starting values,
            as returned by BuildWarmStart(); keyed by phenotype name, each
            entry a dict with keys 'gamma', 'eta', 's' (any of which may
            be None). When a phenotype is not present, or warm_start is
            None, estimation falls back to the usual HEB-based starting
            values.
        label (str or None): human-readable description of the model
            being estimated (e.g. from ModelLabel()), included in the
            "Starting analysis"/"Finished analysis" log lines so a run
            with several models (e.g. --test-all) is easy to follow in
            the log; omitted from those lines when not given.
    '''
    global Y, X, Z, A, W, v, args, proportionalVeVg, Zprofile

    logger.info("Starting analysis"+(f": {label}" if label else ""))
    param_index, _, _, _ = BuildParameterIndex()
    param_names = {idx: name for name, idx in param_index.items()}
    results = []    
    for pheno_name in Y.columns:
        logger.info(f"Analyzing phenotype: {pheno_name}")
        y_df = Y[[pheno_name]].dropna()
        idx = (
            y_df.index
            .intersection(X.index)
            .intersection(Z.index)
            .intersection(A.index)
        )
        if len(idx) < 10:
            logger.warning(
                f"{pheno_name}: too few observations after filtering"
            )
            continue
        y = y_df.loc[idx].values
        X_sub = X.loc[idx].values
        Z_sub = Z.loc[idx].values
        A_sub = A.loc[idx, idx].values
        cov_names = list(X.loc[idx].columns)
        mod_names = list(Z.loc[idx].columns)

        try:
            # look up warm-start values for this phenotype, if any
            ws = warm_start.get(pheno_name) if warm_start else None

            model = ModeratorModel(
                y=y,
                X=X_sub,
                Z=Z_sub,
                A=A_sub,
                W=W,
                v=v,
                multiplicative=not args.additive,
                proportionalVeVg=proportionalVeVg,
                gamma_init=(ws.get('gamma') if ws is not None else None),
                eta_init=(ws.get('eta') if ws is not None else None),
                s_init=(ws.get('s') if ws is not None else None)
            )
            #estimate model
            model.PerformEstimation()
            #do prediction if Zprofile provided                        
            if predict and 'Zprofile' in globals():          
                try:
                    prof = model.Predict(Zprofile.values)      
                    if model.proportionalVeVg:
                        vGhat, vGhat_SE, vEhat, vEhat_SE = prof
                        h2hat = None
                        h2hat_SE = None
                    else:
                        vGhat, vGhat_SE, vEhat, vEhat_SE, h2hat, h2hat_SE = prof          
                except Exception:
                    logger.warning(f"Prediction failed for {pheno_name}")
                    logger.warning(traceback.format_exc())
                    vGhat=vGhat_SE=vEhat=vEhat_SE=h2hat=h2hat_SE=None        
            else:
                vGhat=vGhat_SE=vEhat=vEhat_SE=h2hat=h2hat_SE=None
            
                            
            #store result of this run
            result = {
                "phenotype": pheno_name,
                "param_names": param_names,                           
                "cov_names": cov_names,
                "mod_names": mod_names,
                # sample information
                "n": len(idx),
                "c": model.c,
                # likelihood information
                "loglik": model.loglik,
                # parameter estimates
                "gamma": np.asarray(model.gamma).copy(),                
                # optional parameter blocks
                "eta": (
                    np.asarray(model.eta).copy()
                    if hasattr(model, "eta")
                    else None
                ),
                "s": (
                    float(model.s)
                    if hasattr(model, "s")
                    else None
                ),
                "h2": (
                    np.asarray(model.h2).copy()
                    if hasattr(model, "h2")
                    else None
                ),
                # optimisation diagnostics
                "converged": getattr(model, "converged", True),
                "iterations": getattr(model, "nit", None),
                # covariance matrix
                "param_V": (
                    np.asarray(model.param_V).copy()
                    if hasattr(model, "param_V")
                    else None
                ),
                # standard errors
                "se": (
                    model.param_SE.ravel().copy()
                    if hasattr(model, "param_SE")
                    else None
                ),
                #BLUE
                "b": (np.asarray(model.b).copy()
                    if hasattr(model, "b")
                    else None
                ),
                "b_V": (
                    np.asarray(model.b_V).copy()
                    if hasattr(model, "b_V")
                    else None
                ),                               
                #BLUP
                "BLUP_G": (
                    np.asarray(model.BLUP_G).copy()
                    if hasattr(model, "BLUP_G")
                    else None
                ),
                "BLUP_E": (
                    np.asarray(model.BLUP_E).copy()
                    if hasattr(model, "BLUP_E")
                    else None
                ),   
                # APEs
                "APE_G": (
                    np.asarray(model.APE_G).copy()
                    if hasattr(model, "APE_G")
                    else None
                ),
                "APE_G_SE": (
                    np.asarray(model.APE_G_SE).copy()
                    if hasattr(model, "APE_G_SE")
                    else None
                ),
                "APE_E": (
                    np.asarray(model.APE_E).copy()
                    if hasattr(model, "APE_E")
                    else None
                ),
                "APE_E_SE": (
                    np.asarray(model.APE_E_SE).copy()
                    if hasattr(model, "APE_E_SE")
                    else None
                ),
                #profileoutputs                              
                "vGhat": vGhat,
                "vGhat_SE": vGhat_SE,
                "vEhat": vEhat,
                "vEhat_SE": vEhat_SE,
                "h2_profile": h2hat,
                "h2_profile_SE": h2hat_SE,
                #store sample index for BLUP labeling
                "index": idx,
                # model metadata
                "nested": nested,
                "proportionalVeVg": proportionalVeVg,
                "multiplicative": not args.additive
            }
            #append to results object
            results.append(result)
            logger.info(f"Finished {pheno_name}")
        except Exception:
            logger.error(f"Model failed for {pheno_name}")
            logger.error(traceback.format_exc())
            results.append({
                "phenotype": pheno_name,
                "failed": True
            })
    logger.info("Finished analysis"+(f": {label}" if label else ""))
    return results


    # post-processing: log-likelihood, profiling, blup, APEs, SEs
def ReportOutput(results,tag=None,lrt_results=None):
    # post-processing: log-likelihood, profiling, blup, APEs, SEs
    # store log-likelihood as global logLA if not(nested), for LRT later
    base=args.out
    if tag is not None:
        out_prefix = f"{base}_{tag}"
    else:
        out_prefix = base

    logger.info("Writing output files")
    # Summary table
    summary_rows=[]
    for r in results:
        if r.get("failed",False):
            continue
        AIC,BIC=None,None #clear just to make sure
        AIC,BIC=ComputeAICBIC(r)
        row={
            "phenotype":r["phenotype"],
            "n":r["n"],
            "loglik":r["loglik"],
            "nested":r["nested"],
            "AIC":AIC,
            "BIC":BIC,
            "converged":r["converged"],
            "iterations":r["iterations"]
        }
        if r["h2"] is not None:
            h2=np.asarray(r["h2"]).flatten()
            for i,val in enumerate(h2):
                row[f"h2_{i}"]=val
        summary_rows.append(row)
    summary_df=pd.DataFrame(summary_rows)
    summary_file=f"{out_prefix}_summary.csv"
    summary_df.to_csv(summary_file,index=False)
    logger.info(f"Wrote {summary_file}")
    # Parameter estimates
    param_rows=[]
    for r in results:
        if r.get("failed",False):
            continue
        pheno=r["phenotype"]
        gamma=np.asarray(r["gamma"]).flatten()
        if r["param_V"] is not None:
            se=np.sqrt(np.maximum(0,np.diag(r["param_V"])))
        else:
            se=None
        # gamma              
        param_names=r["param_names"]       
        gamma=np.asarray(r["gamma"]).flatten()
        if r["eta"] is not None:
            eta=np.asarray(r["eta"]).flatten()
            param_vec=np.concatenate([gamma, eta])
        elif r["s"] is not None:
            param_vec=np.concatenate([gamma, [r["s"]]])
        else:
            param_vec=gamma
        
        # standard errors (already aligned with param order)
        if r["param_V"] is not None:
            se=np.sqrt(np.maximum(0, np.diag(r["param_V"])))
        else:
            se=None
        
        # write parameters using names
        for i, val in enumerate(param_vec):
            row={
                "phenotype": pheno,
                "parameter": param_names[i],
                "estimate": val
            }
            if se is not None:
                row["SE"]=se[i]
            param_rows.append(row)

    param_df=pd.DataFrame(param_rows)
    param_file=f"{out_prefix}_parameters.csv"
    param_df.to_csv(param_file,index=False)
    logger.info(f"Wrote {param_file}")
    # LRT results
    if lrt_results is not None:
        lrt_df=pd.DataFrame(lrt_results)
        lrt_file=f"{out_prefix}_lrt.csv"
        lrt_df.to_csv(lrt_file,index=False)
        logger.info(f"Wrote {lrt_file}")
    # Variance-covariance matrices
    for r in results:
        if r.get("failed", False):
            continue   
        if r["param_V"] is None:
            continue 
        pheno = r["phenotype"]
        V = np.asarray(r["param_V"])
        param_names = r["param_names"] 
        try:
            names = [param_names[i] for i in range(len(V))]
            V_df = pd.DataFrame(V, index=names, columns=names) 
            csv_fname = f"{out_prefix}_{pheno}_vcov.csv"
            V_df.to_csv(csv_fname)
        except Exception:
            logger.warning(f"Could not write labeled paramV CSV for {pheno}")
            logger.warning(traceback.format_exc())
    logger.info("Starting BLUE, BLUPs, APEs output")
    # BLUE, BLUPs, APEs
    for r in results:    
        if r.get("failed", False):
            continue
        pheno = r["phenotype"]
        # BLUE
        if r.get("b") is not None:
            b=np.asarray(r["b"]).flatten()
            try:
                cov_names=r["cov_names"]
            except Exception:
                cov_names=[f"b_{i}" for i in range(len(b))]   
            df_b= pd.DataFrame({
                "covariate": cov_names,
                "BLUE": b
            })   
            fname=f"{out_prefix}_{pheno}_BLUE.csv"
            df_b.to_csv(fname, index=False)    
        # VAR(BLUE)
        if r.get("b_V") is not None:
            Vb=np.asarray(r["b_V"])
            try:
                cov_names=r["cov_names"]
            except:
                cov_names=[f"b_{i}" for i in range(Vb.shape[0])] 
            df_Vb=pd.DataFrame(Vb,index=cov_names,columns=cov_names)
            fname=f"{out_prefix}_{pheno}_BLUE_vcov.csv"
            df_Vb.to_csv(fname)    
        # ---------------- BLUPs ----------------
        if r.get("BLUP_G") is not None and r.get("BLUP_E") is not None:
            g=np.asarray(r["BLUP_G"]).flatten()
            e=np.asarray(r["BLUP_E"]).flatten()
            idx = r.get("index", np.arange(len(g)))
            df_blup=pd.DataFrame({
                "BLUP_G": g,
                "BLUP_E": e
            }, index=idx)
            df_blup.index.name = "ID"
            fname=f"{out_prefix}_{pheno}_BLUP.csv"
            df_blup.to_csv(fname)    
        # ---------------- APEs ----------------
        if r.get("APE_G") is not None:
            Zcols=r["mod_names"]
            APE_G=np.asarray(r["APE_G"]).flatten()
            APE_G_SE=np.asarray(r["APE_G_SE"]).flatten()    
            df_APE_G=pd.DataFrame({
                "moderator": Zcols,
                "APE_G": APE_G,
                "SE": APE_G_SE
            }) 
            fname = f"{out_prefix}_{pheno}_APE_G.csv"
            df_APE_G.to_csv(fname, index=False)    
        if r.get("APE_E") is not None:
            Zcols=r["mod_names"]   
            APE_E=np.asarray(r["APE_E"]).flatten()
            APE_E_SE=np.asarray(r["APE_E_SE"]).flatten()  
            df_APE_E=pd.DataFrame({
                "moderator": Zcols,
                "APE_E": APE_E,
                "SE": APE_E_SE
            })
            fname=f"{out_prefix}_{pheno}_APE_E.csv"
            df_APE_E.to_csv(fname, index=False)    
    logger.info("Starting prediction output")        
    # prediction output (Zprofile-based)
    for r in results:
        if r.get("failed", False):
            continue
        if r.get("vGhat") is None:
            continue  
        pheno=r["phenotype"]  
        vG=np.asarray(r["vGhat"]).flatten()
        vG_se=np.asarray(r["vGhat_SE"]).flatten()
        vE=np.asarray(r["vEhat"]).flatten()
        vE_se=np.asarray(r["vEhat_SE"]).flatten()   
        try:
            idx=Zprofile.index
        except Exception:
            idx = np.arange(len(vG))  
        df=pd.DataFrame({
            "vG": vG,
            "vG_SE": vG_se,
            "vE": vE,
            "vE_SE": vE_se
        }, index=idx)
        if r.get("h2_profile") is not None:
            df["h2"]=np.asarray(r["h2_profile"]).flatten()
            df["h2_SE"]=np.asarray(r["h2_profile_SE"]).flatten()
        df.index.name="profile"
        fname=f"{out_prefix}_{pheno}_profile.csv"
        df.to_csv(fname)
    logger.info("Finished writing output")


def WritePerModelOutput(results,tag):
    '''
    Write the per-phenotype output files that are kept separate per
    model rather than combined across models (see CollectModelOutput()
    and WriteCombinedOutput() for the ones that are combined): the
    parameter var-cov matrix, the BLUE var-cov matrix, the BLUPs, and
    (if --profile was used) the prediction profile. These are all
    either large matrices or, for profile, keyed by something other
    than phenotype/model/parameter, so they don't fit naturally into
    one long combined table the way the other output does.

    Args:
        results: results for one model, as returned by PerformAnalysis()
        tag (str): label used as output-file prefix for this model
    '''
    out_prefix=f"{args.out}_{tag}"
    for r in results:
        if r.get("failed",False):
            continue
        pheno=r["phenotype"]
        # parameter var-cov matrix
        if r.get("param_V") is not None:
            V=np.asarray(r["param_V"])
            param_names=r["param_names"]
            try:
                names=[param_names[i] for i in range(len(V))]
                V_df=pd.DataFrame(V,index=names,columns=names)
                V_df.to_csv(f"{out_prefix}_{pheno}_vcov.csv")
            except Exception:
                logger.warning(f"Could not write labeled paramV CSV for {pheno}")
                logger.warning(traceback.format_exc())
        # BLUE var-cov matrix
        if r.get("b_V") is not None:
            Vb=np.asarray(r["b_V"])
            try:
                cov_names=r["cov_names"]
            except Exception:
                cov_names=[f"b_{i}" for i in range(Vb.shape[0])]
            df_Vb=pd.DataFrame(Vb,index=cov_names,columns=cov_names)
            df_Vb.to_csv(f"{out_prefix}_{pheno}_BLUE_vcov.csv")
        # BLUPs
        if r.get("BLUP_G") is not None and r.get("BLUP_E") is not None:
            g=np.asarray(r["BLUP_G"]).flatten()
            e=np.asarray(r["BLUP_E"]).flatten()
            idx=r.get("index",np.arange(len(g)))
            df_blup=pd.DataFrame({"BLUP_G":g,"BLUP_E":e},index=idx)
            df_blup.index.name="ID"
            df_blup.to_csv(f"{out_prefix}_{pheno}_BLUP.csv")
        # prediction profile (only present if --profile was used)
        if r.get("vGhat") is not None:
            vG=np.asarray(r["vGhat"]).flatten()
            vG_se=np.asarray(r["vGhat_SE"]).flatten()
            vE=np.asarray(r["vEhat"]).flatten()
            vE_se=np.asarray(r["vEhat_SE"]).flatten()
            try:
                idx=Zprofile.index
            except Exception:
                idx=np.arange(len(vG))
            df=pd.DataFrame({"vG":vG,"vG_SE":vG_se,"vE":vE,"vE_SE":vE_se},index=idx)
            if r.get("h2_profile") is not None:
                df["h2"]=np.asarray(r["h2_profile"]).flatten()
                df["h2_SE"]=np.asarray(r["h2_profile_SE"]).flatten()
            df.index.name="profile"
            df.to_csv(f"{out_prefix}_{pheno}_profile.csv")


def CollectModelOutput(results,model,accum):
    '''
    Append this model's summary/parameter/BLUE/APE rows to the shared
    accumulator dict, tagged with a "model" column, for combining across
    all models tested by --test-all into single output files (see
    WriteCombinedOutput()). accum must have list-valued keys "summary",
    "param", "blue", "ape_g", "ape_e" (e.g. from a fresh call to
    NewOutputAccumulator()).

    Args:
        results: results for one model, as returned by PerformAnalysis()
        model (str): short label for this model (e.g. a
            SetNestedModelConstraints() mode string), stored in the
            "model" column of every row appended here
        accum (dict): accumulator to append rows to, modified in place
    '''
    for r in results:
        if r.get("failed",False):
            continue
        pheno=r["phenotype"]
        # summary row: sample size, log-likelihood, h2 (if available)
        AIC,BIC=None,None
        AIC,BIC=ComputeAICBIC(r)
        row={"phenotype":pheno,"model":model,"n":r["n"],"loglik":r["loglik"],"AIC":AIC,"BIC":BIC,"converged":r["converged"],"iterations":r["iterations"]}
        if r["h2"] is not None:
            for i,val in enumerate(np.asarray(r["h2"]).flatten()):
                row[f"h2_{i}"]=val
        accum["summary"].append(row)
        # parameter rows: gamma, then eta or s, in param_names order
        param_names=r["param_names"]
        gamma=np.asarray(r["gamma"]).flatten()
        if r["eta"] is not None:
            param_vec=np.concatenate([gamma,np.asarray(r["eta"]).flatten()])
        elif r["s"] is not None:
            param_vec=np.concatenate([gamma,[r["s"]]])
        else:
            param_vec=gamma
        se=r.get("se")
        for i,val in enumerate(param_vec):
            prow={"phenotype":pheno,"model":model,
                 "parameter":param_names[i],"estimate":val}
            if se is not None:
                prow["SE"]=se[i]
            accum["param"].append(prow)
        # BLUE rows (point estimates only; full BLUE var-cov matrix
        # stays in the per-model file written by WritePerModelOutput())
        if r.get("b") is not None:
            b=np.asarray(r["b"]).flatten()
            try:
                cov_names=r["cov_names"]
            except Exception:
                cov_names=[f"b_{i}" for i in range(len(b))]
            for name,val in zip(cov_names,b):
                accum["blue"].append({"phenotype":pheno,"model":model,
                                      "covariate":name,"BLUE":val})
        # APE rows (genetic and environmental)
        for which,key_out in (("G","ape_g"),("E","ape_e")):
            key,se_key=f"APE_{which}",f"APE_{which}_SE"
            if r.get(key) is None:
                continue
            vals=np.asarray(r[key]).flatten()
            ses=(np.asarray(r[se_key]).flatten()
                if r.get(se_key) is not None else [None]*len(vals))
            for name,val,se_val in zip(r["mod_names"],vals,ses):
                accum[key_out].append({"phenotype":pheno,"model":model,
                                       "moderator":name,key:val,"SE":se_val})


def NewOutputAccumulator():
    '''Empty accumulator for CollectModelOutput()/WriteCombinedOutput().'''
    return {"summary":[],"param":[],"blue":[],"ape_g":[],"ape_e":[]}


def WriteCombinedOutput(accum,lrt_rows):
    '''
    Write the rows accumulated by CollectModelOutput() (plus the LRT
    rows collected separately, each already tagged with a "model"
    column) as a single combined CSV per output type, across all models
    tested by --test-all, instead of one set of files per model.

    Args:
        accum (dict): accumulator built up via CollectModelOutput()
        lrt_rows (list of dict): LRT results across all nested models,
            each row a dict as returned by PerformLRT() with a "model"
            key added
    '''
    logger.info("Writing combined output files across all models")
    base=args.out
    specs=(
        ("summary","_summary.csv"),
        ("param",  "_parameters.csv"),
        ("blue",   "_BLUE.csv"),
        ("ape_g",  "_APE_G.csv"),
        ("ape_e",  "_APE_E.csv"),
    )
    for key,suffix in specs:
        if accum[key]:
            fname=f"{base}{suffix}"
            pd.DataFrame(accum[key]).to_csv(fname,index=False)
            logger.info(f"Wrote {fname}")
    if lrt_rows:
        fname=f"{base}_lrt.csv"
        pd.DataFrame(lrt_rows).to_csv(fname,index=False)
        logger.info(f"Wrote {fname}")
    logger.info("Finished writing combined output")




def RelCutoff():
    # get relevant globals
    global A,Y,X,Z
    # print update
    logger.info('Applying relatedness cutoff')
    logger.info('Removing individuals such that there is no relatedness in '+\
                'excess of '+str(args.grm_cutoff)+' in GRM')
    # create binary matrix: equal to one iff in excess of cutoff
    B=(A.values>args.grm_cutoff).astype(int)
    # count no. of observations
    n=B.shape[0]
    # set vector of indices we start with
    ids=np.arange(n)
    # set diagonal elements binary marix to zero
    B[ids,ids]=0
    # count missingness per observation
    m=np.array(Y.isna().sum(axis=1)).ravel()
    # count no. of elements per row in excess of threshold
    c=B.sum(axis=1)
    # if there is any unwanted relatedness at all
    if c.sum()>0:
        # temporarily keep only obs with 1 entry > threshold (singletons)
        s=(c==1)
        idt=ids[s]
        B=B[s,:][:,s]
        # count no. of elements per row in excess of threshold for singletons
        c=B.sum(axis=0)
        # if there is any unwanted relatedness amongst singletons
        if c.sum()>0:
            # temporarily keep only obs with 1 entry > threshold
            # (singletons with singletons, not singletons with multiples)
            s=(c==1)
            idt=idt[s]
            B=B[s,:][:,s]
            # find upper matrix of subset of rows and columns
            BU=np.triu(B)
            # find cols and rows where BU indicates relatedness > threshold
            (row,col)=np.where(BU)
            # for each such pair: get phenotypic missingness
            mrow=m[idt[row]]
            mcol=m[idt[col]]
            # for each pair: choose whether to drop col or row
            dropcol=(mrow<mcol).astype(int)+\
                    ((mrow==mcol)*\
                     (rng.uniform(size=row.shape)>0.5)).astype(int)
            drop_subset=np.hstack((row[dropcol==0],col[dropcol==1]))
            drop = np.unique(idt[drop_subset])
            # take full set of IDs and remove the ones to drop
            keep=np.sort(np.array(list(set(ids)-set(ids[drop]))))
            # select corresponding subset of rows and cols of data
            A=A.iloc[keep,keep]
            X=X.iloc[keep,:]
            Y=Y.iloc[keep,:]
            Z=Z.iloc[keep,:]
            # count no. of dropped rows and columns
            i=drop.shape[0]
        else:
            # if no relatedness amongst singletons: nothing dropped in 1st pass
            i=0
        # print no. of observations dropped in 1st pass
        logger.info('First pass: dropped '+str(i)+\
                    ' individuals with only one relatedness value'+\
                    ' in excess of '+str(args.grm_cutoff))
        # count no. of observations
        n=A.shape[0]
        # set vector of indices
        ids=np.arange(n)
        # find positions of elements in A with row index < column index
        (ids_rows,ids_cols)=np.where(ids[:,None]<ids[None,:])
        # get values from GRM
        v=A.values[ids_rows,ids_cols]
        # find all entries with value in excess of cutoff
        (indGTtau,)=np.where(v>args.grm_cutoff)
        # if there is any remaining unwanted relatedness at all
        if len(indGTtau)>0:
            # keep only entries corresponding to the excess relatedness
            ids_rows=ids_rows[indGTtau]
            ids_cols=ids_cols[indGTtau]
            v=v[indGTtau]
            # get matrix of pairs s.t. each row is pair with excess relatedness
            relateds=np.c_[ids_rows,ids_cols]
            # get all unique IDs appearing in related and turn into list
            unique_ids_relateds=np.unique(np.array(relateds.ravel()))
            # create a graph
            relGraph=nx.Graph()
            # add an edge for each related pair
            relGraph.add_edges_from(tuple(map(tuple,relateds)))
            # use Boppana & Halldorsso 1992 algorithm:
            # keep largest subset with no edges
            keep_ids=nx.maximal_independent_set(relGraph,seed=args.random_seed)
            # find IDs to drop among ids of related individuals
            drop_ids=set(unique_ids_relateds)-set(keep_ids)
            # take full set of IDs and remove the ones to drop
            keep_ids=np.sort(np.array(list(set(ids)-drop_ids)))
            # select corresponding subset of rows and cols of data
            A=A.iloc[keep_ids,keep_ids]
            X=X.iloc[keep_ids,:]
            Y=Y.iloc[keep_ids,:]
            Z=Z.iloc[keep_ids,:]
            # count no. of dropped rows and columns
            i=len(drop_ids)
            # print no. of observations dropped in 2nd pass
            logger.info('Second pass: dropped '+str(i)+\
                        ' individuals with relatedness values in excess of '\
                            +str(args.grm_cutoff))
        else:
            logger.info('Second pass not required, as there are no'+\
                        ' individuals with relatedness in excess of '+\
                            str(args.grm_cutoff)+' left after first pass')
        logger.info('Relatedness cutoff has been applied')
    else:
        logger.info('No cutoff has been applied, as there are no individuals'+\
                    ' with relatedness in excess of '+str(args.grm_cutoff))
    logger.info('Remaining sample size is '+str(A.shape[0]))
    ReportMemoryUsage()

def ExportGRM():
    # print update
    logger.info('Exporting simulated GRM')
    logger.info('Exporting FIDs and IIDs to '+args.out+extGRM_ID)
    # export FIDs and IIDs
    A.index.to_frame().to_csv(args.out+extGRM_ID,\
                              index=False,header=False,sep=TAB)
    # print update
    logger.info('Vectorising relatedness values; this may take a while')
    # get n and no. of unique values in GRM
    n=len(A.index)
    N=int(n*(n+1)/2)
    v=np.empty(N,dtype='f4')
    # set counter for elements of GRM vectorised thus far
    k=0
    # for each row in GRM
    for i in range(0,n):
        # fill elements
        v[k:(k+i+1)]=A.values[i,0:(i+1)]
        # update counter
        k+=(i+1)
    # print update
    logger.info('Exporting relatedness values to '+args.out+extGRM_DATA+\
                '; this may take a while')
    # export relatedness values
    v.tofile(args.out+extGRM_DATA)
    # print update
    logger.info('Exporting SNP counts to '+args.out+extGRM_N_DATA+\
                '; this may take a while')
    # vectorise and export SNP counts
    v=args.simul_s*np.ones(N,dtype='f4')
    v.tofile(args.out+extGRM_N_DATA)
    # clean up memory
    del v
    # print update
    logger.info('Finished exporting GRM')
    ReportMemoryUsage()

def ExportModerators():
    # print update
    logger.info('Exporting simulated moderators to '+args.out+extMOD)
    # expore moderators without intercept
    Z.iloc[:,1:].to_csv(args.out+extMOD)
    # print update
    logger.info('Exporting simulated covariates (=moderators) to '\
                +args.out+extCOV)
    # expore covariates without intercept
    Z.iloc[:,1:].to_csv(args.out+extCOV)
    # print update
    logger.info('Finished exporting moderators and covariates')
    ReportMemoryUsage()
    
def RecursiveInverseLogDet(A,nmin=2000,sym=False,logdet=True):
    # get size
    n=A.shape[0]
    # if at min size
    if n<=nmin:
        # get inverse and logdet if needed
        if sym and logdet:
            return np.linalg.inv(A),np.log(np.linalg.eigvalsh(A)).sum()
        if logdet:
            return np.linalg.inv(A),np.log(np.linalg.eigvals(A)).sum()
        return np.linalg.inv(A)
    else:
        # split roughly in half
        n0=int(n/2)
        # get inverse (and logdet if needed) of A11
        if logdet:
            (B1,logDetA11)=RecursiveInverseLogDet(A[:n0,:n0],nmin,sym)
        else:
            B1=RecursiveInverseLogDet(A[:n0,:n0],nmin,sym,logdet=False)
        # get inverse of A22 (logdet of A22 never needed)
        B2=RecursiveInverseLogDet(A[n0:,n0:],nmin,sym,logdet=False)
        # get co-factor matrices C1 and C2
        C1=A[:n0,:n0]-A[:n0,n0:]@B2@A[n0:,:n0]
        C2=A[n0:,n0:]-A[n0:,:n0]@B1@A[:n0,n0:]
        # get inverse of C1 (logdet of C1 never needed)
        D1=RecursiveInverseLogDet(C1,nmin,sym,logdet=False)
        # get inverse (and logdet if needed) of C2
        if logdet:
            (D2,logDetC2)=RecursiveInverseLogDet(C2,nmin,sym)
        else:
            D2=RecursiveInverseLogDet(C2,nmin,sym,logdet=False)
        # initialise full inverse as n-by-n matrix
        B=np.empty((n,n))
        # fill first diagonal block (inverse of C1)
        B[:n0,:n0]=D1
        # fill second diagonal block (inverse of C2)
        B[n0:,n0:]=D2
        # calculate top-right block
        B[:n0,n0:]=-B1@A[:n0,n0:]@D2
        # if symmetric, set bottom-left block as transpose of top-right block
        if sym:
            B[n0:,:n0]=B[:n0,n0:].T
        else:
            # else calculate bottom-left block
            B[n0:,:n0]=-D2@A[n0:,:n0]@B1
        # return inverse (and logdet if needed) of A
        if logdet:
            return B,logDetA11+logDetC2
        return B

def RestoreSymmetry(A):
    return (A+A.T)/2

def SafeSqrt(value,context=''):
    '''
    Take the square root of a variance, or an array of variances,
    clipping any negative value to zero first. If a
    negative value's magnitude exceeds NEG_VAR_TOL, it's still clipped
    to zero, but a warning is logged too, since that's more likely a
    real numerical issue than roundoff, and worth checking.
    '''
    value=np.atleast_1d(np.asarray(value,dtype=float))
    large_neg=value<-NEG_VAR_TOL
    if large_neg.any():
        logger.warning('Encountered variance estimate(s) substantially '+\
            'below zero (< -{T}); '.format(T=NEG_VAR_TOL)+\
            'this points to a real numerical problem, not floating-point '+\
            'noise; corresponding SE(s) set to 0 regardless'+\
            ((' ('+context+')') if context else ''))
    result=np.sqrt(np.clip(value,0,None))
    return result if result.size>1 else result[0]

def ComputeAICBIC(res):
    '''
    Compute AIC and BIC for one model fit (one phenotype, one model specification).
    Follows the usual REML-AIC/BIC convention: k counts only the variance-structure parameters (gamma, and eta or s),
    since REML profiles out the fixed effects (BLUE) rather than estimating them directly in the likelihood;
    parameters pinned by a --test-* constraint don't count as free either (same convention as used for the LRT's degrees of freedom in PerformLRT()).
    Args:
        res (dict): one phenotype's result, as returned by
            PerformAnalysis() (must not be a failed fit)
    '''
    # r["loglik"] is the REML log-likelihood divided by n; recover the total
    loglik_total=res["loglik"]*res["n"]
    # no. of free parameters = all structural params minus active constraints
    k=len(res["param_names"])-res["c"]
    AIC=-2*loglik_total+2*k
    BIC=-2*loglik_total+k*np.log(res["n"])
    return AIC,BIC


class ModeratorModel:
    
    def __init__(self,y,X,Z,A,W,v,multiplicative=True,proportionalVeVg=False,
                 gamma_init=None,eta_init=None,s_init=None):
        '''
        gamma_init, eta_init, s_init (optional): starting values for the
        iterative solver, e.g. from a previously estimated, more
        constrained model (a warm start). Any of these left as None falls
        back to the usual HEB-based starting value for that parameter
        block.
        '''
        # store fact that estimation is not yet done
        self.done=False
        # get condition number of Z'Z; abort if too high
        if np.linalg.cond(Z.T@Z)>MAXCOND_MOD:
            if not args.ignore_cond_num:
                raise ValueError("Too much multicollinearity in moderators; " +\
                                 "GREML-MM cannot reasonably do this; very " +\
                                 "underpowered! (1) standardise fixed-effect " +\
                                 "covariates, (2) consider subset, (3) exclude " +\
                                 "intercept (this is added automatically), (4) " +\
                                 "exclude at least one dummy, if your dummies " +\
                                 "partition observations perfectly")
            else:
                logger.info('Too much multicollinearity in moderators; still continueing because option --ignore-cond-num was provided')
        # store whether model is multiplicative or not
        self.multiplicative=multiplicative
        # store whether Ve is proportional to Vg
        self.proportionalVeVg=proportionalVeVg
        # store dimensionality
        (self.n,self.m)=Z.shape
        self.c=W.shape[0]
        # if Ve is proportional to Vg
        if self.proportionalVeVg:
            # free params = gamma, scaling param, LMs
            self.p=self.m+self.c+1
        else: # else: free params = gamma, eta, LMs
            self.p=(2*self.m+self.c)
        # if one or more constraint: make sure W has full rank
        if self.c>0:
            if np.linalg.matrix_rank(W)<self.c:
                raise ValueError("Not all constraints are independent")
        # throw error if moderators have too much multicollinearity
        # throw error if control variables have too much multicollinearity
        if np.linalg.cond(X.T@X)>MAXCOND_COV:
            if not args.ignore_cond_num:
                raise ValueError("Control variables have "+\
                             "too much multicollinearity")
            else:
                logger.info('Too much multicollinearity in control variables; still continueing because option --ignore-cond-num was provided')
        # store phenotype, GRM, control variables, and moderators
        self.y=y
        self.A=A
        self.X=X
        self.Z=Z
        # store constraints
        self.W=W
        self.v=v
        #slice parameter blocks
        self.idx_gamma=slice(0, self.m)
        self.idx_eta=slice(self.m, 2*self.m) if not self.proportionalVeVg else None
        self.idx_lam= slice(self.p - self.c, self.p)
        self.idx_param=slice(0,self.p-self.c)
        # get and store rank of X and orthogonal basis of its column space
        (U,D,V)=np.linalg.svd(X,full_matrices=False)
        self.r=(D>1E-9).sum()
        self.P=U[:,:self.r]
        # calculate the effective sample size for HE regression
        self.nHE=(self.n-self.r)**2
        # store transformations needed for HE regression
        self.Ay=self.A@self.y
        self.AP=self.A@self.P
        self.PTAP=self.P.T@self.AP
        self.PPTy=self.P@(self.y.T@self.P).T
        # calculate and store constant of lagrangian in HEC regression
        y2=self.y**2
        PPTyy=self.PPTy*self.y
        yTy=y2.sum()
        yTPPTy=PPTyy.sum()
        self.lagrangian_cons=(yTy**2)-(2*yTy*yTPPTy)+yTPPTy*yTPPTy
        # calculate and store constant of log-likelihood in OSE-REML
        self.reml_cons=-0.5*np.log(2*np.pi)*(self.n-self.r)/self.n
        # store relevant parts of that calculation if Ve is proportional to Vg
        if self.proportionalVeVg:
            self.KKTy2=(y2+(self.PPTy**2)-(2*PPTyy)).ravel()
        # calculate sample estimator of phenotypic variance
        self.sig2hat=(yTy-yTPPTy)/(self.n-self.r)
        # get and store estimates gamma1 and eta1 using HEB regression
        (gamma0,eta0)=self.HEB()
        # initialise gamma for HEC
        if gamma_init is not None:
            self.gamma=np.asarray(gamma_init,dtype=float).reshape(self.m,1).copy()
        else:
            # set gamma0 from HEB as coefficient for intercept in gamma
            self.gamma=np.zeros((self.m,1))
            self.gamma[0]=gamma0
        # if Ve is proportional to Vg
        if self.proportionalVeVg:
            if s_init is not None:
                self.s=float(s_init)
            elif self.multiplicative: # if multiplicative model
                # get scaling factor as ratio of exp(eta0) and exp(gamma0)
                self.s=np.exp(eta0)/np.exp(gamma0)
            else: # if additive model
                # get scaling factor as ratio of eta0 and gamma0
                self.s=eta0/gamma0
        else:
            if eta_init is not None:
                # initialise eta for HEC using the warm-start value
                self.eta=np.asarray(eta_init,dtype=float).reshape(self.m,1).copy()
            else:
                # initialise eta for HEC
                self.eta=np.zeros((self.m,1))
                # set eta0 from HEB as coefficient for intercept in eta
                self.eta[0]=eta0
        # initiase lagrange multipliers at zero
        self.lam=np.zeros((self.c,1))
    
    def PerformEstimation(self):
        # perform HEC regression
        self.HEC()
        # perform one-step efficient REML and return output
        self.OSEREML()
        # store fact that estimation is done
        self.done=True
    
    def HEB(self):
        # set X'X matrix for regressors in HEB (A and I)
        XTX=np.zeros((2,2))
        XTX[0,0]=(self.A**2).sum()-2*(self.AP**2).sum()+(self.PTAP**2).sum()
        XTX[0,1]=np.diag(self.A).sum()-np.diag(self.PTAP).sum()
        XTX[1,0]=XTX[0,1]
        XTX[1,1]=self.n-self.r
        # set X'y vector for regressors in HEB
        XTy=np.zeros((2,1))
        XTy[0]=(self.y.T@(self.Ay))-2*(self.PPTy.T@self.Ay)\
            +(self.PPTy.T@(self.A@self.PPTy))
        XTy[1]=(self.y**2).sum()-(self.y*self.PPTy).sum()
        # get HEB estimates and cast estimates below 1E-3 to 1E-3
        b=(np.linalg.inv(XTX)@XTy).ravel()
        b[b<1E-3]=1E-3
        # get gamma0 and eta0 from these estimates
        if self.multiplicative:
            gamma0=np.log(b[0])/2
            eta0=np.log(b[1])/2
        else:
            gamma0=b[0]**0.5
            eta0=b[1]**0.5
        # return gamma0 and eta0
        return gamma0,eta0
    
    def HEC(self):
        # get initial ingredients: lagrangian, V, and so on
        if self.proportionalVeVg:
            (lagrangian,DG,V,VP,PTVP)=\
                self.CalcLagrangianProportionalVeVg(self.gamma,self.s,self.lam)
        else:
            (lagrangian,DG,DGADG,DE,DEDE,V,VP,PTVP)=\
                self.CalcLagrangian(self.gamma,self.eta,self.lam)
        # set convergence to false
        converged=False
        # no stall detected yet
        stalled=False
        # start iteration counter at zero
        t=0
        # initialise Hessian SSR
        hessian=np.zeros((self.p,self.p))
        # get part of Hessian that is constant across iterations
        if self.proportionalVeVg:
            hessian[self.idx_gamma,self.idx_lam]=self.W[:,self.idx_gamma].T
            hessian[self.idx_lam,self.idx_gamma]=self.W[:,self.idx_gamma]
        else:
            hessian[self.idx_param, self.idx_lam]=self.W[:,self.idx_param].T
            hessian[self.idx_lam,self.idx_param]=self.W[:,self.idx_param]
        # if there may exist constraints not yet satisfied: print warning
        if self.c>0:
            logger.info('WARNING: Lagrangian may increase in first iteration,'\
                +' to satisfy all constraints')
        # while not converged
        while not(converged) and t<MAXITER_HEC:
            # update iteration counter
            t+=1
            # initialise gradient SSR
            grad=np.zeros((self.p,1))
            # get part of gradient corresponding to constraints
            if self.proportionalVeVg:
                grad[self.idx_gamma]=self.W[:,self.idx_gamma].T@self.lam
                grad[self.idx_lam]=(self.W[:,self.idx_gamma]@self.gamma)-self.v
            else:
                grad[self.idx_param]=self.W[:, self.idx_param].T@self.lam
                grad[self.idx_lam]=(self.W[:,self.idx_gamma]@self.gamma)\
                    +(self.W[:,self.idx_eta]@self.eta)-self.v
            # get diagonals of V
            diagV=np.diag(V)
            # calculate DjY, DjPP'Y, DjP for j=1,...,m
            DjY=self.Z*self.y
            DjPPTY=self.Z*self.PPTy
            DjP=self.Z[:,None,:]*self.P[:,:,None]
            # calculate DkDj
            DkDj=self.Z[:,None,:]*self.Z[:,:,None]
            # if multiplicative model
            if self.multiplicative:
                # if Ve is proportional to Vg
                if self.proportionalVeVg:
                    # get DGDG, V**2, Vy, VPP'y, diagV
                    DGDG=DG**2
                    V2=V**2
                    VY=V@self.y[:,0]
                    VPPTY=V@self.PPTy[:,0]
                    diagV=np.diag(V)
                else:
                    # get DGADGP, DGADG**2, DGADGV, diagDGADG, DEDEP, DEDE**2
                    DGADGP=DGADG@self.P
                    DGADG2=DGADG**2
                    DGADGV=DGADG*V
                    diagDGADG=np.diag(DGADG)
                    DEDEP=DEDE[:,None]*self.P
                    DEDE2=DEDE**2
                    # get DGADGY, DGADGPPTY, DEDEY, DEDEPPTY, DEDEdiagV
                    DGADGY=DGADG@self.y[:,0]
                    DGADGPPTY=DGADG@self.PPTy[:,0]
                    DEDEY=DEDE*self.y[:,0]
                    DEDEPPTY=DEDE*self.PPTy[:,0]
                    DEDEdiagV=DEDE*diagV
            else: # if additive model
                # if Ve is proportional to Vg
                if self.proportionalVeVg:
                    # get DGDG and diagV
                    DGDG=DG**2
                    diagV=np.diag(V)
                    # get Aadj=A+s^2*I (GRM adjusted for environmental part)
                    Aadj=self.A+((self.s**2)*np.eye(self.n))
                    # get AadjDG, its transpose, and its diagonal elements
                    AadjDG=Aadj*(DG[None,:])
                    DGAadj=AadjDG.T
                    diagAadjDG=np.diag(AadjDG)
                    # get AadjDGP, AadjDG**2, AadjDGV
                    AadjDGP=AadjDG@self.P
                    AadjDG2=AadjDG**2 
                    AadjDGV=AadjDG*V
                    # get DGAadj2DG, i.e. elements Aadj_il^2*DG_i*DG_l
                    DGAadj2DG=(Aadj**2)*np.outer(DG,DG)
                    # get AadjDGY, AadjDGPPTY
                    AadjDGY=AadjDG@self.y[:,0]
                    AadjDGPPTY=AadjDG@self.PPTy[:,0]
                else:
                    # get ADG and its transpose
                    ADG=self.A*(DG[None,:])
                    DGA=ADG.T
                    # get ADGP, ADG**2, ADGV, diagADG, DEP
                    ADGP=ADG@self.P
                    ADG2=ADG**2 
                    ADGV=ADG*V
                    # get DGA2DG, i.e. elements A_il^2*DG_i*DG_l
                    DGA2DG=(self.A**2)*np.outer(DG,DG)
                    diagADG=np.diag(ADG)
                    DEP=DE[:,None]*self.P
                    # get ADGY, ADGPPTY, DEY, DEPPTY, DEdiagV
                    ADGY=ADG@self.y[:,0]
                    ADGPPTY=ADG@self.PPTy[:,0]
                    DEY=DE*self.y[:,0]
                    DEPPTY=DE*self.PPTy[:,0]
                    DEdiagV=DE*diagV
            # initialise 3D arrays for dVP and PTdVP
            if self.proportionalVeVg:
                dVP=np.empty((self.m+1,self.n,self.r))
                PTdVP=np.empty((self.m+1,self.r,self.r))
            else:
                dVP=np.empty((2*self.m,self.n,self.r))
                PTdVP=np.empty((2*self.m,self.r,self.r))
            # for each moderator
            for j in range(self.m):
                if self.proportionalVeVg:
                    # set dVP on genetic and environmental side combined
                    if self.multiplicative:
                        dVP[j]=self.Z[:,[j]]*VP+V@DjP[:,:,j]
                    else:
                        dVP[j]=self.Z[:,[j]]*AadjDGP+DGAadj@DjP[:,:,j]
                    PTdVP[j]=self.P.T@dVP[j]
                else:
                    # set dVP on genetic side
                    if self.multiplicative:
                        dVP[j]=self.Z[:,[j]]*DGADGP+DGADG@DjP[:,:,j]
                    else:
                        dVP[j]=self.Z[:,[j]]*ADGP+DGA@DjP[:,:,j]
                    PTdVP[j]=self.P.T@dVP[j]
                    # set dVP on environmental side
                    if self.multiplicative:
                        dVP[self.m+j]=self.Z[:,[j]]*DEDEP+\
                            DEDE[:,None]*DjP[:,:,j]
                    else:
                        dVP[self.m+j]=self.Z[:,[j]]*DEP+DE[:,None]*DjP[:,:,j]
                    PTdVP[self.m+j]=self.P.T@dVP[self.m+j]
            # if proportional: get (dV/ds)P and P'(dV/ds)P
            if self.proportionalVeVg:
                dVP[self.m]=((2*self.s*DGDG)[:,None])*self.P
                PTdVP[self.m]=self.P.T@dVP[self.m]
            # for each genetic parameter
            for j in range(self.m):
                if self.multiplicative:
                    # get quadratic forms and traces for multiplicative model
                    if self.proportionalVeVg:
                        qforms=2*DjY[:,j]@VY\
                            -2*DjY[:,j]@VPPTY\
                            -2*DjPPTY[:,j]@VY\
                            +2*DjPPTY[:,j]@VPPTY
                        traces=-2*(self.Z[:,j]@V2).sum()+\
                            2*(dVP[j]*VP).sum()-((PTdVP[j])*PTVP).sum()
                    else:
                        qforms=2*DjY[:,j]@DGADGY\
                            -2*DjY[:,j]@DGADGPPTY\
                            -2*DjPPTY[:,j]@DGADGY\
                            +2*DjPPTY[:,j]@DGADGPPTY
                        traces=-2*(self.Z[:,j]@DGADGV).sum()+\
                            2*(dVP[j]*VP).sum()-((PTdVP[j])*PTVP).sum()
                else:
                    # get quadratic forms and traces for additive model
                    if self.proportionalVeVg:
                        qforms=2*DjY[:,j]@AadjDGY\
                            -2*DjY[:,j]@AadjDGPPTY\
                            -2*DjPPTY[:,j]@AadjDGY\
                            +2*DjPPTY[:,j]@AadjDGPPTY
                        traces=-2*(self.Z[:,j]@AadjDGV).sum()+\
                            2*(dVP[j]*VP).sum()-((PTdVP[j])*PTVP).sum()
                    else:
                        qforms=2*DjY[:,j]@ADGY\
                            -2*DjY[:,j]@ADGPPTY\
                            -2*DjPPTY[:,j]@ADGY\
                            +2*DjPPTY[:,j]@ADGPPTY
                        traces=-2*(self.Z[:,j]@ADGV).sum()+\
                            2*(dVP[j]*VP).sum()-((PTdVP[j])*PTVP).sum()
                # update element gradient
                grad[j]+=-(2/self.nHE)*(qforms+traces)
                # for each other genetic parameter
                for k in range(j,self.m):
                    if self.multiplicative:
                        # get element JTJ for multiplicative model
                        if self.proportionalVeVg:
                            JTJ=2*(((DkDj[:,j,k]@V2).sum())+\
                                   ((self.Z[:,j]@V2)@self.Z[:,k]))-\
                                2*(dVP[j]*dVP[k]).sum()+\
                                    (PTdVP[j]*PTdVP[k]).sum()
                        else:
                            JTJ=2*(((DkDj[:,j,k]@DGADG2).sum())+\
                                   ((self.Z[:,j]@DGADG2)@self.Z[:,k]))-\
                                2*(dVP[j]*dVP[k]).sum()+\
                                    (PTdVP[j]*PTdVP[k]).sum()
                    else:
                        # get element JTJ for additive model
                        if self.proportionalVeVg:
                            JTJ=2*(((DkDj[:,j,k]@AadjDG2).sum())+\
                                   ((self.Z[:,j]@DGAadj2DG)@self.Z[:,k]))-\
                                2*(dVP[j]*dVP[k]).sum()+\
                                    (PTdVP[j]*PTdVP[k]).sum()
                        else:
                            JTJ=2*(((DkDj[:,j,k]@ADG2).sum())+\
                                   ((self.Z[:,j]@DGA2DG)@self.Z[:,k]))-\
                                2*(dVP[j]*dVP[k]).sum()+\
                                    (PTdVP[j]*PTdVP[k]).sum()
                    # store elements Hessian
                    hessian[j,k]=(2/self.nHE)*JTJ
                    if k!=j: hessian[k,j]=hessian[j,k]
                if self.proportionalVeVg:
                    # for the scaling parameter
                    if self.multiplicative:
                        # get element JTJ for multiplicative model
                        JTJ=4*self.s*(diagV*self.Z[:,j]*DGDG).sum()-\
                            2*(dVP[j]*dVP[self.m]).sum()+\
                                (PTdVP[j]*PTdVP[self.m]).sum()
                    else:
                        # get element JTJ for additive model
                        JTJ=4*self.s*(diagAadjDG*self.Z[:,j]*DGDG).sum()-\
                            2*(dVP[j]*dVP[self.m]).sum()+\
                                (PTdVP[j]*PTdVP[self.m]).sum()
                    # store elements Hessian
                    hessian[j,self.m]=(2/self.nHE)*JTJ
                    hessian[self.m,j]=hessian[j,self.m]
                else:
                    # for each other environmental parameter
                    for k in range(self.m):
                        if self.multiplicative:
                            # get element JTJ for multiplicative model
                            JTJ=4*(diagDGADG*DkDj[:,j,k]*DEDE).sum()-\
                                2*(dVP[j]*dVP[self.m+k]).sum()+\
                                    (PTdVP[j]*PTdVP[self.m+k]).sum()
                        else:
                            # get element JTJ for additive model
                            JTJ=4*(diagADG*DkDj[:,j,k]*DE).sum()-\
                                2*(dVP[j]*dVP[self.m+k]).sum()+\
                                    (PTdVP[j]*PTdVP[self.m+k]).sum()
                        # store elements Hessian
                        hessian[j,self.m+k]=(2/self.nHE)*JTJ
                        hessian[self.m+k,j]=hessian[j,self.m+k]
            if self.proportionalVeVg:
                # get quadratic forms and traces for scaling parameter
                qforms=2*self.s*(self.KKTy2*DGDG).sum()
                traces=-2*self.s*((DGDG*diagV).sum())+\
                    2*(dVP[self.m]*VP).sum()-((PTdVP[self.m])*PTVP).sum()
                # update element gradient
                grad[self.m]+=-(2/self.nHE)*(qforms+traces)
                # get element JTJ
                JTJ=4*(self.s**2)*(DGDG**2).sum()-2*(dVP[self.m]**2).sum()+\
                    (PTdVP[self.m]**2).sum()
                # store element Hessian
                hessian[self.m,self.m]=(2/self.nHE)*JTJ
            else:
                # for each environmental parameter
                for j in range(self.m):
                    if self.multiplicative:
                        # get quadratic forms and traces multiplicative model
                        qforms=2*(DjY[:,j]*DEDEY).sum()\
                            -4*(DjY[:,j]*DEDEPPTY).sum()\
                            +2*(DjPPTY[:,j]*DEDEPPTY).sum()
                        traces=-2*(self.Z[:,j]*DEDEdiagV).sum()+\
                            2*(dVP[self.m+j]*VP).sum()-\
                                ((PTdVP[self.m+j])*PTVP).sum()
                    else:
                        # get quadratic forms and traces additive model
                        qforms=2*(DjY[:,j]*DEY).sum()\
                            -4*(DjY[:,j]*DEPPTY).sum()\
                            +2*(DjPPTY[:,j]*DEPPTY).sum()
                        traces=-2*(self.Z[:,j]*DEdiagV).sum()+\
                            2*(dVP[self.m+j]*VP).sum()-\
                                ((PTdVP[self.m+j])*PTVP).sum()
                    # update element of gradient
                    grad[self.m+j]+=-(2/self.nHE)*(qforms+traces)
                    # for each other environmental parameter
                    for k in range(j,self.m):
                        if self.multiplicative:
                            # get element JTJ for multiplicative model
                            JTJ=4*(DkDj[:,j,k]*DEDE2).sum()-\
                                2*(dVP[self.m+j]*dVP[self.m+k]).sum()+\
                                    (PTdVP[self.m+j]*PTdVP[self.m+k]).sum()
                        else:
                            # get element JTJ for additive model
                            JTJ=4*(DkDj[:,j,k]*DEDE).sum()-\
                                2*(dVP[self.m+j]*dVP[self.m+k]).sum()+\
                                    (PTdVP[self.m+j]*PTdVP[self.m+k]).sum()
                        # store elements Hessian
                        hessian[self.m+j,self.m+k]=(2/self.nHE)*JTJ
                        if k!=j:
                            hessian[self.m+k,self.m+j]=\
                                hessian[self.m+j,self.m+k]
            # get submatrix of Hessian matching (2/nHE)*J'J and its eigenvals
            h11=hessian[self.idx_param,self.idx_param]
            h11D=np.linalg.eigvalsh(h11)
            # bend (2/nHE)*J'J its lowest eigenvalue is too low
            if min(h11D)<((self.sig2hat**2)*(1E-6)):
                alpha=(((self.sig2hat**2)*(1E-6))-min(h11D))/(1-min(h11D))
                alpha=min(alpha,1)
                alpha=max(alpha,0)
                h11=(1-alpha)*h11+alpha*np.eye(self.p-self.c)
                hessian[self.idx_param,self.idx_param]=h11
            # get update of parameters
            update=-np.linalg.solve(hessian,grad)
            # calculate rmsd (d=deviation from zero)
            rmsd_grad=((grad**2).mean())**0.5
            # in first iteration
            if t==1:
                # take full step
                self.gamma+=update[self.idx_gamma]
                if self.proportionalVeVg:
                    self.s+=update[self.m,0]
                    self.lam+=update[self.idx_lam]
                else:
                    self.eta+=update[self.idx_eta]
                    self.lam+=update[self.idx_lam]
                # calculate lagrangian and so on at new point
                if self.proportionalVeVg:
                    (lagrangian1,DG,V,VP,PTVP)=\
                        self.CalcLagrangianProportionalVeVg(self.gamma,\
                                                            self.s,self.lam)
                else:
                    (lagrangian1,DG,DGADG,DE,DEDE,V,VP,PTVP)=\
                        self.CalcLagrangian(self.gamma,self.eta,self.lam)
                # print update
                logger.info('Iteration t='+str(t)+': L='+str(lagrangian)+\
                      '; RMSD gradient='+str(rmsd_grad)+'; no bisection yet')
            else: # in all remaining iterations
                # do bisection
                if self.proportionalVeVg:   
                    (alpha,gamma,s,lam,lagrangian1,DG,V,VP,PTVP)=\
                    self.Bisection(update,lagrangian)
                else:
                    (alpha,gamma,eta,lam,lagrangian1,DG,\
                     DE,DEDE,DGADG,V,VP,PTVP)=\
                     self.Bisection(update,lagrangian)
                     
                if lagrangian1>lagrangian:
                    logger.warning('HEC iteration t='+str(t)+': no decrease '+\
                        'found after '+str(MAXITER_BISECTION)+' halvings; '+\
                        'stopping at previous estimates')
                    stalled=True
                    break
                # update parameter
                self.gamma=gamma
                if self.proportionalVeVg:
                    self.s=s
                else:
                    self.eta=eta
                self.lam=lam
                # print update
                logger.info('Iteration t='+str(t)+': L='+str(lagrangian)+\
                      ' -> '+str(lagrangian1)+\
                      '; RMSD gradient='+str(rmsd_grad)+\
                          '; bisection alpha='+str(alpha))
                if self.proportionalVeVg:   
                    logger.info('gamma ='+str(gamma))
                    logger.info('s='+str(s))
                else:
                    logger.info('gamma ='+str(gamma))
                    logger.info('eta='+str(eta))
                        
            # relative change in the objective (skip for t=1: it may rise to satisfy constraints)
            rel_change=abs(lagrangian1-lagrangian)/max(abs(lagrangian),1e-300)
            lagrangian=lagrangian1
            # converged if gradient is tiny, or objective no longer changes
            if rmsd_grad<((self.sig2hat**2)*(1E-8)) or \
               (t>1 and rel_change<TOL_HEC):
                converged=True
            self.CheckBoundary(t)
        if t>1 and rel_change<TOL_HEC and \
           rmsd_grad>=((self.sig2hat**2)*(1E-8)):
            logger.warning('HEC terminated because of small relative change ('+\
                str(rel_change)+'); RMSD gradient='+str(rmsd_grad)+\
                ' is still above the convergence threshold '+\
                str((self.sig2hat**2)*(1E-8)))
        self.converged=converged
        self.nit=t
        if not converged:
            logger.warning('HEC did not converge'+\
                (' (stalled)' if stalled else \
                 ' within '+str(MAXITER_HEC)+' iterations')+\
                '; RMSD gradient='+str(rmsd_grad)+\
                '; continuing with OSE-REML from last estimates')

    def CheckBoundary(self,t):
        '''
        Stop estimation if a parameter is so large that a variance has
        effectively become zero (or infinite). This happens when the data
        support (almost) no genetic or no environmental variance for some
        moderator values. Left unchecked, HEC keeps pushing the parameter
        further.
        '''
        # in the additive model variances do not drift off this way
        if not(self.multiplicative):
            return
        # collect parameters on the log-variance scale
        if self.proportionalVeVg:
            # s enters as s^2, so log|s| plays the role of an eta intercept when in the proportional multiplicative model
            params=np.vstack((self.gamma,\
                              [[np.log(max(abs(self.s),1E-300))]]))
        else:
            params=np.vstack((self.gamma,self.eta))
        # find largest parameter in absolute value
        largest=np.abs(params).max()
        # if too large: stop estimation for this phenotype
        if largest>MAXPARAM_MULT:
            if self.proportionalVeVg:
                values='gamma='+str(np.round(self.gamma.ravel(),2))+\
                    ', s='+str(self.s)
            else:
                values='gamma='+str(np.round(self.gamma.ravel(),2))+\
                    ', eta='+str(np.round(self.eta.ravel(),2))
            raise ValueError('Estimation stopped at '+\
                ('iteration '+str(t)+' of HEC' if t!='REML' else \
                 'the REML step')+\
                ': a parameter reached '+str(round(largest,1))+' ('+\
                values+'), meaning the genetic or environmental '+\
                'variance collapses to zero for some moderator values; '+\
                'the model is not identified for this phenotype; '+\
                'consider fewer moderators, standardising them, '+\
                'or a more constrained model')


    
    def Bisection(self,update,lagrangian):
        max_iter=MAXITER_BISECTION
        i=0
        alpha=1
        gamma1=self.gamma+update[self.idx_gamma]
        if self.proportionalVeVg:
            s1=self.s+update[self.m,0]
            lam1=self.lam+update[self.idx_lam]
            (lagrangian1,DG1,V1,VP1,PTVP1)=\
                self.CalcLagrangianProportionalVeVg(gamma1,s1,lam1)
        else:
            eta1=self.eta+update[self.idx_eta]
            lam1=self.lam+update[self.idx_lam]
            (lagrangian1,DG1,DGADG1,DE1,DEDE1,V1,VP1,PTVP1)=\
                self.CalcLagrangian(gamma1,eta1,lam1)
        while lagrangian1>lagrangian and i<max_iter:
            i+=1
            alpha/=2
            gamma1=self.gamma+alpha*update[self.idx_gamma]
            if self.proportionalVeVg:
                s1=self.s+alpha*update[self.m,0]
                lam1=self.lam+alpha*update[self.idx_lam]
                (lagrangian1,DG1,V1,VP1,PTVP1)=\
                    self.CalcLagrangianProportionalVeVg(gamma1,s1,lam1)
            else:
                eta1=self.eta+alpha*update[self.idx_eta]
                lam1=self.lam+alpha*update[self.idx_lam]
                (lagrangian1,DG1,DGADG1,DE1,DEDE1,V1,VP1,PTVP1)=\
                    self.CalcLagrangian(gamma1,eta1,lam1)
        if i==max_iter and lagrangian1>lagrangian:
            logger.warning('Bisection failed to find a sufficient decrease after '+\
                            str(max_iter)+' halvings at this HEC iteration')
        if self.proportionalVeVg:
            return alpha,gamma1,s1,lam1,lagrangian1,DG1,V1,VP1,PTVP1
        else:
            return alpha,gamma1,eta1,lam1,lagrangian1,DG1,DE1,DEDE1,DGADG1,V1,VP1,PTVP1
    
    def CalcLagrangian(self,gamma,eta,lam,reml=False):
        # calculate DG and DE
        DG=(self.Z@gamma).ravel()
        DE=(self.Z@eta).ravel()
        if self.multiplicative:
            DG=np.exp(DG)
            DE=np.exp(DE)
        # calculate DEDE, DGADG, and V
        DEDE=DE**2
        DGADG=np.outer(DG,DG)*self.A
        V=DGADG.copy()
        V[np.arange(self.n),np.arange(self.n)]+=DEDE
        # if reml: calculate REML lagrangian, else HEC lagrangian
        if reml:
            # calculate VP, P'VP, Vy, and VPP'y
            (Vinv,logdetV)=RecursiveInverseLogDet(V,sym=True,logdet=True)
            Vinv=RestoreSymmetry(Vinv)
            # calculate ingredients log-likelihood
            ytil=Vinv@self.y
            Ptil=Vinv@self.P
            PTPtil=RestoreSymmetry(self.P.T@Ptil)
            S=RestoreSymmetry(np.linalg.inv(PTPtil))
            yhat=Ptil@(S@(self.P.T@ytil))
            e=ytil-yhat
            yTMy=(self.y*e).sum()
            logdetPTVinvP=np.log(np.linalg.eigvalsh(PTPtil)).sum()
            # calculate lagrangian
            lagrangian=-0.5*(logdetV+logdetPTVinvP+yTMy)/self.n
            lagrangian+=self.reml_cons
            lagrangian+=(((self.W[:,self.idx_gamma]@gamma)+\
                (self.W[:,self.idx_eta]@eta)-self.v).T@lam)[0,0]
            # return lagrangian and additional outputs
            return lagrangian,DG,DE,Vinv,Ptil,S,e
        # calculate VP, P'VP, Vy, and VPP'y
        VP=V@self.P
        PTVP=self.P.T@VP
        Vy=V@self.y
        VPPTy=V@self.PPTy
        # calculate lagrangian
        lagrangian=self.lagrangian_cons+\
            ((V**2).sum()+(PTVP**2).sum()-2*(VP**2).sum())\
                -2*(self.y.T@Vy+self.PPTy.T@VPPTy-2*self.PPTy.T@Vy)[0,0]
        lagrangian/=self.nHE
        lagrangian+=(((self.W[:,self.idx_gamma]@gamma)+\
                (self.W[:,self.idx_eta]@eta)-self.v).T@lam)[0,0]
        # return lagrangian and additional outputs
        return lagrangian,DG,DGADG,DE,DEDE,V,VP,PTVP
    
    def CalcLagrangianProportionalVeVg(self,gamma,s,lam,reml=False):
        # calculate DG
        DG=(self.Z@gamma).ravel()
        if self.multiplicative:
            DG=np.exp(DG)
        # calculate DGADG and V
        DGADG=np.outer(DG,DG)*self.A
        V=DGADG.copy()
        V[np.arange(self.n),np.arange(self.n)]+=(DG**2)*(s**2)
        # if reml: calculate REML lagrangian, else HEC lagrangian
        if reml:
            # calculate VP, P'VP, Vy, and VPP'y
            (Vinv,logdetV)=RecursiveInverseLogDet(V,sym=True,logdet=True)
            Vinv=RestoreSymmetry(Vinv)
            # calculate ingredients log-likelihood
            ytil=Vinv@self.y
            Ptil=Vinv@self.P
            PTPtil=RestoreSymmetry(self.P.T@Ptil)
            S=RestoreSymmetry(np.linalg.inv(PTPtil))
            yhat=Ptil@(S@(self.P.T@ytil))
            e=ytil-yhat
            yTMy=(self.y*e).sum()
            logdetPTVinvP=np.log(np.linalg.eigvalsh(PTPtil)).sum()
            # calculate lagrangian
            lagrangian=-0.5*(logdetV+logdetPTVinvP+yTMy)/self.n
            lagrangian+=self.reml_cons
            lagrangian+=(((self.W[:,self.idx_gamma]@gamma)-self.v).T@lam)[0,0]
            # return lagrangian and additional outputs
            return lagrangian,DG,Vinv,Ptil,S,e
        # calculate VP, P'VP, Vy, and VPP'y
        VP=V@self.P
        PTVP=self.P.T@VP
        Vy=V@self.y
        VPPTy=V@self.PPTy
        # calculate lagrangian
        lagrangian=self.lagrangian_cons+\
            ((V**2).sum()+(PTVP**2).sum()-2*(VP**2).sum())\
                -2*(self.y.T@Vy+self.PPTy.T@VPPTy-2*self.PPTy.T@Vy)[0,0]
        lagrangian/=self.nHE
        lagrangian+=(((self.W[:,self.idx_gamma]@gamma)-self.v).T@lam)[0,0]
        # return lagrangian and additional outputs
        return lagrangian,DG,V,VP,PTVP
    
    def GetREMLUpdate(self,getvar=False):
        # get initial ingredients: V, and so on
        if self.proportionalVeVg:
            (lagrangian,DG,Vinv,Ptil,S,e) = \
                self.CalcLagrangianProportionalVeVg(self.gamma,self.s,\
                                                    self.lam,reml=True)
            dVe=np.empty((self.n,self.m+1))
            MdVe=np.empty((self.n,self.m+1))
            grad=np.empty((self.m+1,1))
        else:
            (lagrangian,DG,DE,Vinv,Ptil,S,e) = \
                self.CalcLagrangian(self.gamma,self.eta,self.lam,reml=True)
            dVe=np.empty((self.n,2*self.m))
            MdVe=np.empty((self.n,2*self.m))
            grad=np.empty((2*self.m,1))
        # get the diagonal of the inverse of V
        diagVinv=np.diag(Vinv)
        # for each genetic parameter
        for j in range(self.m):
            # get derivative of V w.r.t. to that parameter
            Dj=self.Z[:,j]
            if self.multiplicative and self.proportionalVeVg:
                dV=np.outer(Dj*DG,DG)*(self.A+(self.s**2)*np.eye(self.n))
            elif self.multiplicative:
                dV=np.outer(Dj*DG,DG)*self.A
            elif self.proportionalVeVg:
                dV=np.outer(Dj,DG)*(self.A+(self.s**2)*np.eye(self.n))
            else:
                dV=np.outer(Dj,DG)*self.A
            dV+=dV.T
            # calculate the trace term of the gradient
            tr=((Vinv*dV).sum())-((S*(Ptil.T@(dV@Ptil))).sum())
            # calculate and store dVMy, where e=My
            v=dV@e
            dVe[:,j]=v.ravel()
            # calculate the quadratic term y'MdVMy and the gradient
            grad[j,0]=(0.5/self.n)*(((v*e).sum())-tr)
            # calculate and store MdVMy
            vtil=Vinv@v
            vhat=Ptil@(S@(self.P.T@vtil))
            MdVe[:,j]=(vtil-vhat).ravel()
        # if Ve is proportional to Vg
        if self.proportionalVeVg:
            # get derivative of V w.r.t. s
            diagdV=(2*self.s)*(DG**2)
            # calculate the trace term of the gradient
            tr=(diagdV*diagVinv).sum()
            tr-=(S*(Ptil.T@(diagdV[:,None]*Ptil))).sum()
            # calculate and store dVMy, where e=My
            v=diagdV[:,None]*e
            dVe[:,self.m]=v.ravel()
            # calculate the quadratic term y'MdVMy and the gradient
            grad[self.m,0]=(0.5/self.n)*(((v*e).sum())-tr)
            # calculate and store MdVMy
            vtil=Vinv@v
            vhat=Ptil@(S@(self.P.T@vtil))
            MdVe[:,self.m]=(vtil-vhat).ravel()
        else: # if Ve not proportional to Vg: for each environmental parameter
            for j in range(self.m):
                # get derivative of V w.r.t. to that parameter
                Dj=self.Z[:,j]
                if self.multiplicative:
                    diagdV=2*Dj*(DE**2)
                else:
                    diagdV=2*Dj*DE
                # calculate the trace term of the gradient
                tr=(diagdV*diagVinv).sum()
                tr-=(S*(Ptil.T@(diagdV[:,None]*Ptil))).sum()
                # calculate and store dVMy, where e=My
                v=diagdV[:,None]*e
                dVe[:,self.m+j]=v.ravel()
                # calculate the quadratic term y'MdVMy and the gradient
                grad[self.m+j,0]=(0.5/self.n)*(((v*e).sum())-tr)
                # calculate and store MdVMy
                vtil=Vinv@v
                vhat=Ptil@(S@(self.P.T@vtil))
                MdVe[:,self.m+j]=(vtil-vhat).ravel()
        # calculate the AI matrix from y'MdV1(MdV2My)
        AI=RestoreSymmetry((0.5/self.n)*(dVe.T@MdVe))
        # get inv(AI) matrix
        invAI=np.linalg.inv(AI)
        # get update
        update=invAI@grad
        # if Ve is proportional to Vg (so M+1 parameters): make W conformable
        W_struct = self.W[:, self.idx_param]
        # get inv(AI) W'
        invAIWT=invAI@(W_struct.T)
        # get inv(W inv(AI) W')
        invWinvAIWT=RestoreSymmetry(np.linalg.inv(RestoreSymmetry(W_struct@invAIWT)))
        # get negative value of new LMs
        neglam=invWinvAIWT@(W_struct@update[self.idx_param])
        # adjust update to account for constraints
        update-=invAIWT@neglam
        # adjust gradient for contribution from LMs
        if self.proportionalVeVg:
            grad[self.idx_gamma]+=self.W[:,self.idx_gamma].T@self.lam
        else:
            grad+=self.W[:, self.idx_param].T@self.lam
        # if variance of estimates and so on desired: calculate and return
        if getvar:
            # estimate variance matrix of parameters
            param_V=(invAI-invAIWT@(invWinvAIWT@(invAIWT.T)))/self.n
            # calculate BLUE and its variance
            b_V=np.linalg.inv(self.X.T@(Vinv@self.X))
            b=b_V@(self.X.T@(Vinv@self.y))
            # calculate BLUPs
            BLUP_G=DG[:,None]*(self.A@(DG[:,None]*(Vinv@(self.y-self.X@b))))
            if self.proportionalVeVg:
                DE = self.s * DG
            BLUP_E=((DE**2)[:,None])*(Vinv@(self.y-self.X@b))
            # return lagrangian, gradient, and so on
            return lagrangian,grad,update,neglam,param_V,b,b_V,BLUP_G,BLUP_E
        # else return everything except variance matrix
        return lagrangian,grad,update,neglam
    
    def OSEREML(self):
        # get REML stats (lagrangian, gradient, AI, update, and so on)
        (lagrangian,grad,update,neglam)=self.GetREMLUpdate()
        # calculate rmsd (d=deviation from zero)
        rmsd_grad=((grad**2).mean())**0.5
        # print update
        logger.info('REML lagrangian before update='+str(lagrangian)+\
              '; RMSD gradient='+str(rmsd_grad))
        # take full step in update direction
        self.gamma+=update[self.idx_gamma]
        self.lam=-neglam
        if self.proportionalVeVg:
            self.s+=update[self.m,0]
        else:
            self.eta+=update[self.idx_eta]
        #do extra AI steos uf required
        if args.extra_ai is not None:
            for i in range(args.extra_ai):
                # get REML stats (lagrangian, gradient, AI, update, and so on)
                (lagrangian,grad,update,neglam)=self.GetREMLUpdate()
                # calculate rmsd (d=deviation from zero)
                rmsd_grad=((grad**2).mean())**0.5
                # print update
                logger.info('REML lagrangian after extra AI step' +str(i+1)+ ' = '+str(lagrangian)+\
                      '; RMSD gradient='+str(rmsd_grad))
                # take full step in update direction
                self.gamma+=update[self.idx_gamma]
                self.lam=-neglam
                if self.proportionalVeVg:
                    self.s+=update[self.m,0]
                else:
                    self.eta+=update[self.idx_eta]
                
        if self.proportionalVeVg:
            self.s=abs(self.s)
        self.CheckBoundary('REML')
        # get REML stats after full step
        (lagrangian,grad,update,neglam,param_V,b,b_V,BLUP_G,BLUP_E)=\
            self.GetREMLUpdate(getvar=True)
        # store estimated variance matrix, BLUE and its variance, and BLUPs
        self.param_V=param_V
        self.b=b
        self.b_V=b_V
        self.BLUP_G=BLUP_G
        self.BLUP_E=BLUP_E
        self.loglik = lagrangian
        # calculate rmsd (d=deviation from zero)
        rmsd_grad=((grad**2).mean())**0.5
        # print update
        logger.info('REML lagrangian after final update='+str(lagrangian)+\
              '; RMSD gradient='+str(rmsd_grad))
        # calculate marginal effects and standard errors
        self.CalcREMLStats()
    
    def CalcREMLStats(self):
        if self.proportionalVeVg:
            self.param=np.vstack((self.gamma,self.s))
        else:
            self.param=np.vstack((self.gamma,self.eta))
        self.param_SE=SafeSqrt(np.diag(self.param_V),
                               context='parameter SEs')[:,None]
        self.APE_G=np.zeros((self.m,1))
        self.APE_G_SE=np.zeros((self.m,1))
        self.APE_E=np.zeros((self.m,1))
        self.APE_E_SE=np.zeros((self.m,1))
        z=(self.Z.mean(axis=0))[:,None]
        zTgamma=(z*self.gamma).sum()
        if not(self.proportionalVeVg):
            zTeta=(z*self.eta).sum()
        for j in range(self.m):
            if self.multiplicative:
                varG=np.exp(2*zTgamma)
                self.APE_G[j,0]=2*self.gamma[j,0]*varG
                bj=4*self.gamma[j,0]*z
                bj[j,0]+=2
                bj=varG*bj
                self.APE_G_SE[j,0]=\
                    SafeSqrt((bj.T@self.param_V[0:self.m,0:self.m]@bj)[0,0],
                            context=f'APE_G_SE[{j}]')
                if self.proportionalVeVg:
                    varE=(self.s**2)*np.exp(2*zTgamma)
                    self.APE_E[j,0]=2*self.gamma[j,0]*varE
                    bjtilde=np.vstack(((self.s**2)*bj,\
                                       4*self.s*self.gamma[j,0]*\
                                           np.exp(2*zTgamma)))
                    self.APE_E_SE[j,0]=\
                        SafeSqrt((bjtilde.T@self.param_V@bjtilde)[0,0],
                                context=f'APE_E_SE[{j}]')
                else:
                    varE=np.exp(2*zTeta)
                    self.APE_E[j,0]=2*self.eta[j,0]*varE
                    cj=4*self.eta[j,0]*z
                    cj[j,0]+=2
                    cj=varE*cj
                    self.APE_E_SE[j,0]=\
                        SafeSqrt((cj.T@self.param_V[self.m:,self.m:]@cj)[0,0],
                                context=f'APE_E_SE[{j}]')
            else:
                self.APE_G[j,0]=2*zTgamma*self.gamma[j,0]
                Bj=self.gamma[j,0]*np.eye(self.m)
                Bj[:,j]+=self.gamma.ravel()
                BjTz=Bj.T@z
                self.APE_G_SE[j,0]=\
                    2*SafeSqrt((BjTz.T@self.param_V[0:self.m,0:self.m]@BjTz)[0,0],
                              context=f'APE_G_SE[{j}]')
                if self.proportionalVeVg:
                    self.APE_E[j,0]=2*zTgamma*self.gamma[j,0]*(self.s**2)
                    BjTilde=np.hstack(((self.s**2)*Bj,\
                                       2*self.s*self.gamma[j,0]*self.gamma))
                    BjTildeTz=BjTilde.T@z
                    self.APE_E_SE[j,0]=\
                        2*SafeSqrt((BjTildeTz.T@self.param_V@BjTildeTz)[0,0],
                                  context=f'APE_E_SE[{j}]')
                else:
                    self.APE_E[j,0]=2*zTeta*self.eta[j,0]
                    Cj=self.eta[j,0]*np.eye(self.m)
                    Cj[:,j]+=self.eta.ravel()
                    CjTz=Cj.T@z
                    self.APE_E_SE[j,0]=\
                        2*SafeSqrt((CjTz.T@\
                            self.param_V[self.m:,self.m:]@CjTz)[0,0],
                                  context=f'APE_E_SE[{j}]')
        if self.proportionalVeVg:
            self.h2=1/(1+(self.s**2))
            self.h2_SE=(2/abs(self.s))*self.h2*(1-self.h2)*self.param_SE[self.m,0]
    
    def Predict(self,Z):
        if not(self.done):
            logger.info("Cannot predict since the model has not been estimated")
            return
        # count number of predictions
        Nout=Z.shape[0]
        # calculate linear predictor for vG
        Zgamma=(Z@self.gamma).ravel()
        if self.multiplicative:
            # get vGhat and corresponding SE for multiplicative model
            vGhat=np.exp(2*Zgamma)
            vGhat_SE=2*vGhat*\
                ((Z[:,:,None]*Z[:,None,:]*\
                  self.param_V[None,0:self.m,0:self.m]).sum(axis=(1,2)))**0.5
        else:
            # get vGhat and corresponding SE for additive model
            vGhat=Zgamma**2
            vGhat_SE=2*(vGhat**0.5)*\
                ((Z[:,:,None]*Z[:,None,:]*\
                  self.param_V[None,0:self.m,0:self.m]).sum(axis=(1,2)))**0.5
        # get vEhat and corresponding SE when vE is proportional to vG
        if self.proportionalVeVg:
            # get vEhat
            vEhat=(self.s**2)*vGhat
            if self.multiplicative:
                # get corresponding SE for multiplicative model
                Ztilde=np.hstack((Z,(1/self.s)*np.ones((Nout,1))))
                vEhat_SE=2*vEhat*\
                    ((Ztilde[:,:,None]*Ztilde[:,None,:]*\
                      self.param_V[None,:,:]).sum(axis=(1,2)))**0.5
            else:
                # get corresponding SE for additive
                Ztilde=np.hstack((Z*self.s,Zgamma[:,None]))
                vEhat_SE=2*(vEhat**0.5)*\
                    ((Ztilde[:,:,None]*Ztilde[:,None,:]*\
                      self.param_V[None,:,:]).sum(axis=(1,2)))**0.5
            # return variance predictions and standard errors
            return vGhat,vGhat_SE,vEhat,vEhat_SE
        else:
            # calculate linear predictor for vE (if vE not proportional to vG)
            Zeta=(Z@self.eta).ravel()
            if self.multiplicative:
                # get vEhat its SE and Ztilde for multiplicative model
                vEhat=np.exp(2*Zeta)
                vEhat_SE=2*vEhat*\
                    ((Z[:,:,None]*Z[:,None,:]*\
                      self.param_V[None,self.m:,self.m:]).sum(axis=(1,2)))**0.5
                Ztilde=np.hstack((Z,-Z))
            else:
                # get vEhat its SE and Ztilde for additive model
                vEhat=Zeta**2
                vEhat_SE=2*(vEhat**0.5)*\
                    ((Z[:,:,None]*Z[:,None,:]*\
                      self.param_V[None,self.m:,self.m:]).sum(axis=(1,2)))**0.5
                Ztilde=np.hstack((Z*((1/Zgamma)[:,None]),\
                                  -Z*((1/Zeta)[:,None])))
            # calculate h2hat and its SE
            h2hat=vGhat/(vGhat+vEhat)
            h2hat_SE=2*h2hat*(1-h2hat)*\
                ((Ztilde[:,:,None]*Ztilde[:,None,:]\
                  *self.param_V[None,:,:]).sum(axis=(1,2)))**0.5
            # return variance and h2 predictions and standard errors
            return vGhat,vGhat_SE,vEhat,vEhat_SE,h2hat,h2hat_SE
        



def PerformLRT(full_results, nested_results):

    lrt_results = []

    for full, nested in zip(full_results, nested_results):

        if full.get("failed", False):
            continue

        if nested.get("failed", False):
            continue

        LRT =2*nested["n"]*(full["loglik"]-nested["loglik"])

        free_full   = len(full["param_names"])   - full["c"]
        free_nested = len(nested["param_names"]) - nested["c"]
        df = free_full - free_nested

        if df <= 0:
            logger.warning(f"Non-positive df ({df}), cannot perform LRT")
            continue
        p = stats.chi2.sf(LRT, df)
        if LRT<0:
            logger.warning(f"LRT-statistic ({LRT}) not positive, ensure both models converged, if you are sure things are going right, you could run extra AI steps with the option --extra-ai")
        lrt_results.append({
            "phenotype":full["phenotype"],
            "LRT":LRT,
            "df":df,
            "p":p
        })
        logger.info(
            f"{full['phenotype']}: "
            f"LRT={LRT:.4f}, df={df}, p={p:.4e}")


    return lrt_results

# invoke main function when called on as a script
if __name__ == '__main__':
    main()