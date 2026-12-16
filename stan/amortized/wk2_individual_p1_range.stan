// One individual under the broad prior p1 of src/hiercal/amortized.py, with the range of R and C as data (PHYS_RANGE,
// see set_phys_range): the target of stage 1. wk2_individual_p1.stan is the same model with the range (0.5, 3).
functions {
#include wk2_pigp.stanfunctions
}
data {
  int<lower=1> nP;
  int<lower=1> nI;
  vector[nP] tP;
  vector[nI] tI;
  vector[nP] yP;
  vector[nI] yI;
  real phys_lo;
  real<lower=phys_lo> phys_hi;
}
parameters {
  real<lower=phys_lo, upper=phys_hi> R;
  real<lower=phys_lo, upper=phys_hi> C;
  real<lower=0.05> rho;
  real<lower=0> alpha;
  real<lower=0> rho_d;
  real<lower=0> alpha_d;
  real mu_wk2;
  real<lower=0, upper=20> sigmaP;
  real<lower=0, upper=20> sigmaI;
}
model {
  rho ~ normal(0, 1.0 / 3);
  alpha ~ normal(0, 20);
  rho_d ~ normal(0, 1.0 / 3);
  alpha_d ~ normal(0, 20);
  mu_wk2 ~ normal(110, 30);
  append_row(yP, yI) ~ multi_normal_cholesky(wk2_mean(mu_wk2, R, nP, nI),
                                             cholesky_decompose(wk2_cov(tP, tI, R, C, rho, alpha, rho_d, alpha_d,
                                                                        sigmaP, sigmaI)));
}
