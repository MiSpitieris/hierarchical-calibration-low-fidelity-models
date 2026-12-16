// Hierarchical WK2 PI-GP with individual discrepancies and the paper's population prior for R and C
// (STAN_optimized/WK2/WK2_shared_delta.stan): R_m = mu_R + tau_R * nu_m with nu_m >= 0 standard normal, a half-normal
// that starts at mu_R, with mu_R ~ U(0.5, 2), tau_R ~ U(1, 2) and no upper bound; the same for C. The
// discrepancy hyperparameters are log-normal and non-centred, the other parameters keep the broad prior p1, and
// every individual has its own noise levels. This is the target of stage 2 of wk_amortized.py with
// population="paper". With likelihood = 0 the data are ignored (a prior-only run).
functions {
#include wk2_pigp.stanfunctions
}
data {
  int<lower=1> nP;
  int<lower=1> nI;
  int<lower=1> Ns;
  vector[nP] tP;  // observation times, shared by all individuals
  vector[nI] tI;
  matrix[Ns, nP] yP;
  matrix[Ns, nI] yI;
  int<lower=0, upper=1> likelihood;
}
parameters {
  real<lower=0.5, upper=2> mu_R;  // uniform on its bounds, as in the paper
  real<lower=1, upper=2> tau_R;
  real<lower=0.5, upper=2> mu_C;
  real<lower=1, upper=2> tau_C;
  real mu_rho_d;
  real<lower=0> tau_rho_d;
  real mu_alpha_d;
  real<lower=0> tau_alpha_d;
  vector<lower=0>[Ns] R_raw;
  vector<lower=0>[Ns] C_raw;
  vector[Ns] rho_d_raw;
  vector[Ns] alpha_d_raw;
  vector<lower=0.05>[Ns] rho;
  vector<lower=0>[Ns] alpha;
  vector[Ns] mu_wk2;
  vector<lower=0, upper=20>[Ns] sigmaP;
  vector<lower=0, upper=20>[Ns] sigmaI;
}
transformed parameters {
  vector[Ns] R = mu_R + tau_R * R_raw;
  vector[Ns] C = mu_C + tau_C * C_raw;
  vector[Ns] rho_d = exp(mu_rho_d + tau_rho_d * rho_d_raw);
  vector[Ns] alpha_d = exp(mu_alpha_d + tau_alpha_d * alpha_d_raw);
}
model {
  mu_rho_d ~ normal(log(0.2), 1);
  tau_rho_d ~ normal(0, 0.5);
  mu_alpha_d ~ normal(log(10), 1);
  tau_alpha_d ~ normal(0, 0.5);
  R_raw ~ std_normal();  // half-normal through the lower bound of 0
  C_raw ~ std_normal();
  rho_d_raw ~ std_normal();
  alpha_d_raw ~ std_normal();
  rho ~ normal(0, 1.0 / 3);
  alpha ~ normal(0, 20);
  mu_wk2 ~ normal(110, 30);
  if (likelihood) {
    for (s in 1:Ns) {
      append_row(yP[s]', yI[s]') ~ multi_normal_cholesky(
          wk2_mean(mu_wk2[s], R[s], nP, nI),
          cholesky_decompose(wk2_cov(tP, tI, R[s], C[s], rho[s], alpha[s], rho_d[s], alpha_d[s], sigmaP[s],
                                     sigmaI[s])));
    }
  }
}
