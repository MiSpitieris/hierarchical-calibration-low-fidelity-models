// Optimized version of the original model STAN/WK2/WK2_shared_delta.stan: same data, parameters, priors and
// outputs; see STAN_optimized/README.md for what changed.
functions {
  // Distinct values of t (in order of first appearance) and the position of
  // each t[i] among them. Repeated time points, such as two cardiac cycles on
  // the same grid, then cost one kernel evaluation instead of several.
  int n_distinct(vector t) {
    int m = 0;
    for (i in 1:rows(t)) {
      int seen = 0;
      for (j in 1:(i - 1)) {
        if (t[j] == t[i]) {
          seen = 1;
          break;
        }
      }
      m += 1 - seen;
    }
    return m;
  }
  vector distinct_values(vector t, int m) {
    vector[m] u;
    int k = 0;
    for (i in 1:rows(t)) {
      int seen = 0;
      for (j in 1:k) {
        if (u[j] == t[i]) {
          seen = 1;
          break;
        }
      }
      if (seen == 0) {
        k += 1;
        u[k] = t[i];
      }
    }
    return u;
  }
  array[] int distinct_index(vector t, vector u) {
    array[rows(t)] int idx;
    for (i in 1:rows(t)) {
      for (j in 1:rows(u)) {
        if (u[j] == t[i]) {
          idx[i] = j;
          break;
        }
      }
    }
    return idx;
  }
  array[] int shift(array[] int a, int k) {
    array[size(a)] int b;
    for (i in 1:size(a)) {
      b[i] = a[i] + k;
    }
    return b;
  }
  // a[i] - b[j]
  matrix differences(vector a, vector b) {
    return rep_matrix(a, rows(b)) - rep_matrix(b', rows(a));
  }

  // WK2 physics-informed kernel blocks, evaluated on time differences that are
  // computed once as data: D = t - t' and D2 = square(D).
  matrix k_PP(matrix D2, real rho, real alpha) {
    return square(alpha) * exp(-inv_square(rho) * D2);
  }
  matrix k_PI(matrix D, matrix D2, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv(R) + 2 * C * rho_inv2 * D) .* exp(-rho_inv2 * D2);
  }
  matrix k_II(matrix D2, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv_square(R) + square(C) * (2 * rho_inv2 - 4 * square(rho_inv2) * D2))
           .* exp(-rho_inv2 * D2);
  }
  // covariance of the distinct pressure and flow times, without noise
  matrix K_wk2_distinct(matrix D2PP, matrix DPI, matrix D2PI, matrix D2II,
                        real rho, real alpha, real R, real C) {
    int mP = rows(D2PP);
    int mI = rows(D2II);
    matrix[mP + mI, mP + mI] K;
    K[1:mP, 1:mP] = k_PP(D2PP, rho, alpha);
    K[1:mP, (mP + 1):(mP + mI)] = k_PI(DPI, D2PI, rho, alpha, R, C);
    K[(mP + 1):(mP + mI), 1:mP] = K[1:mP, (mP + 1):(mP + mI)]';
    K[(mP + 1):(mP + mI), (mP + 1):(mP + mI)] = k_II(D2II, rho, alpha, R, C);
    return K;
  }
}
data {
  int<lower=1> nP;
  int<lower=1> nI;
  int<lower=1> Ns;
  array[Ns] int<lower=1, upper=Ns> id;
  array[Ns] vector[nP] tP;
  array[Ns] vector[nI] tI;
  matrix[Ns, nP] yP;
  matrix[Ns, nI] yI;
}
transformed data {
  int N_tot = nP + nI;
  matrix[Ns, N_tot] y = append_col(yP, yI);
  // distinct times of every individual and the time differences between them;
  // individual s uses the leading mP[s] x mI[s] blocks
  array[Ns] int mP;
  array[Ns] int mI;
  array[Ns, N_tot] int idx;
  array[Ns] matrix[nP, nP] D2PP;
  array[Ns] matrix[nP, nI] DPI;
  array[Ns] matrix[nP, nI] D2PI;
  array[Ns] matrix[nI, nI] D2II;
  int same_tP = 1; // do all individuals have the same pressure times?
  for (s in 1:Ns) {
    mP[s] = n_distinct(tP[s]);
    mI[s] = n_distinct(tI[s]);
    {
      vector[mP[s]] uP = distinct_values(tP[s], mP[s]);
      vector[mI[s]] uI = distinct_values(tI[s], mI[s]);
      idx[s] = append_array(distinct_index(tP[s], uP), shift(distinct_index(tI[s], uI), mP[s]));
      D2PP[s] = rep_matrix(0, nP, nP);
      DPI[s] = rep_matrix(0, nP, nI);
      D2PI[s] = rep_matrix(0, nP, nI);
      D2II[s] = rep_matrix(0, nI, nI);
      D2PP[s, 1:mP[s], 1:mP[s]] = square(differences(uP, uP));
      DPI[s, 1:mP[s], 1:mI[s]] = differences(uP, uI);
      D2PI[s, 1:mP[s], 1:mI[s]] = square(differences(uP, uI));
      D2II[s, 1:mI[s], 1:mI[s]] = square(differences(uI, uI));
    }
    for (j in 1:nP) {
      if (tP[s, j] != tP[1, j]) {
        same_tP = 0;
      }
    }
  }
}
parameters {
  array[Ns] real<lower=0> R_tilde;
  array[Ns] real<lower=0> C_tilde;
  
  array[Ns] real<lower=0> mu_wk2_tilde;
  array[Ns] real rho_tilde; //non-center parameterization
  array[Ns] real alpha_tilde; //non-center parameterization
  // delta
  array[Ns] real rho_d_tilde; //non-centered parameterization (delta)
  array[Ns] real alpha_d_tilde; //non-centered parameterization (delta)
  // real sigma_tilde[Ns]; //non-centered parameterization (delta)
  real<lower=0, upper=10> sigmaP;
  real<lower=0, upper=20> sigmaI;
  // Global level parameters
  real<lower=0> rho_m; // median of rho 
  real<lower=0> rho_s; //sd of rho 
  real<lower=0> alpha_m; // median of alpha 
  real<lower=0> alpha_s; //sd of alpha 
  // delta
  real<lower=0> rho_d_m; // median of rho (delta)
  real<lower=0> rho_d_s; //sd of rho (delta)
  real<lower=0> alpha_d_m; // median of alpha (delta)
  real<lower=0> alpha_d_s; //sd of alpha (delta)
  // Global paramters (for R, C, mu_wk2) 
  real<lower=0.5, upper=2> mu_R;
  real<lower=1, upper=2> tau_R;
  real<lower=0.5, upper=2> mu_C;
  real<lower=1, upper=2> tau_C;
  real<lower=60, upper=100> mu_muWK2;
  real<lower=20> tau_muWK2;
}
transformed parameters {
  array[Ns] real<lower=0> mu_wk2; // PI prior: mean parameters
  array[Ns] real<lower=0> rho; //PI prior: individual length scales 
  array[Ns] real<lower=0> alpha; // PI prior: marginal sd
  array[Ns] real<lower=0> rho_d; //delta: length scale
  array[Ns] real<lower=0> alpha_d; // delta: marginal sd
  
  array[Ns] real<lower=0> R;
  array[Ns] real<lower=0> C;
  // Non-centered parameterization of per-subject parameters
  for (s in 1 : Ns) {
    rho[s] = exp(log(rho_m) + rho_s * rho_tilde[s]);
    alpha[s] = exp(log(alpha_m) + alpha_s * alpha_tilde[s]);
    rho_d[s] = exp(log(rho_d_m) + rho_d_s * rho_d_tilde[s]);
    alpha_d[s] = exp(log(alpha_d_m) + alpha_d_s * alpha_d_tilde[s]);
    R[s] = mu_R + tau_R * R_tilde[s];
    C[s] = mu_C + tau_C * C_tilde[s];
    mu_wk2[s] = mu_muWK2 + tau_muWK2 * mu_wk2_tilde[s];
  }
}
model {
  // noise variances plus the 1e-9 diagonal jitter of the original model
  vector[N_tot] noise = append_row(rep_vector(square(sigmaP) + 1e-9, nP), rep_vector(square(sigmaI) + 1e-9, nI));
  // priors
  rho_m ~ inv_gamma(2, 2);
  alpha_m ~ normal(0, 20);
  rho_s ~ normal(0, 0.5);
  alpha_s ~ normal(0, 10);
  rho_d_m ~ inv_gamma(2, 0.5);
  alpha_d_m ~ normal(0, 20);
  rho_d_s ~ normal(0, 0.5);
  alpha_d_s ~ normal(0, 10);
  rho_tilde ~ normal(0, 1);
  alpha_tilde ~ normal(0, 1);
  rho_d_tilde ~ normal(0, 1);
  alpha_d_tilde ~ normal(0, 1);
  R_tilde ~ normal(0, 1);
  C_tilde ~ normal(0, 1);
  mu_wk2_tilde ~ normal(0, 1);

  // likelihood, one individual at a time
  for (i in 1:Ns) {
    int s = id[i];
    matrix[mP[s] + mI[s], mP[s] + mI[s]] K = K_wk2_distinct(D2PP[s, 1:mP[s], 1:mP[s]], DPI[s, 1:mP[s], 1:mI[s]],
                                                        D2PI[s, 1:mP[s], 1:mI[s]], D2II[s, 1:mI[s], 1:mI[s]],
                                                        rho[s], alpha[s], R[s], C[s]);
    K[1:mP[s], 1:mP[s]] = K[1:mP[s], 1:mP[s]] + k_PP(D2PP[s, 1:mP[s], 1:mP[s]], rho_d[s], alpha_d[s]);
    y[i] ~ multi_normal_cholesky(append_row(rep_vector(mu_wk2[s], nP), rep_vector(mu_wk2[s] / R[s], nI)),
                                 cholesky_decompose(add_diag(K[idx[s], idx[s]], noise)));
  }
}
