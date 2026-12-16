// Optimized version of the original model STAN/WK2_periodic/WK2_shared_delta_per.stan: same data, parameters, priors and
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

  // Periodic WK2 kernel blocks, evaluated on data computed once from the time
  // differences D = t - t': S = 2 sin^2(pi p D), SC = 4 pi p sin(pi p D) cos(pi p D),
  // A = 4 (pi p)^2 (cos^2 - sin^2) and B = 16 (pi p)^2 sin^2 cos^2.
  matrix per_S(matrix D, real p) {
    return 2 * square(sin(pi() * p * D));
  }
  matrix per_SC(matrix D, real p) {
    return 4 * pi() * p * (sin(pi() * p * D) .* cos(pi() * p * D));
  }
  matrix per_A(matrix D, real p) {
    return 4 * square(pi() * p) * (square(cos(pi() * p * D)) - square(sin(pi() * p * D)));
  }
  matrix per_B(matrix D, real p) {
    return 16 * square(pi() * p) * (square(sin(pi() * p * D)) .* square(cos(pi() * p * D)));
  }
  matrix k_PP(matrix S, real rho, real alpha) {
    return square(alpha) * exp(-inv_square(rho) * S);
  }
  matrix k_PI(matrix SC, matrix S, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv(R) + C * rho_inv2 * SC) .* exp(-rho_inv2 * S);
  }
  matrix k_II(matrix S, matrix A, matrix B, real rho, real alpha, real R, real C) {
    real rho_inv2 = inv_square(rho);
    return square(alpha) * (inv_square(R) + square(C) * (rho_inv2 * A - square(rho_inv2) * B))
           .* exp(-rho_inv2 * S);
  }
  // covariance of the distinct pressure and flow times, without noise
  matrix K_wk2_distinct(matrix SPP, matrix SCPI, matrix SPI, matrix SII, matrix AII, matrix BII,
                        real rho, real alpha, real R, real C) {
    int mP = rows(SPP);
    int mI = rows(SII);
    matrix[mP + mI, mP + mI] K;
    K[1:mP, 1:mP] = k_PP(SPP, rho, alpha);
    K[1:mP, (mP + 1):(mP + mI)] = k_PI(SCPI, SPI, rho, alpha, R, C);
    K[(mP + 1):(mP + mI), 1:mP] = K[1:mP, (mP + 1):(mP + mI)]';
    K[(mP + 1):(mP + mI), (mP + 1):(mP + mI)] = k_II(SII, AII, BII, rho, alpha, R, C);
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
  array[Ns] real p;
}
transformed data {
  int N_tot = nP + nI;
  matrix[Ns, N_tot] y = append_col(yP, yI);
  // distinct times of every individual and the periodic-kernel terms between
  // them (they depend on the individual's period p[s]); individual s uses the
  // leading mP[s] x mI[s] blocks
  array[Ns] int mP;
  array[Ns] int mI;
  array[Ns, N_tot] int idx;
  array[Ns] matrix[nP, nP] SPP;
  array[Ns] matrix[nP, nI] SCPI;
  array[Ns] matrix[nP, nI] SPI;
  array[Ns] matrix[nI, nI] SII;
  array[Ns] matrix[nI, nI] AII;
  array[Ns] matrix[nI, nI] BII;
  int same_grid = 1; // do all individuals have the same pressure times and period?
  for (s in 1:Ns) {
    mP[s] = n_distinct(tP[s]);
    mI[s] = n_distinct(tI[s]);
    {
      vector[mP[s]] uP = distinct_values(tP[s], mP[s]);
      vector[mI[s]] uI = distinct_values(tI[s], mI[s]);
      idx[s] = append_array(distinct_index(tP[s], uP), shift(distinct_index(tI[s], uI), mP[s]));
      SPP[s] = rep_matrix(0, nP, nP);
      SCPI[s] = rep_matrix(0, nP, nI);
      SPI[s] = rep_matrix(0, nP, nI);
      SII[s] = rep_matrix(0, nI, nI);
      AII[s] = rep_matrix(0, nI, nI);
      BII[s] = rep_matrix(0, nI, nI);
      SPP[s, 1:mP[s], 1:mP[s]] = per_S(differences(uP, uP), p[s]);
      SCPI[s, 1:mP[s], 1:mI[s]] = per_SC(differences(uP, uI), p[s]);
      SPI[s, 1:mP[s], 1:mI[s]] = per_S(differences(uP, uI), p[s]);
      SII[s, 1:mI[s], 1:mI[s]] = per_S(differences(uI, uI), p[s]);
      AII[s, 1:mI[s], 1:mI[s]] = per_A(differences(uI, uI), p[s]);
      BII[s, 1:mI[s], 1:mI[s]] = per_B(differences(uI, uI), p[s]);
    }
    if (p[s] != p[1]) {
      same_grid = 0;
    }
    for (j in 1:nP) {
      if (tP[s, j] != tP[1, j]) {
        same_grid = 0;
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
  array[Ns] real<lower=0, upper=10> sigmaP;
  array[Ns] real<lower=0, upper=40> sigmaI;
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
    matrix[mP[s] + mI[s], mP[s] + mI[s]] K = K_wk2_distinct(SPP[s, 1:mP[s], 1:mP[s]], SCPI[s, 1:mP[s], 1:mI[s]],
                                                        SPI[s, 1:mP[s], 1:mI[s]], SII[s, 1:mI[s], 1:mI[s]],
                                                        AII[s, 1:mI[s], 1:mI[s]], BII[s, 1:mI[s], 1:mI[s]],
                                                        rho[s], alpha[s], R[s], C[s]);
    K[1:mP[s], 1:mP[s]] = K[1:mP[s], 1:mP[s]] + k_PP(SPP[s, 1:mP[s], 1:mP[s]], rho_d[s], alpha_d[s]);
    y[i] ~ multi_normal_cholesky(append_row(rep_vector(mu_wk2[s], nP), rep_vector(mu_wk2[s] / R[s], nI)),
                                 cholesky_decompose(add_diag(K[idx[s], idx[s]],
                                                             append_row(rep_vector(square(sigmaP[s]), nP),
                                                                        rep_vector(square(sigmaI[s]), nI)))));
  }
}
