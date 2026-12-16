// Optimized version of the original model STAN/WK2/WK2_delta.stan: same data, parameters, priors and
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
  vector[nP] tP;
  vector[nI] tI;
  vector[nP] yP;
  vector[nI] yI;
}
transformed data {
  vector[nP + nI] y = append_row(yP, yI);
  real mean_yP = mean(yP);
  int mP = n_distinct(tP);
  int mI = n_distinct(tI);
  vector[mP] uP = distinct_values(tP, mP);
  vector[mI] uI = distinct_values(tI, mI);
  array[nP + nI] int idx = append_array(distinct_index(tP, uP), shift(distinct_index(tI, uI), mP));
  // time differences between the distinct times
  matrix[mP, mP] D2PP = square(differences(uP, uP));
  matrix[mP, mI] DPI = differences(uP, uI);
  matrix[mP, mI] D2PI = square(DPI);
  matrix[mI, mI] D2II = square(differences(uI, uI));
}
parameters {
  // hyper-parameters
  real<lower=0.05> rho;
  real<lower=0> alpha;
  real<lower=0> rho_d;
  real<lower=0> alpha_d;
  real<lower=0, upper=400> mu_wk2;
  real<lower=0, upper=20> sigmaP;
  real<lower=0, upper=20> sigmaI;
  // physical parameters
  real<lower=0.5, upper=3> R;
  real<lower=0.5, upper=3> C;
}
model {
  matrix[mP + mI, mP + mI] K = K_wk2_distinct(D2PP, DPI, D2PI, D2II, rho, alpha, R, C);
  matrix[nP + nI, nP + nI] L_K;
  K[1:mP, 1:mP] = K[1:mP, 1:mP] + k_PP(D2PP, rho_d, alpha_d);
  L_K = cholesky_decompose(add_diag(K[idx, idx], append_row(rep_vector(square(sigmaP), nP),
                                                             rep_vector(square(sigmaI), nI))));
  // priors
  rho ~ normal(0, 1.0 / 3);
  alpha ~ normal(0, 20);
  rho_d ~ normal(0, 1.0 / 3);
  alpha_d ~ normal(0, 20);
  mu_wk2 ~ normal(mean_yP, 20);

  y ~ multi_normal_cholesky(append_row(rep_vector(mu_wk2, nP), rep_vector(mu_wk2 / R, nI)), L_K);
}
