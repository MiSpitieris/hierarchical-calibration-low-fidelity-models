// Optimized version of the original model STAN/WK2_periodic/WK2_delta_per.stan: same data, parameters, priors and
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
  matrix[nP, 1] tP;
  matrix[nI, 1] tI;
  vector[nP] yP;
  vector[nI] yI;
  real p;
}
transformed data {
  vector[nP + nI] y = append_row(yP, yI);
  real mean_yP = mean(yP);
  vector[nP] tPv = col(tP, 1);
  vector[nI] tIv = col(tI, 1);
  int mP = n_distinct(tPv);
  int mI = n_distinct(tIv);
  vector[mP] uP = distinct_values(tPv, mP);
  vector[mI] uI = distinct_values(tIv, mI);
  array[nP + nI] int idx = append_array(distinct_index(tPv, uP), shift(distinct_index(tIv, uI), mP));
  // trigonometric terms of the periodic kernel between the distinct times
  matrix[mP, mP] SPP = per_S(differences(uP, uP), p);
  matrix[mP, mI] SCPI = per_SC(differences(uP, uI), p);
  matrix[mP, mI] SPI = per_S(differences(uP, uI), p);
  matrix[mI, mI] SII = per_S(differences(uI, uI), p);
  matrix[mI, mI] AII = per_A(differences(uI, uI), p);
  matrix[mI, mI] BII = per_B(differences(uI, uI), p);
}
parameters {
  real<lower=0> rho;
  real<lower=0, upper=50> alpha;
  real<lower=0> rho_d;
  real<lower=0, upper=30> alpha_d;
  real<lower=0, upper=10> sigmaP;
  real<lower=3, upper=40> sigmaQ;
  real<lower=0> mu_wk2;
  real<lower=0.5, upper=3> R;
  real<lower=0.5, upper=6> C;
}
model {
  matrix[mP + mI, mP + mI] K = K_wk2_distinct(SPP, SCPI, SPI, SII, AII, BII, rho, alpha, R, C);
  matrix[nP + nI, nP + nI] L_K;
  K[1:mP, 1:mP] = K[1:mP, 1:mP] + k_PP(SPP, rho_d, alpha_d);
  L_K = cholesky_decompose(add_diag(K[idx, idx], append_row(rep_vector(square(sigmaP), nP),
                                                             rep_vector(square(sigmaQ), nI))));
  // priors
  rho ~ normal(0, 1);
  alpha ~ normal(0, 20);
  rho_d ~ normal(0, 1.0 / 3);
  alpha_d ~ normal(0, 10);
  mu_wk2 ~ normal(mean_yP, 10);

  y ~ multi_normal_cholesky(append_row(rep_vector(mu_wk2, nP), rep_vector(mu_wk2 / R, nI)), L_K);
}
