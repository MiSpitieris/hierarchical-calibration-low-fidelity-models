functions {
  vector mu_fn(real mu_wk2, 
               real R, 
               int nP, 
               int nI){
                 return append_row(rep_vector(mu_wk2, nP), 
                                   rep_vector(mu_wk2 / R, nI));
  }
  
  // Physics informed prior kernel of the WK2 model - optimized
  matrix K_wk2(vector tP, 
               vector tI,
               real rho,
               real alpha,
               real sigmaP,
               real sigmaI,
               real rho_d,
               real alpha_d,
               real R,
               real C) {
    int nP = rows(tP);
    int nI = rows(tI);
    matrix[nP + nI, nP + nI] K;
    
    // Pre-compute frequently used values
    real alpha2 = square(alpha);
    real alpha_d2 = square(alpha_d);
    real rho_inv2 = inv_square(rho);
    real rho_d_inv2 = inv_square(rho_d);
    real R_inv = inv(R);
    real R_inv2 = square(R_inv);
    real C2 = square(C);
    real sigmaP2 = square(sigmaP);
    real sigmaI2 = square(sigmaI);

    // KP - Use vectorized approach where possible
    // Diagonal elements
    for(i in 1:nP) {
      K[i,i] = alpha2;
    }
    
    // Off-diagonal elements (upper triangular)
    for (i in 1:(nP-1)){
      for (j in (i+1):nP){
        real dist2 = square(tP[i] - tP[j]);
        K[i,j] = alpha2 * exp(-dist2 * rho_inv2);
        K[j,i] = K[i,j];  // Symmetric
      }
    }
    
    // Add noise to diagonal
    for(i in 1:nP) {
      K[i,i] = K[i,i] + sigmaP2;
    }  

    // K_delta (bias term) - optimized
    // Add diagonal elements directly to K
    for(i in 1:nP) {
      K[i,i] = K[i,i] + alpha_d2;
    }
    
    // Add off-diagonal bias terms directly to K
    for (i in 1:(nP-1)){
      for (j in (i+1):nP){
        real dist2 = square(tP[i] - tP[j]);
        real KB_ij = alpha_d2 * exp(-dist2 * rho_d_inv2);
        K[i,j] = K[i,j] + KB_ij;
        K[j,i] = K[j,i] + KB_ij;
      }
    }

    // KPI - optimized
    for (i in 1:nP){
      for (j in 1:nI){
        real dt = tP[i] - tI[j];
        real dist2 = square(dt);
        real exp_term = exp(-dist2 * rho_inv2);
        K[i, nP + j] = alpha2 * (R_inv * exp_term + 2.0 * C * dt * rho_inv2 * exp_term);
      }
    }

    // KIP - optimized (compute directly instead of transpose)
    for (i in 1:nI){
      for (j in 1:nP){
        real dt = tI[i] - tP[j];
        real dist2 = square(dt);
        real exp_term = exp(-dist2 * rho_inv2);
        K[nP + i, j] = alpha2 * (R_inv * exp_term - 2.0 * C * dt * rho_inv2 * exp_term);
      }
    }
     
    // KI - heavily optimized
    real rho_inv4 = square(rho_inv2);
    
    // Diagonal elements (tI[i] - tI[i] = 0, so many terms simplify)
    for (i in 1:nI){
      K[nP + i, nP + i] = alpha2 * (R_inv2 + C2 * 2.0 * rho_inv2) + sigmaI2;
    }
    
    // Off-diagonal elements
    for (i in 1:(nI-1)){
      for (j in (i+1):nI){
        real dt = tI[i] - tI[j];
        real dist2 = square(dt);
        real exp_term = exp(-dist2 * rho_inv2);
        real ki_val = alpha2 * (R_inv2 * exp_term + 
                               C2 * (2.0 * rho_inv2 * exp_term - 4.0 * dist2 * rho_inv4 * exp_term));
        K[nP + i, nP + j] = ki_val;
        K[nP + j, nP + i] = ki_val;
      }
    }
    
    // Add small diagonal jitter for numerical stability
    for(i in 1:(nP + nI)) {
      K[i,i] = K[i,i] + 1e-9;
    }
    
    return cholesky_decompose(K);
  }
}
data { 
  int<lower=1> nP;
  int<lower=1> nI;
  int<lower=1> Ns;
  int<lower=1,upper=Ns> id[Ns];
  vector[nP] tP[Ns]; 
  vector[nI] tI[Ns];
  matrix[Ns, nP] yP;
  matrix[Ns, nI] yI;
}

transformed data {
  int<lower=1> N_tot=nP+nI;
  matrix[Ns,N_tot] y;
  y=append_col(yP, yI);
}
parameters {
  real<lower=0> R_tilde[Ns];
  real<lower=0> C_tilde[Ns];
  
  real<lower=0> mu_wk2_tilde[Ns];
  real rho_tilde[Ns];   //non-centered sd of rho
  real alpha_tilde[Ns]; //non-centered sd of alpha
  // delta
  real rho_d_tilde;   //non-centered sd of rho (delta)
  real alpha_d_tilde; //non-centered sd of marginal sd (delta)
  // noise sds
  real<lower=0,upper=10> sigmaP;
  real<lower=0,upper=20> sigmaI;
  // global parameters
  real<lower=0> rho_m;   // median of individual prior on rho 
  real<lower=0> rho_s;   //sd of individual prior on rho
  real<lower=0> alpha_m; // median of individual prior on alpha
  real<lower=0> alpha_s; //sd of individual prior on alpha
  // delta
  real<lower=0.05,upper=1> rho_d;  // length scale for delta
  real<lower=5, upper=40> alpha_d; // marginal standard deviation
  // global parameters
  real<lower=0.5,upper=2> mu_R;
  real<lower=1,upper=2> tau_R;
  real<lower=0.5,upper=2> mu_C;
  real<lower=1,upper=2> tau_C;
  real<lower=60,upper=100> mu_muWK2;
  real<lower=20> tau_muWK2;
}
transformed parameters {
  real<lower=0> mu_wk2[Ns]; // PI prior mean
  real<lower=0> rho[Ns];    // length scale
  real<lower=0> alpha[Ns]; //marginal standard deviation
  real<lower=0> R[Ns]; // physical parameters
  real<lower=0> C[Ns]; // physical parameters
  // Non-centered parameterization of individual parameters
  for (s in 1:Ns) {
    rho[s] = exp(log(rho_m) + rho_s * rho_tilde[s]);
    alpha[s] = exp(log(alpha_m) + alpha_s * alpha_tilde[s]);
    R[s] = mu_R + tau_R * R_tilde[s];
    C[s] = mu_C + tau_C * C_tilde[s];
    mu_wk2[s] = mu_muWK2 + tau_muWK2 * mu_wk2_tilde[s];
  }
}
model {
  matrix[nP + nI, nP + nI] L_K[Ns];
  vector[nP + nI] mu[Ns];
  for (s in 1:Ns) {
    L_K[s] = K_wk2(tP[s], tI[s], rho[s], alpha[s], sigmaP, sigmaI, rho_d, alpha_d, R[s], C[s]);
    mu[s] = mu_fn(mu_wk2[s], R[s], nP, nI);
  }
  // Global level
  rho_m ~ inv_gamma(2, 2);
  alpha_m ~ normal(0,20); 
  rho_s ~ normal(0, 0.5);
  alpha_s ~ normal(0, 10);
  // delta
  rho_d~ inv_gamma(2, 0.5);
  alpha_d ~ normal(0,20);

  // non centered parameterization
  rho_tilde ~ normal(0, 1); 
  alpha_tilde ~ normal(0, 1); 
  // delta
  rho_d_tilde ~ normal(0, 1);
  alpha_d_tilde ~ normal(0, 1);
  R_tilde ~ normal(0, 1);  
  C_tilde ~ normal(0, 1);
  mu_wk2_tilde ~ normal(0, 1);

  // likelihood
  for (i in 1:Ns){
    y[i] ~ multi_normal_cholesky(mu[id[i]], L_K[id[i]]);
  }
}
