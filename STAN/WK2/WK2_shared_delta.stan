functions {
  vector mu_fn(real mu_wk2, 
               real R, 
               int nP, 
               int nI){
                 return append_row(rep_vector(mu_wk2, nP), 
                                   rep_vector(mu_wk2 / R, nI));
  }
  // Physics informed prior kernel of the WK2 model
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

    // KP + K_delta combined - optimized
    for(i in 1:nP) {
      K[i,i] = alpha2 + alpha_d2 + sigmaP2;
    }
    
    for (i in 1:(nP-1)){
      for (j in (i+1):nP){
        real dist2 = square(tP[i] - tP[j]);
        K[i,j] = alpha2 * exp(-dist2 * rho_inv2) + alpha_d2 * exp(-dist2 * rho_d_inv2);
        K[j,i] = K[i,j];
      }
    }  

    // K_delta - optimized to add directly to K matrix
    // Add diagonal bias terms
    for(i in 1:nP) {
      K[i,i] = K[i,i] + alpha_d2;
    }
    
    // Add off-diagonal bias terms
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
        // KIP (KIP = KPI')
        K[(nP + 1):(nP + nI), 1:nP] = K[1:nP, (nP + 1):(nP + nI)]';
        // for (i in 1:nI){
        //   for (j in 1:nP){
        //     K[nP + i, j] = 0.1e1 / R * exp(-pow(tI[i] - tP[j], 0.2e1) * pow(rho, -0.2e1))
        //     - 0.2e1 * C * (tI[i] - tP[j]) * pow(rho, -0.2e1)
        //     * exp(-pow(tI[i] - tP[j], 0.2e1) * pow(rho, -0.2e1));
        //     K[nP + i, j] = pow(alpha, 0.2e1) * K[nP + i, j];
        //   }
        // }        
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
  real rho_tilde[Ns];   //non-center parameterization
  real alpha_tilde[Ns]; //non-center parameterization
  // delta
  real rho_d_tilde[Ns];   //non-centered parameterization (delta)
  real alpha_d_tilde[Ns]; //non-centered parameterization (delta)
  // real sigma_tilde[Ns]; //non-centered parameterization (delta)
  real<lower=0,upper=10> sigmaP;
  real<lower=0,upper=20> sigmaI;
  // Global level parameters
  real<lower=0> rho_m;   // median of rho 
  real<lower=0> rho_s;   //sd of rho 
  real<lower=0> alpha_m; // median of alpha 
  real<lower=0> alpha_s; //sd of alpha 
  // delta
  real<lower=0> rho_d_m;   // median of rho (delta)
  real<lower=0> rho_d_s;   //sd of rho (delta)
  real<lower=0> alpha_d_m; // median of alpha (delta)
  real<lower=0> alpha_d_s; //sd of alpha (delta)
  // Global paramters (for R, C, mu_wk2) 
  real<lower=0.5,upper=2> mu_R;
  real<lower=1,upper=2> tau_R;
  real<lower=0.5,upper=2> mu_C;
  real<lower=1,upper=2> tau_C;
  real<lower=60,upper=100> mu_muWK2;
  real<lower=20> tau_muWK2;
}
transformed parameters {
  real<lower=0> mu_wk2[Ns];  // PI prior: mean parameters
  real<lower=0> rho[Ns];     //PI prior: individual length scales 
  real<lower=0> alpha[Ns];   // PI prior: marginal sd
  real<lower=0> rho_d[Ns];   //delta: length scale
  real<lower=0> alpha_d[Ns]; // delta: marginal sd

  real<lower=0> R[Ns];
  real<lower=0> C[Ns];
  // Non-centered parameterization of per-subject parameters
  for (s in 1:Ns) {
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
  matrix[nP + nI, nP + nI] L_K[Ns];
  vector[nP + nI] mu[Ns];
  for (s in 1:Ns) {
    L_K[s] = K_wk2(tP[s], tI[s], rho[s], alpha[s], sigmaP, sigmaI, rho_d[s], alpha_d[s], R[s], C[s]);
    mu[s] = mu_fn(mu_wk2[s], R[s], nP, nI);
  }

  rho_m ~ inv_gamma(2, 2);
  alpha_m ~ normal(0,20); 
  rho_s ~ normal(0, 0.5);
  alpha_s ~ normal(0, 10);
  // delta
  rho_d_m ~ inv_gamma(2, 0.5);
  alpha_d_m ~ normal(0,20); 
  rho_d_s ~ normal(0, 0.5);
  alpha_d_s ~ normal(0, 10);
  // priors on individual parameters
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
