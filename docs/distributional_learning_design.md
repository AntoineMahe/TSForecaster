# Distributional Learning for TSForecaster

**Design Document** - Based on "A Distributional Perspective on Reinforcement Learning" (Bellemare et al., 2017)

## Motivation

### Why Learn Distributions Instead of Point Estimates?

**Current limitation**: TSForecaster predicts point estimates (expected values) of future time series values.

**Distributional learning benefits**:

1. **Uncertainty Quantification**: Capture both aleatoric (inherent randomness) and epistemic (model uncertainty) uncertainty
2. **Risk-Aware Predictions**: Critical for financial forecasting - understand tail risks, Value-at-Risk (VaR), Conditional VaR
3. **Multi-Modal Scenarios**: Capture multiple possible futures (e.g., market crash vs. normal conditions vs. rally)
4. **Better Optimization**: More stable learning, preserves multimodality, mitigates non-stationary policy effects
5. **Richer Information**: Full distribution provides more actionable information than mean alone

### From RL to Time Series

**Distributional Bellman Equation** (RL):
```
Z(x, a) = R(x, a) + γZ(X', A')
```

**Adapted to Time Series Forecasting**:
```
Z(y_t | X_t) = distribution of future value y_t given history X_t
```

Instead of predicting `E[y_t | X_t]`, we predict the full distribution `P(y_t | X_t)`.

## Proposed Approaches

We propose **four complementary approaches**, each with different trade-offs:

### 1. Categorical Distribution (C51-style)

**Based on**: C51 algorithm from the paper

**Concept**: Discretize the prediction space into N atoms with learnable probabilities.

**Representation**:
- Support: `{z_i = V_MIN + i*Δz : 0 ≤ i < N}` where `Δz = (V_MAX - V_MIN)/(N-1)`
- Output: `p_i(X_t)` = probability of atom `z_i`
- Prediction distribution: `Z_θ(X_t) = z_i with probability p_i(X_t)`

**Architecture**:
```python
class CategoricalHead(keras.layers.Layer):
    def __init__(self, n_atoms, v_min, v_max, n_features=1):
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.n_features = n_features
        self.atoms = np.linspace(v_min, v_max, n_atoms)
        # Output: (n_features, n_atoms) logits
        self.dense = Dense(n_features * n_atoms)

    def call(self, x):
        logits = self.dense(x)  # (batch, n_features * n_atoms)
        logits = tf.reshape(logits, (-1, self.n_features, self.n_atoms))
        probs = tf.nn.softmax(logits, axis=-1)
        return probs, self.atoms
```

**Loss Function**: Cross-entropy (KL divergence)
```python
def categorical_loss(target_probs, pred_probs):
    """
    target_probs: (batch, n_features, n_atoms) from projected Bellman update
    pred_probs: (batch, n_features, n_atoms) from model
    """
    return -tf.reduce_sum(target_probs * tf.math.log(pred_probs + 1e-8), axis=-1)
```

**Projection for Multi-Step Prediction**:
When predicting `y_{t+k}`, project onto support via linear interpolation (Algorithm 1 from paper).

**Pros**:
- Highly expressive
- Proven in RL (state-of-the-art on Atari)
- Handles bounded domains well
- Computationally efficient

**Cons**:
- Requires specifying V_MIN, V_MAX
- Discretization artifacts
- Not smooth

**Best for**: Bounded prediction problems, when you want maximum expressiveness

---

### 2. Mixture Density Networks (MDN)

**Based on**: Classic probabilistic forecasting approach

**Concept**: Output parameters of a Gaussian mixture model.

**Representation**:
```
P(y_t | X_t) = Σ_k π_k(X_t) * N(μ_k(X_t), σ_k²(X_t))
```

**Architecture**:
```python
class MDNHead(keras.layers.Layer):
    def __init__(self, n_components, n_features=1):
        self.n_components = n_components
        self.n_features = n_features
        # Output: mixture weights, means, log-stds
        self.dense_pi = Dense(n_features * n_components)  # Mixture weights
        self.dense_mu = Dense(n_features * n_components)  # Means
        self.dense_sigma = Dense(n_features * n_components)  # Log std devs

    def call(self, x):
        pi_logits = self.dense_pi(x)
        pi_logits = tf.reshape(pi_logits, (-1, self.n_features, self.n_components))
        pi = tf.nn.softmax(pi_logits, axis=-1)

        mu = self.dense_mu(x)
        mu = tf.reshape(mu, (-1, self.n_features, self.n_components))

        log_sigma = self.dense_sigma(x)
        log_sigma = tf.reshape(log_sigma, (-1, self.n_features, self.n_components))
        sigma = tf.exp(log_sigma)

        return pi, mu, sigma
```

**Loss Function**: Negative log-likelihood
```python
def mdn_loss(y_true, pi, mu, sigma):
    """
    y_true: (batch, n_features, 1)
    pi, mu, sigma: (batch, n_features, n_components)
    """
    # Gaussian likelihood for each component
    y_true = tf.expand_dims(y_true, axis=-1)  # (batch, n_features, 1, 1)
    exponent = -0.5 * tf.square((y_true - mu) / sigma)
    normalizer = tf.sqrt(2 * np.pi * tf.square(sigma))
    gauss = tf.exp(exponent) / normalizer

    # Weighted mixture
    weighted = pi * gauss
    mixture = tf.reduce_sum(weighted, axis=-1)

    # Negative log-likelihood
    return -tf.math.log(mixture + 1e-8)
```

**Sampling**:
```python
def sample_mdn(pi, mu, sigma, n_samples=1000):
    # Sample component indices
    component_idx = tf.random.categorical(tf.math.log(pi), n_samples)
    # Sample from selected Gaussians
    mu_selected = tf.gather(mu, component_idx, batch_dims=2)
    sigma_selected = tf.gather(sigma, component_idx, batch_dims=2)
    samples = tf.random.normal(shape=mu_selected.shape) * sigma_selected + mu_selected
    return samples
```

**Pros**:
- Parametric and interpretable
- Captures multi-modality naturally
- Smooth distributions
- Works with unbounded domains

**Cons**:
- Limited to Gaussian mixtures
- May struggle with complex distributions
- Choosing K (number of components) is tricky

**Best for**: Multi-modal scenarios, interpretability, unbounded predictions

---

### 3. Quantile Regression

**Based on**: Non-parametric quantile prediction

**Concept**: Predict multiple quantiles (e.g., 10%, 25%, 50%, 75%, 90%) of the distribution.

**Representation**:
- Output: `q_τ(X_t)` for τ ∈ {0.1, 0.25, 0.5, 0.75, 0.9, ...}
- τ is the quantile level

**Architecture**:
```python
class QuantileHead(keras.layers.Layer):
    def __init__(self, quantiles=[0.1, 0.25, 0.5, 0.75, 0.9], n_features=1):
        self.quantiles = np.array(quantiles)
        self.n_quantiles = len(quantiles)
        self.n_features = n_features
        # Output: (n_features, n_quantiles)
        self.dense = Dense(n_features * self.n_quantiles)

    def call(self, x):
        preds = self.dense(x)
        preds = tf.reshape(preds, (-1, self.n_features, self.n_quantiles))
        # Enforce monotonicity: q_τ1 < q_τ2 if τ1 < τ2
        preds = tf.cumsum(tf.nn.softplus(preds), axis=-1)
        return preds
```

**Loss Function**: Quantile loss (pinball loss)
```python
def quantile_loss(y_true, y_pred, quantiles):
    """
    y_true: (batch, n_features)
    y_pred: (batch, n_features, n_quantiles)
    quantiles: (n_quantiles,)
    """
    y_true = tf.expand_dims(y_true, axis=-1)  # (batch, n_features, 1)
    errors = y_true - y_pred  # (batch, n_features, n_quantiles)

    quantiles = tf.constant(quantiles, dtype=tf.float32)
    loss = tf.where(
        errors >= 0,
        quantiles * errors,
        (quantiles - 1) * errors
    )
    return tf.reduce_mean(loss)
```

**Distribution Reconstruction**:
```python
def quantiles_to_distribution(quantile_values, quantile_levels):
    """
    Interpolate CDF from quantiles
    Returns: callable CDF and inverse CDF
    """
    from scipy.interpolate import interp1d
    cdf = interp1d(quantile_values, quantile_levels,
                   kind='linear', fill_value='extrapolate')
    inv_cdf = interp1d(quantile_levels, quantile_values,
                       kind='linear', fill_value='extrapolate')
    return cdf, inv_cdf
```

**Pros**:
- Non-parametric
- Works with any distribution shape
- Direct uncertainty quantification
- Popular in financial forecasting

**Cons**:
- Doesn't provide full density (only CDF)
- Number of quantiles affects resolution
- Non-smooth

**Best for**: Risk metrics (VaR, CVaR), non-parametric uncertainty, financial applications

---

### 4. Evidential Deep Learning

**Based on**: "Deep Evidential Regression" (Amini et al., 2020) and the original toolbox's EVDMLP

**Concept**: Place distribution over distribution parameters (epistemic uncertainty) + model data uncertainty (aleatoric).

**Representation**: Normal-Inverse-Gamma (NIG) distribution
```
P(y, σ² | γ, ν, α, β) = N(y | γ, σ²) * InverseGamma(σ² | α, β)
```

**Architecture**:
```python
class EvidentialHead(keras.layers.Layer):
    def __init__(self, n_features=1):
        self.n_features = n_features
        # Output: 4 parameters per feature (gamma, nu, alpha, beta)
        self.dense = Dense(n_features * 4)

    def call(self, x):
        outputs = self.dense(x)
        outputs = tf.reshape(outputs, (-1, self.n_features, 4))

        gamma = outputs[..., 0]  # mean
        nu = tf.nn.softplus(outputs[..., 1])  # > 0
        alpha = tf.nn.softplus(outputs[..., 2]) + 1  # > 1
        beta = tf.nn.softplus(outputs[..., 3])  # > 0

        return gamma, nu, alpha, beta
```

**Loss Function**: NIG negative log-likelihood + regularization
```python
def evidential_loss(y_true, gamma, nu, alpha, beta, lambda_reg=0.01):
    """
    NIG-NLL loss with regularization term
    """
    # Predictive distribution is Student-t
    # Mean = gamma, Variance = beta(1 + nu) / (nu * alpha)

    # NLL term
    omega = 2 * beta * (1 + nu)
    nll = 0.5 * tf.math.log(np.pi / nu) \
          - alpha * tf.math.log(omega) \
          + (alpha + 0.5) * tf.math.log(nu * tf.square(y_true - gamma) + omega) \
          + tf.math.lgamma(alpha) \
          - tf.math.lgamma(alpha + 0.5)

    # Regularization: penalize large uncertainty where error is small
    error = tf.abs(y_true - gamma)
    evidence = 2 * alpha  # Higher evidence = lower epistemic uncertainty
    reg = error * (2 * nu + alpha)

    return nll + lambda_reg * reg
```

**Uncertainty Decomposition**:
```python
def get_uncertainties(gamma, nu, alpha, beta):
    """
    Decompose into aleatoric and epistemic uncertainty
    """
    # Aleatoric: data uncertainty
    aleatoric = beta / (alpha - 1)  # Expected variance

    # Epistemic: model uncertainty
    epistemic = beta / (nu * (alpha - 1))  # Variance of mean

    # Total predictive variance
    total = aleatoric + epistemic

    return {
        'mean': gamma,
        'aleatoric_std': tf.sqrt(aleatoric),
        'epistemic_std': tf.sqrt(epistemic),
        'total_std': tf.sqrt(total)
    }
```

**Pros**:
- Separates aleatoric/epistemic uncertainty
- Principled Bayesian framework
- Single forward pass (no ensemble needed)
- Already mentioned in original toolbox!

**Cons**:
- Assumes Gaussian-like data likelihood
- More complex loss function
- Harder to interpret parameters

**Best for**: Uncertainty decomposition, out-of-distribution detection, active learning

---

## Unified API Design

To support all approaches with a consistent interface:

```python
# models/distributional_base.py

from abc import ABC, abstractmethod
import tensorflow as tf

class DistribionalOutput(ABC):
    """Base class for distributional model outputs"""

    @abstractmethod
    def mean(self):
        """Expected value E[Y]"""
        pass

    @abstractmethod
    def variance(self):
        """Variance Var[Y]"""
        pass

    @abstractmethod
    def sample(self, n_samples=1000):
        """Draw samples from the distribution"""
        pass

    @abstractmethod
    def quantile(self, q):
        """Compute quantile(s)"""
        pass

    @abstractmethod
    def pdf(self, y):
        """Probability density at y"""
        pass

    @abstractmethod
    def cdf(self, y):
        """Cumulative probability at y"""
        pass

    def confidence_interval(self, alpha=0.05):
        """Compute (alpha/2, 1-alpha/2) confidence interval"""
        return self.quantile([alpha/2, 1 - alpha/2])

    def risk_metrics(self, alpha=0.05):
        """Financial risk metrics"""
        var = self.quantile(alpha)  # Value at Risk
        # Conditional VaR (expected shortfall)
        samples = self.sample(10000)
        cvar = tf.reduce_mean(samples[samples <= var])
        return {'VaR': var, 'CVaR': cvar}


class DistributionalModel(keras.Model):
    """Base class for models with distributional outputs"""

    def __init__(self, base_model, dist_head, dist_type='categorical'):
        super().__init__()
        self.base_model = base_model
        self.dist_head = dist_head
        self.dist_type = dist_type

    def call(self, inputs, training=False):
        features = self.base_model(inputs, training=training)
        dist_params = self.dist_head(features)
        return dist_params

    def predict_distribution(self, inputs):
        """Returns DistributionalOutput object"""
        params = self(inputs, training=False)

        if self.dist_type == 'categorical':
            return CategoricalDistOutput(*params)
        elif self.dist_type == 'mdn':
            return MDNDistOutput(*params)
        elif self.dist_type == 'quantile':
            return QuantileDistOutput(*params)
        elif self.dist_type == 'evidential':
            return EvidentialDistOutput(*params)
        else:
            raise ValueError(f"Unknown distribution type: {self.dist_type}")
```

## Training Scheme Integration

**How it fits with existing training schemes**:

### Uniform Training
- Straightforward: replace MSE loss with distributional loss
- Sample uniformly from training data
- Use appropriate loss for each distribution type

### PER (Prioritized Experience Replay)
- **Priority metric**: Use distributional metrics instead of TD error
- Options:
  1. Wasserstein distance between predicted and target distributions
  2. KL divergence
  3. Quantile-based error (e.g., CVaR of residuals)

```python
def compute_priorities_distributional(pred_dist, target_dist, method='wasserstein'):
    if method == 'wasserstein':
        # Compute 1-Wasserstein distance
        priorities = wasserstein_distance(pred_dist, target_dist)
    elif method == 'kl':
        priorities = kl_divergence(pred_dist, target_dist)
    elif method == 'quantile':
        # Use error at extreme quantiles
        q10_error = abs(pred_dist.quantile(0.1) - target_dist.quantile(0.1))
        q90_error = abs(pred_dist.quantile(0.9) - target_dist.quantile(0.9))
        priorities = (q10_error + q90_error) / 2
    return priorities
```

### GRAD (Gradient-Based Sampling)
- Compute per-sample gradients of distributional loss
- Sample based on gradient magnitude
- Works naturally with all distribution types

## Configuration

Add to `train.py` command-line arguments:

```python
# Distribution type
parser.add_argument('--distribution', type=str, default='point',
                    choices=['point', 'categorical', 'mdn', 'quantile', 'evidential'],
                    help='Type of prediction distribution')

# Categorical-specific
parser.add_argument('--n-atoms', type=int, default=51,
                    help='Number of atoms for categorical distribution')
parser.add_argument('--v-min', type=float, default=None,
                    help='Minimum value for categorical support (auto if None)')
parser.add_argument('--v-max', type=float, default=None,
                    help='Maximum value for categorical support (auto if None)')

# MDN-specific
parser.add_argument('--n-components', type=int, default=5,
                    help='Number of mixture components for MDN')

# Quantile-specific
parser.add_argument('--quantiles', type=float, nargs='+',
                    default=[0.1, 0.25, 0.5, 0.75, 0.9],
                    help='Quantile levels to predict')

# Evidential-specific
parser.add_argument('--evidential-lambda', type=float, default=0.01,
                    help='Regularization strength for evidential loss')
```

## Implementation Phases

### Phase 1: Foundation (Week 1-2)
- [ ] Implement `DistributionalOutput` base class and concrete implementations
- [ ] Implement categorical head + loss
- [ ] Test on simple synthetic data
- [ ] Integrate with one model (MLP)

### Phase 2: Core Distribution Types (Week 3-4)
- [ ] Implement MDN head + loss
- [ ] Implement Quantile head + loss
- [ ] Implement Evidential head + loss
- [ ] Unit tests for all distribution types
- [ ] Integration with all models (MLP, LSTM, CNN, etc.)

### Phase 3: Training Integration (Week 5-6)
- [ ] Integrate with Uniform training scheme
- [ ] Adapt PER to use distributional priorities
- [ ] Adapt GRAD for distributional losses
- [ ] Add distributional metrics to TensorBoard

### Phase 4: Visualization (Week 7)
- [ ] Extend visualization to plot distributions
- [ ] Add uncertainty bands to prediction plots
- [ ] Create distribution comparison plots (predicted vs actual)
- [ ] Add quantile/confidence interval plots

### Phase 5: Evaluation & Benchmarking (Week 8)
- [ ] Compare all distribution types on benchmark datasets
- [ ] Evaluate uncertainty calibration
- [ ] Measure risk metric accuracy (VaR, CVaR)
- [ ] Performance on volatile periods (market crashes, etc.)

## File Structure

```
TSForecaster/
├── models/
│   ├── distributional/
│   │   ├── __init__.py
│   │   ├── base.py              # DistributionalOutput, DistributionalModel
│   │   ├── categorical.py       # CategoricalHead, CategoricalDistOutput
│   │   ├── mdn.py               # MDNHead, MDNDistOutput
│   │   ├── quantile.py          # QuantileHead, QuantileDistOutput
│   │   ├── evidential.py        # EvidentialHead, EvidentialDistOutput
│   │   └── utils.py             # Helper functions (Wasserstein, etc.)
│   ├── mlp.py                   # Extend to support distributional
│   ├── lstm.py                  # Extend to support distributional
│   └── ...
├── training/
│   ├── losses.py                # Add distributional losses
│   ├── metrics.py               # Add distributional metrics
│   └── ...
├── visualization/
│   ├── distributional_plots.py  # Distribution-specific visualizations
│   └── ...
├── tests/
│   ├── test_distributional_categorical.py
│   ├── test_distributional_mdn.py
│   ├── test_distributional_quantile.py
│   └── test_distributional_evidential.py
└── docs/
    └── distributional_learning_design.md  # This file
```

## Example Usage

```python
# Train MLP with categorical distribution
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model MLP \
  --distribution categorical \
  --n-atoms 51 \
  --v-min -1000 \
  --v-max 1000 \
  --epochs 100

# Train LSTM with MDN
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --distribution mdn \
  --n-components 5 \
  --epochs 100

# Train with quantile regression
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model CNN \
  --distribution quantile \
  --quantiles 0.05 0.1 0.25 0.5 0.75 0.9 0.95 \
  --epochs 100

# Train with evidential learning
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model GRU \
  --distribution evidential \
  --evidential-lambda 0.01 \
  --epochs 100
```

## Evaluation Metrics

### Distribution Quality Metrics
1. **Continuous Ranked Probability Score (CRPS)**: Proper scoring rule
2. **Negative Log-Likelihood (NLL)**: Likelihood of observed data
3. **Wasserstein Distance**: Distance between predicted and empirical distributions
4. **Quantile Score**: Average pinball loss across quantiles

### Calibration Metrics
1. **Calibration Plot**: Expected vs observed coverage at different confidence levels
2. **Prediction Interval Coverage Probability (PICP)**: Fraction of observations within intervals
3. **Sharpness**: Average width of prediction intervals

### Risk Metrics (Financial)
1. **VaR Accuracy**: Violation rate at different confidence levels
2. **CVaR Accuracy**: Mean excess loss
3. **Sortino Ratio**: Downside risk-adjusted returns

## References

1. Bellemare et al. (2017) - "A Distributional Perspective on Reinforcement Learning"
2. Amini et al. (2020) - "Deep Evidential Regression"
3. Bishop (1994) - "Mixture Density Networks"
4. Koenker & Hallock (2001) - "Quantile Regression"
5. Original Deep-Model-Identification-Toolbox - EVDMLP implementation

## Open Questions for Discussion

1. **Which distribution type should be the default?**
   - Categorical is most expressive but needs bounds
   - Quantile is most practical for finance
   - Evidential provides best uncertainty decomposition

2. **How to handle multi-step predictions?**
   - Option A: Factorized (predict each step independently)
   - Option B: Autoregressive (sample from t+1 to predict t+2)
   - Option C: Joint distribution (computationally expensive)

3. **Integration with K-fold CV?**
   - Ensemble uncertainty vs. distributional uncertainty
   - How to aggregate distributions across folds?

4. **Visualization priority?**
   - Which plots are most valuable for financial users?
   - Interactive HTML reports with distribution animations?

5. **Computational overhead?**
   - Categorical with 51 atoms: ~51x output size vs point estimate
   - Is this acceptable for real-time trading applications?

---

**Next Steps**: Please review and provide feedback on:
- Priority of distribution types to implement first
- Any missing considerations for financial applications
- Visualization requirements
- Timeline adjustments
