---
title: 'LLM AI from the least mathematics`\texorpdfstring{\\[1.2ex]\large\itshape A standalone text on probability, linear algebra, calculus and what builds a modern language model}{}`{=latex}'
author: "Michaël Perreault"
date: "2026-12-07"
format: "article"
toc: false
header_footer_policy: "all"
footer: "© 2026 Michaël Perreault · CC BY 4.0"
pageof: true
date_footer: "YYYY-MM-DD"
header_title: "LLM AI from the least mathematics"
---

This is a standalone beginner text. It asks how little mathematics is needed to build a modern Large Language Model (LLM) from scratch, from raw bytes on disk to a quantized assistant running on a laptop, and it follows the answer in one unbroken line. It requires undergraduate linear algebra, probability and multivariable calculus, and no prior exposure to machine learning. Every formula is written out and explained.

**Nothing in this text is a new result.** Every theorem, algorithm and empirical scaling law below is known, and each one is credited to its authors where it appears. Where numerical checks are reported, they were run with the accompanying pure-Python script (`code/verify_identities.py`), which uses only the Python standard library and requires no graphics hardware. Throughout, we separate **exact mathematics** (identities and theorems that hold unconditionally) from **empirical engineering choices** (architectural selections and fitted exponents justified by experiment rather than proof).

# What an LLM actually computes

Strip away the user interface, the chat history and the terminology, and a modern language model is one mathematical object: a probability distribution over finite strings drawn from a finite alphabet.

Let $\mathcal{V}$ be a finite set of discrete symbols called **tokens**, with vocabulary size $V = |\mathcal{V}|$ (typically between $32{,}000$ and $130{,}000$ in current systems). A document, program or conversation is a finite sequence $x = (x_1, x_2, \dots, x_L) \in \mathcal{V}^L$. To assign a probability $P(x_1, \dots, x_L)$ to every possible sequence of length $L$, one would naively need $V^L - 1$ numbers, an impossibility even for $L = 20$.

The **chain rule of probability** rewrites any joint distribution, with zero approximations or independence assumptions, as a product of next-token conditionals:

$$P(x_1, x_2, \dots, x_L) = \prod_{t=1}^{L} P(x_t \mid x_1, \dots, x_{t-1}).$$

An autoregressive LLM is a parametric function $f_\theta$ (with real parameters $\theta \in \mathbb{R}^P$) that takes any prefix $x_{<t} = (x_1, \dots, x_{t-1})$ and outputs a vector of $V$ real numbers $z_t = f_\theta(x_{<t}) \in \mathbb{R}^V$, called **logits**. The **softmax** map converts those unconstrained real scores into a valid probability vector on the simplex $\Delta^{V-1}$:

$$p_\theta(x_t = i \mid x_{<t}) = \frac{\exp(z_{t,i})}{\sum_{j=1}^{V} \exp(z_{t,j})}.$$

Every entry is strictly positive and the entries sum to one. Generating text means sampling $x_t \sim p_\theta(\cdot \mid x_{<t})$ one token at a time, appending $x_t$ to the prefix, and repeating.

**Why next-token prediction is optimal lossless compression.** This framing is not merely convenient; it links language modeling directly to Claude Shannon's source coding theorem [Sha48]. Given any computable next-token probability distribution $p_\theta$, arithmetic coding encodes a sequence $x = (x_1, \dots, x_L)$ losslessly into a bit string of length

$$\ell(x) \le \left\lceil -\log_2 p_\theta(x) \right\rceil + 1 = \left\lceil \sum_{t=1}^{L} -\log_2 p_\theta(x_t \mid x_{<t}) \right\rceil + 1 \text{ bits}.$$

Conversely, any uniquely decodable lossless code of lengths $\ell(x)$ induces a probability model proportional to $2^{-\ell(x)}$. Predicting the next token accurately and compressing text losslessly are mathematically the same problem. To compress a mathematical proof, a computer program or a dialogue to near its theoretical bit limit, a predictor must model every regular pattern in the data, from spelling and syntax to arithmetic and factual structure.

# Dataset and information theory

Suppose documents in the world are drawn from an unknown true distribution $q$ over finite sequences. In practice we possess only a finite training corpus of $N_{\text{doc}}$ documents, which defines an **empirical distribution** $\hat{q}$ placing weight $1/N_{\text{doc}}$ on each collected sequence.

**Shannon entropy** measures the irreducible uncertainty of $q$, in nats (natural logarithm) or bits (base-2 logarithm):

$$H(q) = -\sum_{x} q(x) \log q(x).$$

No model, however large or clever, can achieve an expected code length below $H(q)$. To measure how well our parametric model $p_\theta$ approximates $q$, we compute the **cross-entropy** loss:

$$H(q, p_\theta) = -\mathbb{E}_{x \sim q}[\log p_\theta(x)] = -\sum_{x} q(x) \log p_\theta(x).$$

Subtracting and adding $H(q)$ yields an exact identity that governs all of pretraining:

$$H(q, p_\theta) = H(q) + D_{\mathrm{KL}}(q \,\|\, p_\theta), \qquad D_{\mathrm{KL}}(q \,\|\, p_\theta) = \sum_{x} q(x) \log \frac{q(x)}{p_\theta(x)}.$$

Here $D_{\mathrm{KL}}(q \,\|\, p_\theta)$ is the **Kullback-Leibler (KL) divergence**. By Jensen's inequality applied to the strictly concave function $\log u$ (known in this form as **Gibbs' inequality**),

$$-D_{\mathrm{KL}}(q \,\|\, p_\theta) = \sum_{x} q(x) \log \frac{p_\theta(x)}{q(x)} \le \log\!\left(\sum_{x} q(x) \frac{p_\theta(x)}{q(x)}\right) = \log 1 = 0.$$

Hence $D_{\mathrm{KL}}(q \,\|\, p_\theta) \ge 0$, with equality if and only if $p_\theta(x) = q(x)$ everywhere on the support of $q$. Because $H(q)$ does not depend on the parameters $\theta$, minimizing cross-entropy $H(\hat{q}, p_\theta)$ over the corpus minimizes the KL divergence to the corpus distribution without ever needing to know the irreducible floor $H(q)$.

**Perplexity** translates per-token cross-entropy back into intuitive units. If $H_{\text{tok}}(q, p_\theta)$ is the average negative log-likelihood per token (in nats), the perplexity is

$$\operatorname{PPL}(q, p_\theta) = \exp\!\big(H_{\text{tok}}(q, p_\theta)\big).$$

A perplexity of $12$ means the model is, on average, as uncertain about the next token as if it were choosing uniformly among $12$ equally likely candidates. A perplexity of $1$ means deterministic certainty; a perplexity of $V$ means uniform guessing across the whole vocabulary.

**Data quality and deduplication.** This decomposition immediately separates two effects of corpus curation. Corrupted, noisy or incoherent text raises the intrinsic entropy $H(q)$, lifting the floor that no optimization can cross. Exact and near-duplicate documents distort the empirical distribution $\hat{q}$ away from the true distribution $q$ of unseen text: they create artificial spikes of probability mass that reward verbatim memorization while spending training compute on redundant low-entropy sequences. That exact information-theoretic mechanism explains why corpus deduplication empirically lowers validation loss and reduces memorization [Lee22], though the precise filtering thresholds used in production pipelines remain empirical engineering rather than theorems.

# Tokenization: from UTF-8 bytes to discrete symbols

Before any matrix multiplication can happen, raw text must become a sequence of integers in $\{0, 1, \dots, V - 1\}$. Every modern text file is stored as a sequence of bytes in $\{0, \dots, 255\}$ under UTF-8, a self-synchronizing variable-length encoding of Unicode. Starting from raw bytes eliminates out-of-vocabulary failures completely: any string in any human script or programming language maps losslessly to bytes.

Raw bytes, however, produce long sequences. Because self-attention compares every position against every earlier position at cost proportional to $L^2$, feeding raw bytes directly into a transformer wastes compute reconstructing ordinary words character by character. **Byte-Pair Encoding (BPE)**, introduced for data compression by Gage [Gag94] and adapted to neural language modeling by Sennrich, Haddow and Birch [Sen16], solves this with one greedy rule:

1. Initialize the vocabulary $\mathcal{V}$ with all $256$ single-byte symbols.
2. Count every adjacent pair $(a, b)$ across the training corpus.
3. Merge the most frequent pair $(a^*, b^*)$ into a single new symbol $c$, append $(a^*, b^*) \to c$ to the merge table, and replace every non-overlapping occurrence of $(a^*, b^*)$ with $c$.
4. Repeat steps 2 and 3 until $|\mathcal{V}| = V$.

Encoding new text applies the recorded merge table in order; decoding simply concatenates the byte strings stored for each token ID.

**Exact math versus heuristic.** BPE is deterministic and guaranteed to be **lossless**: every byte sequence decodes back to the exact original bytes. It is **not** mathematically guaranteed to find the globally shortest dictionary parse for a fixed vocabulary size $V$; it is a greedy compression heuristic that runs quickly and works well in practice.

**The $V$ versus $L$ trade-off.** Increasing vocabulary size $V$ packs more bytes into each token, shrinking sequence length $L$ and cutting the $O(L^2)$ attention cost per document. At the same time, larger $V$ enlarges the embedding and output projection matrices ($2 V d$ parameters), increases the cost of the final $V$-way softmax, and splits rare morphemes into tokens seen too infrequently to learn reliable vectors. Choosing $V \approx 50{,}000$ to $128{,}000$ balances these two costs empirically.

**Numerical check.** Running our pure-Python BPE implementation (`code/verify_identities.py`) on a $999$-byte passage of English technical prose for $100$ greedy merges compresses the stream from $999$ bytes to $479$ tokens ($2.09$ bytes per token, a $52.1\%$ reduction in sequence length) and verifies that decoding recovers all $999$ bytes identically.

# Geometry of representation and rotary positions

Once text is a sequence of token IDs $(x_1, \dots, x_L)$, the model maps each discrete symbol into continuous Euclidean space $\mathbb{R}^d$ (where $d$, the model width, is typically $2{,}048$ to $16{,}384$).

**Embeddings and inner-product geometry.** An **embedding matrix** $E \in \mathbb{R}^{V \times d}$ stores one row vector $e_i \in \mathbb{R}^d$ per token $i \in \{0, \dots, V - 1\}$. Looking up token $i$ is simply selecting row $i$, equivalent to multiplying by a one-hot basis vector: $e_i = E^\top \mathbf{1}_i$. At the top of the network, an unembedding matrix $W_U \in \mathbb{R}^{V \times d}$ (often tied so $W_U = E$) converts the final hidden vector $h_t \in \mathbb{R}^d$ back into logits via $V$ inner products:

$$z_{t,i} = \langle w_{U,i}, h_t \rangle = \|w_{U,i}\|_2 \, \|h_t\|_2 \cos \phi_i.$$

Why does high-dimensional Euclidean space work so effectively for representing language? Take two independent random unit vectors $u, v \in \mathbb{R}^d$ drawn uniformly on the unit sphere $S^{d-1}$. By symmetry, $\mathbb{E}[u^\top v] = 0$ and

$$\mathbb{E}\!\big[(u^\top v)^2\big] = \frac{1}{d}.$$

In $d = 4{,}096$ dimensions, two random directions have typical cosine similarity $1/\sqrt{d} \approx 0.0156$: they are almost orthogonal. High-dimensional geometry therefore provides room not just for $d$ orthogonal axes, but for exponentially many nearly orthogonal directions, letting the network pack many distinct linguistic features into one vector space.

**Rotary Position Embedding (RoPE).** Pure attention over a set of vectors is permutation-equivariant: it does not know whether "dog bites man" or "man bites dog" was written unless position is encoded. The cleanest modern solution, **RoPE** [Su21], uses nothing more than $2 \times 2$ planar rotations from the circle group $SO(2)$.

Assume the head dimension $d$ is even, and split any vector $v \in \mathbb{R}^d$ into $d/2$ coordinate pairs $(v_{2j}, v_{2j+1})$ for $j = 0, 1, \dots, d/2 - 1$. Assign each plane a geometric angular frequency

$$\theta_j = b^{-2j/d},$$

with base $b = 10{,}000$ (or larger bases such as $500{,}000$ for long contexts). At sequence position $m \in \{0, 1, 2, \dots\}$, rotate plane $j$ by angle $m \theta_j$ via the $2 \times 2$ orthogonal matrix

$$R(\alpha) = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}, \qquad R_m = \operatorname{diag}\!\big(R(m\theta_0), R(m\theta_1), \dots, R(m\theta_{d/2-1})\big).$$

Two elementary identities of planar rotations now do all the work: $R(\alpha)^\top = R(-\alpha)$ (orthogonality) and $R(\alpha) R(\beta) = R(\alpha + \beta)$ (angle addition). Applying $R_m$ to a query vector $q$ at position $m$ and $R_n$ to a key vector $k$ at position $n$ gives an **exact algebraic identity**:

$$(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{-m} R_n k = q^\top R_{n-m} k.$$

Two properties follow immediately as theorems. First, $R_m$ is an **isometry**: $\|R_m q\|_2 = \|q\|_2$, so positional encoding never stretches or distorts vector norms. Second, the attention dot product depends **strictly on the relative displacement $n - m$**, never on the absolute indices $m$ and $n$ separately.

![Rotary Position Embedding (RoPE). Left (a): in each 2D coordinate plane, rotating query $q$ by $m\theta$ and key $k$ by $n\theta$ preserves vector lengths on the circle and shifts the angle between them by exactly $(n-m)\theta$. Right (b): averaging $\cos(\Delta \theta_j)$ across $d/2 = 32$ geometric frequencies ($d=64$, $b=10{,}000$) combines fast local oscillators ($j=0$) with slow long-range planes ($j=14$), yielding a multi-scale relative kernel that decays as relative distance $\Delta = n - m$ grows.](figures/fig1_rope_rotation.png){width=96%}

Figure 1 shows both sides of this construction. In any single 2D plane (panel a), shifting both tokens forward by the same offset leaves the green relative angle $(n-m)\theta + \Delta\phi$ unchanged, which is why the inner product is translation-invariant. Across all $d/2$ planes (panel b), fast-rotating planes ($j = 0$, period $2\pi \approx 6.3$ tokens) resolve adjacent word order while slow-rotating planes ($j = 14$ and higher) track paragraph-scale offsets; summing them produces the blue interference curve that peaks at $\Delta = 0$ and tapers with distance. Our verification script checks $50$ random position pairs $(m, n) \in [0, 2048]^2$ at $d = 64$ and confirms $|(R_m q)^\top (R_n k) - q^\top R_{n-m} k| \le 1.43 \times 10^{-13}$ and norm preservation to $8.88 \times 10^{-16}$.

# The transformer layer

A modern decoder-only LLM stacks $N_{\text{layer}}$ identical transformer blocks [Vas17]. Each block performs two operations on a shared vector sequence $X \in \mathbb{R}^{L \times d}$: **attention** (mixing information *across positions*) and a **feed-forward network** (transforming information *within each position*).

**Scaled dot-product attention.** From the input sequence $X$, three learned linear projections form queries $Q = X W_Q$, keys $K = X W_K$, and values $V = X W_V$, each in $\mathbb{R}^{L \times d_k}$. Attention computes weighted averages of the values:

$$\operatorname{Attn}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V,$$

where softmax is applied row by row. The **causal mask** $M \in \mathbb{R}^{L \times L}$ has $M_{ij} = 0$ for $j \le i$ and $M_{ij} = -\infty$ for $j > i$. Because $\exp(-\infty) = 0$, position $i$ can attend only to positions $1, \dots, i$, strictly enforcing the autoregressive chain rule of Section 1 during parallel training.

**Exact derivation of the $1/\sqrt{d_k}$ scaling.** Suppose the entries of $q, k \in \mathbb{R}^{d_k}$ are independent random variables with mean $0$ and variance $1$. Then $\mathbb{E}[q^\top k] = \sum_{r=1}^{d_k} \mathbb{E}[q_r]\mathbb{E}[k_r] = 0$, and because cross terms vanish by independence,

$$\operatorname{Var}(q^\top k) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}[q_r^2]\,\mathbb{E}[k_r^2] = d_k.$$

The typical magnitude of an unscaled dot product therefore grows as $\sqrt{d_k}$. Now look at the Jacobian of softmax $s = \operatorname{softmax}(z)$:

$$\frac{\partial s_i}{\partial z_j} = s_i(\delta_{ij} - s_j).$$

When logits have standard deviation $\sqrt{d_k} \gg 1$, one entry dominates the exponential, pushing $s$ into a corner of the simplex ($s_{\max} \to 1$, all other $s_i \to 0$). Every entry $s_i(\delta_{ij} - s_j)$ then collapses toward zero, killing gradients during training. Dividing by $\sqrt{d_k}$ restores exact unit variance:

$$\operatorname{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1,$$

independent of the head dimension $d_k$.

![Effect of $1/\sqrt{d_k}$ attention scaling. Left (a): empirical standard deviation of $q^\top k$ across $4{,}000$ Gaussian pairs climbs exactly along $\sqrt{d_k}$ (crimson), while dividing by $\sqrt{d_k}$ holds standard deviation flat at $1.0$ (navy). Right (b): normalized softmax entropy $H / \ln L$ over $L = 32$ keys collapses into the shaded vanishing-gradient regime without scaling, whereas scaled attention stays well-conditioned across all head widths.](figures/fig2_attention_variance.png){width=96%}

Figure 2 confirms this calculation numerically. In panel (a), unscaled dot products climb from standard deviation $2.8$ at $d_k = 8$ to $22.6$ at $d_k = 512$, tracking $\sqrt{d_k}$ exactly. In panel (b), unscaled softmax entropy drops from $0.49$ at $d_k = 8$ to $0.06$ at $d_k = 256$ (where the single largest weight already absorbs $91.1\%$ of the probability mass in our $10{,}000$-trial standard-library check), whereas $1/\sqrt{d_k}$ scaling keeps normalized entropy steady near $0.87$ ($H = 3.01$ out of $\ln 32 = 3.47$ nats, mean peak weight $0.167$).

**Multi-head and grouped-query attention.** Rather than running one attention map of width $d$, a transformer runs $h$ parallel heads of width $d_k = d/h$ with separate matrices $(W_Q^{(r)}, W_K^{(r)}, W_V^{(r)})$, concatenates their outputs, and mixes them with $W_O \in \mathbb{R}^{d \times d}$. This lets distinct heads specialize simultaneously in syntax, coreference or long-range copying. In modern inference-efficient models, **Grouped-Query Attention (GQA)** shares one key-value head across $g$ query heads, cutting the runtime KV-cache memory by a factor of $g$ with minimal quality loss.

**Residual stream, RMSNorm and SwiGLU.** Surrounding attention and the MLP are three stabilizing pieces:

1. **Residual connections** [He16] update the hidden state additively: $x^{(\ell+1)} = x^{(\ell)} + f_\ell(x^{(\ell)})$. By the chain rule, the Jacobian of one layer is $I + J_{f_\ell}$, giving gradients an unimpeded identity highway from the loss back to the earliest layers.
2. **RMSNorm** [ZS19] rescales each token vector by its root-mean-square norm before each sub-layer:
   $$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}} \odot \gamma,$$
   where $\gamma \in \mathbb{R}^d$ is a learned per-coordinate scale and $\varepsilon > 0$ prevents division by zero. Geometrically, RMSNorm projects activations onto a sphere of radius $\sqrt{d}$ (up to $\gamma$), bounding signal magnitude across depth without the mean-centering of LayerNorm.
3. **SwiGLU feed-forward block** [Sha20] applies a gated nonlinear transformation independently at each token position:
   $$\operatorname{SwiGLU}(x) = \big(\operatorname{SiLU}(x W_1) \odot (x W_3)\big) W_2, \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}.$$

Here the separation between proof and engineering is sharp. The $1/\sqrt{d_k}$ variance law, the causal mask, the identity term in the residual Jacobian and spherical normalization by RMSNorm are exact mathematics. Choosing pre-norm over post-norm, RMSNorm over LayerNorm, and SwiGLU over plain ReLU are **empirical engineering choices** supported by ablation studies rather than theorems.

# Pretraining: calculus, optimization and scaling

Pretraining adjusts all $P$ parameters $\theta$ to minimize the average next-token cross-entropy $\mathcal{L}(\theta)$ across trillions of tokens. Three mathematical ideas make this feasible at scale.

**Reverse-mode automatic differentiation (backpropagation).** Let the loss be a composition of $K$ differentiable maps $\mathcal{L} = f_K \circ f_{K-1} \circ \dots \circ f_1(\theta) \in \mathbb{R}$. Computing $\nabla_\theta \mathcal{L} \in \mathbb{R}^P$ by finite differences or forward-mode differentiation requires $O(P)$ forward passes, utterly impossible when $P = 10^{10}$. Reverse-mode automatic differentiation [Lin70, RHW86] applies the multivariable chain rule from the scalar output backward to the inputs via **vector-Jacobian products (VJPs)**:

$$g_{K} = 1, \qquad g_{k-1}^\top = g_k^\top J_{f_k}(a_{k-1}), \qquad \nabla_{\theta_k} \mathcal{L} = g_k^\top \frac{\partial f_k}{\partial \theta_k}.$$

Because the loss is a single scalar, every intermediate sensitivity $g_k$ is a vector (never a $P \times P$ matrix), and every linear layer $y = W x$ requires only two transposed matrix multiplications in the backward pass: $\frac{\partial \mathcal{L}}{\partial x} = W^\top g_y$ and $\frac{\partial \mathcal{L}}{\partial W} = g_y x^\top$. The exact gradient of all $P$ parameters therefore costs only about $2\times$ the arithmetic of a single forward pass, regardless of whether $P$ is a thousand or a trillion.

**Exact arithmetic of $C \approx 6 N D$.** For a dense transformer with $N$ non-embedding parameters processing one token, each parameter participates in one multiply-add ($2$ floating-point operations) during the forward pass, and two multiply-adds ($4$ FLOPs: one for input gradients, one for weight gradients) during backpropagation. Training on $D$ tokens therefore requires approximately

$$C \approx 6 N D \text{ FLOPs}$$

(ignoring the sub-leading $O(L^2 d)$ attention term at moderate context lengths). That factor of $6$ is elementary operation counting.

**From gradient descent to AdamW.** Plain stochastic gradient descent, $\theta_t = \theta_{t-1} - \eta g_t$, struggles on transformers because gradient scales vary by orders of magnitude across embeddings, attention heads and feed-forward weights. Adding **momentum** averages gradients exponentially across steps ($m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$). **Adam** [KB14] adds a second moment estimate $v_t$ to divide each coordinate by its running root-mean-square gradient, acting as a diagonal adaptive preconditioner. **AdamW** [LH17] fixes a subtle mathematical flaw in combining Adam with weight decay:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^{\odot 2},$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}.$$

Why decouple weight decay? Adding an $L_2$ penalty $\frac{\lambda}{2}\|\theta\|_2^2$ directly to the loss adds $\lambda \theta_{t-1}$ inside $g_t$, which Adam then divides by $\sqrt{\hat{v}_t}$: weights with large historical gradients barely decay, while quiet weights decay strongly. Decoupling $(1 - \eta \lambda)\theta_{t-1}$ restores uniform multiplicative shrinkage across every coordinate.

**Compute-optimal scaling laws.** How should a fixed compute budget $C = 6 N D$ be split between model size $N$ and training tokens $D$? Empirically, pretraining cross-entropy across orders of magnitude is well fit by a parametric power law [Kap20, Hof22]:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},$$

where $E$ is the irreducible entropy of natural language, $A N^{-\alpha}$ is the finite-capacity error, and $B D^{-\beta}$ is the finite-data error. Treating that empirical formula as given, **Lagrange multipliers** solve the constrained minimization of $L(N, D)$ subject to $6 N D = C$ exactly. Setting $\frac{\partial}{\partial N}(L + \mu(6 N D - C)) = 0$ and $\frac{\partial}{\partial D}(L + \mu(6 N D - C)) = 0$ gives the exact balance condition

$$\alpha A N^{-\alpha} = \beta B D^{-\beta}.$$

Substituting $D = C / (6 N)$ yields exact closed-form scaling exponents:

$$N_{\text{opt}}(C) \propto C^{\frac{\beta}{\alpha + \beta}}, \qquad D_{\text{opt}}(C) \propto C^{\frac{\alpha}{\alpha + \beta}}.$$

When $\alpha \approx \beta$, both model size and dataset size scale together as $C^{0.5}$, meaning one should double training tokens whenever one doubles model parameters.

![Compute-optimal scaling laws. Left (a): iso-FLOP loss curves $L(N, C/(6N))$ plotted using the Hoffmann et al. Approach 3 parameters ($E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$) across four compute budgets; red dots mark the exact Lagrange minima where $\alpha A N^{-\alpha} = \beta B D^{-\beta}$. Right (b): optimal allocation $N_{\mathrm{opt}}(C)$ and $D_{\mathrm{opt}}(C)$ on log-log axes, comparing the asymmetric Approach 3 fit ($C^{0.45}$ and $C^{0.55}$) against the symmetric equal-exponent rule $D = 20 N$ ($C^{0.50}$).](figures/fig3_scaling_laws.png){width=96%}

Figure 3 illustrates the clean boundary between exact calculus and empirical fitting. Given any $(\alpha, \beta, A, B)$, the Lagrange condition locates each U-shaped curve's minimum to machine precision (our verification script checks $|\alpha A N^{-\alpha} - \beta B D^{-\beta}| = 8.33 \times 10^{-17}$ at $C = 10^{23}$ FLOPs, where the published Approach 3 table gives $N_{\text{opt}} = 14.60$ billion and $D_{\text{opt}} = 1{,}141.7$ billion). Yet notice how sensitive the token-to-parameter ratio is to small differences in fitted exponents: Hoffmann et al.'s Approaches 1 and 2 yield nearly equal exponents ($\approx 0.50, 0.50$) and the well-known heuristic $D \approx 20 N$, whereas their Approach 3 table ($\alpha = 0.34, \beta = 0.28$) tilts progressively toward more tokens as compute grows. Moreover, modern labs intentionally train *past* the training-compute optimum ("over-training" smaller models on many trillions of tokens) whenever inference cost dominates lifetime compute.

# Post-training and preference alignment

A pretrained model predicts how internet text continues; it does not yet follow instructions reliably or decline harmful requests. Post-training steers the base distribution in two mathematically clean steps.

**Supervised Fine-Tuning (SFT).** Collect curated prompt-response pairs $(x, y)$ and train with the exact same next-token cross-entropy loss, multiplied by a binary mask $m_t \in \{0, 1\}$ that equals $0$ on prompt tokens and $1$ on assistant response tokens:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{t=1}^{L} m_t} \sum_{t=1}^{L} m_t \log p_\theta(x_t \mid x_{<t}).$$

SFT teaches format and style, but cross-entropy alone penalizes every wrong token equally and cannot express subtle pairwise rankings ("response A is clearer and safer than response B").

**Bradley-Terry preferences and KL-regularized optimization.** Given a prompt $x$ and two candidate completions $(y_w, y_l)$ where a human prefers $y_w \succ y_l$, the classical **Bradley-Terry model** [BT52] assumes preferences arise from a latent scalar reward $r^*(x, y)$ via the logistic sigmoid $\sigma(u) = (1 + e^{-u})^{-1}$:

$$P(y_w \succ y_l \mid x) = \sigma\!\big(r^*(x, y_w) - r^*(x, y_l)\big).$$

In Reinforcement Learning from Human Feedback (RLHF), one first fits a reward model $r_\phi$ by maximum likelihood on human comparisons, and then optimizes a language model policy $\pi$ to maximize expected reward while staying close (in KL divergence) to the SFT reference model $\pi_{\text{ref}}$:

$$\max_{\pi} \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta \, D_{\mathrm{KL}}\!\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big),$$

where $\beta > 0$ controls how strongly the model resists drifting from $\pi_{\text{ref}}$.

**Direct Preference Optimization (DPO): an exact closed-form reparameterization.** Rafailov et al. [Raf23] observed that this variational problem has an exact elementary solution. Define the tilted distribution and its partition function

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y'} \pi_{\text{ref}}(y' \mid x) \exp\!\left(\frac{1}{\beta} r(x, y')\right).$$

Rewriting the RLHF objective algebraically gives

$$\mathbb{E}_{y \sim \pi}[r(x, y)] - \beta \, D_{\mathrm{KL}}(\pi \,\|\, \pi_{\text{ref}}) = -\beta \, D_{\mathrm{KL}}(\pi \,\|\, \pi^*) + \beta \log Z(x).$$

Because $\beta \log Z(x)$ does not depend on $\pi$ and $D_{\mathrm{KL}}(\pi \,\|\, \pi^*) \ge 0$ by Gibbs' inequality (Section 2), the unique global maximizer is $\pi = \pi^*$ with maximum value $\beta \log Z(x)$. Now invert the definition of $\pi^*$ to express the reward directly in terms of the optimal policy:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x).$$

Normally $Z(x)$ is completely intractable because it sums over all possible text sequences $y'$. **The algebraic miracle of DPO is that Bradley-Terry depends only on the difference $r(x, y_w) - r(x, y_l)$, so $\beta \log Z(x)$ cancels identically:**

$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}.$$

Substituting a parametric policy $\pi_\theta$ into the negative log-likelihood of the Bradley-Terry model produces the **DPO loss**:

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right].$$

A separate reward model and an online reinforcement learning loop collapse into a single supervised binary cross-entropy loss over log-probability ratios. Our verification script checks this identity on a $12$-outcome discrete space ($\beta = 0.25$): the variational maximum matches $\beta \log Z(x)$ to $0.00$, every random simplex perturbation lowers the objective, and all $144$ pairwise Bradley-Terry probabilities match their DPO reparameterizations to $1.11 \times 10^{-16}$. What remains empirical is not the algebra, which is exact, but the modeling assumption that human preferences are transitive and that offline pairs suffice when $\pi_\theta$ shifts away from the dataset.

# Distillation, low-rank adaptation and quantization

Once a large model is trained, three compact mathematical tools make it cheaper to specialize and deploy.

**Knowledge distillation and the high-temperature limit.** Suppose we have a strong, expensive teacher model with logits $z^{(T)} \in \mathbb{R}^V$ and want to train a smaller student model with logits $z^{(S)} \in \mathbb{R}^V$. Training the student only on one-hot ground-truth tokens discards everything the teacher knows about *near-miss* alternatives (for example, that after "The capital of France is", "Paris" is highest, "Lyon" is plausible, and "banana" is absurd). Hinton, Vinyals and Dean [HVD15] soften both distributions using a **temperature** $T > 1$:

$$p_i^{(T)}(T) = \frac{\exp(z_i^{(T)} / T)}{\sum_{j=1}^{V} \exp(z_j^{(T)} / T)}, \qquad p_i^{(S)}(T) = \frac{\exp(z_i^{(S)} / T)}{\sum_{j=1}^{V} \exp(z_j^{(S)} / T)},$$

and minimize the rescaled KL divergence $L_T = T^2 D_{\mathrm{KL}}\!\big(p^{(T)}(T) \,\|\, p^{(S)}(T)\big)$. Differentiating with respect to student logit $z_i^{(S)}$ gives the exact gradient $\frac{\partial L_T}{\partial z_i^{(S)}} = T\big(p_i^{(S)}(T) - p_i^{(T)}(T)\big)$. When the logits are zero-centered ($\sum_j z_j = 0$) and $T \gg \|z\|_\infty$, expanding $\exp(z_i / T) = 1 + z_i / T + O(T^{-2})$ yields an **exact asymptotic theorem**:

$$\lim_{T \to \infty} \frac{\partial}{\partial z_i^{(S)}} \Big(T^2 D_{\mathrm{KL}}\!\big(p^{(T)}(T) \,\|\, p^{(S)}(T)\big)\Big) = \frac{1}{V}\!\left(z_i^{(S)} - z_i^{(T)}\right).$$

In the high-temperature limit, KL distillation becomes exact squared-error matching of the teacher's full logit vector, transferring the teacher's relational structure ("dark knowledge") across all $V - 1$ non-target tokens. At moderate temperatures ($T \approx 2$ to $5$), it retains that relational signal while suppressing noise in deeply negative logits. Our pure-Python script verifies this $O(1/T)$ convergence directly ($V = 8$): the maximum gradient discrepancy falls cleanly from $1.29 \times 10^{-1}$ at $T = 1$ to $1.92 \times 10^{-2}$ at $T = 10$, $1.86 \times 10^{-3}$ at $T = 100$, and $1.86 \times 10^{-4}$ at $T = 1000$.

**Low-Rank Adaptation (LoRA).** Fine-tuning all $P$ weights for each downstream task requires storing a separate full checkpoint per task. **LoRA** [Hu21] freezes each pretrained weight matrix $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and constrains the update $\Delta W$ to have rank at most $r \ll \min(d_{\text{out}}, d_{\text{in}})$:

$$W = W_0 + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r}, \quad A \in \mathbb{R}^{r \times d_{\text{in}}},$$

with $A$ initialized randomly and $B = 0$ so that $W = W_0$ identically at step zero. For $d_{\text{out}} = d_{\text{in}} = 4{,}096$ and $r = 16$, $B$ and $A$ hold only $2 \cdot 16 \cdot 4{,}096 = 131{,}072$ trainable entries instead of $16{,}777{,}216$ (a $128\times$ reduction). After training, the single matrix $W = W_0 + \frac{\alpha}{r} B A$ is added in place, introducing **zero extra inference latency**. That low-rank updates suffice for many adaptation tasks is an empirical discovery; the parameter reduction and exact merge are elementary matrix algebra.

**Affine and group-wise quantization (INT8 and INT4).** Serving a $70$-billion-parameter model in $16$-bit floating point requires $140$ GB of memory. **Symmetric uniform quantization** compresses a real weight block $w \in \mathbb{R}^g$ to $b$-bit signed integers in $\{-Q, \dots, Q\}$ where $Q = 2^{b-1} - 1$ ($Q = 127$ for INT8, $Q = 7$ for INT4):

$$s = \frac{\max_{1 \le i \le g} |w_i|}{Q}, \qquad q_i = \operatorname{clip}\!\big(\operatorname{round}(w_i / s), -Q, Q\big), \qquad \hat{w}_i = s \, q_i.$$

Two classical bounds govern the approximation error $e_i = \hat{w}_i - w_i$. First, because rounding moves any value by at most half a grid step, the **exact worst-case bound** $|e_i| \le s/2$ holds for every weight. Second, under the high-resolution uniform rounding-noise model $e_i \sim \operatorname{Unif}[-s/2, s/2]$, the mean squared quantization error is $\mathbb{E}[e_i^2] = s^2 / 12$. Halving $s$ by adding $1$ bit reduces noise variance by a factor of $4$, increasing the **Signal-to-Quantization-Noise Ratio (SQNR)** by exactly

$$10 \log_{10}(4) = 20 \log_{10}(2) \approx 6.02 \text{ dB per bit}.$$

Why, then, does naive per-tensor INT4 quantization degrade LLMs severely while **group-wise INT4** works remarkably well? Real transformer weight matrices exhibit rare large outliers. A single $10\sigma$ weight inside a $4{,}096$-element row forces the scale $s = \max |w_i| / 7$ to expand by nearly $3\times$, crushing all other $4{,}095$ normal weights into only two or three integer levels. Partitioning each row into small groups of $g = 64$ or $128$ weights with one FP16 scale per group (an overhead of only $16/g = 0.25$ bits per weight at $g = 64$) quarantines each outlier inside its own small block, restoring accurate resolution everywhere else.

![Knowledge distillation and weight quantization. Left (a): softmax probabilities over six candidate tokens across temperatures $T \in \{0.5, 1, 2, 5\}$; raising $T > 1$ lifts suppressed secondary tokens (t2 through t6) while preserving exact rank order, exposing the teacher's relational structure. Right (b): measured SQNR (dB) versus bit width on $4{,}096$ weights ($0.5\%$ outliers at $\pm 10\sigma$); per-tensor INT4 drops from $16.33$ dB (Gaussian) to $9.32$ dB under outliers, while group-wise quantization ($g = 64$) recovers $+4.41$ dB to $13.73$ dB, tracking the theoretical $6.02$ dB/bit slope.](figures/fig4_distillation_quantization.png){width=96%}

Figure 4 ties both compression ideas together. Panel (a) shows how raising temperature from $T = 0.5$ (nearly one-hot) to $T = 2$ or $5$ spreads probability smoothly across runner-up tokens without changing their ordering, transferring rich supervision per token. Panel (b) demonstrates the exact outlier effect measured by `code/verify_identities.py`: on $4{,}096$ standard Gaussian weights, per-tensor SQNR climbs from $16.33$ dB at INT4 to $41.57$ dB at INT8 ($6.31$ dB/bit, close to the $6.02$ dB/bit asymptotic law). Injecting just $0.5\%$ outliers ($\pm 10\sigma$) slashes per-tensor INT4 SQNR to $9.32$ dB, whereas splitting into groups of $g = 64$ recovers $+4.41$ dB to $13.73$ dB while holding $|\hat{w}_i - w_i| \le s/2$ on every weight.

# The complete minimal mathematical inventory

Putting every chapter side by side reveals a striking fact: the entire mathematical foundation of modern LLM AI fits inside eight standard undergraduate topics, with zero exotic mathematics required.

| # | Classical mathematics | Exact role in an LLM | Exact theorem or empirical? |
|:-:|:----------------------|:---------------------|:----------------------------|
| 1 | Discrete probability & chain rule | Autoregressive factorization $\prod_t p_\theta(x_t \mid x_{<t})$ | Exact identity |
| 2 | Information theory (entropy, KL) | Cross-entropy loss, Gibbs' inequality, perplexity, coding | Exact theorems; corpus filters empirical |
| 3 | Greedy dictionary coding | UTF-8 Byte-Pair Encoding (BPE) | Lossless exact; merge count $V$ empirical |
| 4 | Linear algebra & inner products | Embeddings, multi-head attention, MLP, LoRA $W_0 + BA$ | Algebra exact; architecture & rank $r$ empirical |
| 5 | Planar rotations $SO(2)$ | RoPE: $R_m^\top R_n = R_{n-m}$, norm isometry | Exact theorem; base $b$ empirical |
| 6 | Multivariable calculus & chain rule | Reverse-mode autodiff (VJPs), $6ND$ FLOPs, softmax Jacobian | Exact calculus; $1/\sqrt{d_k}$ variance exact |
| 7 | Constrained & variational optimization | AdamW, Chinchilla Lagrange optimum, DPO partition cancellation | Derivations exact; exponents & $\beta$ empirical |
| 8 | Finite-precision rounding bounds | Symmetric & group-wise INT4/INT8 ($|e_i| \le s/2$, $6.02$ dB/bit) | Bounds exact; group size $g$ empirical |

Table: The complete minimal mathematical inventory of a modern Large Language Model. Every mechanism in Sections 1 through 8 reduces to one of these eight undergraduate ingredients.

**What remains empirical rather than proved.** A complete account of LLMs must state clearly what current mathematics **does not prove**:

- **Generalization in overparameterized non-convex optimization.** No general theorem explains why stochastic gradient descent with AdamW on a non-convex loss with billions of parameters finds low-loss basins that generalize to unseen text instead of overfitting.
- **Why transformers and their specific blocks win at scale.** Pre-norm RMSNorm, SwiGLU gating, grouped-query ratios and specific RoPE frequency bases are chosen by empirical ablation, not derived from first principles.
- **Origin of the scaling exponents.** Lagrange multipliers derive $N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}$ *given* $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$, but why human language obeys a power law with $\alpha \approx 0.34, \beta \approx 0.28$ remains an empirical observation with only partial theoretical models.
- **Emergence of complex behaviors.** Why minimizing next-token cross-entropy yields in-context learning, multi-step arithmetic, translation and program synthesis at large scale is actively studied empirically and mechanistically, not yet deduced as a theorem.
- **Human preference geometry.** DPO's cancellation of $\log Z(x)$ is exact under Bradley-Terry, but real human preferences can be intransitive, context-dependent and noisy, and offline alignment can degrade when a model moves far outside its training distribution.

**Verification of numerical claims.** Every numerical value quoted in this text is reproduced by a single self-contained script, `code/verify_identities.py`, written in pure Python with zero third-party packages and a fixed random seed. Running `python3 code/verify_identities.py` verifies all seven checks in under two seconds: RoPE exactness ($1.43 \times 10^{-13}$) and isometry ($8.88 \times 10^{-16}$); attention variance scaling ($\operatorname{Var} \approx 1.00$ across $d_k \in \{16, 64, 256\}$) and unscaled softmax collapse; lossless BPE compression ($999$ bytes to $479$ tokens); high-temperature distillation $O(1/T)$ convergence ($1.86 \times 10^{-4}$ at $T = 1000$); DPO variational optimality and exact Bradley-Terry equivalence ($1.11 \times 10^{-16}$); INT4/INT8 quantization error bounds and group-wise outlier recovery ($+4.41$ dB); and the Chinchilla Lagrange balance condition ($8.33 \times 10^{-17}$).

# What this text does not do

It does not prove anything new. Every mathematical result, architecture component, optimization rule and scaling law is the work of the authors credited in the references. We have assembled them in one minimal order to show how compact the underlying mathematics truly is.

It does not cover distributed systems engineering (tensor parallelism, pipeline parallelism, FlashAttention hardware tiling or speculative decoding), which is essential to train and serve frontier models efficiently but adds no new mathematical principle to the function the model computes. Nor does it claim that mathematics alone explains intelligence: it draws the exact line where proved identities end and empirical science begins.

# Use of AI {-}

Gemini (Google) was used in December 2026, under the author's direction, for drafting, figures and checks.

# References {-}

The works are listed in the alphabetical order of their citation labels. Where a permanent identifier (DOI or arXiv identifier) exists, it is included.

[BT52] R. A. Bradley, M. E. Terry, *Rank analysis of incomplete block designs: I. The method of paired comparisons*, Biometrika **39** (1952) 324, [doi:10.1093/biomet/39.3-4.324](https://doi.org/10.1093/biomet/39.3-4.324).

[Gag94] P. Gage, *A new algorithm for data compression*, The C Users Journal **12**(2) (1994) 23.

[He16] K. He, X. Zhang, S. Ren, J. Sun, *Deep residual learning for image recognition*, Proc. IEEE CVPR (2016) 770, [arXiv:1512.03385](https://arxiv.org/abs/1512.03385), [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).

[Hof22] J. Hoffmann et al., *Training compute-optimal large language models*, Adv. Neural Inf. Process. Syst. **35** (2022) 30016, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556).

[Hu21] E. J. Hu et al., *LoRA: Low-rank adaptation of large language models*, ICLR (2022), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

[HVD15] G. Hinton, O. Vinyals, J. Dean, *Distilling the knowledge in a neural network*, NIPS Deep Learning Workshop (2015), [arXiv:1503.02531](https://arxiv.org/abs/1503.02531).

[Kap20] J. Kaplan et al., *Scaling laws for neural language models*, 2020, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361).

[KB14] D. P. Kingma, J. Ba, *Adam: A method for stochastic optimization*, ICLR (2015), [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).

[Lee22] K. Lee et al., *Deduplicating training data makes language models better*, Proc. ACL (2022) 8424, [arXiv:2107.06499](https://arxiv.org/abs/2107.06499).

[LH17] I. Loshchilov, F. Hutter, *Decoupled weight decay regularization*, ICLR (2019), [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

[Lin70] S. Linnainmaa, *Taylor expansion of the accumulated rounding error*, BIT Numerical Mathematics **16** (1976) 146 (from 1970 Master's thesis, University of Helsinki), [doi:10.1007/BF01931367](https://doi.org/10.1007/BF01931367).

[Raf23] R. Rafailov et al., *Direct Preference Optimization: Your language model is secretly a reward model*, Adv. Neural Inf. Process. Syst. **36** (2023) 53728, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).

[RHW86] D. E. Rumelhart, G. E. Hinton, R. J. Williams, *Learning representations by back-propagating errors*, Nature **323** (1986) 533, [doi:10.1038/323533a0](https://doi.org/10.1038/323533a0).

[Sen16] R. Sennrich, B. Haddow, A. Birch, *Neural machine translation of rare words with subword units*, Proc. ACL (2016) 1715, [arXiv:1508.07909](https://arxiv.org/abs/1508.07909).

[Sha48] C. E. Shannon, *A mathematical theory of communication*, Bell System Technical Journal **27** (1948) 379 and 623, [doi:10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x).

[Sha20] N. Shazeer, *GLU variants improve transformer*, 2020, [arXiv:2002.05202](https://arxiv.org/abs/2002.05202).

[Su21] J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu, *RoFormer: Enhanced transformer with rotary position embedding*, Neurocomputing **568** (2024) 127063, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864).

[Vas17] A. Vaswani et al., *Attention is all you need*, Adv. Neural Inf. Process. Syst. **30** (2017) 5998, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

[ZS19] B. Zhang, R. Sennrich, *Root mean square layer normalization*, Adv. Neural Inf. Process. Syst. **32** (2019) 12381, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467).
