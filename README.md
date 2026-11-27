# Geometry of Data and Machine Learning — Laboratory Repository

**Course:** Géométrie des Données et Apprentissage Machine (MINES Paris – PSL)

This repository contains the complete set of laboratory notebooks and experiments investigating how geometric structure in high-dimensional data enables representation learning, graph-based inference, message-passing neural networks, and generative modeling.

---

## Narrative Overview

Across the four modules, the labs follow a continuous progression from raw Euclidean geometry to deep generative models:

1. **Why naive high-dimensional geometry fails—and why real data survives (Module 1):** We first prove empirically that uniformly distributed points in $[0, 1]^d$ suffer from distance concentration, rendering Euclidean nearest neighbors uninformative. Moving to real data (MNIST) and synthetic manifolds (Swiss Roll), we show that data concentrates near low-dimensional manifolds, and we evaluate linear (PCA) versus nonlinear (Isomap, Diffusion Maps, t-SNE) embeddings under noise, non-uniform sampling, and non-convexity.
2. **From manifolds to graphs and diffusion (Module 2):** Because only local distances are reliable in high dimensions, we represent data as weighted neighborhood graphs ($k$-NN and $\varepsilon$-graphs) and study their Graph Laplacian $L = D - W$. We connect the Laplacian spectrum, heat diffusion ($e^{-tL}$), random walks ($P^t$), Cheeger's bottleneck inequality, semi-supervised label propagation (Harmonic Extension and Poisson Learning), and Random Walker image segmentation.
3. **Making graph filters learnable—and their theoretical limits (Module 3):** Extending fixed graph diffusion to learnable Graph Neural Networks, we verify permutation equivariance and the spectral filter $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$, benchmark MLP, GCN, and GAT on Cora, and demonstrate two fundamental limitations: over-smoothing in deep GCNs and the 1-Weisfeiler–Leman (1-WL) expressivity bound.
4. **Learning and sampling the data distribution (Module 5):** Finally, we model the underlying data manifold directly using four generative paradigms—VAEs, GANs, Normalizing Flows (RealNVP), and Denoising Diffusion Probabilistic Models (DDPM / DDIM)—contrasting sample quality, mode coverage, sampling cost, and likelihood tractability.

---

## Summary of Laboratories and Key Findings

### Module 1 — High-Dimensional Geometry and Manifold Learning

| Lab | Focus | Implemented Methods & Core Findings |
| :--- | :--- | :--- |
| [TP0: Distance Concentration](TP0_Lecture_1_concentration_structure.ipynb) | Curse of dimensionality in $[0, 1]^d$ | Simulated $n=1000$ uniform points for $d \in [1, 1000]$. Verified $\mathbb{E}[S_d] = d/6$ and $\text{Var}(S_d) = 7d/180$; observed that absolute $\text{std}(D_d) \approx 0.24$ remains constant while $\text{std}/\text{mean}$ decays as $O(d^{-1/2})$ and relative contrast vanishes. |
| [TP1: MNIST Structure](TP1_Lecture_1_MNIST_structure.ipynb) | Dimensionality reduction & intrinsic dimension | Subsampled $5000$ MNIST images in $\mathbb{R}^{784}$. Evaluated PCA, Isomap, Diffusion Maps, and t-SNE using 2D 5-NN cross-validation accuracy and `trustworthiness`. Estimated MNIST's intrinsic dimension via Levina–Bickel MLE ($\approx 10\text{–}14$ globally, lower for simpler digits). |
| [TP2: Swiss Roll](TP2_Lecture_1_SwissRoll_structure.ipynb) | Nonlinear manifold unrolling | Compared PCA, Isomap, and Diffusion Maps on 3D Swiss Roll ($n=1500$) via Spearman correlation with intrinsic $(t, h)$. PCA collapses layers; Isomap unrolls cleanly at $k \approx 12$ but short-circuits at large $k$; Diffusion Maps encodes $t$ in leading harmonics before capturing $h$ in higher modes. |
| [TP3: Parameter Robustness](TP3_Lecture_1_parametres_structure.ipynb) | Sensitivity, noise & non-convexity | Quantified graph connectivity and short-circuits in Isomap ($k \in \{4,\dots,80\}$), $\alpha$-normalization ($\alpha \in \{0, 0.5, 1\}$) for density-invariant Diffusion Maps on non-uniform sampling, t-SNE perplexity/learning rate trade-offs, and Procrustes disparity under Gaussian noise ($\sigma \in [0, 1.5]$) and non-convex rectangular holes. |

*Distance concentration in $[0,1]^d$ (TP0) and t-SNE 2D projection of MNIST (TP1):*

![Distance concentration in high dimensions](figures/tp0_distance_concentration.png)

![t-SNE 2D projection of MNIST](figures/tp1_mnist_tsne.png)

*Isomap unrolling of the Swiss Roll (TP2) and Procrustes distortion on a non-convex perforated Swiss Roll (TP3):*

![Isomap unrolling of the Swiss Roll](figures/tp2_swissroll_isomap.png)

![Procrustes distortion on perforated Swiss Roll](figures/tp3_swissroll_hole_procrustes.png)

---

### Module 2 — Graphs, Spectral Analysis, and Diffusion

| Lab | Focus | Implemented Methods & Core Findings |
| :--- | :--- | :--- |
| [TP2: Graphs & Diffusion](TP_Lecture_2_Graphes_Diffusion_structure.ipynb) | Laplacians, diffusion, semi-supervised learning & segmentation | Built symmetrized $k$-NN and $\varepsilon$-graphs; verified $L\mathbf{1}=0$, Dirichlet energy $f^\top L f$, and $L_{\text{sym}}$ spectrum in $[0, 2]$. Demonstrated Fiedler-vector spectral clustering, Cheeger's inequality ($\lambda_1/2 \le h \le \sqrt{2\lambda_1}$), heat conservation via `expm(-t*L)`, and diffusion distance amplification across bottlenecks. Benchmarked Harmonic Extension vs. Poisson Learning on `load_digits` (Poisson excels at 1 label/class) and implemented Random Walker 4-connected image segmentation. |
| [Demo: $k$-NN vs. $\varepsilon$-Graph](graphe_knn_epsilon.ipynb) | Density adaptation & label propagation | Contrasted $k$-NN and $\varepsilon$-graphs on clusters of unequal density, and demonstrated why Gaussian-weighted Harmonic Extension (100% accuracy) avoids the boundary leakage of greedy majority voting (96.9%). |

![Comparison of k-NN and epsilon graphs on clusters of uneven density](graphe_knn_epsilon.png)

![Comparison of iterated majority vote and harmonic extension for label propagation](labels_propagation_knn.png)

*Random Walker 4-connected image segmentation vs. pixel-wise thresholding under Gaussian noise:*

![Random Walker image segmentation](figures/tp2_random_walker_segmentation.png)

---

### Module 3 — Graph Neural Networks and Expressivity

| Lab | Focus | Implemented Methods & Core Findings |
| :--- | :--- | :--- |
| [TP3: GNN & Message Passing](TP_Lecture_3_GNN_message_passing.ipynb) | Message passing, Cora, over-smoothing & 1-WL | Verified hand-coded message passing convergence to the degree-weighted stationary mean, permutation equivariance ($f(PAP^\top, PX) = P f(A, X)$), and exact equivalence between manual $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2} X W^\top + b$ and `GCNConv` ($\lambda(\hat{A}) \in (-1, 1]$). Compared MLP, 2-layer GCN, and 8-head GAT on Cora (homophily drives strong GNN gains over MLP). Demonstrated over-smoothing on Cora's largest connected component ($\hat{A}^k X$ dispersion $\to 0$; accuracy drops from $80.5\%$ at depth 2 to $19.8\%$ at depth 32) and the 1-WL limit (`GINConv` fails to separate $C_3 \cup C_3$ from $C_6$ with constant features, resolved by triangle-count features). |

*Over-smoothing of $\hat{A}^k X$ row directions and resulting GCN test accuracy collapse on Cora:*

![Over-smoothing and GCN accuracy vs depth on Cora](figures/tp3_gnn_oversmoothing.png)

---

### Module 5 — Generative Models

| Lab | Focus | Implemented Methods & Core Findings |
| :--- | :--- | :--- |
| [TP5: Generative Models](TP_Lecture_5_Generative_Models.ipynb) | VAE, GAN, Normalizing Flows & DDPM | Implemented a 2D-latent MLP VAE (ELBO, reparameterization trick, latent grid decoding), an MLP GAN in $[-1, 1]$ with non-saturating generator loss, an 8-layer alternating RealNVP Normalizing Flow on standardized `make_moons` (invertibility error $\sim 10^{-6}$, exact log-density), and a convolutional U-Net DDPM ($T=1000$, MSE training) compared against 50-step deterministic DDIM sampling and Tweedie denoiser $\hat{x}_0$ reconstructions across noise levels. |

*Decoded 2D VAE latent grid and RealNVP Normalizing Flow density estimation on `make_moons`:*

![VAE decoded 2D latent grid](figures/tp5_vae_latent_grid.png)

![RealNVP learned density and samples on make_moons](figures/tp5_realnvp_moons.png)

*DDPM 1000-step samples and Tweedie one-step denoiser $\hat{x}_0$ across noise levels $t \in \{50, 200, 500, 800\}$:*

![DDPM 1000-step samples](figures/tp5_ddpm_samples.png)

![Tweedie denoiser across noise levels](figures/tp5_tweedie_denoiser.png)

---

## Environment and Reproducibility

```bash
git clone https://github.com/rares8283682/psl_week_labs.git
cd psl_week_labs
pip install numpy scipy matplotlib scikit-learn networkx torch torch_geometric
```

All notebooks can be executed sequentially in JupyterLab or VS Code. Downloaded benchmark datasets (such as MNIST and Cora) are cached in `data/` and excluded via `.gitignore`.
