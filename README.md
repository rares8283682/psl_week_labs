# 📐 Geometry of Data & Machine Learning — PSL Week Labs

A collection of hands-on Jupyter notebooks for **Géométrie des Données et Apprentissage Machine** (*MINES Paris – PSL*), exploring how geometry, graphs, message passing, and generative models work from first principles up to real datasets.

---

## 🗂️ Lab Index

| Module | Topic | Notebooks | Key Takeaways |
| :--- | :--- | :--- | :--- |
| **1** | **High-Dimensional Geometry & Manifolds** | [TP0: Concentration](TP0_Lecture_1_concentration_structure.ipynb)<br>[TP1: MNIST](TP1_Lecture_1_MNIST_structure.ipynb)<br>[TP2: Swiss Roll](TP2_Lecture_1_SwissRoll_structure.ipynb)<br>[TP3: Robustness](TP3_Lecture_1_parametres_structure.ipynb) | Uniform distances concentrate as $O(1/\sqrt{d})$, yet MNIST has intrinsic dimension $\approx 12$. Compare PCA, Isomap, Diffusion Maps ($\alpha$-normalization), and t-SNE under noise, holes, and varying $k$. |
| **2** | **Graphs & Diffusion on Data** | [TP2: Graphs & Diffusion](TP_Lecture_2_Graphes_Diffusion_structure.ipynb)<br>[Demo: $k$-NN vs. $\varepsilon$](graphe_knn_epsilon.ipynb) | Build $k$-NN & $\varepsilon$-graphs, verify $L\mathbf{1}=0$ & Cheeger's inequality, simulate the heat kernel $e^{-tL}$, compare Harmonic Extension vs. Poisson Learning, and segment images via Random Walker. |
| **3** | **Graph Neural Networks** | [TP3: GNN & Message Passing](TP_Lecture_3_GNN_message_passing.ipynb) | Hand-coded message passing & permutation equivariance, manual `GCNConv` verification, MLP vs. GCN vs. GAT on Cora, over-smoothing up to 32 layers, and 1-WL expressivity limits (`GINConv` on $C_3 \cup C_3$ vs. $C_6$). |
| **5** | **Generative Models** | [TP5: VAE, GAN, Flows, DDPM](TP_Lecture_5_Generative_Models.ipynb) | Train a 2D-latent VAE, non-saturating GAN, invertible RealNVP Normalizing Flow on `make_moons`, and a U-Net DDPM / 50-step DDIM + Tweedie denoiser on MNIST. |

---

## 👀 Visual Highlights from Module 2

### $k$-NN vs. $\varepsilon$-Graph on Uneven Densities
*The $k$-NN graph adapts naturally to both sparse and dense regions, whereas a fixed-radius $\varepsilon$-graph over-connects dense clusters and risks isolating outer points.*

![k-NN vs epsilon graph](graphe_knn_epsilon.png)

### Label Propagation: Majority Vote vs. Harmonic Extension
*Greedy majority voting leaks across the bottleneck bridge (96.9%), while Harmonic Extension on the Gaussian-weighted graph respects the cluster geometry (100%).*

![Label propagation comparison](labels_propagation_knn.png)

---

## 🚀 Running Locally

```bash
git clone https://github.com/rares8283682/psl_week_labs.git
cd psl_week_labs
pip install numpy scipy matplotlib scikit-learn networkx torch torch_geometric
```

Open any `.ipynb` file in VS Code or JupyterLab and run all cells (`data/` is excluded from git and will be downloaded automatically on first run).
