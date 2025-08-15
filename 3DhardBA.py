S1tot = 700

N_S1 = len(S1_values)
N_E = len(E_values)

E1_grid, E2_grid, E3_grid = np.meshgrid(E_values, E_values, E_values, indexing='ij')

# Liste des couples (S1A, S1B) valides
valid_pairs = []
for i, s1a in enumerate(S1_values):
    for j, s1b in enumerate(S1_values):
        s1c = S1tot - s1a - s1b
        if 0 <= s1c <= max(S1_values):
            valid_pairs.append((s1a, s1b, s1c))

# Nombre de paires valides
N_valid = len(valid_pairs)

# Canal effectif P(EA, EB, EC | S1A, S1B)
P_gc = np.zeros((N_E**3, N_valid))

# Construction du canal
for idx, (s1a, s1b, s1c) in enumerate(valid_pairs):
    mu1 = ERK(s1a, args)
    mu2 = ERK(s1b, args)
    mu3 = ERK(s1c, args)
    
    sigma1 = sigma(s1a, args)
    sigma2 = sigma(s1b, args)
    sigma3 = sigma(s1c, args)

    P_e1 = norm.pdf(E_values, loc=mu1, scale=sigma1)
    P_e2 = norm.pdf(E_values, loc=mu2, scale=sigma2)
    P_e3 = norm.pdf(E_values, loc=mu3, scale=sigma3)

    P_e1e2e3 = np.einsum('i,j,k->ijk', P_e1, P_e2, P_e3)
    P_gc[:, idx] = P_e1e2e3.ravel()

# Sécurisation et normalisation
P_gc = np.clip(P_gc, 1e-300, 1)
P_gc /= P_gc.sum(axis=0, keepdims=True)

# Blahut-Arimoto
P_c, I = BA(P_gc, n_iter=20)

# Conversion en matrice pour affichage : P_c(s1a, s1b)
P_opt = np.zeros((N_S1, N_S1))
for prob, (s1a, s1b, s1c) in zip(P_c, valid_pairs):
    index_S1 = {val: idx for idx, val in enumerate(S1_values)}
    idx_a = index_S1[s1a]
    idx_b = index_S1[s1b]
    P_opt[idx_a, idx_b] = prob
    
    
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection='3d')

S1A_grid, S1B_grid = np.meshgrid(S1_values, S1_values, indexing='ij')

ax.plot_surface(S1A_grid, S1B_grid, P_opt, cmap='viridis')
ax.set_xlabel('S1A')
ax.set_ylabel('S1B')
ax.set_zlabel('P*(S1A, S1B)')
ax.set_title('Distribution optimale en 3D')
plt.tight_layout()
plt.show()

# Tracé
plt.figure(figsize=(6, 5))
plt.imshow(P_opt.T, origin='lower', extent=(S1_values[0], S1_values[-1], S1_values[0], S1_values[-1]),
           aspect='auto', cmap='hot')
plt.colorbar(label="P*(S1A, S1B)")
plt.xlabel("S1A")
plt.ylabel("S1B")
plt.title("Distribution optimale sous contrainte S1A + S1B + S1C = S1tot")
plt.tight_layout()
plt.show()




import numpy as np
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt


indexes=np.where(S1_values<=S1tot+100)
# Grille S1
S1A_vals, S1B_vals = np.meshgrid(S1_values[indexes], S1_values[indexes], indexing='ij')  # shape (N_S1, N_S1)
P_c_flat = P_opt[indexes].flatten()
S1A_flat = S1A_vals.flatten()
S1B_flat = S1B_vals.flatten()

# Données pondérées
samples = np.vstack([S1A_flat, S1B_flat])  # shape (2, N)

# Estimation KDE pondérée
kde = gaussian_kde(samples, weights=P_c_flat)
kde.set_bandwidth(bw_method=.35)

# Grille fine pour évaluer la densité
grid_size = 100
x_grid = np.linspace(S1_values[indexes].min(), S1_values[indexes].max(), grid_size)
y_grid = np.linspace(S1_values[indexes].min(), S1_values[indexes].max(), grid_size)
X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
eval_points = np.vstack([X_grid.ravel(), Y_grid.ravel()])

# Densité estimée
Z = kde(eval_points).reshape(grid_size, grid_size)

# Tracé 2D
plt.figure(figsize=(6, 5))
plt.contourf(X_grid, Y_grid, Z, levels=50, cmap='viridis')
plt.colorbar(label="Estimated density")
plt.xlabel("S1 (cell A)")
plt.ylabel("S1 (cell B)")
plt.title("Densité estimée (KDE) à partir de $P_c$")
plt.show()

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X_grid, Y_grid, Z, cmap='viridis', edgecolor='none', alpha=0.9)
ax.set_xlabel("$S_1^A (\mu m^2)$")
ax.set_ylabel("$S_1^B (\mu m^2)$")
ax.set_zlabel("$P^*(S_1^A, S_1^B)$")

ax.view_init(elev=30, azim=135)  # Ajuste la vue

plt.show()

# bw_method=.35