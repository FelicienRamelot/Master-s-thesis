SIGM1=[0.03990280182470697, 0.04069522552111683, 0.049179046342911995, 0.058755617042050276, 0.0625122646035311, 0.0809321748184847, 0.08876917831022955, 0.099151181370928, 0.10989784911397427, 0.12736758538810475, 0.1366968140104248, 0.15530288350799887, 0.1699750923249996, 0.1809896793681673, 0.22680429276291178, 0.2757060167031969, 0.3320327925711056, 0.4142899459943629, 0.5205062142987386, 0.657413112311155, 0.823482327713285, 1.0384381155556823, 1.3290766822466602, 1.7239127999944588, 2.190251962809265, 2.8231204923103395, 3.64931986505645, 4.754247146341318, 6.159421521975576, 8.023737730521386]

S1_values1=np.logspace(-1,np.log10(200),30)
S1_values2=np.linspace(201,3000,500)

S1_values = np.concatenate((S1_values1,S1_values2))

SIGM2=sigma(S1_values2,args)
SIGM=np.concatenate((SIGM1,SIGM2))
SIGMA, SIGMB = np.meshgrid(SIGM, SIGM, indexing='ij')


S1_values = np.linspace(.1,3000,200)
S1A, S1B = np.meshgrid(S1_values, S1_values, indexing='ij')
SIGMA=sigma(S1A,args)
SIGMB=sigma(S1B,args)


S1A, S1B = np.meshgrid(S1_values, S1_values)

# Calcul de la distribution optimale (sans contrainte)


def maxInfo(S1A, S1B, args): 
    S1A_grid, S1B_grid = np.meshgrid(S1A, S1B, indexing='ij')
    
    sigmA = SIGMA
    dErkA = dERK(S1A_grid, args=args)
    sigmB = SIGMB
    dErkB = dERK(S1B_grid, args=args)
    
    P = (np.abs(dErkA) / sigmA)* (np.abs(dErkB) / sigmB)/(2*np.pi*np.e)

    
    Z = np.trapz(np.trapz(P, S1B, axis=1), S1A, axis=0)
    P_normalized = P / Z
    I = np.log2(Z)
    
    return I, P_normalized


I, P = maxInfo(S1_values, S1_values, args=args)


# Tracé
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(S1A, S1B, P, cmap=cm.viridis)
ax.set_xlabel("$S_1^A$")
ax.set_ylabel("$S_1^B$")
ax.set_zlabel(r"$P^*(S_1^A, S_1^B)$")
plt.show()



N_E = len(E_values)
S1A_grid, S1B_grid = np.meshgrid(S1_values, S1_values, indexing='ij')
E1_grid, E2_grid = np.meshgrid(E_values, E_values, indexing='ij')

P_es_2D = np.zeros((N_E, N_E, N_S1, N_S1))

S1A_grid, S1B_grid = np.meshgrid(S1_values, S1_values, indexing='ij')
mu1 = ERK(S1A_grid, args=args)
mu2 = ERK(S1B_grid, args=args)
sigma1 = sigma(S1A_grid, args=args)
sigma2 = sigma(S1B_grid, args=args)

mu1_flat = mu1.ravel()            # shape (N_S1**2,)
mu2_flat = mu2.ravel()
sigma1_flat = sigma1.ravel()
sigma2_flat = sigma2.ravel()

P_e1_all = norm.pdf(E1_grid[..., None], loc=mu1_flat, scale=sigma1_flat)  # shape (N_E, N_E, N_S1**2)
P_e2_all = norm.pdf(E2_grid[..., None], loc=mu2_flat, scale=sigma2_flat)

P_joint = P_e1_all * P_e2_all    # shape (N_E, N_E, N_S1**2)

P_gc = P_joint.reshape(N_E**2, N_S1**2)
P_gc = np.clip(P_gc, 1e-300, 1)
P_gc /= P_gc.sum(axis=0, keepdims=True)

P_c, I = BA(P_gc, n_iter=20, epsilon=0.01)

P_c_matrix = P_c.reshape(N_S1, N_S1)
S1A, S1B = np.meshgrid(S1_values, S1_values)


from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(S1A, S1B, P_c_matrix, cmap=cm.viridis)
ax.set_xlabel("S1 (Surface 1)")
ax.set_ylabel("S2 (Surface 2)")
ax.set_zlabel("P(S1, S2)")
plt.title("Distribution optimale sans contrainte (BA)")
plt.show()



import numpy as np
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt

# Grille S1
S1A_vals, S1B_vals = np.meshgrid(S1_values, S1_values, indexing='ij')  # shape (N_S1, N_S1)
P_c_flat = P_c_matrix.flatten()
S1A_flat = S1A_vals.flatten()
S1B_flat = S1B_vals.flatten()

# Données pondérées
samples = np.vstack([S1A_flat, S1B_flat])  # shape (2, N)

# Estimation KDE pondérée
kde = gaussian_kde(samples, weights=P_c_flat)
kde.set_bandwidth(bw_method=.35)

# Grille fine pour évaluer la densité
grid_size = 100
x_grid = np.linspace(S1_values.min(), S1_values.max(), grid_size)
y_grid = np.linspace(S1_values.min(), S1_values.max(), grid_size)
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
ax.plot_surface(X_grid, Y_grid, Z, cmap=cm.viridis)
ax.set_xlabel("$S_1^A (\mu m^2)$")
ax.set_ylabel("$S_1^B (\mu m^2)$")
ax.set_zlabel("$P^*(S_1^A, S_1^B)$")
plt.show()




import numpy as np

def maxInfo_constrained(S1_values, args, S1_tot_target):
    # Grilles S1A et S1B
    S1A, S1B = np.meshgrid(S1_values, S1_values, indexing='ij')
    
    # Sigmas et dérivées
    sigmA = sigma(S1A, args)
    sigmB = sigma(S1B, args)
    dErkA = dERK(S1A, args=args)
    dErkB = dERK(S1B, args=args)
    
    # Fonction pour calculer P*(Gamma)
    def compute_P_gamma(Gamma):
        P_A = (np.abs(dErkA) / sigmA) * 2**(-Gamma * S1A)
        Z_A = np.trapz(P_A[:,0], S1_values)  # normalisation A
        P_A /= Z_A
        
        P_B = (np.abs(dErkB) / sigmB) * 2**(-Gamma * S1B)
        Z_B = np.trapz(P_B[0,:], S1_values)  # normalisation B
        P_B /= Z_B
        
        # P_total factorisé
        P_total = np.outer(P_A[:,0], P_B[0,:])
        return P_total, P_A, P_B
    
    # Fonction qui donne <S1A>+<S1B> pour un Gamma
    def mean_S1_sum(Gamma):
        P_total, P_A, P_B = compute_P_gamma(Gamma)
        mean_A = np.trapz(P_A[:,0] * S1_values, S1_values)
        mean_B = np.trapz(P_B[0,:] * S1_values, S1_values)
        return mean_A + mean_B
    
    # Recherche Gamma par bissection
    Gamma_low, Gamma_high = -1e-2, 1e2
    tol = 1e-5
    for _ in range(100):
        Gamma_mid = 0.5 * (Gamma_low + Gamma_high)
        mean_mid = mean_S1_sum(Gamma_mid)
        if mean_mid > S1_tot_target:
            Gamma_low = Gamma_mid
        else:
            Gamma_high = Gamma_mid
        if abs(mean_mid - S1_tot_target) < tol:
            break
    Gamma_opt = Gamma_mid
    
    # P_opt et I_opt
    P_total, P_A, P_B = compute_P_gamma(Gamma_opt)
    Z_total = np.trapz(np.trapz(P_total, S1_values, axis=1), S1_values, axis=0)
    I_opt = np.log2(Z_total) + Gamma_opt * S1_tot_target
    
    return I_opt, P_total, Gamma_opt



S1_values = np.linspace(.1,6000,50)

I, P, Gamma_opt = maxInfo_constrained(S1_values, args, S1_tot_target=4000)
print("S1A + S1B mean =", mean_sum)
print("Target S1tot =", 1000)



S1A, S1B = np.meshgrid(S1_values, S1_values, indexing="ij")

# Tracé
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(S1A, S1B, P, cmap=cm.viridis)
ax.set_xlabel("$S_1^A$")
ax.set_ylabel("$S_1^B$")
ax.set_zlabel(r"$P^*(S_1^A, S_1^B)$")
plt.show()




S = np.linspace(1,3000,2000)
RAPPORT = [(sigma(S1,args)/ERK(S1,args)) for S1 in S]


plt.plot(S[100:], RAPPORT[100:])
plt.xlabel("$S_1$")
plt.ylabel("$\sigma_e$")
plt.show()



S = np.logspace(-1,np.log10(200),30)
RAPPORT1 = [(sigma(S1,args)/ERK(S1,args)) for S1 in S]
RAPPORT2 = [(SIGM1[i]/ERK(S[i],args)) for i in range(len(S))]



plt.plot(S, RAPPORT1, label="Langevin", color="red")
plt.plot(S, RAPPORT2, label="Gillespie", color="blue")
plt.xlabel("$S_1$")
plt.ylabel("$\sigma_e$")
plt.legend()
plt.show()
