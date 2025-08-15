S1_values = np.linspace(1e-1,3000,700)
S1_tot = 700
indexes=np.where(S1_values<=S1_tot+100)


def maxInfo(S1A, S1B, S1tot, args): 
    
    det_cov_minus1 = np.empty(shape=(len(S1A),len(S1B)))
    
    for i in range(len(S1A)):
        for j in range(len(S1B)):
            
            S1C = S1tot - S1A[i] - S1B[j]
    
            if S1C < 0 or S1C > 3000:
                
                det_cov_minus1[i,j]=0
        
            else:
        
                sigmA = sigma(S1A[i], args=args)
                dErkA = dERK(S1A[i], args=args)
    
                sigmB = sigma(S1B[j],args=args)
                dErkB = dERK(S1B[j], args=args)

                sigmC = sigma(S1C, args=args)
                dErkC = dERK(S1C, args=args)

                det_cov_minus1[i][j]=((dErkA**2 * dErkC**2)/(sigmA**2 * sigmC**2) + (dErkA**2 * dErkB**2) / (sigmA**2 * sigmB**2) + (dErkB**2 * dErkC**2)/(sigmB**2 * sigmC**2))/(2*np.pi*np.e)
            
    P = np.sqrt(det_cov_minus1)
    Z = np.trapz(np.trapz(P, S1B, axis=1), S1A, axis=0)
    P_normalized = P / Z
    I = np.log2(Z)
    
    
    return I, P_normalized


S1_values = np.linspace(1e-1,3000,100)


I, P = maxInfo(S1_values, S1_values, S1_tot, args)

S1A, S1B = np.meshgrid(S1_values[indexes], S1_values[indexes], indexing="ij")

# Calcul de la distribution optimale (sans contrainte)

# Tracé
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(S1A, S1B, P, cmap=cm.viridis)
ax.set_xlabel("$S_1^A$")
ax.set_ylabel("$S_1^B$")
ax.set_zlabel("$P^*(S_1^A, S_1^B)$")
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D

# Supposons que ces fonctions sont déjà définies :
# sigma(S1, args), dERK(S1, args), etc.

S1_values = np.linspace(1e-1, 3000, 100)
S1_tot = 700

I, P = maxInfo(S1_values, S1_values, S1_tot, args)

# Grille complète
S1A_full, S1B_full = np.meshgrid(S1_values, S1_values, indexing="ij")
S1C_full = S1_tot - S1A_full - S1B_full

# Masque : on garde les points où P > seuil et S1C valide
valid_mask = (P > 1e-10) & (S1C_full > 0) & (S1C_full < 3000)

# Trouver les bornes des indices valides
rows, cols = np.where(valid_mask)
if len(rows) == 0 or len(cols) == 0:
    print("Aucune zone non nulle trouvée.")
else:
    i_min, i_max = rows.min(), rows.max()
    j_min, j_max = cols.min(), cols.max()

    # Zoomer sur cette sous-grille
    S1A_zoom = S1A_full[i_min:i_max+1, j_min:j_max+1]
    S1B_zoom = S1B_full[i_min:i_max+1, j_min:j_max+1]
    P_zoom = P[i_min:i_max+1, j_min:j_max+1]

    # Tracé
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(S1A_zoom, S1B_zoom, P_zoom, cmap=cm.viridis)
    ax.set_xlabel("$S_1^A$")
    ax.set_ylabel("$S_1^B$")
    ax.set_zlabel("$P^*(S_1^A, S_1^B)$")
    plt.show()

