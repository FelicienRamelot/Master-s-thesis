S1_values = np.linspace(1,3000,700)
S1_tot = 2000
indexes=np.where(S1_values<=S1_tot+3)

def maxInfo(S1A, S1tot, args): 
    
    P_squared = []
    for i in range(len(S1A)):
        S1B = S1tot - S1A[i]
    
        if S1B <= 0 or S1B > 3000:
    
                P_squared.append(0) 
    
        else: 
    
            sigmA = sigma(S1A[i], args=args)
            dErkA = dERK(S1A[i], args=args)

            sigmB = sigma(S1B, args=args)
            dErkB = dERK(S1B, args=args)
      
            P_squared.append((np.abs(dErkA)**2/sigmA**2 + np.abs(dErkB)**2/sigmB**2)/(2*np.pi*np.e))
    
    
    P = np.sqrt(P_squared)
    Z = np.trapz(P, S1A)
    P_normalized = P / Z
    I = np.log2(Z)
    
    return I,P_normalized

I, P = maxInfo(S1_values, S1_tot, args=args)

fig, ax = plt.subplots()
ax.plot(S1_values[indexes],P[indexes])
ax.set_xlabel("$S_1^A$")  # axe X avec μ et m²
ax.set_ylabel("$P^*(S_1^A)$")
plt.show()







































S1A, S1B = np.meshgrid(S1_values, S1_values)


from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(S1A, S1B, P, cmap=cm.viridis)
ax.set_xlabel("S1 (Surface 1)")
ax.set_ylabel("S2 (Surface 2)")
ax.set_zlabel("P(S1, S2)")
plt.title("Distribution optimale sans contrainte (approx. petit bruit)")
plt.show()



S1tot = 500

N_S1 = len(S1_values)
N_E = len(E_values)

E1_grid, E2_grid = np.meshgrid(E_values, E_values, indexing='ij')

# Liste des couples (S1A, S1B) valides
valid_pairs = []
for i, s1a in enumerate(S1_values):
    s1b = S1tot - s1a
    if 0 < s1b < max(S1_values):
        valid_pairs.append((s1a, s1b))

# Nombre de paires valides
N_valid = len(valid_pairs)

# Canal effectif P(EA, EB, EC | S1A, S1B)
P_gc = np.zeros((N_E**2, N_valid))

from scipy.stats import lognorm

# Construction du canal
for idx, (s1a, s1b) in enumerate(valid_pairs):
    mu1 = ERK(s1a, args)
    mu2 = ERK(s1b, args)
    
    sigma1 = sigma(s1a, args)
    sigma2 = sigma(s1b, args)
    
    P_e1 = norm.pdf(E_values, loc=mu1, scale=sigma1)
    P_e2 = norm.pdf(E_values, loc=mu2, scale=sigma2)
    
    P_e1e2 = np.einsum('i,j->ij', P_e1, P_e2)
    P_gc[:, idx] = P_e1e2.ravel()

# Sécurisation et normalisation
P_gc = np.clip(P_gc, 1e-300, 1)
P_gc /= P_gc.sum(axis=0, keepdims=True)

# Blahut-Arimoto
P_c, I = BA(P_gc, n_iter=50, epsilon=0)

# Conversion en matrice pour affichage : P_c(s1a, s1b)
P_opt = np.zeros(N_S1)
for prob, (s1a, s1b) in zip(P_c, valid_pairs):
    index_S1 = {val: idx for idx, val in enumerate(S1_values)}
    idx_a = index_S1[s1a]
    P_opt[idx_a] = prob
    
    
from mpl_toolkits.mplot3d import Axes3D


plt.plot(S1_values, P_opt)
ax.set_xlabel('S1A')
ax.set_ylabel('S1B')
ax.set_title('Distribution optimale en 3D')
plt.show()







from scipy.stats import gaussian_kde

# Données brutes obtenues par Blahut-Arimoto
S1_discret = S1_values  # Les valeurs de S1 discrétisées
P_BA = P_opt  # Distribution obtenue par Blahut-Arimoto
 
# Estimation de densité par noyau
kde = gaussian_kde(S1_discret, weights=P_BA)  # Pondération par la masse de probabilité
kde.set_bandwidth(bw_method=.25)
 
# Création d'un nouvel axe pour l'estimation continue
S1_lisse =  np.linspace(0.1,S1_max,N_S1) # Plus de points pour lisser
P_lisse = kde(S1_lisse)  # Densité estimée

# Normalisation
P_lisse /= np.trapz(P_lisse, S1_lisse)



plt.plot(S1_lisse[:50], P_lisse[:50], label="Optimal density (BA)", color="red")
plt.xlabel("$S_1^A (\, \mu m^2)$")
plt.ylabel("$P^*(S_1^A)$")
plt.show()

#0.1 bw and I=4.89
#0.25 bw           I= 3.64