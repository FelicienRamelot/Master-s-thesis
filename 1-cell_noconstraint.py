import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Normalized concentration of molecules c_v = [FGF]/[FGF]_0, e_v = [eph]/[eph]_0
c_v =  40
e_v =  5

# Total number of molecules in each cell
Rt_v =  2000 # Total number of FGF receptors
Qt_v =  2000 # Total number of ephrin receptors
Erkt_v= 4000 # Total number of ERK molecules

# Values of the reaction rates  
Kd =  60 
kd_plus_v = 0.1  
kd_minus_v = Kd*kd_plus_v
 
Ke =  40 
ke_plus_v = 0.1 
ke_minus_v = Ke*ke_plus_v

k_v =  0.2
Vs_v=  1*k_v 
Vrg_v = 0.4*k_v

# Values of half saturation constants
Ks_v =  200  
Krg_v =  200 

# Cell surface
Scell_v = 6000 # Total cell surface (um^2)
S1_max = Scell_v/2 # Maximum surface exposed to FGF

# The surface exposed to FGF (S1) is related to the surface exposed to ephrin (S2) through:
# S2 = A*S1+B*Scell  (Eq.5) 
A = -1.1265
B = 0.9092

N_S1 = 50
#S1_values = np.logspace(-7,np.log10(S1_max),N_S1)
S1_values = np.linspace(1, S1_max, N_S1)

def ERK(S1, args):

    kd_plus, kd_minus, ke_plus, ke_minus, c, e, k, Ks, Krg, Vs, Vrg, Qt, Rt, Erkt, Scell = args
    
    A = - 1.1265
    B = 0.9092

    S2= A*S1 +B*Scell
    Rb_ss = Rt*S1/Scell*c/(c+kd_minus/kd_plus)
    Qb_ss = Qt*S2/Scell*e/(e+ke_minus/ke_plus)
    Erk_ss = Erkt* (Vs*Rb_ss**2/(Rb_ss**2+Ks**2)) /(Vs*Rb_ss**2/(Rb_ss**2+Ks**2) + Vrg*Qb_ss/(Qb_ss+Krg)+ k)
        
    return Erk_ss


def sigma(S1, args):
    
    kd_plus, kd_minus, ke_plus, ke_minus, c, e, k, Ks, Krg, Vs, Vrg, Qt, Rt, Erkt, Scell = args
    
    A = -1.1265
    B = 0.9092
    Pi = np.pi
    
    S2= A*S1 +B*Scell
    Rb_ss = Rt*S1/Scell*c/(c+kd_minus/kd_plus)
    Qb_ss = Qt*S2/Scell*e/(e+ke_minus/ke_plus)
    Erk_ss = Erkt* (Vs*Rb_ss**2/(Rb_ss**2+Ks**2)) /(Vs*Rb_ss**2/(Rb_ss**2+Ks**2) + Vrg*Qb_ss/(Qb_ss+Krg)+ k)

    Tau_c = (kd_plus*c+kd_minus)**(-1)
    Tau_e = (ke_plus*e+ke_minus)**(-1)
    Tau_E = (k + Vs*Rb_ss**2/(Rb_ss**2+Ks**2) + Vrg*Qb_ss/(Qb_ss+Krg) )**(-1)

    Gamma_R = 2*Vs*Rb_ss*Ks**2/(Rb_ss**2+Ks**2)**2*(Erkt-Erk_ss)
    Gamma_Q = Vrg*Krg/(Qb_ss+Krg)**2*Erk_ss

    n_ss = c*kd_plus/(kd_minus + c*kd_plus)
    m_ss = e*ke_plus/(ke_minus + e*ke_plus)

    A_R = 2/Tau_c*Rt*S1/Scell*n_ss*(1-n_ss)
    A_Q = 2/Tau_e*Qt*S2/Scell*m_ss*(1-m_ss)
    A_E = 2*Vs*Rb_ss**2/(Rb_ss**2+Ks**2)*(Erkt-Erk_ss)

    sigma_R = Gamma_R**2*A_R/2*(Tau_c-Tau_E)/(Tau_E**(-2)-Tau_c**(-2))
    sigma_Q = Gamma_Q**2*A_Q/2*(Tau_e-Tau_E)/(Tau_E**(-2)-Tau_e**(-2))
    sigma_E = A_E/2*Tau_E

    sigma2 = sigma_R + sigma_Q + sigma_E
        
    return np.float32(np.sqrt(sigma2))

def dERK(S1, args):
    
    kd_plus, kd_minus, ke_plus, ke_minus, c, e, k, Ks, Krg, Vs, Vrg, Qt, Rt, Erkt, Scell = args
    
    A = -1.1265
    B = 0.9092
    
    S2= A*S1 +B*Scell
    Rb_ss = Rt*S1/Scell*c/(c+kd_minus/kd_plus)
    Qb_ss = Qt*S2/Scell*e/(e+ke_minus/ke_plus)
    Erk_ss = Erkt* (Vs*Rb_ss**2/(Rb_ss**2+Ks**2)) /(Vs*Rb_ss**2/(Rb_ss**2+Ks**2) + Vrg*Qb_ss/(Qb_ss+Krg)+ k)

    A_R = Vs*Rb_ss**2/(Rb_ss**2+Ks**2)
    A_Q = Vrg*Qb_ss/(Qb_ss+Krg)
    
    dAR_dRb = Vs*2*Ks**2*Rb_ss/(Rb_ss**2+Ks**2)**2
    dAQ_dQb = Vrg*Krg/(Qb_ss+Krg)**2
    
    dRb_dS1 = Rt/Scell*c/(c+kd_minus/kd_plus)
    dQb_dS1 = -Qt*A/Scell*e/(e+ke_minus/ke_plus)
    
    dE_dS1 = Erkt* ((A_Q+k)*dAR_dRb*dRb_dS1 - A_R*dAQ_dQb*dQb_dS1)/(A_R+A_Q+k)**2 
        
    return dE_dS1


args = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, Scell_v]


E_values = [ERK(S1, args) for S1 in S1_values[:]]

E_values = np.concatenate((E_values, np.linspace(E_values[-1],E_values[-1]+100,20)))




End_domain = [ERK(S,args) for S in np.linspace(3000,3200,10)[:]] # the P_es at the end of the domain would be otherwise truncated 
E_values = np.concatenate((E_values, End_domain))

def conditional_P_ES(S1, args):
    
    mean_E = ERK(S1,args=args)
    noise = sigma(S1,args=args)
  
    return  norm.pdf(E_values, loc=mean_E, scale=noise)
 
 
P_es = np.array([conditional_P_ES(S, args=args) for S in S1_values]).T
P_es = np.clip(P_es, 1e-300, 1)
P_es /= P_es.sum(axis=1, keepdims=True)



import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.stats import lognorm
from scipy.special import xlogy

def BA(P_gc, n_iter=100, epsilon=0):
    """
    Blahut-Arimoto algorithm for mutual information maximization.
    
    Parameters:
    - P_gc: np.ndarray of shape (n_g, n_c), conditional probability P(g | c)
    - n_iter: number of iterations
    - epsilon: regularization term added to P_c at each update
    
    Returns:
    - P_c: optimized marginal distribution over c
    - I: mutual information I(G;C)
    """

    n_g, n_c = P_gc.shape
    P_c = np.ones(n_c) / n_c  # Prior uniforme sur c

    for _ in range(n_iter):
        # Étape 1 : calcul de P(g)
        P_g = np.dot(P_gc, P_c)  # P_g[g] = sum_c P(g|c) P(c)
        P_g = np.clip(P_g, 1e-300, None)

        # Étape 2 : calcul de P(c|g)
        P_joint = P_gc * P_c  # forme implicite de P(g,c)
        P_cg = P_joint / P_g[:, None]  # broadcasting pour P(g)
        P_cg /= np.sum(P_cg, axis=1, keepdims=True)  # normalise pour chaque g

        # Étape 3 : mise à jour de P(c)
        log_term = xlogy(P_gc, P_cg)  # log défini seulement quand P_gc > 0
        P_c_new = np.exp(np.sum(log_term, axis=0))
        P_c_new += epsilon  # régularisation
        P_c_new = np.clip(P_c_new, 1e-300,1)
        P_c_new /= np.sum(P_c_new)

        P_c = P_c_new

    # Calcul final de l'information mutuelle
    P_g = np.dot(P_gc, P_c)
    P_joint = P_gc * P_c
    P_cg = P_joint / P_g[:, None]

    I = np.sum(xlogy(P_joint, P_cg / P_c[None, :])) / np.log(2)  # log base 2

    return P_c, I

def BA(P_gc, n_iter):
    _, n_c = P_gc.shape
    P_c = np.ones(n_c) / n_c  # prior uniforme sur les c

    for i in range(n_iter):
        # Étape 1 : marginale P(g)
        P_g = np.sum(P_gc * P_c, axis=1)
        P_g = np.clip(P_g, 1e-300, 1)
        P_g /= np.sum(P_g)  #

        # Étape 2 : joint P(g,c)
        P_joint = P_gc * P_c
        P_joint = np.clip(P_joint, 1e-300, 1)
        P_joint /= np.sum(P_joint)  

        # Étape 3 : conditionnelle inverse P(c|g)
        P_cg = P_joint / P_g[:, None]
        P_cg /= np.sum(P_cg, axis=1, keepdims=True)  
        # Étape 4 : mise à jour de P(c)
        P_c_new = np.exp(np.sum(P_gc * np.log(P_cg), axis=0))
        P_c_new = np.clip(P_c_new, 1e-300, 1)
        P_c_new /= np.sum(P_c_new)
        P_c = P_c_new

    # Normalisation 
    P_c = np.clip(P_c, 1e-300, 1)
    P_c /= np.sum(P_c)

    # Recalcul de P(g), P_joint, P(c|g)
    P_g = np.sum(P_gc * P_c, axis=1)
    P_g = np.clip(P_g, 1e-300, 1)
    P_g /= np.sum(P_g)

    P_joint = P_gc * P_c
    P_joint = np.clip(P_joint, 1e-300, 1)
    P_joint /= np.sum(P_joint)

    P_cg = P_joint / P_g[:, None]
    P_cg /= np.sum(P_cg, axis=1, keepdims=True)

    # Calcul de l'information mutuelle
    log_term = np.log2(P_cg + 1e-300) - np.log2(P_c + 1e-300)
    I = np.sum(P_joint * log_term)

    return P_c, I
 
"""

def BA(P_gc,n_iter): 
    
    P_c = np.ones(len(P_gc[0]))/len(P_gc[0])
    
    for _ in range(n_iter):

        P_g = np.sum(P_gc*P_c, axis=0)  # Probabilité marginale p(g)
        P_cg = P_gc * P_c / P_g # matrice "q" dans BA
        P_c_new = np.exp(np.sum(P_gc * np.log(P_cg), axis=0)) # optimisation de p(c)
        P_c_new /= np.sum(P_c_new, axis=0)
        P_c = P_c_new
     
    I = np.sum(P_gc * P_c * np.log2(P_cg / P_c[None, :])) # compute the capacity
    
    return P_c,I

"""

input, capacity = BA(P_es, 20)



plt.plot(S1_values, input, label="Distribution optimale", color='red')
plt.plot()
plt.xlabel("S1")
plt.ylabel("P*(S1)")
plt.legend()
plt.show()


from scipy.stats import gaussian_kde

# Données brutes obtenues par Blahut-Arimoto
S1_discret = S1_values  # Les valeurs de S1 discrétisées
P_BA = input  # Distribution obtenue par Blahut-Arimoto
 
# Estimation de densité par noyau
kde = gaussian_kde(S1_discret, weights=P_BA)  # Pondération par la masse de probabilité
kde.set_bandwidth(bw_method=.1)
 
# Création d'un nouvel axe pour l'estimation continue
S1_lisse =  np.logspace(-7, np.log10(S1_max),10000) # Plus de points pour lisser
P_lisse = kde(S1_lisse)  # Densité estimée

# Normalisation
P_lisse /= np.trapz(P_lisse, S1_lisse)



def maxInfo(S1, args):
    
    kd_plus, kd_minus, ke_plus, ke_minus, c, e, k, Ks, Krg, Vs, Vrg, Qt, Rt, Erkt, Scell = args
    
    sigm = sigma(S1, args=args)
    dErk = dERK(S1, args=args)
    
    P = np.abs(dErk)/(sigm*np.sqrt(2*np.pi*np.exp(1)))
    Z = np.trapz(P,S1)
    Pstar = P/Z 
    I= np.log2(Z) 
    
    return I, Pstar


I, Pstar = maxInfo(S1_values, args)


plt.plot(S1_lisse, P_lisse, label="Optimal distribution (BA)", color="red")
plt.plot(S1_values, Pstar, label="Small-noise approximation", linestyle='--')
plt.xlabel("S1")
plt.ylabel("P*(S1)")
plt.legend()
plt.show()


S1_values = np.linspace(.1,3000,500)

plt.plot(S1_values,[ERK(S1,args) for S1 in S1_values])
plt.show()