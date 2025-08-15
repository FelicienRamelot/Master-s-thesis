import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Normalized concentration of molecules c_v = [FGF]/[FGF]_0, e_v = [eph]/[eph]_0
c_v =  5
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

args = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, Scell_v]



SIGM = [0.05945097059737655,
 2.5014896355048952,
 4.964123392466818,
 7.331808092423208,
 9.128474249083014,
 11.761014170852066,
 14.783587951433583,
 16.49225784999576,
 17.51908794218029,
 19.606519976963718,
 21.62937413281402,
 22.194880226767985,
 23.804028565258314,
 24.478670247264397,
 25.482471139769647,
 26.30184618890061,
 27.16224335758746,
 28.150657249818742,
 28.708222965623765,
 29.011667152225158,
 29.073417061260926,
 29.6599285028289,
 29.877815843214428,
 29.642220464048076,
 29.913653494157654,
 30.8428898464162,
 30.79437687274496,
 31.0089210244808,
 31.183128311214418,
 31.261766775395035,
 31.1546839795826,
 31.06454447694512,
 30.784072593469368,
 30.54278542412291,
 30.703568540303035,
 30.70432270851499,
 30.440174218600383,
 30.41704032664082,
 30.85829168487709,
 31.272720239072545,
 31.533609204258852,
 31.918333509675794,
 31.971178966087688,
 31.67966274454799,
 31.7868975626888,
 31.729412561652826,
 31.690511859481386,
 31.919403657407027,
 31.9051958164544,
 32.177271503253905]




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


def distribution_E(S1_val, E_vals, args):
    mu = ERK(S1_val, args)
    sigma_val = sigma(S1_val, args)
    
    if sigma_val <= 0 or mu <= 0:
        return np.zeros_like(E_vals)

    if S1_val > 10000:
        p = norm.pdf(E_vals, loc=mu, scale=sigma_val)
    else:
        mu_log = np.log(mu**2 / np.sqrt(sigma_val**2 + mu**2))
        sigma_log = np.sqrt(np.log(1 + (sigma_val**2) / mu**2))
        p = lognorm.pdf(E_vals, s=sigma_log, scale=np.exp(mu_log))

    p /= np.trapz(p, E_vals) 
    return p

argsA = args
argsB = args
argsC = args
argsD = args

argsA = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, ScellA[18]]
argsB = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, ScellB[18]]
argsC = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, ScellC[18]]
argsD = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, ScellD[18]]

S1tot = S1TOT[18]
S1_max = ScellD[18]/2
S1_min = 1
S1vals = np.linspace(S1_min, S1_max,50)

S1A_grid, S1B_grid, S1C_grid = np.meshgrid(S1vals, S1vals, S1vals, indexing='ij')
MI_grid = np.full_like(S1A_grid, np.nan)

S1 = np.logspace(-1e-7, np.log10(S1_max+500), 500)
eps = 1e-12

for i in range(S1A_grid.shape[0]):
    for j in range(S1A_grid.shape[1]):
        for k in range(S1A_grid.shape[2]):
            a = S1A_grid[i, j, k]
            b = S1B_grid[i, j, k]
            c = S1C_grid[i, j, k]
            d = S1tot - a - b - c
            if d < S1_min or d > S1_max:
                continue
            muA = ERK(a, argsA)
            muB = ERK(b, argsB)
            muC = ERK(c, argsC)
            muD = ERK(d, argsD)
        
            sigA = sigma(a,argsA)
            sigB = sigma(b,argsB)
            sigC = sigma(c,argsC)
            sigD = sigma(d,argsD)
        
        
            pa = distribution_E(a, S1, argsA)
            pb = distribution_E(b, S1, argsB)
            pc = distribution_E(c, S1, argsC)
            pd = distribution_E(d, S1, argsD)
        
        
            HA = -np.trapz(pa * np.log(pa + eps), S1)
            HB = -np.trapz(pb * np.log(pb + eps), S1)
            HC = -np.trapz(pc * np.log(pc + eps), S1)
            HD = -np.trapz(pd * np.log(pd + eps), S1)

            mix = 0.25 * (pa + pb + pc + pd)
            mix /= np.trapz(mix, S1)  # normalisation
            Hmix = - np.trapz(mix * np.log(mix + eps), S1)

        # Information mutuelle
            MI_grid[i, j, k] =  Hmix - 0.25 * (HA + HB + HC + HD)


idx_max = np.nanargmax(MI_grid)
max_pos = np.unravel_index(idx_max, MI_grid.shape)

S1A_opt = S1A_grid[max_pos]
S1B_opt = S1B_grid[max_pos]
S1C_opt = S1C_grid[max_pos]
S1D_opt = (S1tot - S1A_opt - S1B_opt - S1C_opt)
MI_opt = MI_grid[max_pos]

print(f"Max MI = {MI_opt/np.log(2):.6f}") # Max MI = 1.999461 vs 1.9935767163821345
print(f"S1A = {S1A_opt/argsA[-1]:.2f}, S1B = {S1B_opt/argsB[-1]:.2f}, S1C = {S1C_opt/argsC[-1]:.2f}, S1D = {S1D_opt/argsD[-1]:.2f}")
print(f"Total S1 = {S1A_opt + S1B_opt + S1C_opt + S1D_opt:.2f}")



import numpy as np

# Étape 1: valeur max
MI_grid = MI_grid_without_plateau

MI_max = np.nanmax(MI_grid)

# Étape 2: on considère comme plateau tous les points très proches du max (ici, tolérance 0.001 bits)
epsilon = 1e-3
plateau_mask = np.abs(MI_grid - MI_max) < epsilon

# Étape 3: on crée une nouvelle copie de MI_grid avec les points du plateau mis à NaN
MI_grid_without_plateau = MI_grid.copy()
MI_grid_without_plateau[plateau_mask] = np.nan

# Étape 4: recherche du second maximum
if np.all(np.isnan(MI_grid_without_plateau)):
    print("Pas de second maximum en dehors du plateau.")
else:
    MI_second = np.nanmax(MI_grid_without_plateau)
    second_pos = np.unravel_index(np.nanargmax(MI_grid_without_plateau), MI_grid.shape)

    S1A_second = S1A_grid[second_pos]
    S1B_second = S1B_grid[second_pos]
    S1C_second = S1C_grid[second_pos]
    S1D_second = S1tot - S1A_second - S1B_second - S1C_second

    print(f"Second Max MI = {MI_second:.6f}")
    print(f"S1A = {S1A_second/argsA[-1]:.2f}, S1B = {S1B_second/argsB[-1]:.2f}, S1C = {S1C_second/argsC[-1]:.2f}, S1D = {S1D_second/argsD[-1]:.2f}")
    print(f"Total S1 = {S1A_second + S1B_second + S1C_second + S1D_second:.2f}")




# 1.9928373136765176 1.9994609838531523[1]
# est ce que S1tot vient avant, et donc grey et green ne peuvent pas se confondre totalement au risque de confondre pink et blue
# 



MI_grid[15,2]













import numpy as np
from scipy.stats import lognorm, norm
import matplotlib.pyplot as plt

# Constantes globales (à adapter)
r_min, r_max = 0.05, 0.6
n_points = 30
eps = 1e-12
R_vals = np.linspace(r_min, r_max, n_points)
rA_grid, rB_grid, rC_grid = np.meshgrid(R_vals, R_vals, R_vals, indexing='ij')

# Choix embryon
ScellA_i = ScellA[18]
ScellB_i = ScellB[18]
ScellC_i = ScellC[18]
ScellD_i = ScellD[18]
S1TOT_i = S1TOT[18]

argsA = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v,
         Qt_v, Rt_v, Erkt_v, ScellA_i]
argsB = [*argsA[:-1], ScellB_i]
argsC = [*argsA[:-1], ScellC_i]
argsD = [*argsA[:-1], ScellD_i]

MI_grid = np.full_like(rA_grid, np.nan)
S1 = np.logspace(-1e-7, np.log10(5000 + 500), 500)

for i in range(n_points):
    for j in range(n_points):
        for k in range(n_points):
            rA = rA_grid[i, j, k]
            rB = rB_grid[i, j, k]
            rC = rC_grid[i, j, k]

            S1A = rA * ScellA_i
            S1B = rB * ScellB_i
            S1C = rC * ScellC_i
            S1D = S1TOT_i - S1A - S1B - S1C
            rD = S1D / ScellD_i

            if S1D <= 0 or rD < r_min or rD > r_max:
                continue

            muA = ERK(S1A, argsA)
            muB = ERK(S1B, argsB)
            muC = ERK(S1C, argsC)
            muD = ERK(S1D, argsD)

            sigA = sigma(S1A, argsA)
            sigB = sigma(S1B, argsB)
            sigC = sigma(S1C, argsC)
            sigD = sigma(S1D, argsD)

            pa = distribution_E(S1A, S1, argsA)
            pb = distribution_E(S1B, S1, argsB)
            pc = distribution_E(S1C, S1, argsC)
            pd = distribution_E(S1D, S1, argsD)

            HA = -np.trapz(pa * np.log(pa + eps), S1)
            HB = -np.trapz(pb * np.log(pb + eps), S1)
            HC = -np.trapz(pc * np.log(pc + eps), S1)
            HD = -np.trapz(pd * np.log(pd + eps), S1)

            mix = 0.25 * (pa + pb + pc + pd)
            mix /= np.trapz(mix, S1)
            Hmix = -np.trapz(mix * np.log(mix + eps), S1)

            MI_grid[i, j, k] = Hmix - 0.25 * (HA + HB + HC + HD)

# --- Résultat optimal ---
idx_max = np.nanargmax(MI_grid)
i_max, j_max, k_max = np.unravel_index(idx_max, MI_grid.shape)
rA_opt, rB_opt, rC_opt = rA_grid[i_max, j_max, k_max], rB_grid[i_max, j_max, k_max], rC_grid[i_max, j_max, k_max]
S1A_opt = rA_opt * ScellA_i
S1B_opt = rB_opt * ScellB_i
S1C_opt = rC_opt * ScellC_i
S1D_opt = S1TOT_i - S1A_opt - S1B_opt - S1C_opt
rD_opt = S1D_opt / ScellD_i
MI_opt = MI_grid[i_max, j_max, k_max]

print("Max MI:", MI_opt)
print(f"Ratios optimaux: rA={rA_opt:.3f}, rB={rB_opt:.3f}, rC={rC_opt:.3f}, rD={rD_opt:.3f}")
print(f"S1 (absolus): A={S1A_opt:.2f}, B={S1B_opt:.2f}, C={S1C_opt:.2f}, D={S1D_opt:.2f}")
print(f"Total S1 = {S1A_opt + S1B_opt + S1C_opt + S1D_opt:.2f}")



