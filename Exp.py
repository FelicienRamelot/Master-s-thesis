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

from scipy.stats import lognorm

def distribution_E(S1_val, E_vals, args):
    mu = ERK(S1_val, args)
    sigma_val = sigma(S1_val, args)
    
    if sigma_val <= 0 or mu <= 0:
        return np.zeros_like(E_vals)

    if S1_val > 3000:
        p = norm.pdf(E_vals, loc=mu, scale=sigma_val)
    else:
        mu_log = np.log(mu**2 / np.sqrt(sigma_val**2 + mu**2))
        sigma_log = np.sqrt(np.log(1 + (sigma_val**2) / mu**2))
        p = lognorm.pdf(E_vals, s=sigma_log, scale=np.exp(mu_log))

    p /= np.trapz(p, E_vals) 
    return p



import numpy as np
import matplotlib.pyplot as plt
from zipfile import ZipFile
from io import TextIOWrapper
import csv

# --- Chargement des données depuis le zip ---

def read_single_column_csv(zf, filename, cast=float):
    with zf.open(filename, 'r') as f:
        reader = csv.reader(TextIOWrapper(f, 'utf-8'))
        return [cast(row[0]) for row in reader if row]

with ZipFile("./Results_mu_scan_perEmbryo.zip") as zf:
    ScellA = read_single_column_csv(zf, "a6.6_TotSurface.txt")
    ScellB = read_single_column_csv(zf, "a6.8_TotSurface.txt")
    ScellC = read_single_column_csv(zf, "a6.7_TotSurface.txt")
    ScellD = read_single_column_csv(zf, "a6.5_TotSurface.txt")
    S1TOT  = read_single_column_csv(zf, "S1tot_exp.txt")

# --- Constantes globales à définir avant ---
# Exemple :
# kd_plus_v = 0.1
# ke_plus_v = ...
# etc.

# --- Préparation des grilles et constantes ---
S1_max = 3000
S1_min = 1
S1vals = np.linspace(S1_min, S1_max,50)
S1A_grid, S1B_grid, S1C_grid = np.meshgrid(S1vals, S1vals, S1vals, indexing='ij')
S1 = np.logspace(-1e-7, np.log10(S1_max+500), 500)
eps = 1e-12

# --- Stockage des résultats ---
S1A_opts, S1B_opts, S1C_opts, S1D_opts = [], [], [], []

for i_embryo in range(26):
    S_tot = S1TOT[i_embryo]
    
    # Création des args par embryon
    argsA = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v,
             Vs_v, Vrg_v, Qt_v, Rt_v, Erkt_v, ScellA[i_embryo]]
    argsB = [*argsA[:-1], ScellB[i_embryo]]
    argsC = [*argsA[:-1], ScellC[i_embryo]]
    argsD = [*argsA[:-1], ScellD[i_embryo]]
    
    MI_grid = np.full_like(S1A_grid, np.nan)

    for i in range(S1A_grid.shape[0]):
        for j in range(S1A_grid.shape[1]):
            for k in range(S1A_grid.shape[2]):
                a = S1A_grid[i, j, k]
                b = S1B_grid[i, j, k]
                c = S1C_grid[i, j, k]
                d = S_tot - a - b - c
                if d < S1_min or d > S1_max:
                    continue
                
                muA = ERK(a, argsA)
                muB = ERK(b, argsB)
                muC = ERK(c, argsC)
                muD = ERK(d, argsD)

                sigA = sigma(a, argsA)
                sigB = sigma(b, argsB)
                sigC = sigma(c, argsC)
                sigD = sigma(d, argsD)

                pa = distribution_E(a, S1, argsA)
                pb = distribution_E(b, S1, argsB)
                pc = distribution_E(c, S1, argsC)
                pd = distribution_E(d, S1, argsD)

                HA = -np.trapz(pa * np.log(pa + eps), S1)
                HB = -np.trapz(pb * np.log(pb + eps), S1)
                HC = -np.trapz(pc * np.log(pc + eps), S1)
                HD = -np.trapz(pd * np.log(pd + eps), S1)

                mix = 0.25 * (pa + pb + pc + pd)
                mix /= np.trapz(mix, S1)
                Hmix = -np.trapz(mix * np.log(mix + eps), S1)

                MI_grid[i, j, k] = Hmix - 0.25 * (HA + HB + HC + HD)

    idx_max = np.nanargmax(MI_grid)
    max_pos = np.unravel_index(idx_max, MI_grid.shape)

    S1A_opt = S1A_grid[max_pos]
    S1B_opt = S1B_grid[max_pos]
    S1C_opt = S1C_grid[max_pos]
    S1D_opt = S_tot - S1A_opt - S1B_opt - S1C_opt

    S1A_opts.append(S1A_opt)
    S1B_opts.append(S1B_opt)
    S1C_opts.append(S1C_opt)
    S1D_opts.append(S1D_opt)

# --- Affichage graphique ---
plt.figure(figsize=(10, 6))

colors = plt.cm.viridis(np.linspace(0, 1, 26))

for i in range(26):
    plt.plot(
        [0, 1, 2, 3],
        [S1A_opts[i]/ScellA[i], S1B_opts[i]/ScellB[i], S1C_opts[i]/ScellC[i], S1D_opts[i]/ScellD[i]],
        label=f"Embryo {i+1}",
        color=colors[i]
    )

plt.xticks([0, 1, 2, 3], ['$S_1^B$', '$S_1^D$', '$S_1^C$', '$S_1^A$'])
plt.ylabel("Optimal relative surfaces $S_1/S_{cell}$")
plt.grid(True)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize="small")
plt.tight_layout()
plt.show()



# est ce que S1tot vient avant, et donc grey et green ne peuvent pas se confondre totalement au risque de confondre pink et blue
# 