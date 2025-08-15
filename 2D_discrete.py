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



from scipy.stats import norm, lognorm

def distribution_E(S1_val, E_vals, args):
    mu = ERK(S1_val, args)
    sigma_val = sigma(S1_val, args)
    
    if sigma_val <= 0 or mu <= 0:
        return np.zeros_like(E_vals)


    mu_log = np.log(mu**2 / np.sqrt(sigma_val**2 + mu**2))
    sigma_log = np.sqrt(np.log(1 + (sigma_val**2) / mu**2))
    p = lognorm.pdf(E_vals, s=sigma_log, scale=np.exp(mu_log))

    p /= np.trapz(p, E_vals) 
    return p







import numpy as np
from scipy.stats import norm

S1_max = 3000
S1A_grid, S1B_grid = np.meshgrid(np.linspace(.1, S1_max, 50), np.linspace(.1, S1_max, 50), indexing='ij')
MI_grid = np.zeros_like(S1A_grid)

eps = 1e-12

for i in range(S1A_grid.shape[0]):
    for j in range(S1A_grid.shape[1]):
        
        S1A_val = S1A_grid[i, j]
        S1B_val = S1B_grid[i, j]
        
        mu1 = ERK(S1A_val, args)
        mu2 = ERK(S1B_val, args)
        sig1 = sigma(S1A_val,args)
        sig2 = sigma(S1B_val,args)
      
        
        S1 = np.linspace(0, 3000, 500)
        
        p1 = distribution_E(S1A_val, S1, args)
        p2 = distribution_E(S1B_val, S1, args)
        
        
        H1 = -np.trapz(p1 * np.log(p1 + eps), S1)
        H2 = -np.trapz(p2 * np.log(p2 + eps), S1)

        mix = 0.5 * (p1 + p2)
        mix /= np.trapz(mix, S1)  # normalisation

        Hmix = - np.trapz(mix * np.log(mix + eps), S1)

        # Information mutuelle
        MI_grid[i, j] =  (Hmix - 0.5 * (H1 + H2))/np.log(2)

    
    
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
plt.contourf(S1A_grid, S1B_grid, MI_grid, levels=50, cmap='viridis')
plt.colorbar(label='Mutual Information (bits)')
plt.xlabel('$S_1^A$ ($\mu \, m^2$)')
plt.ylabel('$S_1^B$ ($\mu \, m^2$)')


S1A_min, S1A_max = 0, 1500
S1B_min, S1B_max = 0, 4000
S1A_vals = np.linspace(S1A_min, S1A_max, 500)

# Ligne 1 : S1B = 1500 - S1A
S1B_line1 = 1500 - S1A_vals
mask1 = (S1B_line1 >= S1B_min) & (S1B_line1 <= S1B_max)
plt.plot(S1A_vals[mask1], S1B_line1[mask1], 'r', linewidth=2)

# Ligne 2 : S1B = 4000 - S1A
S1A_vals2 = np.linspace(0, 4000, 500)
S1B_line2 = 4000 - S1A_vals2
mask2 = (S1B_line2 >= S1B_min) & (S1B_line2 <= S1B_max)
plt.plot(S1A_vals2[mask2], S1B_line2[mask2], 'r', linewidth=2)

plt.tight_layout()
plt.show()






max_idx = np.unravel_index(np.argmax(MI_grid), MI_grid.shape)

mu = ERK(300, args)
sig = sigma(300, args)
S1 = np.linspace(-1, 500, 500)
plt.plot(S1, norm.pdf(S1, loc=mu, scale=sig))
plt.axvline(0, color='red', linestyle='--')
plt.show()
    
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Paramètres
S1TOT = 2000
S1 = np.linspace(.001, 3500, 1000)
eps = 1e-12

S1A_vals = np.linspace(.1,3000,100)

MI_vals = np.zeros_like(S1A_vals)

# Boucle sur les couples (S1A, S1B)
for i in range(len(S1A_vals)):
    S1A_val = S1A_vals[i]
    S1B_val = S1TOT - S1A_val
    
    if S1B_val > 3000 or S1B_val < .1 :
        continue

    mu1 = ERK(S1A_val, args)
    mu2 = ERK(S1B_val, args)
    sig1 = sigma(S1A_val, args)
    sig2 = sigma(S1B_val, args)

    p1 = distribution_E(S1A_val, S1, args)
    p2 = distribution_E(S1B_val, S1, args)
        
        
    H1 = -np.trapz(p1 * np.log(p1 + eps), S1)
    H2 = -np.trapz(p2 * np.log(p2 + eps), S1)

    mix = 0.5 * (p1 + p2)
    mix /= np.trapz(mix, S1)  # normalisation

    Hmix = - np.trapz(mix * np.log(mix + eps), S1)

        # Information mutuelle
    MI_vals[i] =  Hmix - 0.5 * (H1 + H2)



plt.figure(figsize=(8, 5))
plt.plot(S1A_vals, MI_vals, label='Mutual Information', color='darkblue')
plt.xlabel('S1A (with S1B = S1TOT - S1A)')
plt.ylabel('Information mutuelle (nats)')
plt.title(f'Information mutuelle sous la contrainte S1A + S1B = {S1TOT}')
plt.grid(True)
plt.tight_layout()
plt.show()


S1_values = np.linspace(.1,3000,500)
plt.plot(S1_values, [ERK(S,args) for S in S1_values])
plt.show()




