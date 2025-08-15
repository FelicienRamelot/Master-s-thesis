import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt
from zipfile import ZipFile
from io import TextIOWrapper
import csv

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


Stot_cellA_exp = np.loadtxt('a6.5_TotSurface.txt')
Stot_cellB_exp = np.loadtxt('a6.6_TotSurface.txt')
Stot_cellC_exp = np.loadtxt('a6.7_TotSurface.txt')
Stot_cellD_exp = np.loadtxt('a6.8_TotSurface.txt')

S1tot_exp = np.loadtxt('S1tot_exp.txt')

S1_cellA_exp = np.loadtxt('a6.5_S1.txt')
S1_cellB_exp = np.loadtxt('a6.6_S1.txt')
S1_cellC_exp = np.loadtxt('a6.7_S1.txt')
S1_cellD_exp = np.loadtxt('a6.8_S1.txt')

Stot_cellA_exp < Stot_cellC_exp 
Stot_cellD_exp > Stot_cellB_exp


# Embryo 0 
Info_embryo0 = np.loadtxt('Imax_embryo0.txt')
cv_embryo0 = np.loadtxt('cv_temp_embryo0.txt')
S1opt_cellA_embryo0 = np.loadtxt('Opt_S1A_embryo0.txt')/Stot_cellA_exp[0]
S1opt_cellB_embryo0 = np.loadtxt('Opt_S1B_embryo0.txt')/Stot_cellB_exp[0]
S1opt_cellC_embryo0 = np.loadtxt('Opt_S1C_embryo0.txt')/Stot_cellC_exp[0]
S1opt_cellD_embryo0 = np.loadtxt('Opt_S1D_embryo0.txt')/Stot_cellD_exp[0]

# Embryo 1 
Info_embryo1 = np.loadtxt('Imax_embryo1.txt')
cv_embryo1 = np.loadtxt('cv_temp_embryo1.txt')
S1opt_cellA_embryo1 = np.loadtxt('Opt_S1A_embryo1.txt')/Stot_cellA_exp[1]
S1opt_cellB_embryo1 = np.loadtxt('Opt_S1B_embryo1.txt')/Stot_cellB_exp[1]
S1opt_cellC_embryo1 = np.loadtxt('Opt_S1C_embryo1.txt')/Stot_cellC_exp[1]
S1opt_cellD_embryo1 = np.loadtxt('Opt_S1D_embryo1.txt')/Stot_cellD_exp[1]

# Embryo 2 
Info_embryo2 = np.loadtxt('Imax_embryo2.txt')
cv_embryo2 = np.loadtxt('cv_temp_embryo2.txt')
S1opt_cellA_embryo2 = np.loadtxt('Opt_S1A_embryo2.txt')/Stot_cellA_exp[2]
S1opt_cellB_embryo2 = np.loadtxt('Opt_S1B_embryo2.txt')/Stot_cellB_exp[2]
S1opt_cellC_embryo2 = np.loadtxt('Opt_S1C_embryo2.txt')/Stot_cellC_exp[2]
S1opt_cellD_embryo2 = np.loadtxt('Opt_S1D_embryo2.txt')/Stot_cellD_exp[2]


# Embryo 4 
Info_embryo4 = np.loadtxt('Imax_embryo4.txt')
cv_embryo4 = np.loadtxt('cv_temp_embryo4.txt')
S1opt_cellA_embryo4 = np.loadtxt('Opt_S1A_embryo4.txt')/Stot_cellA_exp[4]
S1opt_cellB_embryo4 = np.loadtxt('Opt_S1B_embryo4.txt')/Stot_cellB_exp[4]
S1opt_cellC_embryo4 = np.loadtxt('Opt_S1C_embryo4.txt')/Stot_cellC_exp[4]
S1opt_cellD_embryo4 = np.loadtxt('Opt_S1D_embryo4.txt')/Stot_cellD_exp[4]

# Embryo 5 
Info_embryo5 = np.loadtxt('Imax_embryo5.txt')
cv_embryo5 = np.loadtxt('cv_temp_embryo5.txt')
S1opt_cellA_embryo5 = np.loadtxt('Opt_S1A_embryo5.txt')/Stot_cellA_exp[5]
S1opt_cellB_embryo5 = np.loadtxt('Opt_S1B_embryo5.txt')/Stot_cellB_exp[5]
S1opt_cellC_embryo5 = np.loadtxt('Opt_S1C_embryo5.txt')/Stot_cellC_exp[5]
S1opt_cellD_embryo5 = np.loadtxt('Opt_S1D_embryo5.txt')/Stot_cellD_exp[5]

# Embryo 6 
Info_embryo6 = np.loadtxt('Imax_embryo6.txt')
cv_embryo6 = np.loadtxt('cv_temp_embryo6.txt')
S1opt_cellA_embryo6 = np.loadtxt('Opt_S1A_embryo6.txt')/Stot_cellA_exp[6]
S1opt_cellB_embryo6 = np.loadtxt('Opt_S1B_embryo6.txt')/Stot_cellB_exp[6]
S1opt_cellC_embryo6 = np.loadtxt('Opt_S1C_embryo6.txt')/Stot_cellC_exp[6]
S1opt_cellD_embryo6 = np.loadtxt('Opt_S1D_embryo6.txt')/Stot_cellD_exp[6]

# Embryo 7 
Info_embryo7 = np.loadtxt('Imax_embryo7.txt')
cv_embryo7 = np.loadtxt('cv_temp_embryo7.txt')
S1opt_cellA_embryo7 = np.loadtxt('Opt_S1A_embryo7.txt')/Stot_cellA_exp[7]
S1opt_cellB_embryo7 = np.loadtxt('Opt_S1B_embryo7.txt')/Stot_cellB_exp[7]
S1opt_cellC_embryo7 = np.loadtxt('Opt_S1C_embryo7.txt')/Stot_cellC_exp[7]
S1opt_cellD_embryo7 = np.loadtxt('Opt_S1D_embryo7.txt')/Stot_cellD_exp[7]

# Embryo 8 
Info_embryo8 = np.loadtxt('Imax_embryo8.txt')
cv_embryo8 = np.loadtxt('cv_temp_embryo8.txt')
S1opt_cellA_embryo8 = np.loadtxt('Opt_S1A_embryo8.txt')/Stot_cellA_exp[8]
S1opt_cellB_embryo8 = np.loadtxt('Opt_S1B_embryo8.txt')/Stot_cellB_exp[8]
S1opt_cellC_embryo8 = np.loadtxt('Opt_S1C_embryo8.txt')/Stot_cellC_exp[8]
S1opt_cellD_embryo8 = np.loadtxt('Opt_S1D_embryo8.txt')/Stot_cellD_exp[8]

# Embryo 9 
Info_embryo9 = np.loadtxt('Imax_embryo9.txt')
cv_embryo9 = np.loadtxt('cv_temp_embryo9.txt')
S1opt_cellA_embryo9 = np.loadtxt('Opt_S1A_embryo9.txt')/Stot_cellA_exp[9]
S1opt_cellB_embryo9 = np.loadtxt('Opt_S1B_embryo9.txt')/Stot_cellB_exp[9]
S1opt_cellC_embryo9 = np.loadtxt('Opt_S1C_embryo9.txt')/Stot_cellC_exp[9]
S1opt_cellD_embryo9 = np.loadtxt('Opt_S1D_embryo9.txt')/Stot_cellD_exp[9]

# Embryo 10 
Info_embryo10 = np.loadtxt('Imax_embryo10.txt')
cv_embryo10 = np.loadtxt('cv_temp_embryo10.txt')
S1opt_cellA_embryo10 = np.loadtxt('Opt_S1A_embryo10.txt')/Stot_cellA_exp[10]
S1opt_cellB_embryo10 = np.loadtxt('Opt_S1B_embryo10.txt')/Stot_cellB_exp[10]
S1opt_cellC_embryo10 = np.loadtxt('Opt_S1C_embryo10.txt')/Stot_cellC_exp[10]
S1opt_cellD_embryo10 = np.loadtxt('Opt_S1D_embryo10.txt')/Stot_cellD_exp[10]

# Embryo 11 
Info_embryo11 = np.loadtxt('Imax_embryo11.txt')
cv_embryo11 = np.loadtxt('cv_temp_embryo11.txt')
S1opt_cellA_embryo11 = np.loadtxt('Opt_S1A_embryo11.txt')/Stot_cellA_exp[11]
S1opt_cellB_embryo11 = np.loadtxt('Opt_S1B_embryo11.txt')/Stot_cellB_exp[11]
S1opt_cellC_embryo11 = np.loadtxt('Opt_S1C_embryo11.txt')/Stot_cellC_exp[11]
S1opt_cellD_embryo11 = np.loadtxt('Opt_S1D_embryo11.txt')/Stot_cellD_exp[11]


# Embryo 14 
Info_embryo14 = np.loadtxt('Imax_embryo14.txt')
cv_embryo14 = np.loadtxt('cv_temp_embryo14.txt')
S1opt_cellA_embryo14 = np.loadtxt('Opt_S1A_embryo14.txt')/Stot_cellA_exp[14]
S1opt_cellB_embryo14 = np.loadtxt('Opt_S1B_embryo14.txt')/Stot_cellB_exp[14]
S1opt_cellC_embryo14 = np.loadtxt('Opt_S1C_embryo14.txt')/Stot_cellC_exp[14]
S1opt_cellD_embryo14 = np.loadtxt('Opt_S1D_embryo14.txt')/Stot_cellD_exp[14]

# Embryo 15 
Info_embryo15 = np.loadtxt('Imax_embryo15.txt')
cv_embryo15 = np.loadtxt('cv_temp_embryo15.txt')
S1opt_cellA_embryo15 = np.loadtxt('Opt_S1A_embryo15.txt')/Stot_cellA_exp[15]
S1opt_cellB_embryo15 = np.loadtxt('Opt_S1B_embryo15.txt')/Stot_cellB_exp[15]
S1opt_cellC_embryo15 = np.loadtxt('Opt_S1C_embryo15.txt')/Stot_cellC_exp[15]
S1opt_cellD_embryo15 = np.loadtxt('Opt_S1D_embryo15.txt')/Stot_cellD_exp[15]

# Embryo 16 
Info_embryo16 = np.loadtxt('Imax_embryo16.txt')
cv_embryo16 = np.loadtxt('cv_temp_embryo16.txt')
S1opt_cellA_embryo16 = np.loadtxt('Opt_S1A_embryo16.txt')/Stot_cellA_exp[16]
S1opt_cellB_embryo16 = np.loadtxt('Opt_S1B_embryo16.txt')/Stot_cellB_exp[16]
S1opt_cellC_embryo16 = np.loadtxt('Opt_S1C_embryo16.txt')/Stot_cellC_exp[16]
S1opt_cellD_embryo16 = np.loadtxt('Opt_S1D_embryo16.txt')/Stot_cellD_exp[16]

# Embryo 17 
Info_embryo17 = np.loadtxt('Imax_embryo17.txt')
cv_embryo17 = np.loadtxt('cv_temp_embryo17.txt')
S1opt_cellA_embryo17 = np.loadtxt('Opt_S1A_embryo17.txt')/Stot_cellA_exp[17]
S1opt_cellB_embryo17 = np.loadtxt('Opt_S1B_embryo17.txt')/Stot_cellB_exp[17]
S1opt_cellC_embryo17 = np.loadtxt('Opt_S1C_embryo17.txt')/Stot_cellC_exp[17]
S1opt_cellD_embryo17 = np.loadtxt('Opt_S1D_embryo17.txt')/Stot_cellD_exp[17]


# Embryo 24 
Info_embryo24 = np.loadtxt('Imax_embryo24.txt')
cv_embryo24 = np.loadtxt('cv_temp_embryo24.txt')
S1opt_cellA_embryo24 = np.loadtxt('Opt_S1A_embryo24.txt')/Stot_cellA_exp[24]
S1opt_cellB_embryo24 = np.loadtxt('Opt_S1B_embryo24.txt')/Stot_cellB_exp[24]
S1opt_cellC_embryo24 = np.loadtxt('Opt_S1C_embryo24.txt')/Stot_cellC_exp[24]
S1opt_cellD_embryo24 = np.loadtxt('Opt_S1D_embryo24.txt')/Stot_cellD_exp[24]



# Pull together the data of all the embryos embryos
info_allembryos= np.vstack((Info_embryo0, Info_embryo1, Info_embryo2, Info_embryo4, \
                            Info_embryo5, Info_embryo6, Info_embryo7, Info_embryo8, \
                            Info_embryo9, Info_embryo10, Info_embryo11, \
                            Info_embryo14, Info_embryo15, Info_embryo16, Info_embryo17, \
                            Info_embryo24))

cv_allembryos = np.vstack((cv_embryo0, cv_embryo1, cv_embryo2, cv_embryo4, \
                           cv_embryo5, cv_embryo6, cv_embryo7, cv_embryo8, \
                           cv_embryo9, cv_embryo10, cv_embryo11, \
                           cv_embryo14, cv_embryo15, cv_embryo16, cv_embryo17, \
                           cv_embryo24))

S1A_allembryos = np.vstack((S1opt_cellA_embryo0, S1opt_cellA_embryo1, S1opt_cellA_embryo2, S1opt_cellA_embryo4, \
                            S1opt_cellA_embryo5, S1opt_cellA_embryo6,  S1opt_cellA_embryo7, S1opt_cellA_embryo8, \
                            S1opt_cellA_embryo9, S1opt_cellA_embryo10, S1opt_cellA_embryo11, \
                            S1opt_cellA_embryo14, S1opt_cellA_embryo15, S1opt_cellA_embryo16, S1opt_cellA_embryo17, \
                            S1opt_cellA_embryo24))

S1B_allembryos = np.vstack((S1opt_cellB_embryo0, S1opt_cellB_embryo1, S1opt_cellB_embryo2, S1opt_cellB_embryo4, \
                            S1opt_cellB_embryo5, S1opt_cellB_embryo6,  S1opt_cellB_embryo7, S1opt_cellB_embryo8, \
                            S1opt_cellB_embryo9, S1opt_cellB_embryo10, S1opt_cellB_embryo11, \
                            S1opt_cellB_embryo14, S1opt_cellB_embryo15, S1opt_cellB_embryo16, S1opt_cellB_embryo17, \
                            S1opt_cellB_embryo24))

S1C_allembryos = np.vstack((S1opt_cellC_embryo0, S1opt_cellC_embryo1, S1opt_cellC_embryo2, S1opt_cellC_embryo4, \
                            S1opt_cellC_embryo5, S1opt_cellC_embryo6, S1opt_cellC_embryo7, S1opt_cellC_embryo8, \
                            S1opt_cellC_embryo9, S1opt_cellC_embryo10, S1opt_cellC_embryo11, \
                            S1opt_cellC_embryo14, S1opt_cellC_embryo15, S1opt_cellC_embryo16, S1opt_cellC_embryo17, \
                            S1opt_cellC_embryo24))

S1D_allembryos = np.vstack((S1opt_cellD_embryo0, S1opt_cellD_embryo1, S1opt_cellD_embryo2, S1opt_cellD_embryo4, \
                            S1opt_cellD_embryo5, S1opt_cellD_embryo6,  S1opt_cellD_embryo7, S1opt_cellD_embryo8, \
                            S1opt_cellD_embryo9, S1opt_cellD_embryo10, S1opt_cellD_embryo11, \
                            S1opt_cellD_embryo14, S1opt_cellD_embryo15, S1opt_cellD_embryo16, S1opt_cellD_embryo17, \
                            S1opt_cellD_embryo24))


index_expdata = [0,1,2,3,4,5,6,7,8,9,10,11,15,16,17,24]


np.random.seed(16)
x_exp = np.random.normal(1,0.1, 26)

# Select only the data used
x_exp = x_exp[index_expdata]
S1A_exp = S1_cellA_exp[index_expdata]
S1B_exp = S1_cellB_exp[index_expdata]
S1C_exp = S1_cellC_exp[index_expdata]
S1D_exp = S1_cellD_exp[index_expdata]
StotA_exp = Stot_cellA_exp[index_expdata]
StotB_exp = Stot_cellB_exp[index_expdata]
StotC_exp = Stot_cellC_exp[index_expdata]
StotD_exp = Stot_cellD_exp[index_expdata]

S1tot_exp = S1tot_exp[index_expdata]

S1_max = 3000
S1_min = 1
S1vals = np.linspace(S1_min, S1_max,70)
S1A_grid, S1B_grid, S1C_grid = np.meshgrid(S1vals, S1vals, S1vals, indexing='ij')
S1 = np.logspace(-1e-7, np.log10(S1_max+500), 500)
eps = 1e-300

# --- Stockage des résultats ---
S1A_opts, S1B_opts, S1C_opts, S1D_opts = [], [], [], []

for i_embryo in range(len(index_expdata)):
    S_tot = S1tot_exp[i_embryo]
    
    # Création des args par embryon
    argsA = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v,
             Vs_v, Vrg_v, Qt_v, Rt_v, Erkt_v, StotA_exp[i_embryo]]
    argsB = [*argsA[:-1], StotB_exp[i_embryo]]
    argsC = [*argsA[:-1], StotC_exp[i_embryo]]
    argsD = [*argsA[:-1], StotD_exp[i_embryo]]
    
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

StotA_expLOL=StotA_exp.pop(0)
S1A_optsLOL=S1A_opt.pop(0)
plt.figure(figsize=(3.4,2.5))
plt.scatter(x_exp, S1A_exp/StotA_exp, alpha=0.65, edgecolor='k', color='orchid', marker='o')
plt.scatter(x_exp, S1B_exp/StotB_exp, alpha=0.65, edgecolor='k', color='tab:green', marker='o')
plt.scatter(x_exp, S1C_exp/StotC_exp, alpha=0.65, edgecolor='k', color='tab:blue', marker='o')
plt.scatter(x_exp, S1D_exp/StotD_exp, alpha=0.65, edgecolor='k', color='grey', marker='o')

plt.scatter(x_exp +1, S1A_opts/StotA_exp, alpha=0.65, edgecolor='k', color='orchid')
plt.scatter(x_exp +1, S1B_opts/StotB_exp, alpha=0.65, edgecolor='k', color='tab:green')
plt.scatter(x_exp +1, S1C_opts/StotC_exp, alpha=0.65, edgecolor='k', color='tab:blue')
plt.scatter(x_exp +1, S1D_opts/StotD_exp, alpha=0.65, edgecolor='k', color='grey')

plt.errorbar(2,np.mean(S1D_optimal) ,np.std(S1D_optimal), marker='o',markersize=3,color='black', capsize=5,mfc='black', mec='black', ls='none',zorder=2)

plt.ylabel('$S_1/S_{cell}$', fontsize=10)
plt.xticks([1, 2], ['Exp data', 'Optimal'], fontsize=10)
plt.xlim([0.5,2.5])

plt.tight_layout()
plt.show()



import matplotlib.pyplot as plt
import numpy as np

# Exemple : calculer les valeurs et écarts-types directement depuis tes données
def mean_std_str(data):
    return f"{np.mean(data):.2f} \u00B1 {np.std(data):.2f}"

cell_text = [
    [mean_std_str(S1D_opts/StotD_exp), mean_std_str(S1B_opts/StotB_exp), mean_std_str(S1C_opts/StotC_exp), mean_std_str(S1A_opts/StotA_exp)],
    [mean_std_str(S1D_exp/StotD_exp), mean_std_str(S1B_exp/StotB_exp), mean_std_str(S1C_exp/StotC_exp), mean_std_str(S1A_exp/StotA_exp)]
]
rows = ["Optimal", "Exp data"]
columns = ["a6.8", "a6.6", "a6.7", "a6.5"]

colors = [
    ["#d4dad2e6", '#d9ead3', '#cfe2f3', '#f4cccc'],  # ligne Optimal
    ["#d4dad2e6", '#d9ead3', '#cfe2f3', '#f4cccc']   # ligne Exp data
]

# Création du tableau seul
fig, ax = plt.subplots(figsize=(3, 1.5))
ax.axis('off')  # pas d'axes
the_table = ax.table(
    cellText=cell_text,
    rowLabels=rows,
    colLabels=columns,
    cellColours=colors,
    loc='center'
)
the_table.auto_set_font_size(False)
the_table.set_fontsize(8)

plt.show()





for i_embryo in range(len(index_expdata)):
    S_tot = S1tot_exp[i_embryo]
    
    # Création des args par embryon
    argsA = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v,
             Vs_v, Vrg_v, Qt_v, Rt_v, Erkt_v, StotA_exp[i_embryo]]
    argsB = [*argsA[:-1], StotB_exp[i_embryo]]
    argsC = [*argsA[:-1], StotC_exp[i_embryo]]
    argsD = [*argsA[:-1], StotD_exp[i_embryo]]
 
    a = S1A_exp[i_embryo]
    b = S1B_exp[i_embryo]
    c = S1C_exp[i_embryo]
    d = S1D_exp[i_embryo]
       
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

    MI_grid = Hmix - 0.25 * (HA + HB + HC + HD)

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