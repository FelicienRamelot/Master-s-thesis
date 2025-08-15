import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import xlogy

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
S1max = Scell_v/2 # Maximum surface exposed to FGF

# The surface exposed to FGF (S1) is related to the surface exposed to ephrin (S2) through:
# S2 = A*S1+B*Scell  (Eq.5) 
A = -1.1265
B = 0.9092


S1_values = np.linspace(.1,3000,50) 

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



def inputrangeS1(S1_max, lb= -5, num=50):
    S1m = 10**S1_max
    
    S1_temp1= np.logspace(lb, S1_max,num)
    S1_temp2= S1m-S1_temp1
    S1_temp= np.sort(np.concatenate((S1_temp1, S1_temp2), 0))

    return S1_temp

args = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, Scell_v]


S1max=6000
S1_values = inputrangeS1(np.log10(S1max),lb=-5,num=200)[1:]
E_values = np.array([ERK(S1, args) for S1 in S1_values[:]])

def conditional_P_ES(S1, args):

    mean_E = ERK(S1,args=args)
    noise = sigma(S1,args=args)
  
    return  norm.pdf(E_values, loc=mean_E, scale=noise)
 

P_gc = np.array([conditional_P_ES(S, args=args) for S in S1_values]).T
P_gc = np.clip(P_gc, 1e-300, 1)
P_gc /= P_gc.sum(axis=1, keepdims=True)



def bisec(S1, P_ES, P_SE, args, S1tot=100, la=1, lb=-1, th=1e-5, verbose=False):
    Scell = args[-1]

    if S1tot > Scell:
        return 'S1tot is too high'

    def compute_S1mean(l):
         
        exponent = np.sum(P_ES * np.log(P_SE), axis=0) - l * S1
        exponent -= np.max(exponent)  # pour éviter les très grandes valeurs
        P = np.exp(exponent)
        Z = np.sum(P)
        P /= Z  
        return np.sum(P*S1),P,Z

    # Check bounds
    S1mean_a, _, _ = compute_S1mean(la)
    S1mean_b, P, Z = compute_S1mean(lb)

    if S1mean_a > S1tot:
        if verbose: print(f"<S1>(la) = {S1mean_a:.6f} > S1tot")
        return 'The lower bound on l (la) is too low'

    if S1mean_b < S1tot:
        if verbose: print(f"<S1>(lb) = {S1mean_b:.6f} < S1tot")
        return 'The upper bound on l (lb) is too high'

    # Bisection loop
    diff = float('inf')
    while diff >= th:
        lc = (la + lb) / 2
        S1mean_c, Pc, Zc = compute_S1mean(lc)
        diff = float(abs(S1tot - S1mean_c))

        if verbose:
            print(f"lc = {lc:.6e}, ⟨S1⟩ = {S1mean_c:.6f}, diff = {diff:.2e}")

        if S1tot > S1mean_c:
            la = lc
        else:
            lb = lc

    # Final normalized distribution
    l = lc
    exponent = np.sum(P_ES * np.log(P_SE), axis=0) - l * S1
    exponent -= np.max(exponent)
    P_final = np.exp(exponent)
    Z_final = np.sum(P_final)

    return P_final / Z_final


def BA(P_gc, S1tot, n_iter, verbose=False):
    n_g, n_c = P_gc.shape
    P_c = np.ones(n_c) / n_c  # prior uniforme sur les c

    for i in range(n_iter):
        # Étape 1 : marginale P(g)
        P_g = np.sum(P_gc * P_c, axis=1)
        P_g = np.clip(P_g, 1e-300, 1)
        P_g /= np.sum(P_g)  # <-- normalisation utile si instabilités

        # Étape 2 : joint P(g,c)
        P_joint = P_gc * P_c
        P_joint = np.clip(P_joint, 1e-300, 1)
        P_joint /= np.sum(P_joint)  # <-- indispensable ici aussi

        # Étape 3 : conditionnelle inverse P(c|g)
        P_cg = P_joint / P_g[:, None]
        P_cg /= np.sum(P_cg, axis=1, keepdims=True)  # ← garantit que P(c|g) est normalisée

        # Étape 4 : mise à jour de P(c)
        P_c_new = bisec(S1_values, P_gc, P_cg, args=args, S1tot=S1tot)
        P_c_new = np.clip(P_c_new, 1e-300, 1)
        P_c_new /= np.sum(P_c_new)

        if verbose:
            delta = np.linalg.norm(P_c_new - P_c, 1)
            print(f"Iteration {i+1}: ΔP_c = {delta:.2e}")

        P_c = P_c_new

    # Normalisation finale (par sûreté)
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

from scipy.signal import convolve

capacities = []
points = np.linspace(50,3000,100)
for point in points:
    input, capacity = BA(P_gc,point,10)
    capacities.append(capacity)





def maxInfo_S1tot(S1, args, S1tot= 100, la=1e-2, lb=0, th= 100):
        
    Scell = args[-1]
    
    # Check that S1tot < Scell
    if S1tot > Scell:
        return 'S1tot is too high'
    
    Erk = ERK(S1, args=args) 
    sigm = sigma(S1, args=args)
    dErk = dERK(S1, args=args)
    
    # Find the best value of l with the bisection method:
    
    # Check that <S1>(la) < S1tot and  <S1>(lb) > S1tot
    Pa = 1/np.sqrt(2*np.pi*np.exp(1))*np.abs(dErk)/sigm*np.exp(-la*S1) # Compute the opt distrib for l=la
    Pb = 1/np.sqrt(2*np.pi*np.exp(1))*np.abs(dErk)/sigm*np.exp(-lb*S1) # Compute the opt distrib for l=lb
    
    Za = np.trapz(Pa,S1) # Compute the normalization constant
    Zb = np.trapz(Pb,S1)
    
    S1mean_a = np.trapz(Pa/Za*S1, S1) # Compute <S1>(la)
    S1mean_b = np.trapz(Pb/Zb*S1, S1) # Compute <S1>(lb)
    
    if S1mean_a > S1tot: 
        print('<S1>(la)=',S1mean_a)
        return 'The lower bound on l (la) is too low'
        
    if S1mean_b < S1tot: 
        print('<S1>(lb)=',S1mean_b)
        return 'The upper bound on l (lb) is too high'
    
    lc = (la+lb)/2
    Pc = 1/np.sqrt(2*np.pi*np.exp(1))*np.abs(dErk)/sigm*np.exp(-lc*S1) # Compute the opt distrib for l=lc
    Zc = np.trapz(Pc,S1)
    S1mean_c = np.trapz(Pc/Zc*S1, S1) # Compute <S1>(lc)
    
    diff0 = np.abs(S1tot- S1mean_c).tolist()
    diff = np.abs(S1tot- S1mean_c).tolist()

    while (diff>= th): 
        lc = (la+lb)/2
        Pa = 1/np.sqrt(2*np.pi*np.exp(1))*np.abs(dErk)/sigm*np.exp(-la*S1) # Compute the opt distrib for l=la
        Za = np.trapz(Pa,S1)
        S1mean_a = np.trapz(Pa/Za*S1, S1) # Compute <S1>(la)
        
        Pc = 1/np.sqrt(2*np.pi*np.exp(1))*np.abs(dErk)/sigm*np.exp(-lc*S1) # Compute the opt distrib for l=lc
        Zc = np.trapz(Pc,S1)
        S1mean_c = np.trapz(Pc/Zc*S1, S1) # Compute <S1>(lc)
        
        diff = np.abs(S1tot- S1mean_c).tolist()
        
        if S1tot > S1mean_c:
            la=lc
        else:
            lb=lc
    
    l = lc
    
    # Compute the optimal distr and the max information
    P = 1/np.sqrt(2*np.pi*np.exp(1))*np.abs(dErk)/sigm*np.exp(-l*S1)
    Z = np.trapz(P,S1) 
    S1mean = np.trapz(P/Z*S1, S1) 
    I= np.log2(Z)+l/np.log(2)*S1tot
    
    return I, P/Z




S1tot_temp = np.linspace(50,3000, 200)

Smax= Scell_v
S1_temp = inputrangeS1( np.log10(Smax),lb= -15, num=200)[1:] 

args = [kd_plus_v, kd_minus_v, ke_plus_v, ke_minus_v, c_v, e_v, k_v, Ks_v, Krg_v, Vs_v, Vrg_v, Qt_v,\
       Rt_v, Erkt_v, Scell_v]

# Compute the maximal transmitted information as a function of S1tot
I_S1tot = []
Pstar_S1tot = []   
for i in range(len(S1tot_temp)):
    IS1_max_S1tot, PS1_S1tot = maxInfo_S1tot(S1_temp, args, S1tot= S1tot_temp[i], la=1e0, lb=-1e-1, th=0.1)
    I_S1tot.append(IS1_max_S1tot)
    Pstar_S1tot.append(PS1_S1tot)
    
    

color = cm.YlOrRd(np.linspace(0.1, 1, len(S1tot_temp)))

fig, ax = plt.subplots()
ax.plot(S1tot_temp, I_S1tot, '-', color='k', label='Small noise approximation')
ax.plot(points, capacities, '-', color='r', label='Blahut-Arimoto')
ax.set_ylabel('I*($S_1$; E*) (bits)')
ax.set_xlabel('$S_1^{mean}$ $(\\mu m^2)$')
ax.legend()
plt.show()






