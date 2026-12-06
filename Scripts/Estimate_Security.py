from math import *
from proba_util import *
from MLWE_security import MLWE_summarize_attacks, MLWEParameterSet
from MSIS_security import MSIS_summarize_attacks, MSISParameterSet


# A in R_q^{k \times l}
# key dimension l, samples k

class ParameterSet:
    def __init__(self, n,  k, l, eta1, eta2, beta1, beta2, q, d, c, w, gamma1, gamma2, gamma3 = 0):
        self.n = n         		#ring dimension
        self.k = k         		#number of samples
        self.l = l         		#key dimension
        self.q = q         		#modulus
        self.d = d         		# d bits for compressing pk
        self.eta1= eta1    		# uniform distribution for the RLWE secret s
        self.eta2 = eta2   		# unfirom distribution for the (R)LWE error
        self.beta1 = beta1  	#rejection for security
        self.beta2 = beta2  	#	rejection for correctness
        self.c = c    				# number of challenge bits
        self.gamma1 = gamma1  # for rejection signature
        self.gamma2 = gamma2  # for rejection signature correctness
        
        if gamma3 == 0:
        	self.gamma3 = 2*gamma2 + 1 # Dilithium's default parameter
        else:
        	self.gamma3 = gamma3 # enchanded rejection
        		
       	self.w = w #the number of 1's in h
        


#key security 
def Scheme_to_MLWE(kps):
    return MLWEParameterSet(kps.n, kps.l, kps.k, kps.eta1, kps.eta2, kps.q, "uniform")


#strong unforgeability    
def Scheme_to_MSIS(kps,UseDilithiumModel=True):
		B1 = 2*(kps.gamma1 - kps.beta1)
		if UseDilithiumModel:
			B1 = B2 = max(B1,2*kps.gamma3)
		else:
			B2 = 2*kps.gamma3
		
		return MSISParameterSet(kps.n, kps.k, kps.l + kps.k +1, B1, B2, kps.q)
    
def communication_costs(ps):
		pk = ps.n/8.*ps.k*(ceil(log(ps.q,2))-ps.d)+32
		sigma = ps.n/8.*ps.l*(ceil(log(2.0*(ps.gamma1-ps.beta1),2.0))) + ps.w + ps.n/256*ps.k + 32
		return pk, sigma, pk+sigma


def repetition(ps):
		
		if ps.q == 8380417:
			r1 = ((2.*(ps.gamma1-ps.beta1)-1)/(2.*ps.gamma1))**(-ps.l*ps.n)
			if ps.gamma3 == 2*ps.gamma2 + 1:# Dilithium
				r2 = ((2.*(ps.gamma2-ps.beta2)-1)/(2.*ps.gamma2))**(-ps.k*ps.n)
			else:# P-X
				r2 = ((2.*(ps.gamma2-ps.beta2-ps.eta1))/(2.*ps.gamma2))**(-ps.k*ps.n)
		else: #C-X
			r1 = ((2.*(ps.gamma1-ps.beta1))/(2.*ps.gamma1))**(-ps.l*ps.n)
			r2 = ((2.*(ps.gamma2-ps.beta2-ps.eta1))/(2.*ps.gamma2))**(-ps.k*ps.n)
		
		return r1,r2, r1*r2
		
def summarize(ps,isDilithium=False):
    print ("params: ", ps.__dict__)
    print ("Repet.: ", repetition(ps))
    print ("com costs: ", communication_costs(ps))

    


if __name__ == "__main__":
    # Parameter sets
    
    
    #Dilithium 
    q = 8380417
    dnps1 = ParameterSet(256, 4, 4, 2, 2, 2*39, 2*39, q, 13, 39, 80, 2**17, int((q-1)/88))
    dnps2 = ParameterSet(256, 6, 5, 4, 4, 4*49, 4*49, q, 13, 49, 55, 2**19, int((q-1)/32))
    dnps3 = ParameterSet(256, 8, 7, 2, 2, 2*60, 2*60, q, 13, 60, 75, 2**19, int((q-1)/32))
    
    #speed optimized
    
    snps1 = ParameterSet(256, 4, 4, 2, 2, 2*39, 2*39, q, 13, 39, 60, 2**17, int((q-1)/62),185168)
    snps2 = ParameterSet(256, 6, 5, 4, 4, 4*49, 4*49, q, 14, 49, 70, 2**19, int((q-1)/22),495928)
    snps3 = ParameterSet(256, 8, 7, 2, 2, 2*60, 2*60, q, 14, 60, 100, 2**19, int((q-1)/22),509928)
    
    #size optimized
    q = 2081281
    cnps1 = ParameterSet(256, 4, 4, 1, 1, 1*39, 1*39, q, 13, 39, 62, 2**15, int(q/16),180080)
    cnps2 = ParameterSet(256, 6, 5, 2, 2, 2*49, 2*49, q, 13, 49, 54, 2**17, int((q-1)/8),315160)
    cnps3 = ParameterSet(256, 8, 7, 1, 1, 1*60, 1*60, q, 13, 60, 75, 2**17, int((q-1)/8),324160)
    
    
    #enchanced security
    q = 8380417
    ecnps1 = ParameterSet(256, 4, 4, 2, 4, 2*39, 4*39, q, 13, 39, 80, 2**16, int((q-1)/32),311964)
    ecnps3 = ParameterSet(256, 8, 7, 2, 3, 2*60, 3*60, q, 13, 60, 75, 2**18, int((q-1)/12),762871)
    
    
    
    
def Print_restult(name,ps,tag=True):   
    print (name)
    print ("--------------------")
    summarize(ps)
    print ("SIS Attack:")
    MSIS_summarize_attacks(Scheme_to_MSIS(ps,tag))
    print ("LWE Attack:")
    MLWE_summarize_attacks(Scheme_to_MLWE(ps))
    print()
    print()


"""
Print_restult("Dilihtum PARAMS I:",dnps1)
Print_restult("Dilihtum PARAMS II:",dnps2)
Print_restult("Dilihtum PARAMS III:",dnps3)

Print_restult("Speed-Opt PARAMS I:",snps1)
Print_restult("Speed-Opt PARAMS II:",snps2)
Print_restult("Speed-Opt PARAMS III:",snps3)

Print_restult("Compt-Opt PARAMS I:",cnps1,False)
Print_restult("Compt-Opt PARAMS II:",cnps2,False)
Print_restult("Compt-Opt PARAMS III:",cnps3,False)
"""

Print_restult("Secur-Enh PARAMS I:",ecnps1,False)
Print_restult("Secur-Enh PARAMS III:",ecnps3,False)


