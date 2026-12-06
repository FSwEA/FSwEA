from math import *
import math
from model_BKZ import *
from proba_util import *

log_infinity = 9999


#Giant Step
GSTEPS_b = 10
GSTEPS_m = 50

#baby step scan factor [-GSTEPS_b,GSTEPS_b]*BSF, [-GSTEPS_m,GSTEPS_m]*BSF
BSF = 2

#Baby step
BSTEPS_b = 1
BSTEPS_m = 5

class MSISParameterSet:
    def __init__(self, n, d, m, alpha, beta,q):
        self.n = n          # Ring Dimension
        self.d = d          # MSIS Dimension (over the ring)  (n*d) * (n*m) 
        self.m = m          # Number of Ring-Samples
        self.alpha = alpha  #infinity_bound of the first part of the solution
        self.beta = beta    # infinity_bound of the second part of the solution
        self.q = q          # Modulus


def SIS_cost(q, n, m, b, m1, lB, sB, cost_svp=svp_classical, verbose=False): 
    #the solution has the first m1 elment with infinity norm lB
    #and the last m - m1 element with infity norm sB < lB
    
    if b > m:
    	return log_infinity
    	
    glv = n*log(q) + (m-m1)*log(1.0*lB/sB)
    
    (i_beg,i_end,L)=construct_BKZ_shape_randomized(q, n, m-n, b,glv)
    s = exp(L[0])/sqrt(i_end - i_beg + 1)
    log2_eps = (i_end-i_beg) * log(gaussian_center_weight(s, lB),2.0)
    log2_R = max(0, -log2_eps - nvec_sieve(b))
    if verbose:
    		print("SIS attacks uses block-size %d and %d samples"%(b, m))
    return cost_svp(b) + log2_R
            
def MSIS_optimize_attack(q, n, k, l, alpha, beta, cost_attack = SIS_cost, cost_svp=svp_classical, verbose=True):
    """ Find optimal parameters for a given attack
    """
    best_cost = log_infinity
    if alpha > beta:
    	lB = alpha
    	sB = beta
    else:
    	lB = beta
    	sB = alpha
    				
    m = n*(k+l+1)
    
    best_m = m
    best_b = 50
    best_m1 = m
    
    for b in range(50, m, GSTEPS_b):
        if cost_svp(b) > best_cost:
            break
        #for w in range(n*(k+1) + 1, m, GSTEPS_m):
        for w in range(n*k + 1, m, GSTEPS_m):
        		if alpha > beta:
        			m1 = n*k
        		else:
        			m1 = min(w,n*l)
        				
        		cost = cost_attack(q, n*k, w, b, m1, lB, sB, cost_svp)
        		if cost<best_cost:
        			best_cost = cost
        			best_m = w
        			best_b = b
        			best_m1 = m1
        			
    #cost_attack(q, n*k, best_m, best_b, best_m1,lB, sB, cost_svp,verbose)
    
    bs = max(50,best_b - BSF*GSTEPS_b)
    be = min(m, best_b + BSF*GSTEPS_b)
    ms = max(n*(k+1) + 1,best_m - BSF*GSTEPS_m)
    me = min(m, best_m + BSF*GSTEPS_m)
    
    
    for b in range(bs, be, BSTEPS_b):
        if cost_svp(b) > best_cost:
            break
        for w in range(max(n*k+ 1,b), m, BSTEPS_m):
        		if alpha > beta:
        			m1 = n*k
        		else:
        			m1 = min(w,n*l)
        				
        		cost = cost_attack(q, n*k, w, b, m1, lB, sB, cost_svp)
        		if cost<best_cost:
        			best_cost = cost
        			best_m = w
        			best_b = b
        			best_m1 = m1
        			
    cost_attack(q, n*k, best_m, best_b, best_m1,lB, sB, cost_svp,verbose)
    
    return (best_m, best_b, best_cost)


def check_eq(m_pc, m_pq):
    if (m_pc != m_pq):
        print("m and b not equals among the two models, m_pc=%d, m_pq=%d",m_pc,m_pq)

def MSIS_summarize_attacks(ps):
    """ Create a report on lattice attacks on an MSIS instance
    """
    q = ps.q
    alpha = ps.alpha
    beta = ps.beta
    
    n = ps.n
    k = ps.d
    l = ps.m - ps.d -1
    
    m_pp = 0
    b_pp = 0
    c_pp = 0
    
    (m_pc, b_pc, c_pc) = MSIS_optimize_attack(q, n, k, l, alpha, beta, cost_attack = SIS_cost, cost_svp=svp_classical, verbose=True)
    (m_pq, b_pq, c_pq) = MSIS_optimize_attack(q, n, k, l, alpha, beta, cost_attack = SIS_cost, cost_svp=svp_quantum, verbose=False)

    check_eq(m_pc, m_pq)
    check_eq(b_pc, b_pq)

    print("SIS & %d & %d & %d & %d & %d "%(m_pq, b_pq, int(floor(c_pc)), int(floor(c_pq)), int(floor(c_pp))))