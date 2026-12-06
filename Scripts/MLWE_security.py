from math import *
from model_BKZ import *

log_infinity = 9999

#Giant Step
GSTEPS_b = 10
GSTEPS_m = 50

#baby step scan factor [-GSTEPS_b,GSTEPS_b]*BSF, [-GSTEPS_m,GSTEPS_m]*BSF
BSF = 2

#Baby step
BSTEPS_b = 1
BSTEPS_m = 5

class MLWEParameterSet:
    def __init__(self, n, d, m, ks, ke, q, distr="binomial"):
        self.n = n          # Ring Dimension
        self.d = d          # MLWE Dimension (over the ring)
        self.m = m          # Number of Ring-Samples
        self.ks = ks        # secret Parameter
        self.ke = ke        # Error Parameter
        self.q = q          # Modulus
        self.distr = distr  # Type of distribution : binomial or uniform (parameter k)

def primal_cost(q, n, m, s, b, scale =1., cost_svp=svp_classical, verbose=False):
    """ Return the cost of the primal attack using m samples and blocksize b (infinity = fail)
    """
    # d = n + m + 1
    
    ss = s/scale
    glv = m*(log(q) + log(1.0/scale)) + log(ss)
    
    nn = int(ceil(glv/log(q))) #resacle the lattice, increasing the volume by scale^n
    mm = m + n + 1 - nn
    
    if mm <=0 or nn <= 0:
    	return log_infinity
    
    if verbose:
        print("Primal attacks uses block-size %d and %d samples"%(b, m))
    
    if ss * sqrt(b) < BKZ_last_block_length(q, nn, mm, b, glv):
        return cost_svp(b)
    else:
        return log_infinity

def dual_cost(q, n, m, s, b, scale =1., cost_svp=svp_classical, verbose=False):
    """ Return the cost of the dual attack using m samples and blocksize b (infinity = fail)
    """
    #d = n + m
    ss = s
    
    c = scale * sqrt(1.*m/n)
    	
    glv = n*log(q) - n *log(c)
    	
    nn = int(ceil(glv/log(q))) #resacle the lattice, decreasing the volume by scale^n
    mm = m + n - nn
    
    if mm <=0 or nn <= 0:
    	return log_infinity
    	
    l = BKZ_first_length(q, nn, mm, b, glv)
    l = l* sqrt(2.0*m/(m+n)) 
    tau = l * ss / q
    log2_eps = - 2 * pi * pi * tau**2 / log(2) + 2
    log2_R = max(0, - 2 * log2_eps - nvec_sieve(b))
    if verbose:
        print ("Dual attacks uses block-size %d and %d samples"%(b, m))
        print ("shortest vector used has length l=%.2f, q=%d, `l<q'= %d,`l/q<sqrt(n/12)'= %d"%(l, q, l<q,l/q<sqrt(n/12)))
        print ("log2(epsilon) = %.2f, log2 nvector per run %.2f"%(log2_eps, nvec_sieve(b)))
    return cost_svp(b) + log2_R
    
    
def MLWE_optimize_attack(q, n, max_m, s, scale =1., cost_attack=primal_cost, cost_svp=svp_classical, verbose=True):
    """ Find optimal parameters for a given attack
    """
    best_cost = log_infinity
    best_m = max_m
    best_b = 50
    for b in range(50, n+max_m, GSTEPS_b):
        if cost_svp(b) > best_cost:
            break
        for m in range(max(1, b-n), max_m, GSTEPS_m):
            cost = cost_attack(q, n, m, s, b, scale, cost_svp)
            if cost<best_cost:
                best_cost = cost
                best_m = m
                best_b = b
                
    #cost_attack(q, n, best_m, s, best_b, scale, cost_svp=svp_classical, verbose=verbose)
    
    bs = max(50,best_b - BSF*GSTEPS_b)
    be = min(max_m, best_b + BSF*GSTEPS_b)
    ms = max(1,best_m - BSF*GSTEPS_m)
    me = min(max_m, best_m + BSF*GSTEPS_m)
    
    for b in range(bs, be, BSTEPS_b):
        if cost_svp(b) > best_cost:
            break
        for m in range(max(1, b-n), max_m, BSTEPS_m):
            cost = cost_attack(q, n, m, s, b, scale, cost_svp)
            if cost<best_cost:
                best_cost = cost
                best_m = m
                best_b = b
                

    cost_attack(q, n, best_m, s, best_b, scale, cost_svp=svp_classical, verbose=verbose)
    return (best_m, best_b, best_cost)


def check_eq(m_pc, m_pq):
    if (m_pc != m_pq):
        print("m and b not equals among the two models, m_pc=%d, m_pq=%d",m_pc,m_pq)


def MLWE_summarize_attacks(ps):
    """ Create a report on the best primal and dual BKZ attacks on an MLWE instance
    """
    q = ps.q
    n = ps.n * ps.d
    max_m = ps.n * ps.m 
    
    if ps.distr=="binomial":
        ke = sqrt(ps.ke /2.)
    elif ps.distr=="uniform":
        ke = sqrt(sum([i**2 for i in range(-ps.ke, ps.ke+1)])/(2.*ps.ke+1.))
    else:
        raise ValueError("Unknown distribution "+ps.distr)
    
    if ps.distr=="binomial":
        ks = sqrt(ps.ks /2.)
    elif ps.distr=="uniform":
        ks = sqrt(sum([i**2 for i in range(-ps.ks, ps.ks+1)])/(2.*ps.ks+1.))
    else:
        raise ValueError("Unknown distribution "+ps.distr)
    
    scale = ke/ks
    s = ke
    
    m_pp = 0
    b_pp = 0
    c_pp = 0
    
    (m_pc, b_pc, c_pc) = MLWE_optimize_attack(q, n, max_m, s, scale, cost_attack=primal_cost, cost_svp=svp_classical, verbose=True)
    (m_pq, b_pq, c_pq) = MLWE_optimize_attack(q, n, max_m, s, scale, cost_attack=primal_cost, cost_svp=svp_quantum, verbose=False)		
    check_eq(m_pc, m_pq)
    check_eq(b_pc, b_pq)

    print("Primal: %d & %d & %d & %d "%(m_pq, b_pq, int(floor(c_pc)), int(floor(c_pq))))
    print()
    
    (m_pc, b_pc,c_pc) = MLWE_optimize_attack(q, n, max_m, s, scale, cost_attack=dual_cost, cost_svp=svp_classical, verbose=True)
    (m_pq, b_pq,c_pq) = MLWE_optimize_attack(q, n, max_m, s, scale, cost_attack=dual_cost, cost_svp=svp_quantum, verbose=False)

    check_eq(m_pc, m_pq)
    check_eq(b_pc, b_pq)

    print("Dual:   %d & %d & %d & %d "%(m_pq, b_pq, int(floor(c_pc)), int(floor(c_pq))))