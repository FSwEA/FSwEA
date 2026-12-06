#include <stdint.h>
#include "params.h"
#include "poly.h"
#include "ntt.h"
#include "reduce.h"
#include "rounding.h"
#include "symmetric.h"

#ifdef DBENCH
#include "test/cpucycles.h"
extern const uint64_t timing_overhead;
extern uint64_t *tred, *tadd, *tmul, *tround, *tsample, *tpack;
#define DBENCH_START() uint64_t time = cpucycles()
#define DBENCH_STOP(t) t += cpucycles() - time - timing_overhead
#else
#define DBENCH_START()
#define DBENCH_STOP(t)
#endif

/*************************************************
* Name:        poly_reduce
*
* Description: Inplace reduction of all coefficients of polynomial to
*              representative in [-6283009,6283007].
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_reduce(poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    a->coeffs[i] = reduce32(a->coeffs[i]);

  DBENCH_STOP(*tred);
}

/*************************************************
* Name:        poly_caddq
*
* Description: For all coefficients of in/out polynomial add Q if
*              coefficient is negative.
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_caddq(poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    a->coeffs[i] = caddq(a->coeffs[i]);

  DBENCH_STOP(*tred);
}

/*************************************************
* Name:        poly_freeze
*
* Description: Inplace reduction of all coefficients of polynomial to
*              standard representatives.
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_freeze(poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    a->coeffs[i] = freeze(a->coeffs[i]);

  DBENCH_STOP(*tred);
}

/*************************************************
* Name:        poly_add
*
* Description: Add polynomials. No modular reduction is performed.
*
* Arguments:   - poly *c: pointer to output polynomial
*              - const poly *a: pointer to first summand
*              - const poly *b: pointer to second summand
**************************************************/
void poly_add(poly *c, const poly *a, const poly *b)  {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    c->coeffs[i] = a->coeffs[i] + b->coeffs[i];

  DBENCH_STOP(*tadd);
}

/*************************************************
* Name:        poly_sub
*
* Description: Subtract polynomials. No modular reduction is
*              performed.
*
* Arguments:   - poly *c: pointer to output polynomial
*              - const poly *a: pointer to first input polynomial
*              - const poly *b: pointer to second input polynomial to be
*                               subtraced from first input polynomial
**************************************************/
void poly_sub(poly *c, const poly *a, const poly *b) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    c->coeffs[i] = a->coeffs[i] - b->coeffs[i];

  DBENCH_STOP(*tadd);
}

/*************************************************
* Name:        poly_shiftl
*
* Description: Multiply polynomial by 2^D without modular reduction. Assumes
*              input coefficients to be less than 2^{31-D} in absolute value.
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_shiftl(poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    a->coeffs[i] <<= D;

  DBENCH_STOP(*tmul);
}

/*************************************************
* Name:        poly_ntt
*
* Description: Inplace forward NTT. Coefficients can grow by
*              8*Q in absolute value.
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_ntt(poly *a) {
  DBENCH_START();

  ntt(a->coeffs);

  DBENCH_STOP(*tmul);
}

/*************************************************
* Name:        poly_invntt_tomont
*
* Description: Inplace inverse NTT and multiplication by 2^{32}.
*              Input coefficients need to be less than Q in absolute
*              value and output coefficients are again bounded by Q.
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_invntt_tomont(poly *a) {
  DBENCH_START();

  invntt_tomont(a->coeffs);

  DBENCH_STOP(*tmul);
}

/*************************************************
* Name:        poly_pointwise_montgomery
*
* Description: Pointwise multiplication of polynomials in NTT domain
*              representation and multiplication of resulting polynomial
*              by 2^{-32}.
*
* Arguments:   - poly *c: pointer to output polynomial
*              - const poly *a: pointer to first input polynomial
*              - const poly *b: pointer to second input polynomial
**************************************************/
void poly_pointwise_montgomery(poly *c, const poly *a, const poly *b) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    c->coeffs[i] = montgomery_reduce((int64_t)a->coeffs[i] * b->coeffs[i]);

  DBENCH_STOP(*tmul);
}

/*************************************************
* Name:        poly_power2round
*
* Description: For all coefficients c of the input polynomial,
*              compute c0, c1 such that c mod Q = c1*2^D + c0
*              with -2^{D-1} < c0 <= 2^{D-1}. Assumes coefficients to be
*              standard representatives.
*
* Arguments:   - poly *a1: pointer to output polynomial with coefficients c1
*              - poly *a0: pointer to output polynomial with coefficients c0
*              - const poly *a: pointer to input polynomial
**************************************************/
void poly_power2round(poly *a1, poly *a0, const poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    a1->coeffs[i] = power2round(&a0->coeffs[i], a->coeffs[i]);

  DBENCH_STOP(*tround);
}

/*************************************************
* Name:        poly_decompose
*
* Description: For all coefficients c of the input polynomial,
*              compute high and low bits c0, c1 such c mod Q = c1*ALPHA + c0
*              with -ALPHA/2 < c0 <= ALPHA/2 except c1 = (Q-1)/ALPHA where we
*              set c1 = 0 and -ALPHA/2 <= c0 = c mod Q - Q < 0.
*              Assumes coefficients to be standard representatives.
*
* Arguments:   - poly *a1: pointer to output polynomial with coefficients c1
*              - poly *a0: pointer to output polynomial with coefficients c0
*              - const poly *a: pointer to input polynomial
**************************************************/
void poly_decompose(poly *a1, poly *a0, const poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    a1->coeffs[i] = decompose(&a0->coeffs[i], a->coeffs[i]);

  DBENCH_STOP(*tround);
}

/*************************************************
* Name:        poly_make_hint
*
* Description: Compute hint polynomial. The coefficients of which indicate
*              whether the low bits of the corresponding coefficient of
*              the input polynomial overflow into the high bits.
*
* Arguments:   - poly *h: pointer to output hint polynomial
*              - const poly *a0: pointer to low part of input polynomial
*              - const poly *a1: pointer to high part of input polynomial
*
* Returns number of 1 bits.
**************************************************/
unsigned int poly_make_hint(poly *h, const poly *a0, const poly *a1) {
  unsigned int i, s = 0;
  DBENCH_START();

  for(i = 0; i < N; ++i) {
    h->coeffs[i] = make_hint(a0->coeffs[i], a1->coeffs[i]);
    s += h->coeffs[i];
  }

  DBENCH_STOP(*tround);
  return s;
}

/*************************************************
* Name:        poly_use_hint
*
* Description: Use hint polynomial to correct the high bits of a polynomial.
*
* Arguments:   - poly *b: pointer to output polynomial with corrected high bits
*              - const poly *a: pointer to input polynomial
*              - const poly *h: pointer to input hint polynomial
**************************************************/
void poly_use_hint(poly *b, const poly *a, const poly *h) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    b->coeffs[i] = use_hint(a->coeffs[i], h->coeffs[i]);

  DBENCH_STOP(*tround);
}

/*************************************************
* Name:        poly_chknorm
*
* Description: Check infinity norm of polynomial against given bound.
*              Assumes input coefficients were reduced by reduce32().
*
* Arguments:   - const poly *a: pointer to polynomial
*              - int32_t B: norm bound
*
* Returns 0 if norm is strictly smaller than B <= (Q-1)/8 and 1 otherwise.
**************************************************/
int poly_chknorm(const poly *a, int32_t B) {
  unsigned int i;
  int32_t t;
  DBENCH_START();

  if(B > (Q-1)/8)
    return 1;

  for(i = 0; i < N; ++i) {
    t = a->coeffs[i] >> 31;
    t = a->coeffs[i] - (t & 2*a->coeffs[i]);

    if(t >= B) {
      DBENCH_STOP(*tsample);
      return 1;
    }
  }

  DBENCH_STOP(*tsample);
  return 0;
}

/*************************************************
* Name:        rej_uniform
*
* Description: Sample uniformly random coefficients in [0, Q-1] by
*              performing rejection sampling on array of random bytes.
*
* Arguments:   - int32_t *a: pointer to output array (allocated)
*              - unsigned int len: number of coefficients to be sampled
*              - const uint8_t *buf: array of random bytes
*              - unsigned int buflen: length of array of random bytes
*
* Returns number of sampled coefficients. Can be smaller than len if not enough
* random bytes were given.
**************************************************/
static unsigned int rej_uniform(int32_t *a,
                                unsigned int len,
                                const uint8_t *buf,
                                unsigned int buflen)
{
  unsigned int ctr, pos;
  uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
  DBENCH_START();

  ctr = pos = 0;
  while(ctr + 8 <= len && pos + 24 <= buflen) {
    t0  = buf[pos +  0];
    t0 |= (uint32_t)buf[pos +  1] << 8;
    t0 |= (uint32_t)buf[pos +  2] << 16;
    t0 &= QMASK;

    t1  = buf[pos +  3];
    t1 |= (uint32_t)buf[pos +  4] << 8;
    t1 |= (uint32_t)buf[pos +  5] << 16;
    t1 &= QMASK;

    t2  = buf[pos +  6];
    t2 |= (uint32_t)buf[pos +  7] << 8;
    t2 |= (uint32_t)buf[pos +  8] << 16;
    t2 &= QMASK;

    t3  = buf[pos +  9];
    t3 |= (uint32_t)buf[pos + 10] << 8;
    t3 |= (uint32_t)buf[pos + 11] << 16;
    t3 &= QMASK;

    t4  = buf[pos + 12];
    t4 |= (uint32_t)buf[pos + 13] << 8;
    t4 |= (uint32_t)buf[pos + 14] << 16;
    t4 &= QMASK;

    t5  = buf[pos + 15];
    t5 |= (uint32_t)buf[pos + 16] << 8;
    t5 |= (uint32_t)buf[pos + 17] << 16;
    t5 &= QMASK;

    t6  = buf[pos + 18];
    t6 |= (uint32_t)buf[pos + 19] << 8;
    t6 |= (uint32_t)buf[pos + 20] << 16;
    t6 &= QMASK;

    t7  = buf[pos + 21];
    t7 |= (uint32_t)buf[pos + 22] << 8;
    t7 |= (uint32_t)buf[pos + 23] << 16;
    t7 &= QMASK;

    pos += 24;

    if(t0 < Q)
      a[ctr++] = t0;
    if(t1 < Q)
      a[ctr++] = t1;
    if(t2 < Q)
      a[ctr++] = t2;
    if(t3 < Q)
      a[ctr++] = t3;
    if(t4 < Q)
      a[ctr++] = t4;
    if(t5 < Q)
      a[ctr++] = t5;
    if(t6 < Q)
      a[ctr++] = t6;
    if(t7 < Q)
      a[ctr++] = t7;
  }

  while(ctr < len && pos + 3 <= buflen) {
    t0  = buf[pos++];
    t0 |= (uint32_t)buf[pos++] << 8;
    t0 |= (uint32_t)buf[pos++] << 16;
    t0 &= QMASK;

    if(t0 < Q)
      a[ctr++] = t0;
  }

  DBENCH_STOP(*tsample);
  return ctr;
}

/*************************************************
* Name:        poly_uniform
*
* Description: Sample polynomial with uniformly random coefficients
*              in [0,Q-1] by performing rejection sampling on the
*              output stream of SHAKE256(seed|nonce) or AES256CTR(seed,nonce).
*
* Arguments:   - poly *a: pointer to output polynomial
*              - const uint8_t seed[]: byte array with seed of length SEEDBYTES
*              - uint16_t nonce: 2-byte nonce
**************************************************/
#define POLY_UNIFORM_NBLOCKS ((768 + STREAM128_BLOCKBYTES - 1)/STREAM128_BLOCKBYTES)
void poly_uniform(poly *a,
                  const uint8_t seed[SEEDBYTES],
                  uint16_t nonce)
{
  unsigned int i, ctr, off;
  unsigned int buflen = POLY_UNIFORM_NBLOCKS*STREAM128_BLOCKBYTES;
  uint8_t buf[POLY_UNIFORM_NBLOCKS*STREAM128_BLOCKBYTES + 2];
  stream128_state state;

  stream128_init(&state, seed, nonce);
  stream128_squeezeblocks(buf, POLY_UNIFORM_NBLOCKS, &state);

  ctr = rej_uniform(a->coeffs, N, buf, buflen);

  while(ctr < N) {
    off = buflen % 3;
    for(i = 0; i < off; ++i)
      buf[i] = buf[buflen - off + i];

    stream128_squeezeblocks(buf + off, 1, &state);
    buflen = STREAM128_BLOCKBYTES + off;
    ctr += rej_uniform(a->coeffs + ctr, N - ctr, buf, buflen);
  }
}

/*************************************************
* Name:        rej_eta
*
* Description: Sample uniformly random coefficients in [-ETA, ETA] by
*              performing rejection sampling on array of random bytes.
*
* Arguments:   - int32_t *a: pointer to output array (allocated)
*              - unsigned int len: number of coefficients to be sampled
*              - const uint8_t *buf: array of random bytes
*              - unsigned int buflen: length of array of random bytes
*
* Returns number of sampled coefficients. Can be smaller than len if not enough
* random bytes were given.
**************************************************/

#if ETA1 == 1
static unsigned int rej_eta1(int32_t *a, unsigned int len, const uint8_t *buf, unsigned int buflen) {
  unsigned int ctr = 0, pos, j;
  uint32_t t;

  for(pos = 0; pos < buflen && ctr < len; ++pos) {
    t = buf[pos];
    if(t < 243) {
      for(j = 0; j < 5 && ctr < len; ++j) {
        a[ctr++] = 1 - (int32_t)(t % 3);
        t /= 3;
      }
    }
  }
  return ctr;
}
#elif ETA1 == 2
static unsigned int rej_eta1(int32_t *a, unsigned int len, const uint8_t *buf, unsigned int buflen) {
  unsigned int ctr = 0, pos = 0;
  uint32_t t0, t1;

  while(ctr < len && pos < buflen) {
    t0 = buf[pos] & 0x0F;
    t1 = buf[pos++] >> 4;
    if(t0 < 15) {
      t0 = t0 - (205*t0 >> 10)*5;
      a[ctr++] = 2 - t0;
    }
    if(t1 < 15 && ctr < len) {
      t1 = t1 - (205*t1 >> 10)*5;
      a[ctr++] = 2 - t1;
    }
  }
  return ctr;
}
#endif

#if ETA2 == 2
static unsigned int rej_eta2(int32_t *a, unsigned int len, const uint8_t *buf, unsigned int buflen) {
  unsigned int ctr = 0, pos = 0;
  uint32_t t0, t1;

  while(ctr < len && pos < buflen) {
    t0 = buf[pos] & 0x0F;
    t1 = buf[pos++] >> 4;
    if(t0 < 15) {
      t0 = t0 - (205*t0 >> 10)*5;
      a[ctr++] = 2 - t0;
    }
    if(t1 < 15 && ctr < len) {
      t1 = t1 - (205*t1 >> 10)*5;
      a[ctr++] = 2 - t1;
    }
  }
  return ctr;
}
#elif ETA2 == 3
static unsigned int rej_eta2(int32_t *a, unsigned int len, const uint8_t *buf, unsigned int buflen) {
  unsigned int ctr = 0, pos = 0;
  uint32_t t0, t1;

  while(ctr < len && pos < buflen) {
    t0 = buf[pos] & 0x0F;
    t1 = buf[pos++] >> 4;
    if(t0 < 14)
      a[ctr++] = 3 - (int32_t)(t0 % 7);
    if(t1 < 14 && ctr < len)
      a[ctr++] = 3 - (int32_t)(t1 % 7);
  }
  return ctr;
}
#elif ETA2 == 4
static unsigned int rej_eta2(int32_t *a, unsigned int len, const uint8_t *buf, unsigned int buflen) {
  unsigned int ctr = 0, pos = 0;
  uint32_t t0, t1;

  while(ctr < len && pos < buflen) {
    t0 = buf[pos] & 0x0F;
    t1 = buf[pos++] >> 4;
    if(t0 < 9)
      a[ctr++] = 4 - t0;
    if(t1 < 9 && ctr < len)
      a[ctr++] = 4 - t1;
  }
  return ctr;
}
#endif

void poly_uniform_eta1(poly *a, const uint8_t seed[SEEDBYTES], uint16_t nonce) {
  unsigned int ctr = 0;
  uint8_t buf[STREAM128_BLOCKBYTES];
  stream128_state state;

  stream128_init(&state, seed, nonce);
  do {
    stream128_squeezeblocks(buf, 1, &state);
    ctr += rej_eta1(a->coeffs + ctr, N - ctr, buf, sizeof(buf));
  } while(ctr < N);
}

void poly_uniform_eta2(poly *a, const uint8_t seed[SEEDBYTES], uint16_t nonce) {
  unsigned int ctr = 0;
  uint8_t buf[STREAM128_BLOCKBYTES];
  stream128_state state;

  stream128_init(&state, seed, nonce);
  do {
    stream128_squeezeblocks(buf, 1, &state);
    ctr += rej_eta2(a->coeffs + ctr, N - ctr, buf, sizeof(buf));
  } while(ctr < N);
}

/*************************************************
* Name:        poly_uniform_gamma1m1
*
* Description: Sample polynomial with uniformly random coefficients
*              in [-(GAMMA1 - 1), GAMMA1] by unpacking output stream
*              of SHAKE256(seed|nonce) or AES256CTR(seed,nonce).
*
* Arguments:   - poly *a: pointer to output polynomial
*              - const uint8_t seed[]: byte array with seed of length CRHBYTES
*              - uint16_t nonce: 16-bit nonce
**************************************************/
#define POLY_UNIFORM_GAMMA1_NBLOCKS ((POLYZ_PACKEDBYTES + STREAM256_BLOCKBYTES - 1)/STREAM256_BLOCKBYTES)
void poly_uniform_gamma1(poly *a,
                         const uint8_t seed[CRHBYTES],
                         uint16_t nonce)
{
  uint8_t buf[POLY_UNIFORM_GAMMA1_NBLOCKS*STREAM256_BLOCKBYTES];
  stream256_state state;

  stream256_init(&state, seed, nonce);
  stream256_squeezeblocks(buf, POLY_UNIFORM_GAMMA1_NBLOCKS, &state);
  polyz_unpack(a, buf);
}

/*************************************************
* Name:        challenge
*
* Description: Implementation of H. Samples polynomial with TAU nonzero
*              coefficients in {-1,1} using the output stream of
*              SHAKE256(seed).
*
* Arguments:   - poly *c: pointer to output polynomial
*              - const uint8_t mu[]: byte array containing seed of length SEEDBYTES
**************************************************/
void poly_challenge(poly *c, const uint8_t seed[SEEDBYTES]) {
  unsigned int i, b, pos;
  uint64_t signs;
  uint8_t buf[SHAKE256_RATE];
  keccak_state state;

  shake256_init(&state);
  shake256_absorb(&state, seed, SEEDBYTES);
  shake256_finalize(&state);
  shake256_squeezeblocks(buf, 1, &state);

  signs = 0;
  for(i = 0; i < 8; ++i)
    signs |= (uint64_t)buf[i] << 8*i;
  pos = 8;

  for(i = 0; i < N; ++i)
    c->coeffs[i] = 0;
  for(i = N-TAU; i < N; ++i) {
    do {
      if(pos >= SHAKE256_RATE) {
        shake256_squeezeblocks(buf, 1, &state);
        pos = 0;
      }

      b = buf[pos++];
    } while(b > i);

    c->coeffs[i] = c->coeffs[b];
    c->coeffs[b] = 1 - 2*(signs & 1);
    signs >>= 1;
  }
}

/*************************************************
* Name:        polyeta_pack
*
* Description: Bit-pack polynomial with coefficients in [-ETA,ETA].
*
* Arguments:   - uint8_t *r: pointer to output byte array with at least
*                            POLYETA_PACKEDBYTES bytes
*              - const poly *a: pointer to input polynomial
**************************************************/
#if ETA1 == 1
void polyeta1_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint8_t t[8];
  DBENCH_START();

  for (i = 0; i < N / 4; ++i) {
    t[0] = ETA1 - a->coeffs[4 * i + 0];
    t[1] = ETA1 - a->coeffs[4 * i + 1];
    t[2] = ETA1 - a->coeffs[4 * i + 2];
    t[3] = ETA1 - a->coeffs[4 * i + 3];
    r[i] = t[0] | (t[1] << 2) | (t[2] << 4) | (t[3] << 6);
  }
  DBENCH_STOP(*tpack);
}
#elif ETA1 == 2
void polyeta1_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint8_t t[8];
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    t[0] = ETA1 - a->coeffs[8*i+0];
    t[1] = ETA1 - a->coeffs[8*i+1];
    t[2] = ETA1 - a->coeffs[8*i+2];
    t[3] = ETA1 - a->coeffs[8*i+3];
    t[4] = ETA1 - a->coeffs[8*i+4];
    t[5] = ETA1 - a->coeffs[8*i+5];
    t[6] = ETA1 - a->coeffs[8*i+6];
    t[7] = ETA1 - a->coeffs[8*i+7];

    r[3*i+0]  = (t[0] >> 0) | (t[1] << 3) | (t[2] << 6);
    r[3*i+1]  = (t[2] >> 2) | (t[3] << 1) | (t[4] << 4) | (t[5] << 7);
    r[3*i+2]  = (t[5] >> 1) | (t[6] << 2) | (t[7] << 5);
  }
  DBENCH_STOP(*tpack);
}
#endif

#if ETA2 == 2
void polyeta2_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint8_t t[8];
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    t[0] = ETA2 - a->coeffs[8*i+0];
    t[1] = ETA2 - a->coeffs[8*i+1];
    t[2] = ETA2 - a->coeffs[8*i+2];
    t[3] = ETA2 - a->coeffs[8*i+3];
    t[4] = ETA2 - a->coeffs[8*i+4];
    t[5] = ETA2 - a->coeffs[8*i+5];
    t[6] = ETA2 - a->coeffs[8*i+6];
    t[7] = ETA2 - a->coeffs[8*i+7];

    r[3*i+0]  = (t[0] >> 0) | (t[1] << 3) | (t[2] << 6);
    r[3*i+1]  = (t[2] >> 2) | (t[3] << 1) | (t[4] << 4) | (t[5] << 7);
    r[3*i+2]  = (t[5] >> 1) | (t[6] << 2) | (t[7] << 5);
  }
  DBENCH_STOP(*tpack);
}
#elif ETA2 == 3
void polyeta2_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint8_t t[8];
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    t[0] = ETA2 - a->coeffs[8*i+0];
    t[1] = ETA2 - a->coeffs[8*i+1];
    t[2] = ETA2 - a->coeffs[8*i+2];
    t[3] = ETA2 - a->coeffs[8*i+3];
    t[4] = ETA2 - a->coeffs[8*i+4];
    t[5] = ETA2 - a->coeffs[8*i+5];
    t[6] = ETA2 - a->coeffs[8*i+6];
    t[7] = ETA2 - a->coeffs[8*i+7];

    r[3*i+0]  = (t[0] >> 0) | (t[1] << 3) | (t[2] << 6);
    r[3*i+1]  = (t[2] >> 2) | (t[3] << 1) | (t[4] << 4) | (t[5] << 7);
    r[3*i+2]  = (t[5] >> 1) | (t[6] << 2) | (t[7] << 5);
  }
  DBENCH_STOP(*tpack);
}
#elif ETA2 == 4
void polyeta2_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint8_t t[2];
  DBENCH_START();

  for(i = 0; i < N/2; ++i) {
    t[0] = ETA2 - a->coeffs[2*i+0];
    t[1] = ETA2 - a->coeffs[2*i+1];
    r[i] = t[0] | (t[1] << 4);
  }
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyeta_unpack
*
* Description: Unpack polynomial with coefficients in [-ETA,ETA].
*
* Arguments:   - poly *r: pointer to output polynomial
*              - const uint8_t *a: byte array with bit-packed polynomial
**************************************************/
#if ETA1 == 1
void polyeta1_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for (i = 0; i < N / 4; ++i) {
    r->coeffs[4 * i + 0] = a[i] & 0x03;
    r->coeffs[4 * i + 1] = (a[i] >> 2) & 0x03;
    r->coeffs[4 * i + 2] = (a[i] >> 4) & 0x03;
    r->coeffs[4 * i + 3] = (a[i] >> 6) & 0x03;

    r->coeffs[4 * i + 0] = ETA1 - r->coeffs[4 * i + 0];
    r->coeffs[4 * i + 1] = ETA1 - r->coeffs[4 * i + 1];
    r->coeffs[4 * i + 2] = ETA1 - r->coeffs[4 * i + 2];
    r->coeffs[4 * i + 3] = ETA1 - r->coeffs[4 * i + 3];
  }
  DBENCH_STOP(*tpack);
}
#elif ETA1 == 2
void polyeta1_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    r->coeffs[8*i+0] =  (a[3*i+0] >> 0) & 7;
    r->coeffs[8*i+1] =  (a[3*i+0] >> 3) & 7;
    r->coeffs[8*i+2] = ((a[3*i+0] >> 6) | (a[3*i+1] << 2)) & 7;
    r->coeffs[8*i+3] =  (a[3*i+1] >> 1) & 7;
    r->coeffs[8*i+4] =  (a[3*i+1] >> 4) & 7;
    r->coeffs[8*i+5] = ((a[3*i+1] >> 7) | (a[3*i+2] << 1)) & 7;
    r->coeffs[8*i+6] =  (a[3*i+2] >> 2) & 7;
    r->coeffs[8*i+7] =  (a[3*i+2] >> 5) & 7;

    r->coeffs[8*i+0] = ETA1 - r->coeffs[8*i+0];
    r->coeffs[8*i+1] = ETA1 - r->coeffs[8*i+1];
    r->coeffs[8*i+2] = ETA1 - r->coeffs[8*i+2];
    r->coeffs[8*i+3] = ETA1 - r->coeffs[8*i+3];
    r->coeffs[8*i+4] = ETA1 - r->coeffs[8*i+4];
    r->coeffs[8*i+5] = ETA1 - r->coeffs[8*i+5];
    r->coeffs[8*i+6] = ETA1 - r->coeffs[8*i+6];
    r->coeffs[8*i+7] = ETA1 - r->coeffs[8*i+7];
  }
  DBENCH_STOP(*tpack);
}
#endif

#if ETA2 == 2
void polyeta2_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    r->coeffs[8*i+0] =  (a[3*i+0] >> 0) & 7;
    r->coeffs[8*i+1] =  (a[3*i+0] >> 3) & 7;
    r->coeffs[8*i+2] = ((a[3*i+0] >> 6) | (a[3*i+1] << 2)) & 7;
    r->coeffs[8*i+3] =  (a[3*i+1] >> 1) & 7;
    r->coeffs[8*i+4] =  (a[3*i+1] >> 4) & 7;
    r->coeffs[8*i+5] = ((a[3*i+1] >> 7) | (a[3*i+2] << 1)) & 7;
    r->coeffs[8*i+6] =  (a[3*i+2] >> 2) & 7;
    r->coeffs[8*i+7] =  (a[3*i+2] >> 5) & 7;

    r->coeffs[8*i+0] = ETA2 - r->coeffs[8*i+0];
    r->coeffs[8*i+1] = ETA2 - r->coeffs[8*i+1];
    r->coeffs[8*i+2] = ETA2 - r->coeffs[8*i+2];
    r->coeffs[8*i+3] = ETA2 - r->coeffs[8*i+3];
    r->coeffs[8*i+4] = ETA2 - r->coeffs[8*i+4];
    r->coeffs[8*i+5] = ETA2 - r->coeffs[8*i+5];
    r->coeffs[8*i+6] = ETA2 - r->coeffs[8*i+6];
    r->coeffs[8*i+7] = ETA2 - r->coeffs[8*i+7];
  }
  DBENCH_STOP(*tpack);
}
#elif ETA2 == 3
void polyeta2_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    r->coeffs[8*i+0] =  (a[3*i+0] >> 0) & 7;
    r->coeffs[8*i+1] =  (a[3*i+0] >> 3) & 7;
    r->coeffs[8*i+2] = ((a[3*i+0] >> 6) | (a[3*i+1] << 2)) & 7;
    r->coeffs[8*i+3] =  (a[3*i+1] >> 1) & 7;
    r->coeffs[8*i+4] =  (a[3*i+1] >> 4) & 7;
    r->coeffs[8*i+5] = ((a[3*i+1] >> 7) | (a[3*i+2] << 1)) & 7;
    r->coeffs[8*i+6] =  (a[3*i+2] >> 2) & 7;
    r->coeffs[8*i+7] =  (a[3*i+2] >> 5) & 7;

    r->coeffs[8*i+0] = ETA2 - r->coeffs[8*i+0];
    r->coeffs[8*i+1] = ETA2 - r->coeffs[8*i+1];
    r->coeffs[8*i+2] = ETA2 - r->coeffs[8*i+2];
    r->coeffs[8*i+3] = ETA2 - r->coeffs[8*i+3];
    r->coeffs[8*i+4] = ETA2 - r->coeffs[8*i+4];
    r->coeffs[8*i+5] = ETA2 - r->coeffs[8*i+5];
    r->coeffs[8*i+6] = ETA2 - r->coeffs[8*i+6];
    r->coeffs[8*i+7] = ETA2 - r->coeffs[8*i+7];
  }
  DBENCH_STOP(*tpack);
}
#elif ETA2 == 4
void polyeta2_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/2; ++i) {
    r->coeffs[2*i+0] = a[i] & 0x0F;
    r->coeffs[2*i+1] = a[i] >> 4;
    r->coeffs[2*i+0] = ETA2 - r->coeffs[2*i+0];
    r->coeffs[2*i+1] = ETA2 - r->coeffs[2*i+1];
  }
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyt1_pack
*
* Description: Bit-pack polynomial t1 with coefficients fitting in 10 bits.
*              Input coefficients are assumed to be standard representatives.
*
* Arguments:   - uint8_t *r: pointer to output byte array with at least
*                            POLYT1_PACKEDBYTES bytes
*              - const poly *a: pointer to input polynomial
**************************************************/
#if POLYT1_PACKEDBYTES == 320
void polyt1_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/4; ++i) {
    r[5*i+0] = (a->coeffs[4*i+0] >> 0);
    r[5*i+1] = (a->coeffs[4*i+0] >> 8) | (a->coeffs[4*i+1] << 2);
    r[5*i+2] = (a->coeffs[4*i+1] >> 6) | (a->coeffs[4*i+2] << 4);
    r[5*i+3] = (a->coeffs[4*i+2] >> 4) | (a->coeffs[4*i+3] << 6);
    r[5*i+4] = (a->coeffs[4*i+3] >> 2);
  }

  DBENCH_STOP(*tpack);
}
#elif POLYT1_PACKEDBYTES == 288
void polyt1_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  DBENCH_START();

  unsigned int j;
  for (i = 0, j = 0; i < N; i += 8, j += 9)
  {
    r[j] = a->coeffs[i];
    r[j + 1] = (a->coeffs[i] >> 8) | (a->coeffs[i + 1] << 1);
    r[j + 2] = (a->coeffs[i + 1] >> 7) | (a->coeffs[i + 2] << 2);
    r[j + 3] = (a->coeffs[i + 2] >> 6) | (a->coeffs[i + 3] << 3);
    r[j + 4] = (a->coeffs[i + 3] >> 5) | (a->coeffs[i + 4] << 4);
    r[j + 5] = (a->coeffs[i + 4] >> 4) | (a->coeffs[i + 5] << 5);
    r[j + 6] = (a->coeffs[i + 5] >> 3) | (a->coeffs[i + 6] << 6);
    r[j + 7] = (a->coeffs[i + 6] >> 2) | (a->coeffs[i + 7] << 7);
    r[j + 8] = a->coeffs[i + 7] >> 1;
  }
  DBENCH_STOP(*tpack);
}
#elif POLYT1_PACKEDBYTES == 256
void polyt1_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    r[i]  =  a->coeffs[i];
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyt1_unpack
*
* Description: Unpack polynomial t1 with 10-bit coefficients.
*              Output coefficients are standard representatives.
*
* Arguments:   - poly *r: pointer to output polynomial
*              - const uint8_t *a: byte array with bit-packed polynomial
**************************************************/
#if POLYT1_PACKEDBYTES == 320
void polyt1_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/4; ++i) {
    r->coeffs[4*i+0] = ((a[5*i+0] >> 0) | ((uint32_t)a[5*i+1] << 8)) & 0x3FF;
    r->coeffs[4*i+1] = ((a[5*i+1] >> 2) | ((uint32_t)a[5*i+2] << 6)) & 0x3FF;
    r->coeffs[4*i+2] = ((a[5*i+2] >> 4) | ((uint32_t)a[5*i+3] << 4)) & 0x3FF;
    r->coeffs[4*i+3] = ((a[5*i+3] >> 6) | ((uint32_t)a[5*i+4] << 2)) & 0x3FF;
  }

  DBENCH_STOP(*tpack);
}
#elif POLYT1_PACKEDBYTES == 288
void polyt1_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  unsigned int j;
  for (i = 0, j = 0; i < N; i += 8, j += 9)
  {
    r->coeffs[i] = a[j];
    r->coeffs[i] |= (uint32_t)(a[j + 1] & 0x1) << 8;

    r->coeffs[i + 1] = a[j + 1] >> 1;
    r->coeffs[i + 1] |= (uint32_t)(a[j + 2] & 0x3) << 7;

    r->coeffs[i + 2] = a[j + 2] >> 2;
    r->coeffs[i + 2] |= (uint32_t)(a[j + 3] & 0x7) << 6;

    r->coeffs[i + 3] = a[j + 3] >> 3;
    r->coeffs[i + 3] |= (uint32_t)(a[j + 4] & 0xf) << 5;

    r->coeffs[i + 4] = a[j + 4] >> 4;
    r->coeffs[i + 4] |= (uint32_t)(a[j + 5] & 0x1f) << 4;

    r->coeffs[i + 5] = a[j + 5] >> 5;
    r->coeffs[i + 5] |= (uint32_t)(a[j + 6] & 0x3f) << 3;

    r->coeffs[i + 6] = a[j + 6] >> 6;
    r->coeffs[i + 6] |= (uint32_t)(a[j + 7] & 0x7f) << 2;

    r->coeffs[i + 7] = a[j + 7] >> 7;
    r->coeffs[i + 7] |= (uint32_t)a[j + 8] << 1;
  }
  DBENCH_STOP(*tpack);
}
#elif POLYT1_PACKEDBYTES == 256
void polyt1_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N; ++i)
    r->coeffs[i]  =  a[i];
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyt0_pack
*
* Description: Bit-pack polynomial t0 with coefficients in ]-2^{D-1}, 2^{D-1}].
*
* Arguments:   - uint8_t *r: pointer to output byte array with at least
*                            POLYT0_PACKEDBYTES bytes
*              - const poly *a: pointer to input polynomial
**************************************************/
#if D == 12
void polyt0_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint32_t t[8];
  DBENCH_START();

  for(i = 0; i < N/2; ++i) {
    t[0] = (1 << (D-1)) - a->coeffs[2*i];
    t[1] = (1 << (D-1)) - a->coeffs[2*i+1];
    r[3*i] = t[0];
    r[3*i+1] = (t[0] >> 8) | (t[1] << 4);
    r[3*i+2] = t[1] >> 4;
  }
  DBENCH_STOP(*tpack);
}
#elif D == 13
void polyt0_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint32_t t[8];
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    t[0] = (1 << (D-1)) - a->coeffs[8*i+0];
    t[1] = (1 << (D-1)) - a->coeffs[8*i+1];
    t[2] = (1 << (D-1)) - a->coeffs[8*i+2];
    t[3] = (1 << (D-1)) - a->coeffs[8*i+3];
    t[4] = (1 << (D-1)) - a->coeffs[8*i+4];
    t[5] = (1 << (D-1)) - a->coeffs[8*i+5];
    t[6] = (1 << (D-1)) - a->coeffs[8*i+6];
    t[7] = (1 << (D-1)) - a->coeffs[8*i+7];

    r[13*i+ 0]  =  t[0];
    r[13*i+ 1]  =  t[0] >>  8;
    r[13*i+ 1] |=  t[1] <<  5;
    r[13*i+ 2]  =  t[1] >>  3;
    r[13*i+ 3]  =  t[1] >> 11;
    r[13*i+ 3] |=  t[2] <<  2;
    r[13*i+ 4]  =  t[2] >>  6;
    r[13*i+ 4] |=  t[3] <<  7;
    r[13*i+ 5]  =  t[3] >>  1;
    r[13*i+ 6]  =  t[3] >>  9;
    r[13*i+ 6] |=  t[4] <<  4;
    r[13*i+ 7]  =  t[4] >>  4;
    r[13*i+ 8]  =  t[4] >> 12;
    r[13*i+ 8] |=  t[5] <<  1;
    r[13*i+ 9]  =  t[5] >>  7;
    r[13*i+ 9] |=  t[6] <<  6;
    r[13*i+10]  =  t[6] >>  2;
    r[13*i+11]  =  t[6] >> 10;
    r[13*i+11] |=  t[7] <<  3;
    r[13*i+12]  =  t[7] >>  5;
  }
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyt0_unpack
*
* Description: Unpack polynomial t0 with coefficients in ]-2^{D-1}, 2^{D-1}].
*
* Arguments:   - poly *r: pointer to output polynomial
*              - const uint8_t *a: byte array with bit-packed polynomial
**************************************************/
#if D == 12
void polyt0_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/2; ++i) {
    r->coeffs[2*i] = (1 << (D-1)) - (a[3*i] | ((a[3*i+1] & 15) << 8));
    r->coeffs[2*i+1] = (1 << (D-1)) - ((a[3*i+1] >> 4) | (a[3*i+2] << 4));
  }
  DBENCH_STOP(*tpack);
}
#elif D == 13
void polyt0_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    r->coeffs[8*i+0]  = a[13*i+0];
    r->coeffs[8*i+0] |= (uint32_t)a[13*i+1] << 8;
    r->coeffs[8*i+0] &= 0x1FFF;

    r->coeffs[8*i+1]  = a[13*i+1] >> 5;
    r->coeffs[8*i+1] |= (uint32_t)a[13*i+2] << 3;
    r->coeffs[8*i+1] |= (uint32_t)a[13*i+3] << 11;
    r->coeffs[8*i+1] &= 0x1FFF;

    r->coeffs[8*i+2]  = a[13*i+3] >> 2;
    r->coeffs[8*i+2] |= (uint32_t)a[13*i+4] << 6;
    r->coeffs[8*i+2] &= 0x1FFF;

    r->coeffs[8*i+3]  = a[13*i+4] >> 7;
    r->coeffs[8*i+3] |= (uint32_t)a[13*i+5] << 1;
    r->coeffs[8*i+3] |= (uint32_t)a[13*i+6] << 9;
    r->coeffs[8*i+3] &= 0x1FFF;

    r->coeffs[8*i+4]  = a[13*i+6] >> 4;
    r->coeffs[8*i+4] |= (uint32_t)a[13*i+7] << 4;
    r->coeffs[8*i+4] |= (uint32_t)a[13*i+8] << 12;
    r->coeffs[8*i+4] &= 0x1FFF;

    r->coeffs[8*i+5]  = a[13*i+8] >> 1;
    r->coeffs[8*i+5] |= (uint32_t)a[13*i+9] << 7;
    r->coeffs[8*i+5] &= 0x1FFF;

    r->coeffs[8*i+6]  = a[13*i+9] >> 6;
    r->coeffs[8*i+6] |= (uint32_t)a[13*i+10] << 2;
    r->coeffs[8*i+6] |= (uint32_t)a[13*i+11] << 10;
    r->coeffs[8*i+6] &= 0x1FFF;

    r->coeffs[8*i+7]  = a[13*i+11] >> 3;
    r->coeffs[8*i+7] |= (uint32_t)a[13*i+12] << 5;
    r->coeffs[8*i+7] &= 0x1FFF;

    r->coeffs[8*i+0] = (1 << (D-1)) - r->coeffs[8*i+0];
    r->coeffs[8*i+1] = (1 << (D-1)) - r->coeffs[8*i+1];
    r->coeffs[8*i+2] = (1 << (D-1)) - r->coeffs[8*i+2];
    r->coeffs[8*i+3] = (1 << (D-1)) - r->coeffs[8*i+3];
    r->coeffs[8*i+4] = (1 << (D-1)) - r->coeffs[8*i+4];
    r->coeffs[8*i+5] = (1 << (D-1)) - r->coeffs[8*i+5];
    r->coeffs[8*i+6] = (1 << (D-1)) - r->coeffs[8*i+6];
    r->coeffs[8*i+7] = (1 << (D-1)) - r->coeffs[8*i+7];
  }
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyz_pack
*
* Description: Bit-pack polynomial with coefficients
*              in [-(GAMMA1 - 1), GAMMA1].
*
* Arguments:   - uint8_t *r: pointer to output byte array with at least
*                            POLYZ_PACKEDBYTES bytes
*              - const poly *a: pointer to input polynomial
**************************************************/
#if GAMMA1 == (1 << 16)
void polyz_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint32_t t[8];
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {

    t[0] = GAMMA1 - a->coeffs[8*i+0];
    t[1] = GAMMA1 - a->coeffs[8*i+1];
    t[2] = GAMMA1 - a->coeffs[8*i+2];
    t[3] = GAMMA1 - a->coeffs[8*i+3];
    t[4] = GAMMA1 - a->coeffs[8*i+4];
    t[5] = GAMMA1 - a->coeffs[8*i+5];
    t[6] = GAMMA1 - a->coeffs[8*i+6];
    t[7] = GAMMA1 - a->coeffs[8*i+7];

    r[17*i+0] = t[0];
    r[17*i+1] = t[0] >> 8;
    r[17*i+2] = t[0] >> 16;
    r[17*i+2] |= t[1] << 1;
    r[17*i+3] = t[1] >> 7;
    r[17*i+4] = t[1] >> 15;
    r[17*i+4] |= t[2] << 2;
    r[17*i+5] = t[2] >> 6;
    r[17*i+6] = t[2] >> 14;
    r[17*i+6] |= t[3] << 3;
    r[17*i+7] = t[3] >> 5;
    r[17*i+8] = t[3] >> 13;
    r[17*i+8] |= t[4] << 4;
    r[17*i+9] = t[4] >> 4;
    r[17*i+10] = t[4] >> 12;
    r[17*i+10] |= t[5] << 5;
    r[17*i+11] = t[5] >> 3;
    r[17*i+12] = t[5] >> 11;
    r[17*i+12] |= t[6] << 6;
    r[17*i+13] = t[6] >> 2;
    r[17*i+14] = t[6] >> 10;
    r[17*i+14] |= t[7] << 7;
    r[17*i+15] = t[7] >> 1;
    r[17*i+16] = t[7] >> 9;
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 18)
void polyz_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  uint32_t t[8];
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {

    t[0] = GAMMA1 - a->coeffs[8*i+0];
    t[1] = GAMMA1 - a->coeffs[8*i+1];
    t[2] = GAMMA1 - a->coeffs[8*i+2];
    t[3] = GAMMA1 - a->coeffs[8*i+3];
    t[4] = GAMMA1 - a->coeffs[8*i+4];
    t[5] = GAMMA1 - a->coeffs[8*i+5];
    t[6] = GAMMA1 - a->coeffs[8*i+6];
    t[7] = GAMMA1 - a->coeffs[8*i+7];

    r[19*i+0] = t[0];
    r[19*i+1] = t[0] >> 8;
    r[19*i+2] = t[0] >> 16;
    r[19*i+2] |= t[1] << 3;
    r[19*i+3] = t[1] >> 5;
    r[19*i+4] = t[1] >> 13;
    r[19*i+4] |= t[2] << 6;
    r[19*i+5] = t[2] >> 2;
    r[19*i+6] = t[2] >> 10;
    r[19*i+7] = t[2] >> 18;
    r[19*i+7] |= t[3] << 1;
    r[19*i+8] = t[3] >> 7;
    r[19*i+9] = t[3] >> 15;
    r[19*i+9] |= t[4] << 4;
    r[19*i+10] = t[4] >> 4;
    r[19*i+11] = t[4] >> 12;
    r[19*i+11] |= t[5] << 7;
    r[19*i+12] = t[5] >> 1;
    r[19*i+13] = t[5] >> 9;
    r[19*i+14] = t[5] >> 17;
    r[19*i+14] |= t[6] << 2;
    r[19*i+15] = t[6] >> 6;
    r[19*i+16] = t[6] >> 14;
    r[19*i+16] |= t[7] << 5;
    r[19*i+17] = t[7] >> 3;
    r[19*i+18] = t[7] >> 11;
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 17)
void polyz_pack(uint8_t *r, const poly *a) {
  unsigned int i;

  DBENCH_START();

  uint32_t t[4];
  for(i = 0; i < N/4; ++i) {
    t[0] = GAMMA1 - a->coeffs[4*i+0];
    t[1] = GAMMA1 - a->coeffs[4*i+1];
    t[2] = GAMMA1 - a->coeffs[4*i+2];
    t[3] = GAMMA1 - a->coeffs[4*i+3];

    r[9*i+0]  = t[0];
    r[9*i+1]  = t[0] >> 8;
    r[9*i+2]  = t[0] >> 16;
    r[9*i+2] |= t[1] << 2;
    r[9*i+3]  = t[1] >> 6;
    r[9*i+4]  = t[1] >> 14;
    r[9*i+4] |= t[2] << 4;
    r[9*i+5]  = t[2] >> 4;
    r[9*i+6]  = t[2] >> 12;
    r[9*i+6] |= t[3] << 6;
    r[9*i+7]  = t[3] >> 2;
    r[9*i+8]  = t[3] >> 10;
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 19)
void polyz_pack(uint8_t *r, const poly *a) {
  unsigned int i;

  DBENCH_START();

  uint32_t t[4];
  for(i = 0; i < N/2; ++i) {
    t[0] = GAMMA1 - a->coeffs[2*i+0];
    t[1] = GAMMA1 - a->coeffs[2*i+1];

    r[5*i+0]  = t[0];
    r[5*i+1]  = t[0] >> 8;
    r[5*i+2]  = t[0] >> 16;
    r[5*i+2] |= t[1] << 4;
    r[5*i+3]  = t[1] >> 4;
    r[5*i+4]  = t[1] >> 12;
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 15)
void polyz_pack(uint8_t *r, const poly *a) {
  unsigned int i;

  DBENCH_START();

  int32_t t[2];
  for (i = 0; i < N / 2; ++i) {
    t[0] = GAMMA1 - a->coeffs[2 * i + 0];
    t[1] = GAMMA1 - a->coeffs[2 * i + 1];

    r[4 * i + 0] = t[0];
    r[4 * i + 1] = t[0] >> 8;
    r[4 * i + 2] = t[1];
    r[4 * i + 3] = t[1] >> 8;
  }

  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyz_unpack
*
* Description: Unpack polynomial z with coefficients
*              in [-(GAMMA1 - 1), GAMMA1].
*
* Arguments:   - poly *r: pointer to output polynomial
*              - const uint8_t *a: byte array with bit-packed polynomial
**************************************************/
#if GAMMA1 == (1 << 16)
void polyz_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    r->coeffs[8*i+0] = a[17*i+0];
    r->coeffs[8*i+0] |= (uint32_t)a[17*i+1] << 8;
    r->coeffs[8*i+0] |= (uint32_t)(a[17*i+2] & 0x01) << 16;
    r->coeffs[8*i+0] = GAMMA1 - r->coeffs[8*i+0];

    r->coeffs[8*i+1] = a[17*i+2] >> 1;
    r->coeffs[8*i+1] |= (uint32_t)a[17*i+3] << 7;
    r->coeffs[8*i+1] |= (uint32_t)(a[17*i+4] & 0x03) << 15;
    r->coeffs[8*i+1] = GAMMA1 - r->coeffs[8*i+1];

    r->coeffs[8*i+2] = a[17*i+4] >> 2;
    r->coeffs[8*i+2] |= (uint32_t)a[17*i+5] << 6;
    r->coeffs[8*i+2] |= (uint32_t)(a[17*i+6] & 0x07) << 14;
    r->coeffs[8*i+2] = GAMMA1 - r->coeffs[8*i+2];

    r->coeffs[8*i+3] = a[17*i+6] >> 3;
    r->coeffs[8*i+3] |= (uint32_t)a[17*i+7] << 5;
    r->coeffs[8*i+3] |= (uint32_t)(a[17*i+8] & 0x0F) << 13;
    r->coeffs[8*i+3] = GAMMA1 - r->coeffs[8*i+3];

    r->coeffs[8*i+4] = a[17*i+8] >> 4;
    r->coeffs[8*i+4] |= (uint32_t)a[17*i+9] << 4;
    r->coeffs[8*i+4] |= (uint32_t)(a[17*i+10] & 0x1F) << 12;
    r->coeffs[8*i+4] = GAMMA1 - r->coeffs[8*i+4];

    r->coeffs[8*i+5] = a[17*i+10] >> 5;
    r->coeffs[8*i+5] |= (uint32_t)a[17*i+11] << 3;
    r->coeffs[8*i+5] |= (uint32_t)(a[17*i+12] & 0x3F) << 11;
    r->coeffs[8*i+5] = GAMMA1 - r->coeffs[8*i+5];

    r->coeffs[8*i+6] = a[17*i+12] >> 6;
    r->coeffs[8*i+6] |= (uint32_t)a[17*i+13] << 2;
    r->coeffs[8*i+6] |= (uint32_t)(a[17*i+14] & 0x7F) << 10;
    r->coeffs[8*i+6] = GAMMA1 - r->coeffs[8*i+6];

    r->coeffs[8*i+7] = a[17*i+14] >> 7;
    r->coeffs[8*i+7] |= (uint32_t)a[17*i+15] << 1;
    r->coeffs[8*i+7] |= (uint32_t)a[17*i+16] << 9;
    r->coeffs[8*i+7] = GAMMA1 - r->coeffs[8*i+7];
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 18)
void polyz_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    r->coeffs[8*i+0] = a[19*i+0];
    r->coeffs[8*i+0] |= (uint32_t)a[19*i+1] << 8;
    r->coeffs[8*i+0] |= (uint32_t)(a[19*i+2] & 0x07) << 16;
    r->coeffs[8*i+0] = GAMMA1 - r->coeffs[8*i+0];

    r->coeffs[8*i+1] = a[19*i+2] >> 3;
    r->coeffs[8*i+1] |= (uint32_t)a[19*i+3] << 5;
    r->coeffs[8*i+1] |= (uint32_t)(a[19*i+4] & 0x3F) << 13;
    r->coeffs[8*i+1] = GAMMA1 - r->coeffs[8*i+1];

    r->coeffs[8*i+2] = a[19*i+4] >> 6;
    r->coeffs[8*i+2] |= (uint32_t)a[19*i+5] << 2;
    r->coeffs[8*i+2] |= (uint32_t)a[19*i+6] << 10;
    r->coeffs[8*i+2] |= (uint32_t)(a[19*i+7] & 0x01) << 18;
    r->coeffs[8*i+2] = GAMMA1 - r->coeffs[8*i+2];

    r->coeffs[8*i+3] = a[19*i+7] >> 1;
    r->coeffs[8*i+3] |= (uint32_t)a[19*i+8] << 7;
    r->coeffs[8*i+3] |= (uint32_t)(a[19*i+9] & 0x0F) << 15;
    r->coeffs[8*i+3] = GAMMA1 - r->coeffs[8*i+3];

    r->coeffs[8*i+4] = a[19*i+9] >> 4;
    r->coeffs[8*i+4] |= (uint32_t)a[19*i+10] << 4;
    r->coeffs[8*i+4] |= (uint32_t)(a[19*i+11] & 0x7F) << 12;
    r->coeffs[8*i+4] = GAMMA1 - r->coeffs[8*i+4];

    r->coeffs[8*i+5] = a[19*i+11] >> 7;
    r->coeffs[8*i+5] |= (uint32_t)a[19*i+12] << 1;
    r->coeffs[8*i+5] |= (uint32_t)a[19*i+13] << 9;
    r->coeffs[8*i+5] |= (uint32_t)(a[19*i+14] & 0x03) << 17;
    r->coeffs[8*i+5] = GAMMA1 - r->coeffs[8*i+5];

    r->coeffs[8*i+6] = a[19*i+14] >> 2;
    r->coeffs[8*i+6] |= (uint32_t)a[19*i+15] << 6;
    r->coeffs[8*i+6] |= (uint32_t)(a[19*i+16] & 0x1F) << 14;
    r->coeffs[8*i+6] = GAMMA1 - r->coeffs[8*i+6];

    r->coeffs[8*i+7] = a[19*i+16] >> 5;
    r->coeffs[8*i+7] |= (uint32_t)a[19*i+17] << 3;
    r->coeffs[8*i+7] |= (uint32_t)a[19*i+18] << 11;
    r->coeffs[8*i+7] = GAMMA1 - r->coeffs[8*i+7];
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 17)
void polyz_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/4; ++i) {
    r->coeffs[4*i+0]  = a[9*i+0];
    r->coeffs[4*i+0] |= (uint32_t)a[9*i+1] << 8;
    r->coeffs[4*i+0] |= (uint32_t)a[9*i+2] << 16;
    r->coeffs[4*i+0] &= 0x3FFFF;

    r->coeffs[4*i+1]  = a[9*i+2] >> 2;
    r->coeffs[4*i+1] |= (uint32_t)a[9*i+3] << 6;
    r->coeffs[4*i+1] |= (uint32_t)a[9*i+4] << 14;
    r->coeffs[4*i+1] &= 0x3FFFF;

    r->coeffs[4*i+2]  = a[9*i+4] >> 4;
    r->coeffs[4*i+2] |= (uint32_t)a[9*i+5] << 4;
    r->coeffs[4*i+2] |= (uint32_t)a[9*i+6] << 12;
    r->coeffs[4*i+2] &= 0x3FFFF;

    r->coeffs[4*i+3]  = a[9*i+6] >> 6;
    r->coeffs[4*i+3] |= (uint32_t)a[9*i+7] << 2;
    r->coeffs[4*i+3] |= (uint32_t)a[9*i+8] << 10;
    r->coeffs[4*i+3] &= 0x3FFFF;

    r->coeffs[4*i+0] = GAMMA1 - r->coeffs[4*i+0];
    r->coeffs[4*i+1] = GAMMA1 - r->coeffs[4*i+1];
    r->coeffs[4*i+2] = GAMMA1 - r->coeffs[4*i+2];
    r->coeffs[4*i+3] = GAMMA1 - r->coeffs[4*i+3];
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 19)
void polyz_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/2; ++i) {
    r->coeffs[2*i+0]  = a[5*i+0];
    r->coeffs[2*i+0] |= (uint32_t)a[5*i+1] << 8;
    r->coeffs[2*i+0] |= (uint32_t)a[5*i+2] << 16;
    r->coeffs[2*i+0] &= 0xFFFFF;

    r->coeffs[2*i+1]  = a[5*i+2] >> 4;
    r->coeffs[2*i+1] |= (uint32_t)a[5*i+3] << 4;
    r->coeffs[2*i+1] |= (uint32_t)a[5*i+4] << 12;
    r->coeffs[2*i+0] &= 0xFFFFF;

    r->coeffs[2*i+0] = GAMMA1 - r->coeffs[2*i+0];
    r->coeffs[2*i+1] = GAMMA1 - r->coeffs[2*i+1];
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 15)
void polyz_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  DBENCH_START();

  for (i = 0; i < N / 2; ++i) {
    r->coeffs[2 * i + 0] = a[4 * i + 0];
    r->coeffs[2 * i + 0] |= (uint32_t)a[4 * i + 1] << 8;
    r->coeffs[2 * i + 0] = GAMMA1 - r->coeffs[2 * i + 0];

    r->coeffs[2 * i + 1] = a[4 * i + 2];
    r->coeffs[2 * i + 1] |= (uint32_t)a[4 * i + 3] << 8;
    r->coeffs[2 * i + 1] = GAMMA1 - r->coeffs[2 * i + 1];
  }

  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyw1_pack
*
* Description: Bit-pack polynomial w1 with coefficients in [0,15] or [0,43].
*              Input coefficients are assumed to be standard representatives.
*
* Arguments:   - uint8_t *r: pointer to output byte array with at least
*                            POLYW1_PACKEDBYTES bytes
*              - const poly *a: pointer to input polynomial
**************************************************/
#if GAMMA2 == (Q-1)/32
void polyw1_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/2; ++i)
    r[i] = a->coeffs[2*i+0] | (a->coeffs[2*i+1] << 4);

  DBENCH_STOP(*tpack);
}
#elif GAMMA2 == (Q-1)/12
void polyw1_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/8; ++i)
  {
    r[3*i+0] = a->coeffs[8*i+0]      | (a->coeffs[8*i+1] << 3) | (a->coeffs[8*i+ 2] << 6);
    r[3*i+1] = (a->coeffs[8*i+2]>>2) | (a->coeffs[8*i+3] << 1) | (a->coeffs[8*i+ 4] << 4) | (a->coeffs[8*i+ 5] << 7);
    r[3*i+2] = (a->coeffs[8*i+5]>>1) | (a->coeffs[8*i+6] << 2) | (a->coeffs[8*i+ 7] << 5);
  }

  DBENCH_STOP(*tpack);
}
#endif

void poly_subw(poly *c, const poly *a, const poly *w) {
  int i;
  for (i = 0; i < N; ++i)
    c->coeffs[i] = a->coeffs[i] - w->coeffs[i]* 2 * GAMMA2;
}

void poly_cmodq(poly *a) {
  int i;
  for (i = 0; i < N; ++i)
    a->coeffs[i] = cmodq(a->coeffs[i]);
}
