#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include "params.h"
#include "poly.h"
#include "ntt.h"
#include "rounding.h"
#include "rejsample.h"
#include "consts.h"
#include "symmetric.h"
#ifndef DILITHIUM_USE_AES
#include "fips202x4.h"
#endif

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

#define _mm256_blendv_epi32(a,b,mask) \
  _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(a), \
                                       _mm256_castsi256_ps(b), \
                                       _mm256_castsi256_ps(mask)))

static inline uint32_t horizontal_or_4x32(__m128i a) {
  a = _mm_or_si128(a, _mm_srli_si128(a, 8));
  a = _mm_or_si128(a, _mm_srli_si128(a, 4));
  return (uint32_t)_mm_cvtsi128_si32(a);
}

static inline uint32_t horizontal_or_8x32(__m256i a) {
  __m128i b = _mm_or_si128(_mm256_castsi256_si128(a),
                           _mm256_extracti128_si256(a, 1));
  return horizontal_or_4x32(b);
}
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
  __m256i f,g;
  const __m256i q = _mm256_load_si256((__m256i *)&qdata[_8XQ]);
  const __m256i off = _mm256_set1_epi32(1<<22);
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    f = _mm256_load_si256((__m256i *)&a->coeffs[8*i]);
    g = _mm256_add_epi32(f,off);
    g = _mm256_srai_epi32(g,23);
    g = _mm256_mullo_epi32(g,q);
    f = _mm256_sub_epi32(f,g);
    _mm256_store_si256((__m256i *)&a->coeffs[8*i],f);
  }

  DBENCH_STOP(*tred);
}

/*************************************************
* Name:        poly_addq
*
* Description: For all coefficients of in/out polynomial add Q if
*              coefficient is negative.
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_caddq(poly *a) {
  unsigned int i;
  __m256i f,g;
  const __m256i q = _mm256_load_si256((__m256i *)&qdata[_8XQ]);
  const __m256i zero = _mm256_setzero_si256();
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    f = _mm256_load_si256((__m256i *)&a->coeffs[8*i]);
    g = _mm256_blendv_epi32(zero,q,f);
    f = _mm256_add_epi32(f,g);
    _mm256_store_si256((__m256i *)&a->coeffs[8*i],f);
  }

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
  DBENCH_START();

  poly_reduce(a);
  poly_caddq(a);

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
  __m256i vec0, vec1;
  DBENCH_START();

  for(i = 0; i < N; i += 8) {
    vec0 = _mm256_load_si256((__m256i *)&a->coeffs[i]);
    vec1 = _mm256_load_si256((__m256i *)&b->coeffs[i]);
    vec0 = _mm256_add_epi32(vec0, vec1);
    _mm256_store_si256((__m256i *)&c->coeffs[i], vec0);
  }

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
  __m256i vec0, vec1;
  DBENCH_START();

  for(i = 0; i < N; i += 8) {
    vec0 = _mm256_load_si256((__m256i *)&a->coeffs[i]);
    vec1 = _mm256_load_si256((__m256i *)&b->coeffs[i]);
    vec0 = _mm256_sub_epi32(vec0, vec1);
    _mm256_store_si256((__m256i *)&c->coeffs[i], vec0);
  }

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
  __m256i vec;
  DBENCH_START();

  for(i = 0; i < N; i += 8) {
    vec = _mm256_load_si256((__m256i *)&a->coeffs[i]);
    vec = _mm256_slli_epi32(vec, D);
    _mm256_store_si256((__m256i *)&a->coeffs[i], vec);
  }

  DBENCH_STOP(*tmul);
}

/*************************************************
* Name:        poly_ntt
*
* Description: Inplace forward NTT. Coefficients can grow by up to
*              8*Q in absolute value.
*
* Arguments:   - poly *a: pointer to input/output polynomial
**************************************************/
void poly_ntt(poly *a) {
  DBENCH_START();

  ntt_avx(a->coeffs, qdata);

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

  invntt_avx(a->coeffs, qdata);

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
  DBENCH_START();

  pointwise_avx(c->coeffs, a->coeffs, b->coeffs, qdata);

  DBENCH_STOP(*tmul);
}

/*************************************************
* Name:        poly_power2round
*
* Description: For all coefficients c of the input polynomial,
*              compute c0, c1 such that c mod^+ Q = c1*2^D + c0
*              with -2^{D-1} < c0 <= 2^{D-1}. Assumes coefficients to be
*              standard representatives.
*
* Arguments:   - poly *a1: pointer to output polynomial with coefficients c1
*              - poly *a0: pointer to output polynomial with coefficients c0
*              - const poly *a: pointer to input polynomial
**************************************************/
void poly_power2round(poly *a1, poly *a0, const poly *a)
{
  DBENCH_START();

  power2round_avx(a1->coeffs, a0->coeffs, a->coeffs);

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
void poly_decompose(poly *a1, poly *a0, const poly *a)
{
  DBENCH_START();

  decompose_avx(a1->coeffs, a0->coeffs, a->coeffs);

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
unsigned int poly_make_hint(poly *h, const poly *a0, const poly *a1)
{
  unsigned int r;
  DBENCH_START();

  r = make_hint_avx(h->coeffs, a0->coeffs, a1->coeffs);

  DBENCH_STOP(*tround);
  return r;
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
void poly_use_hint(poly *b, const poly *a, const poly *h)
{
  DBENCH_START();

  use_hint_avx(b->coeffs, a->coeffs, h->coeffs);

  DBENCH_STOP(*tround);
}

/*************************************************
* Name:        poly_chknorm
*
* Description: Check infinity norm of polynomial against given bound.
*              Assumes input polynomial to be reduced by poly_reduce().
*
* Arguments:   - const poly *a: pointer to polynomial
*              - int32_t B: norm bound
*
* Returns 0 if norm is strictly smaller than B <= (Q-1)/8 and 1 otherwise.
**************************************************/
int poly_chknorm(const poly *a, int32_t B) {
  unsigned int i;
  int r;
  __m256i f, t;
  const __m256i bound = _mm256_set1_epi32(B-1);
  DBENCH_START();

  if(B > (Q-1)/8)
    return 1;

  t = _mm256_setzero_si256();
  for(i = 0; i < N/8; ++i) {
    f = _mm256_load_si256((__m256i *)&a->coeffs[8*i]);
    f = _mm256_abs_epi32(f);
    f = _mm256_cmpgt_epi32(f, bound);
    t = _mm256_or_si256(t, f);
  }

  r = !_mm256_testz_si256(t,t);
  DBENCH_STOP(*tsample);
  return r;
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
  uint32_t t;
  DBENCH_START();

  ctr = pos = 0;
  while(ctr < len && pos + 3 <= buflen) {
    t  = buf[pos++];
    t |= (uint32_t)buf[pos++] << 8;
    t |= (uint32_t)buf[pos++] << 16;
    t &= QMASK;

    if(t < Q)
      a[ctr++] = t;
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
#define POLY_UNIFORM_NBLOCKS ((768+STREAM128_BLOCKBYTES-1)/STREAM128_BLOCKBYTES)
void poly_uniform_preinit(poly *a, stream128_state *state)
{
  unsigned int ctr;
  __attribute__((aligned(32)))
  uint8_t buf[POLY_UNIFORM_NBLOCKS*STREAM128_BLOCKBYTES+8];

  stream128_squeezeblocks(buf, POLY_UNIFORM_NBLOCKS, state);
  ctr = rej_uniform_avx(a->coeffs, buf);

  while(ctr < N) {
    /* length of buf is always divisible by 3; hence, no bytes left */
    stream128_squeezeblocks(buf, 1, state);
    ctr += rej_uniform(a->coeffs + ctr, N - ctr, buf, STREAM128_BLOCKBYTES);
  }
}

void poly_uniform(poly *a,
                  const uint8_t seed[SEEDBYTES],
                  uint16_t nonce)
{
  stream128_state state;
  stream128_init(&state, seed, nonce);
  poly_uniform_preinit(a, &state);
}

#ifndef DILITHIUM_USE_AES
void poly_uniform_4x(poly *a0,
                     poly *a1,
                     poly *a2,
                     poly *a3,
                     const uint8_t seed[32],
                     uint16_t nonce0,
                     uint16_t nonce1,
                     uint16_t nonce2,
                     uint16_t nonce3)
{
  unsigned int ctr0, ctr1, ctr2, ctr3;
  __attribute__((aligned(32)))
  uint8_t buf[4][864];
  keccakx4_state state;
  __m256i f;

  f = _mm256_loadu_si256((__m256i *)seed);
  _mm256_store_si256((__m256i *)buf[0], f);
  _mm256_store_si256((__m256i *)buf[1], f);
  _mm256_store_si256((__m256i *)buf[2], f);
  _mm256_store_si256((__m256i *)buf[3], f);

  buf[0][SEEDBYTES+0] = nonce0;
  buf[0][SEEDBYTES+1] = nonce0 >> 8;
  buf[1][SEEDBYTES+0] = nonce1;
  buf[1][SEEDBYTES+1] = nonce1 >> 8;
  buf[2][SEEDBYTES+0] = nonce2;
  buf[2][SEEDBYTES+1] = nonce2 >> 8;
  buf[3][SEEDBYTES+0] = nonce3;
  buf[3][SEEDBYTES+1] = nonce3 >> 8;

  shake128x4_absorb(&state, buf[0], buf[1], buf[2], buf[3], SEEDBYTES + 2);
  shake128x4_squeezeblocks(buf[0], buf[1], buf[2], buf[3], 5, &state);

  ctr0 = rej_uniform_avx(a0->coeffs, buf[0]);
  ctr1 = rej_uniform_avx(a1->coeffs, buf[1]);
  ctr2 = rej_uniform_avx(a2->coeffs, buf[2]);
  ctr3 = rej_uniform_avx(a3->coeffs, buf[3]);

  while(ctr0 < N || ctr1 < N || ctr2 < N || ctr3 < N) {
    shake128x4_squeezeblocks(buf[0], buf[1], buf[2], buf[3], 1, &state);

    ctr0 += rej_uniform(a0->coeffs + ctr0, N - ctr0, buf[0], SHAKE128_RATE);
    ctr1 += rej_uniform(a1->coeffs + ctr1, N - ctr1, buf[1], SHAKE128_RATE);
    ctr2 += rej_uniform(a2->coeffs + ctr2, N - ctr2, buf[2], SHAKE128_RATE);
    ctr3 += rej_uniform(a3->coeffs + ctr3, N - ctr3, buf[3], SHAKE128_RATE);
  }
}
#endif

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

void poly_uniform_eta1_preinit(poly *a, stream128_state *state)
{
  unsigned int ctr;
  __attribute__((aligned(32)))
  uint8_t buf[STREAM128_BLOCKBYTES+8];

  stream128_squeezeblocks(buf, 1, state);
  ctr = rej_eta1(a->coeffs, N, buf, STREAM128_BLOCKBYTES);

  while(ctr < N) {
    stream128_squeezeblocks(buf, 1, state);
    ctr += rej_eta1(a->coeffs + ctr, N - ctr, buf, STREAM128_BLOCKBYTES);
  }
}

void poly_uniform_eta1(poly *a, const uint8_t seed[SEEDBYTES], uint16_t nonce)
{
  stream128_state state;
  stream128_init(&state, seed, nonce);
  poly_uniform_eta1_preinit(a, &state);
}

void poly_uniform_eta2_preinit(poly *a, stream128_state *state)
{
  unsigned int ctr;
  __attribute__((aligned(32)))
  uint8_t buf[STREAM128_BLOCKBYTES+8];

  stream128_squeezeblocks(buf, 1, state);
  ctr = rej_eta2(a->coeffs, N, buf, STREAM128_BLOCKBYTES);

  while(ctr < N) {
    stream128_squeezeblocks(buf, 1, state);
    ctr += rej_eta2(a->coeffs + ctr, N - ctr, buf, STREAM128_BLOCKBYTES);
  }
}

void poly_uniform_eta2(poly *a, const uint8_t seed[SEEDBYTES], uint16_t nonce)
{
  stream128_state state;
  stream128_init(&state, seed, nonce);
  poly_uniform_eta2_preinit(a, &state);
}

#ifndef DILITHIUM_USE_AES
static void eta4x_absorb(keccakx4_state *state, uint8_t buf[4][192], const uint8_t seed[SEEDBYTES], uint16_t nonce) {
  unsigned int j;
  __m256i f = _mm256_loadu_si256((const __m256i *)seed);

  for(j = 0; j < 4; ++j) {
    _mm256_store_si256((__m256i *)buf[j], f);
    buf[j][SEEDBYTES] = (uint8_t)(nonce + j);
    buf[j][SEEDBYTES+1] = (uint8_t)((uint16_t)(nonce + j) >> 8);
  }
  shake128x4_absorb(state, buf[0], buf[1], buf[2], buf[3], SEEDBYTES + 2);
}

void poly_uniform_eta1_4x(poly *a0, poly *a1, poly *a2, poly *a3, const uint8_t seed[SEEDBYTES], uint16_t nonce) {
  unsigned int j, ctr[4] = {0};
  poly *a[4] = {a0, a1, a2, a3};
  __attribute__((aligned(32))) uint8_t buf[4][192];
  keccakx4_state state;

  eta4x_absorb(&state, buf, seed, nonce);
  do {
    shake128x4_squeezeblocks(buf[0], buf[1], buf[2], buf[3], 1, &state);
    for(j = 0; j < 4; ++j)
      ctr[j] += rej_eta1(a[j]->coeffs + ctr[j], N - ctr[j], buf[j], SHAKE128_RATE);
  } while(ctr[0] < N || ctr[1] < N || ctr[2] < N || ctr[3] < N);
}

void poly_uniform_eta2_4x(poly *a0, poly *a1, poly *a2, poly *a3, const uint8_t seed[SEEDBYTES], uint16_t nonce) {
  unsigned int j, ctr[4] = {0};
  poly *a[4] = {a0, a1, a2, a3};
  __attribute__((aligned(32))) uint8_t buf[4][192];
  keccakx4_state state;

  eta4x_absorb(&state, buf, seed, nonce);
  do {
    shake128x4_squeezeblocks(buf[0], buf[1], buf[2], buf[3], 1, &state);
    for(j = 0; j < 4; ++j)
      ctr[j] += rej_eta2(a[j]->coeffs + ctr[j], N - ctr[j], buf[j], SHAKE128_RATE);
  } while(ctr[0] < N || ctr[1] < N || ctr[2] < N || ctr[3] < N);
}

#if L == 7
void poly_uniform_eta12_4x(poly *a0, poly *a1, poly *a2, poly *a3, const uint8_t seed[SEEDBYTES], uint16_t nonce) {
  unsigned int ctr[4] = {0};
  __attribute__((aligned(32))) uint8_t buf[4][192];
  keccakx4_state state;

  eta4x_absorb(&state, buf, seed, nonce);
  do {
    shake128x4_squeezeblocks(buf[0], buf[1], buf[2], buf[3], 1, &state);
    ctr[0] += rej_eta1(a0->coeffs + ctr[0], N - ctr[0], buf[0], SHAKE128_RATE);
    ctr[1] += rej_eta1(a1->coeffs + ctr[1], N - ctr[1], buf[1], SHAKE128_RATE);
    ctr[2] += rej_eta1(a2->coeffs + ctr[2], N - ctr[2], buf[2], SHAKE128_RATE);
    ctr[3] += rej_eta2(a3->coeffs + ctr[3], N - ctr[3], buf[3], SHAKE128_RATE);
  } while(ctr[0] < N || ctr[1] < N || ctr[2] < N || ctr[3] < N);
}
#endif

#endif

/*************************************************
* Name:        poly_uniform_gamma1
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
void poly_uniform_gamma1_preinit(poly *a, stream256_state *state)
{
  __attribute__((aligned(32)))
  uint8_t buf[POLY_UNIFORM_GAMMA1_NBLOCKS*STREAM256_BLOCKBYTES];
  stream256_squeezeblocks(buf, POLY_UNIFORM_GAMMA1_NBLOCKS, state);
  polyz_unpack(a, buf);
}

void poly_uniform_gamma1(poly *a,
                         const uint8_t seed[CRHBYTES],
                         uint16_t nonce)
{
  stream256_state state;
  stream256_init(&state, seed, nonce);
  poly_uniform_gamma1_preinit(a, &state);
}

#ifndef DILITHIUM_USE_AES
void poly_uniform_gamma1_4x(poly *a0,
                            poly *a1,
                            poly *a2,
                            poly *a3,
                            const uint8_t seed[48],
                            uint16_t nonce0,
                            uint16_t nonce1,
                            uint16_t nonce2,
                            uint16_t nonce3)
{
  __attribute__((aligned(32)))
  uint8_t buf[4][704];
  keccakx4_state state;
  __m256i f;
  __m128i g;

  f = _mm256_load_si256((__m256i *)seed);
  _mm256_store_si256((__m256i *)buf[0],f);
  _mm256_store_si256((__m256i *)buf[1],f);
  _mm256_store_si256((__m256i *)buf[2],f);
  _mm256_store_si256((__m256i *)buf[3],f);
  g = _mm_load_si128((__m128i *)&seed[32]);
  _mm_store_si128((__m128i *)&buf[0][32],g);
  _mm_store_si128((__m128i *)&buf[1][32],g);
  _mm_store_si128((__m128i *)&buf[2][32],g);
  _mm_store_si128((__m128i *)&buf[3][32],g);

  buf[0][CRHBYTES + 0] = nonce0;
  buf[0][CRHBYTES + 1] = nonce0 >> 8;
  buf[1][CRHBYTES + 0] = nonce1;
  buf[1][CRHBYTES + 1] = nonce1 >> 8;
  buf[2][CRHBYTES + 0] = nonce2;
  buf[2][CRHBYTES + 1] = nonce2 >> 8;
  buf[3][CRHBYTES + 0] = nonce3;
  buf[3][CRHBYTES + 1] = nonce3 >> 8;

  shake256x4_absorb(&state, buf[0], buf[1], buf[2], buf[3], CRHBYTES + 2);
  shake256x4_squeezeblocks(buf[0], buf[1], buf[2], buf[3], POLY_UNIFORM_GAMMA1_NBLOCKS, &state);

  polyz_unpack(a0, buf[0]);
  polyz_unpack(a1, buf[1]);
  polyz_unpack(a2, buf[2]);
  polyz_unpack(a3, buf[3]);
}
#endif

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
*                            POLYETA_PACKED_BYTES bytes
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
* Description: Bit-pack polynomial t1.
*              Input coefficients are assumed to be standard representatives.
*
* Arguments:   - uint8_t *r: pointer to output byte array with at least
*                            POLYT1_PACKED_BYTES bytes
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
    r[i] = a->coeffs[i];
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyt1_unpack
*
* Description: Unpack polynomial t1.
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
    r->coeffs[i] = a[i];
  DBENCH_STOP(*tpack);
}
#endif

/*************************************************
* Name:        polyt0_pack
*
* Description: Bit-pack polynomial t0 with coefficients in ]-2^{D-1}, 2^{D-1}].
*
* Arguments:   - uint8_t *r: pointer to output byte array with at least
*                            POLYT0_PACKED_BYTES bytes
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
*                            POLYZ_PACKED_BYTES bytes
*              - const poly *a: pointer to input polynomial
**************************************************/
#if GAMMA1 == (1 << 16)
void polyz_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  __m256i d0, d1;
  const __m256i gamma1 = _mm256_set1_epi32(GAMMA1);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i permu = _mm256_set_epi32(6, 5, 7, 7, 5, 4, 7, 7);
  const __m256i idx8 = _mm256_set_epi8(15, 15, 15, 15, 15, 15, 15, 12,
    11, 10, 9, 8, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 12,
    11, 10, 9, 8, 15, 15, 15, 15);
  const __m256i idx82 = _mm256_set_epi8(15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 12,
    15, 14, 13, 12, 11, 10, 9, 8,
    7, 6, 5, 4, 3, 2, 1, 0);
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    d0 = _mm256_loadu_si256((const __m256i *)&a->coeffs[8*i]);
    d1 = _mm256_sub_epi32(gamma1, d0);

    d0 = _mm256_blend_epi32(d1, zero, 0xAA);
    d1 = _mm256_blend_epi32(zero, d1, 0xAA);
    d1 = _mm256_srli_epi64(d1, 15);
    d1 = _mm256_or_si256(d0, d1);

    d0 = _mm256_blend_epi32(d1, zero, 0xCC);
    d1 = _mm256_slli_epi64(d1, 2);
    d1 = _mm256_shuffle_epi8(d1, idx8);
    d0 = _mm256_or_si256(d0, d1);

    d1 = _mm256_permutevar8x32_epi32(d0, permu);
    d1 = _mm256_slli_epi64(d1, 4);
    d0 = _mm256_or_si256(d0, d1);
    d0 = _mm256_shuffle_epi8(d0, idx82);

    memcpy(&r[17*i], &d0, 17);
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 18)
void polyz_pack(uint8_t *r, const poly *a) {
  unsigned int i;
  __m256i d0, d1;
  const __m256i gamma1 = _mm256_set1_epi32(GAMMA1);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i permu = _mm256_set_epi32(7, 7, 6, 5, 5, 4, 7, 7);
  const __m256i idx8 = _mm256_set_epi8(15, 15, 15, 15, 15, 15, 13, 12,
    11, 10, 9, 8, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 13, 12,
    11, 10, 9, 8, 15, 15, 15, 15);
  const __m256i idx82 = _mm256_set_epi8(15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 6, 5, 4,
    15, 14, 13, 12, 11, 10, 9, 8,
    7, 6, 5, 4, 3, 2, 1, 0);
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    d0 = _mm256_loadu_si256((const __m256i *)&a->coeffs[8*i]);
    d1 = _mm256_sub_epi32(gamma1, d0);

    d0 = _mm256_blend_epi32(d1, zero, 0xAA);
    d1 = _mm256_blend_epi32(zero, d1, 0xAA);
    d1 = _mm256_srli_epi64(d1, 13);
    d1 = _mm256_or_si256(d0, d1);

    d0 = _mm256_blend_epi32(d1, zero, 0xCC);
    d1 = _mm256_slli_epi64(d1, 6);
    d1 = _mm256_shuffle_epi8(d1, idx8);
    d0 = _mm256_or_si256(d0, d1);

    d1 = _mm256_permutevar8x32_epi32(d0, permu);
    d1 = _mm256_slli_epi64(d1, 12);
    d1 = _mm256_shuffle_epi8(d1, idx82);
    d0 = _mm256_blend_epi32(d0, zero, 0xF0);
    d0 = _mm256_or_si256(d0, d1);

    memcpy(&r[19*i], &d0, 19);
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
  __m256i block = _mm256_setzero_si256();
  __m256i t;
  const __m256i gamma1 = _mm256_set1_epi32(GAMMA1);
  const __m256i permu = _mm256_set_epi32(5, 4, 3, 2, 3, 2, 1, 0);
  const __m256i mask = _mm256_set1_epi32(0x1FFFF);
  const __m256i idx8 = _mm256_set_epi8(9, 8, 7, 6, 7, 6, 5, 4,
    5, 4, 3, 2, 3, 2, 1, 0,
    9, 8, 7, 6, 7, 6, 5, 4,
    5, 4, 3, 2, 3, 2, 1, 0);
  const __m256i shift = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    memcpy(&block, &a[17*i], 17);
    t = _mm256_permutevar8x32_epi32(block, permu);
    t = _mm256_shuffle_epi8(t, idx8);
    t = _mm256_srlv_epi32(t, shift);
    t = _mm256_and_si256(t, mask);
    t = _mm256_sub_epi32(gamma1, t);
    _mm256_store_si256((__m256i *)&r->coeffs[8*i], t);
  }

  DBENCH_STOP(*tpack);
}
#elif GAMMA1 == (1 << 18)
void polyz_unpack(poly *r, const uint8_t *a) {
  unsigned int i;
  __m256i block = _mm256_setzero_si256();
  __m256i t;
  const __m256i gamma1 = _mm256_set1_epi32(GAMMA1);
  const __m256i permu = _mm256_set_epi32(5, 4, 3, 2, 3, 2, 1, 0);
  const __m256i mask = _mm256_set1_epi32(0x7FFFF);
  const __m256i idx8 = _mm256_set_epi8(11, 10, 9, 8, 9, 8, 7, 6,
    6, 5, 4, 3, 4, 3, 2, 1,
    10, 9, 8, 7, 7, 6, 5, 4,
    5, 4, 3, 2, 3, 2, 1, 0);
  const __m256i shift = _mm256_set_epi32(5, 2, 7, 4, 1, 6, 3, 0);
  DBENCH_START();

  for(i = 0; i < N/8; ++i) {
    memcpy(&block, &a[19*i], 19);
    t = _mm256_permutevar8x32_epi32(block, permu);
    t = _mm256_shuffle_epi8(t, idx8);
    t = _mm256_srlv_epi32(t, shift);
    t = _mm256_and_si256(t, mask);
    t = _mm256_sub_epi32(gamma1, t);
    _mm256_store_si256((__m256i *)&r->coeffs[8*i], t);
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
*                            POLYW1_PACKED_BYTES bytes
*              - const poly *a: pointer to input polynomial
**************************************************/
#if GAMMA2 == (Q-1)/32
void polyw1_pack(unsigned char *r, const poly* a)
{
  unsigned int i;
  DBENCH_START();

  for(i = 0; i < N/2; ++i)
    r[i] = a->coeffs[2*i] | (a->coeffs[2*i+1] << 4);

  DBENCH_STOP(*tpack);
}
#elif GAMMA2 == (Q-1)/12
void polyw1_pack(unsigned char *r, const poly* a)
{
  unsigned int i;
  DBENCH_START();

  __m256i d0;
  const __m256i mask = _mm256_set1_epi32(0x7);
  const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
  uint32_t t;

  for(i = 0; i < N/8; ++i) {
    d0 = _mm256_load_si256((__m256i *)&a->coeffs[8*i]);
    d0 = _mm256_and_si256(d0, mask);
    d0 = _mm256_sllv_epi32(d0, shifts);
    t = horizontal_or_8x32(d0);

    r[3*i+0] = t;
    r[3*i+1] = t >> 8;
    r[3*i+2] = t >> 16;
  }

  DBENCH_STOP(*tpack);
}
#endif



void poly_subw(poly *c, const poly *a, const poly *w) {
  int i;
  for (i = 0; i < N; ++i)
    c->coeffs[i] = a->coeffs[i] - w->coeffs[i]* 2 * GAMMA2;
}

int32_t cmodq(int32_t a)
{
  int32_t t;
  a += (a >> 31) & Q;
  t = Q / 2 - a;
  a -= (t >> 31) & Q;
  return a;
}

void poly_cmodq(poly *a) {
  int i;
  for (i = 0; i < N; ++i)
    a->coeffs[i] = cmodq(a->coeffs[i]);
}
