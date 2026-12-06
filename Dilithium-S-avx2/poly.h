#ifndef POLY_H
#define POLY_H

#include <stdint.h>
#include "params.h"
#include "symmetric.h"

typedef struct {
  __attribute__((aligned(32)))
  int32_t coeffs[N];
} poly;

#define poly_reduce DILITHIUM_NAMESPACE(_poly_reduce)
void poly_reduce(poly *a);
#define poly_caddq DILITHIUM_NAMESPACE(_poly_caddq)
void poly_caddq(poly *a);
#define poly_freeze DILITHIUM_NAMESPACE(_poly_freeze)
void poly_freeze(poly *a);

#define poly_add DILITHIUM_NAMESPACE(_poly_add)
void poly_add(poly *c, const poly *a, const poly *b);
#define poly_sub DILITHIUM_NAMESPACE(_poly_sub)
void poly_sub(poly *c, const poly *a, const poly *b);
#define poly_shiftl DILITHIUM_NAMESPACE(_poly_shiftl)
void poly_shiftl(poly *a);

#define poly_ntt DILITHIUM_NAMESPACE(_poly_ntt)
void poly_ntt(poly *a);
#define poly_invntt_tomont DILITHIUM_NAMESPACE(_poly_invntt_tomont)
void poly_invntt_tomont(poly *a);
#define poly_pointwise_montgomery DILITHIUM_NAMESPACE(_poly_pointwise_montgomery)
void poly_pointwise_montgomery(poly *c, const poly *a, const poly *b);

#define poly_power2round DILITHIUM_NAMESPACE(_poly_power2round)
void poly_power2round(poly *a1, poly *a0, const poly *a);
#define poly_decompose DILITHIUM_NAMESPACE(_poly_decompose)
void poly_decompose(poly *a1, poly *a0, const poly *a);
#define poly_make_hint DILITHIUM_NAMESPACE(_poly_make_hint)
unsigned int poly_make_hint(poly *h, const poly *a0, const poly *a1);
#define poly_use_hint DILITHIUM_NAMESPACE(_poly_use_hint)
void poly_use_hint(poly *b, const poly *a, const poly *h);

#define poly_chknorm DILITHIUM_NAMESPACE(_poly_chknorm)
int poly_chknorm(const poly *a, int32_t B);
#define poly_uniform_preinit DILITHIUM_NAMESPACE(_poly_uniform_preinit)
void poly_uniform_preinit(poly *a, stream128_state *state);
#define poly_uniform DILITHIUM_NAMESPACE(_poly_uniform)
void poly_uniform(poly *a,
                  const uint8_t seed[SEEDBYTES],
                  uint16_t nonce);
#define poly_uniform_eta1_preinit DILITHIUM_NAMESPACE(_poly_uniform_eta1_preinit)
void poly_uniform_eta1_preinit(poly *a, stream128_state *state);
#define poly_uniform_eta2_preinit DILITHIUM_NAMESPACE(_poly_uniform_eta2_preinit)
void poly_uniform_eta2_preinit(poly *a, stream128_state *state);
#define poly_uniform_eta1 DILITHIUM_NAMESPACE(_poly_uniform_eta1)
void poly_uniform_eta1(poly *a, const uint8_t seed[SEEDBYTES], uint16_t nonce);
#define poly_uniform_eta2 DILITHIUM_NAMESPACE(_poly_uniform_eta2)
void poly_uniform_eta2(poly *a, const uint8_t seed[SEEDBYTES], uint16_t nonce);
#define poly_uniform_gamma1_preinit DILITHIUM_NAMESPACE(_poly_uniform_gamma1_preinit)
void poly_uniform_gamma1_preinit(poly *a, stream256_state *state);
#define poly_uniform_gamma1 DILITHIUM_NAMESPACE(_poly_uniform_gamma1)
void poly_uniform_gamma1(poly *a,
                         const uint8_t seed[CRHBYTES],
                         uint16_t nonce);
#define poly_challenge DILITHIUM_NAMESPACE(_poly_challenge)
void poly_challenge(poly *c, const uint8_t seed[SEEDBYTES]);

#ifndef DILITHIUM_USE_AES
#define poly_uniform_4x DILITHIUM_NAMESPACE(_poly_uniform_4x)
void poly_uniform_4x(poly *a0,
                     poly *a1,
                     poly *a2,
                     poly *a3,
                     const uint8_t seed[SEEDBYTES],
                     uint16_t nonce0,
                     uint16_t nonce1,
                     uint16_t nonce2,
                     uint16_t nonce3);
#define poly_uniform_eta1_4x DILITHIUM_NAMESPACE(_poly_uniform_eta1_4x)
void poly_uniform_eta1_4x(poly *a0, poly *a1, poly *a2, poly *a3, const uint8_t seed[SEEDBYTES], uint16_t nonce);
#define poly_uniform_eta2_4x DILITHIUM_NAMESPACE(_poly_uniform_eta2_4x)
void poly_uniform_eta2_4x(poly *a0, poly *a1, poly *a2, poly *a3, const uint8_t seed[SEEDBYTES], uint16_t nonce);
#if L % 4 != 0
#define poly_uniform_eta12_4x DILITHIUM_NAMESPACE(_poly_uniform_eta12_4x)
void poly_uniform_eta12_4x(poly *a0, poly *a1, poly *a2, poly *a3, const uint8_t seed[SEEDBYTES], uint16_t nonce);
#endif
#define poly_uniform_gamma1_4x DILITHIUM_NAMESPACE(_poly_uniform_gamma1_4x)
void poly_uniform_gamma1_4x(poly *a0,
                            poly *a1,
                            poly *a2,
                            poly *a3,
                            const uint8_t seed[CRHBYTES],
                            uint16_t nonce0,
                            uint16_t nonce1,
                            uint16_t nonce2,
                            uint16_t nonce3);
#endif

#define polyeta1_pack DILITHIUM_NAMESPACE(_polyeta1_pack)
void polyeta1_pack(uint8_t *r, const poly *a);
#define polyeta2_pack DILITHIUM_NAMESPACE(_polyeta2_pack)
void polyeta2_pack(uint8_t *r, const poly *a);
#define polyeta1_unpack DILITHIUM_NAMESPACE(_polyeta1_unpack)
void polyeta1_unpack(poly *r, const uint8_t *a);
#define polyeta2_unpack DILITHIUM_NAMESPACE(_polyeta2_unpack)
void polyeta2_unpack(poly *r, const uint8_t *a);

#define polyt1_pack DILITHIUM_NAMESPACE(_polyt1_pack)
void polyt1_pack(uint8_t *r, const poly *a);
#define polyt1_unpack DILITHIUM_NAMESPACE(_polyt1_unpack)
void polyt1_unpack(poly *r, const uint8_t *a);

#define polyt0_pack DILITHIUM_NAMESPACE(_polyt0_pack)
void polyt0_pack(uint8_t *r, const poly *a);
#define polyt0_unpack DILITHIUM_NAMESPACE(_polyt0_unpack)
void polyt0_unpack(poly *r, const uint8_t *a);

#define polyz_pack DILITHIUM_NAMESPACE(_polyz_pack)
void polyz_pack(uint8_t *r, const poly *a);
#define polyz_unpack DILITHIUM_NAMESPACE(_polyz_unpack)
void polyz_unpack(poly *r, const uint8_t *a);

#define polyw1_pack DILITHIUM_NAMESPACE(_polyw1_pack)
void polyw1_pack(uint8_t *r, const poly *a);

void poly_subw(poly *c, const poly *a, const poly *w);

void poly_cmodq(poly *a);
#endif
