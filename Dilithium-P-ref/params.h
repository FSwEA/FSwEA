#ifndef PARAMS_H
#define PARAMS_H

#include "config.h"

// #define DILITHIUM_MODE 5

#define SEEDBYTES 32
#define CRHBYTES 48
#define N 256
#define Q 8380417
#define ROOT_OF_UNITY 1753

#if DILITHIUM_MODE == 2
#define K 4
#define L 4
#define D 13
#define ETA 2
#define TAU 39
#define BETA 78
#define BETA2 78
#define GAMMA1 (1 << 17)
#define GAMMA2 135168  //((Q-1)/62)
#define GAMMA3 185168
#define OMEGA 60

#elif DILITHIUM_MODE == 3
#define K 6
#define L 5
#define D 14
#define ETA 4
#define TAU 49
#define BETA 196
#define BETA2 196
#define GAMMA1 (1 << 19)
#define GAMMA2 380928  // ((Q-1)/22)
#define GAMMA3 495928
#define OMEGA 70

#elif DILITHIUM_MODE == 5
#define K 8
#define L 7
#define D 14
#define ETA 2
#define TAU 60
#define BETA 120
#define BETA2 120
#define GAMMA1 (1 << 19)
#define GAMMA2 380928 // ((Q-1)/22)
#define GAMMA3 509928
#define OMEGA 100

#endif

#define POLYT1_PACKEDBYTES  ((N*(23 - D))/8)
#define POLYT0_PACKEDBYTES  ((N*D)/8)
#define POLYVECH_PACKEDBYTES (OMEGA + K)

#if GAMMA1 == (1 << 17)
#define POLYZ_PACKEDBYTES   576
#elif GAMMA1 == (1 << 19)
#define POLYZ_PACKEDBYTES   640
#endif

#if GAMMA2 == (Q-1)/88
#define POLYW1_PACKEDBYTES  192
#elif GAMMA2 == (Q-1)/32 || GAMMA2 == 380928
#define POLYW1_PACKEDBYTES  128
#elif GAMMA2 == 135168
#define POLYW1_PACKEDBYTES 160
#endif

#if ETA == 2
#define POLYETA_PACKEDBYTES  96
#elif ETA == 4
#define POLYETA_PACKEDBYTES 128
#endif

#define CRYPTO_PUBLICKEYBYTES (SEEDBYTES + K*POLYT1_PACKEDBYTES)
#define CRYPTO_SECRETKEYBYTES (2*SEEDBYTES + CRHBYTES \
                               + L*POLYETA_PACKEDBYTES \
                               + K*POLYETA_PACKEDBYTES \
                               + K*POLYT0_PACKEDBYTES)
#define CRYPTO_BYTES (SEEDBYTES + L*POLYZ_PACKEDBYTES + POLYVECH_PACKEDBYTES)

#endif
