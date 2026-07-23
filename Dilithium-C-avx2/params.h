#ifndef PARAMS_H
#define PARAMS_H

#include "config.h"

// #define DILITHIUM_MODE 2

#define SEEDBYTES 32
#define CRHBYTES 48
#define N 256
#define Q 2081281
#define D 13
#define ROOT_OF_UNITY 1477

#if DILITHIUM_MODE == 2
#define K 4
#define L 4
#define ETA 1
#define TAU 39
#define BETA 39
#define BETA2 40
#define GAMMA1 32768 // (1 << 15)
#define GAMMA2 130080  // (Q-1)/16
#define GAMMA3 180080
#define OMEGA 62

#elif DILITHIUM_MODE == 3
#define K 6
#define L 5
#define ETA 2
#define TAU 49
#define BETA 98
#define BETA2 100
#define GAMMA1 131072 // (1 << 17)
#define GAMMA2 260160 // (Q-1)/8
#define GAMMA3 315160
#define OMEGA 54

#elif DILITHIUM_MODE == 5
#define K 8
#define L 7
#define ETA 1
#define TAU 60
#define BETA 60
#define BETA2 61
#define GAMMA1 131072 // (1 << 17)
#define GAMMA2 260160 // (Q-1)/8
#define GAMMA3 324160
#define OMEGA 75

#endif

#define POLYT1_PACKEDBYTES  ((N*(21 - D))/8)
#define POLYT0_PACKEDBYTES  ((N*D)/8)
#define POLYVECH_PACKEDBYTES (OMEGA + K)

#if GAMMA1 == (1 << 17)
#define POLYZ_PACKEDBYTES   576
#elif GAMMA1 == (1 << 19)
#define POLYZ_PACKEDBYTES   640
#elif GAMMA1 == (1 << 15)
#define POLYZ_PACKEDBYTES   512
#endif

#if GAMMA2 == (Q-1)/88
#define POLYW1_PACKEDBYTES  192
#elif GAMMA2 == (Q-1)/32
#define POLYW1_PACKEDBYTES  128
#elif GAMMA2 == (Q-1)/16
#define POLYW1_PACKEDBYTES  96
#elif GAMMA2 == (Q-1)/8
#define POLYW1_PACKEDBYTES  64
#endif

#if ETA == 2
#define POLYETA_PACKEDBYTES  96
#elif ETA == 4
#define POLYETA_PACKEDBYTES 128
#elif ETA == 1
#define POLYETA_PACKEDBYTES 64
#endif


#define CRYPTO_PUBLICKEYBYTES (SEEDBYTES + K*POLYT1_PACKEDBYTES)
#define CRYPTO_SECRETKEYBYTES (2*SEEDBYTES + CRHBYTES \
                               + L*POLYETA_PACKEDBYTES \
                               + K*POLYETA_PACKEDBYTES \
                               + K*POLYT0_PACKEDBYTES)
#define CRYPTO_BYTES (SEEDBYTES + L*POLYZ_PACKEDBYTES + POLYVECH_PACKEDBYTES)

#endif
