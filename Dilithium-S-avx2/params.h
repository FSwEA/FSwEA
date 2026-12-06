#ifndef PARAMS_H
#define PARAMS_H

#include "config.h"

// #define DILITHIUM_MODE 2

#define SEEDBYTES 32
#define CRHBYTES 48
#define N 256

#if DILITHIUM_MODE == 2
#define Q 8380417
#define ROOT_OF_UNITY 1753
#define QBITS 23
#define D 13
#define K 4
#define L 4
#define ETA1 2
#define ETA2 4
#define TAU 39
#define BETA 78
#define BETA2 156
#define GAMMA1 (1 << 16)
#define GAMMA2 261888
#define GAMMA3 311964
#define OMEGA 80

#elif DILITHIUM_MODE == 5
#define Q 8380417
#define ROOT_OF_UNITY 1753
#define QBITS 23
#define D 13
#define K 8
#define L 7
#define ETA1 2
#define ETA2 3
#define TAU 60
#define BETA 120
#define BETA2 180
#define GAMMA1 (1 << 18)
#define GAMMA2 698368
#define GAMMA3 762871
#define OMEGA 75

#endif

#define QMASK ((1U << QBITS) - 1)
#define POLYT1_PACKEDBYTES  ((N*(QBITS - D))/8)
#define POLYT0_PACKEDBYTES  ((N*D)/8)
#define POLYVECH_PACKEDBYTES (OMEGA + K)

#if GAMMA1 == (1 << 16)
#define POLYZ_PACKEDBYTES   544
#elif GAMMA1 == (1 << 18)
#define POLYZ_PACKEDBYTES   608
#endif

#if GAMMA2 == (Q-1)/32
#define POLYW1_PACKEDBYTES  128
#elif GAMMA2 == (Q-1)/12
#define POLYW1_PACKEDBYTES  96
#endif

#define POLYETA1_PACKEDBYTES 96
#if ETA2 == 3
#define POLYETA2_PACKEDBYTES 96
#elif ETA2 == 4
#define POLYETA2_PACKEDBYTES 128
#endif


#define CRYPTO_PUBLICKEYBYTES (SEEDBYTES + K*POLYT1_PACKEDBYTES)
#define CRYPTO_SECRETKEYBYTES (2*SEEDBYTES + CRHBYTES \
                               + L*POLYETA1_PACKEDBYTES \
                               + K*POLYETA2_PACKEDBYTES \
                               + K*POLYT0_PACKEDBYTES)
#define CRYPTO_BYTES (SEEDBYTES + L*POLYZ_PACKEDBYTES + POLYVECH_PACKEDBYTES)

#endif
