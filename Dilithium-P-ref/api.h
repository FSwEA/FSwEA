#ifndef API_H
#define API_H

#include "config.h"

#if DILITHIUM_MODE == 2
#define CRYPTO_PUBLICKEYBYTES 1312
#define CRYPTO_SECRETKEYBYTES 2544
#define CRYPTO_BYTES 2400

#elif DILITHIUM_MODE == 3
#define CRYPTO_PUBLICKEYBYTES 1760
#define CRYPTO_SECRETKEYBYTES 4208
#define CRYPTO_BYTES 3308

#elif DILITHIUM_MODE == 5
#define CRYPTO_PUBLICKEYBYTES 2336
#define CRYPTO_SECRETKEYBYTES 5136
#define CRYPTO_BYTES 4620
#endif

#define crypto_sign_keypair DILITHIUM_NAMESPACE(_keypair)
int crypto_sign_keypair(unsigned char *pk, unsigned char *sk);

#define crypto_sign DILITHIUM_NAMESPACE()
int crypto_sign(unsigned char *sm, unsigned long long *smlen,
                const unsigned char *msg, unsigned long long len,
                const unsigned char *sk);

#define crypto_sign_open DILITHIUM_NAMESPACE(_open)
int crypto_sign_open(unsigned char *m, unsigned long long *mlen,
                     const unsigned char *sm, unsigned long long smlen,
                     const unsigned char *pk);

#endif
