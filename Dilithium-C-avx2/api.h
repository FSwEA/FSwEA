#ifndef API_H
#define API_H

#include "config.h"

#if DILITHIUM_MODE == 2
#define CRYPTO_PUBLICKEYBYTES 1056
#define CRYPTO_SECRETKEYBYTES 2288
#define CRYPTO_BYTES 2146

#elif DILITHIUM_MODE == 3
#define CRYPTO_PUBLICKEYBYTES 1568
#define CRYPTO_SECRETKEYBYTES 3664
#define CRYPTO_BYTES 2972

#elif DILITHIUM_MODE == 5
#define CRYPTO_PUBLICKEYBYTES 2080
#define CRYPTO_SECRETKEYBYTES 4400
#define CRYPTO_BYTES 4147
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
