#ifndef CONFIG_H
#define CONFIG_H

#ifndef DILITHIUM_MODE
#define DILITHIUM_MODE 2
#endif

#if DILITHIUM_MODE == 2
#define CRYPTO_ALGNAME "S2"
#define DILITHIUM_NAMESPACE(s) pqcrystals_s2_avx2##s
#elif DILITHIUM_MODE == 5
#define CRYPTO_ALGNAME "S5"
#define DILITHIUM_NAMESPACE(s) pqcrystals_s5_avx2##s
#endif

#endif
