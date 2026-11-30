"""Encrypted inference in miniature: score data without decrypting it.

Trending context (30 Nov 2026): Belfort Labs released Bel-0, a research
preview of an LLM (Meta's Llama 3.1 8B Instruct) that runs entirely on
encrypted prompts using fully homomorphic encryption (FHE). Belfort's
reported figures (theirs, not measured here): 4.8 s to first token and
1.7 tokens/s on eight NVIDIA B200 GPUs. One reported caveat: the public
demo shares one secret key across users, so it is for test data only.

Real FHE (BFV/CKKS/TFHE) supports both addition and multiplication on
ciphertexts. This demo uses the older, simpler Paillier scheme, which
is *additively* homomorphic:

    Enc(a) * Enc(b)        decrypts to  a + b          (mod n)
    Enc(a) ** k            decrypts to  k * a          (mod n)

That is already enough for the workhorse of applied ML: a linear model.
A client encrypts its feature vector once; a server that never sees the
plaintext (and does not hold the private key) computes the encrypted
dot product Enc(w . x + b) using only ciphertext multiplication and
exponentiation; the client decrypts a single number, the score.

Everything is standard library only, with small (512-bit modulus) keys
so the demo runs in seconds. Production Paillier uses >= 2048-bit keys
and real FHE is far heavier still, which is exactly the cost Bel-0's
1.7 tokens/s is reporting.

Run:  python3 encrypted_inference.py
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

# ---------------------------------------------------------------- key gen

_SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]


def _is_probable_prime(n: int, rng: random.Random, rounds: int = 24) -> bool:
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _gen_prime(bits: int, rng: random.Random) -> int:
    while True:
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if _is_probable_prime(cand, rng):
            return cand


@dataclass
class PublicKey:
    n: int
    g: int

    @property
    def n2(self) -> int:
        return self.n * self.n


@dataclass
class PrivateKey:
    lam: int
    mu: int


def generate_keypair(bits: int = 256, seed: int = 7) -> tuple[PublicKey, PrivateKey]:
    """Paillier keypair with g = n + 1 (the standard simplified choice)."""
    rng = random.Random(seed)
    while True:
        p = _gen_prime(bits, rng)
        q = _gen_prime(bits, rng)
        if p != q and math.gcd(p * q, (p - 1) * (q - 1)) == 1:
            break
    n = p * q
    lam = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
    g = n + 1
    # mu = inverse of L(g^lam mod n^2), where L(u) = (u - 1) // n
    mu = pow((pow(g, lam, n * n) - 1) // n, -1, n)
    return PublicKey(n, g), PrivateKey(lam, mu)


# ------------------------------------------------------------- encryption

def encrypt(pub: PublicKey, m: int, rng: random.Random) -> int:
    """Encrypt an integer in [0, n). Probabilistic: same m, new ciphertext."""
    m %= pub.n
    while True:
        r = rng.randrange(1, pub.n)
        if math.gcd(r, pub.n) == 1:
            break
    return (pow(pub.g, m, pub.n2) * pow(r, pub.n, pub.n2)) % pub.n2


def decrypt(pub: PublicKey, priv: PrivateKey, c: int) -> int:
    u = pow(c, priv.lam, pub.n2)
    return (((u - 1) // pub.n) * priv.mu) % pub.n


def encode_signed(pub: PublicKey, value: int) -> int:
    """Map a signed integer into [0, n) so negatives survive mod-n maths."""
    return value % pub.n


def decode_signed(pub: PublicKey, value: int) -> int:
    """Inverse of encode_signed: values above n/2 are read as negative."""
    return value - pub.n if value > pub.n // 2 else value


# --------------------------------------------------- homomorphic operations

def enc_add(pub: PublicKey, c1: int, c2: int) -> int:
    """Ciphertext whose plaintext is the sum of the two plaintexts."""
    return (c1 * c2) % pub.n2


def enc_scalar_mul(pub: PublicKey, c: int, k: int) -> int:
    """Ciphertext whose plaintext is k times the original plaintext.

    Negative k uses the modular inverse, which is Enc(-m): raising to a
    negative power modulo n^2 is exactly multiplying by the inverse.
    """
    return pow(c, k, pub.n2)


def encrypted_dot(pub: PublicKey, enc_features: list[int],
                  weights: list[int], enc_bias: int) -> int:
    """Server side: Enc(w . x + b) from Enc(x), without any decryption."""
    acc = enc_bias
    for c, w in zip(enc_features, weights):
        if w != 0:
            acc = enc_add(pub, acc, enc_scalar_mul(pub, c, w))
    return acc


# ------------------------------------------------------------------- demo

# A tiny fixed-point linear scorer: features and weights are integers
# scaled by 100, so the decrypted score is read back divided by 10,000.
SCALE = 100
FEATURE_NAMES = ["monthly_spend", "support_tickets", "tenure_months",
                 "late_payments"]
WEIGHTS = [4, 31, -6, 47]          # already scaled by SCALE
BIAS = -180                        # already scaled by SCALE


def run_demo() -> dict:
    pub, priv = generate_keypair()
    rng = random.Random(20261130)

    client_features = [62, 3, 14, 1]                 # the client's private data
    enc_features = [encrypt(pub, encode_signed(pub, int(x * SCALE)), rng)
                    for x in client_features]
    enc_bias = encrypt(pub, encode_signed(pub, BIAS * SCALE), rng)

    t0 = time.perf_counter()
    enc_score = encrypted_dot(pub, enc_features,
                              [w for w in WEIGHTS], enc_bias)
    server_ms = (time.perf_counter() - t0) * 1000

    score = decode_signed(pub, decrypt(pub, priv, enc_score)) / (SCALE * SCALE)
    plain = (sum(w * x for w, x in zip(WEIGHTS, client_features)) / SCALE
             + BIAS / SCALE)
    # NB: plain is computed in scaled units identically below; assert exact.
    plain_exact = (sum(w * int(x * SCALE) for w, x in zip(WEIGHTS, client_features))
                   + BIAS * SCALE) / (SCALE * SCALE)

    # Re-randomisation: encrypting the same value twice differs.
    c1 = encrypt(pub, 42, rng)
    c2 = encrypt(pub, 42, rng)

    return {
        "score_encrypted_path": score,
        "score_plaintext": plain_exact,
        "exact_match": score == plain_exact,
        "server_ms_for_one_dot_product": round(server_ms, 2),
        "ciphertext_bytes": (pub.n2.bit_length() + 7) // 8,
        "plaintext_bytes_for_one_int": 8,
        "same_plaintext_different_ciphertext": c1 != c2,
        "both_decrypt_to_42": decrypt(pub, priv, c1) == decrypt(pub, priv, c2) == 42,
    }


if __name__ == "__main__":
    out = run_demo()
    print("Encrypted inference demo (Paillier, additive homomorphism)")
    print(f"  score via encrypted path : {out['score_encrypted_path']}")
    print(f"  score via plaintext      : {out['score_plaintext']}")
    print(f"  exact match              : {out['exact_match']}")
    print(f"  server time, one dot product (4 features, 512-bit modulus): "
          f"{out['server_ms_for_one_dot_product']} ms")
    print(f"  ciphertext expansion     : {out['plaintext_bytes_for_one_int']} B "
          f"plaintext -> {out['ciphertext_bytes']} B ciphertext "
          f"({out['ciphertext_bytes'] // out['plaintext_bytes_for_one_int']}x)")
    print(f"  re-randomised encryption : {out['same_plaintext_different_ciphertext']}"
          f" (decrypts equal: {out['both_decrypt_to_42']})")
    print("  The server handled only ciphertexts: it never saw the features,")
    print("  the weights' plaintext result, or the private key.")
