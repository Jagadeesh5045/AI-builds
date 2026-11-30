# Encrypted inference: score data without decrypting it

**Trending, 30 Nov 2026:** Belfort Labs released Bel-0, a public research
preview of an LLM that runs entirely on encrypted data. It runs Meta's
Llama 3.1 8B Instruct under fully homomorphic encryption (FHE).
Belfort's reported figures (theirs, not measured here): 4.8 seconds to
the first token and 1.7 tokens per second thereafter on eight NVIDIA
B200 GPUs, which they describe as about 20x faster than the best prior
academic results. One caveat reported on launch day: the public demo
shares a single secret key across users, so anyone holding the
ciphertext could decrypt it with that key; the company advises test
data only for the demo.

## What this miniature does

Real FHE supports addition and multiplication on ciphertexts. This
demo uses the older Paillier scheme, which is additively homomorphic:

- `Enc(a) * Enc(b)` decrypts to `a + b`
- `Enc(a) ** k` decrypts to `k * a` (negative `k` included, via the
  modular inverse)

That is enough for a linear model, the workhorse of applied ML:

1. The client encrypts its feature vector once, with its own key.
2. A server that holds no private key and never sees plaintext computes
   the encrypted dot product `Enc(w . x + b)` using only ciphertext
   multiplication and exponentiation.
3. The client decrypts one number: the score.

## Measured here (stdlib only, 512-bit modulus, seeded keys)

- Score through the encrypted path: **1.24**, exactly equal to the
  plaintext computation (asserted, not approximate, because Paillier is
  exact integer arithmetic under the fixed-point scaling).
- One 4-feature encrypted dot product took about **0.34 ms** of server
  time at this deliberately small key size.
- Ciphertext expansion: an 8-byte integer becomes a **128-byte**
  ciphertext (16x) at a 512-bit modulus. Production Paillier needs at
  least a 2048-bit modulus (64x expansion), and FHE ciphertexts are
  larger and far slower per operation, which is the honest context for
  Bel-0's 1.7 tokens/s on eight top-end GPUs.
- Encryption is probabilistic: the same plaintext encrypts to a
  different ciphertext every time, and a wrong private key does not
  recover the plaintext (both covered by tests).

## Honest limits

- Paillier gives addition and scalar multiplication only. A full neural
  network needs ciphertext-ciphertext multiplication and comparisons
  (activations), which is what FHE schemes add, at much higher cost.
- The server here learns the model weights and the shape of the
  computation; only the client's data and the result stay hidden.
- Fixed-point scaling (features and weights scaled by 100) is how real
  encrypted-ML systems handle non-integer values too; it costs
  precision, and the scale has to be tracked through every operation.

## Files

- `encrypted_inference.py`: key generation, encrypt/decrypt, the
  homomorphic operations, the encrypted dot product, and the demo.
- `test_encrypted_inference.py`: 8 tests, all passing (round trips,
  signed values, homomorphism, negative scalar multiplication,
  probabilistic encryption, wrong-key failure, end-to-end dot product).

Run it:

```bash
python3 encrypted_inference.py
python3 -m pytest -q
```
