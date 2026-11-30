"""Tests for the Paillier encrypted-inference miniature."""

import random

import pytest

from encrypted_inference import (
    BIAS, SCALE, WEIGHTS, decrypt, enc_add, enc_scalar_mul, encrypt,
    encrypted_dot, decode_signed, encode_signed, generate_keypair, run_demo,
)


@pytest.fixture(scope="module")
def keys():
    return generate_keypair()


def test_round_trip(keys):
    pub, priv = keys
    rng = random.Random(1)
    for m in (0, 1, 42, 10_000):
        assert decrypt(pub, priv, encrypt(pub, m, rng)) == m


def test_signed_round_trip(keys):
    pub, priv = keys
    rng = random.Random(2)
    for m in (-1, -250, -99_999):
        c = encrypt(pub, encode_signed(pub, m), rng)
        assert decode_signed(pub, decrypt(pub, priv, c)) == m


def test_homomorphic_addition(keys):
    pub, priv = keys
    rng = random.Random(3)
    total = enc_add(pub, encrypt(pub, 17, rng), encrypt(pub, 25, rng))
    assert decrypt(pub, priv, total) == 42


def test_scalar_multiplication_including_negative(keys):
    pub, priv = keys
    rng = random.Random(4)
    c = encrypt(pub, encode_signed(pub, 9), rng)
    assert decrypt(pub, priv, enc_scalar_mul(pub, c, 5)) == 45
    neg = enc_scalar_mul(pub, c, -5)
    assert decode_signed(pub, decrypt(pub, priv, neg)) == -45


def test_encryption_is_probabilistic(keys):
    pub, priv = keys
    rng = random.Random(5)
    c1, c2 = encrypt(pub, 7, rng), encrypt(pub, 7, rng)
    assert c1 != c2
    assert decrypt(pub, priv, c1) == decrypt(pub, priv, c2) == 7


def test_wrong_key_does_not_recover_plaintext():
    pub, priv = generate_keypair(seed=7)
    _, wrong_priv = generate_keypair(seed=99)
    rng = random.Random(6)
    c = encrypt(pub, 1234, rng)
    assert decrypt(pub, priv, c) == 1234
    assert decrypt(pub, wrong_priv, c) != 1234


def test_encrypted_dot_matches_plaintext(keys):
    pub, priv = keys
    rng = random.Random(7)
    features = [62, 3, 14, 1]
    enc = [encrypt(pub, encode_signed(pub, int(x * SCALE)), rng) for x in features]
    enc_bias = encrypt(pub, encode_signed(pub, BIAS * SCALE), rng)
    got = decode_signed(pub, decrypt(pub, priv,
                                     encrypted_dot(pub, enc, WEIGHTS, enc_bias)))
    want = (sum(w * int(x * SCALE) for w, x in zip(WEIGHTS, features))
            + BIAS * SCALE)
    assert got == want


def test_demo_end_to_end():
    out = run_demo()
    assert out["exact_match"] is True
    assert out["same_plaintext_different_ciphertext"] is True
    assert out["both_decrypt_to_42"] is True
    assert out["ciphertext_bytes"] > out["plaintext_bytes_for_one_int"]
