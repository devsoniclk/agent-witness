import secrets
from typing import Optional

from . import ed25519


def _from_hex(value: str) -> bytes:
    try:
        return bytes.fromhex(value.removeprefix("0x"))
    except (ValueError, AttributeError):
        return b""


def verify_signature(pubkey_hex: str, message: bytes, signature_hex: str) -> bool:
    """Verifies an Ed25519 signature using only the signer's public key."""
    return ed25519.verify(_from_hex(pubkey_hex), message, _from_hex(signature_hex))


class AgentSigner:
    """
    Ed25519 signing key for an autonomous AI agent.

    ``pubkey_hex`` is the real Ed25519 public key, so anyone can check a
    signature without the private key (see ``verify_signature``).
    """

    def __init__(self, private_key_hex: Optional[str] = None):
        if private_key_hex:
            self._seed = bytes.fromhex(private_key_hex.removeprefix("0x"))
        else:
            self._seed = secrets.token_bytes(ed25519.SEED_SIZE)
        self.pubkey_hex = ed25519.public_key(self._seed).hex()

    @property
    def private_key_hex(self) -> str:
        return self._seed.hex()

    def sign(self, message: bytes) -> str:
        """Signs message bytes with Ed25519 and returns the signature as hex."""
        return ed25519.sign(self._seed, message).hex()

    def verify(self, message: bytes, signature_hex: str) -> bool:
        """Verifies a signature against this signer's public key."""
        return verify_signature(self.pubkey_hex, message, signature_hex)

    @staticmethod
    def verify_with_pubkey(
        pubkey_hex: str,
        message: bytes,
        signature_hex: str,
        secret_witness_token: Optional[str] = None,
    ) -> bool:
        """Verifies a signature with only the public key.

        ``secret_witness_token`` is ignored. It is kept so that older callers
        do not break; verification no longer needs any secret.
        """
        return verify_signature(pubkey_hex, message, signature_hex)
