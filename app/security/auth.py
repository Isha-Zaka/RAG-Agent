"""Verify an access token issued by a configured trusted issuer, not the LLM."""
from pathlib import Path
import jwt
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from app.security.identity import Principal


class AuthenticationError(Exception):
    pass


class AuthorizationError(Exception):
    pass


class TokenVerifier:
    def __init__(self, public_key_path: Path, issuer: str, audience: str, max_ttl: int = 900):
        key = load_pem_public_key(public_key_path.read_bytes())
        if not isinstance(key, RSAPublicKey) or key.key_size < 2048:
            raise ValueError("A trusted RSA public key of at least 2048 bits is required")
        if not issuer or not audience or not 0 < max_ttl <= 3600:
            raise ValueError("Invalid JWT verifier configuration")
        self.key = key
        self.issuer, self.audience, self.max_ttl = issuer, audience, max_ttl

    def verify(self, token: str) -> Principal:
        if not token or len(token) > 16384:
            raise AuthenticationError()
        try:
            # The algorithm is configured by the server, never selected by the token.
            claims = jwt.decode(
                token, self.key, algorithms=["RS256"], issuer=self.issuer,
                audience=self.audience,
                options={"require": ["iss", "aud", "sub", "exp", "iat", "nbf", "scope", "groups"]},
            )
            if jwt.get_unverified_header(token).get("typ") != "at+jwt":
                raise ValueError("Expected access token type")
            if any(type(claims[name]) is not int for name in ("exp", "iat", "nbf")):
                raise ValueError("Invalid token timestamps")
            if not (claims["iat"] <= claims["nbf"] < claims["exp"]
                    and 0 < claims["exp"] - claims["iat"] <= self.max_ttl):
                raise ValueError("Invalid token lifetime")
            scope = claims["scope"]
            if not isinstance(scope, str):
                raise ValueError("Invalid scope")
            principal = Principal(subject=claims["sub"], groups=claims["groups"])
        except (jwt.PyJWTError, ValueError, TypeError, KeyError) as exc:
            raise AuthenticationError() from exc
        if "knowledge:read" not in scope.split():
            raise AuthorizationError()
        return principal
