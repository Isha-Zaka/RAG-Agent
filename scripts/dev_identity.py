"""Local practice-only issuer. NEVER deploy or share its private signing key."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
from app.config import settings
from app.security.identity import Principal

PRIVATE = Path("config/dev-token-private.pem")


def create_exclusive(path, data, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
    with os.fdopen(fd, "wb") as file:
        file.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    issue = sub.add_parser("issue")
    issue.add_argument("--subject", required=True)
    issue.add_argument("--groups", nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "init":
        if PRIVATE.exists() or settings.jwt_public_key_path.exists():
            parser.error("Refusing to overwrite signing keys")
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        create_exclusive(PRIVATE, key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption()), 0o600)
        create_exclusive(settings.jwt_public_key_path, key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo), 0o644)
        print("Created local key pair. Keep private key offline from API.")
    else:
        principal = Principal(subject=args.subject, groups=args.groups)
        now = int(datetime.now(timezone.utc).timestamp())
        print(jwt.encode({
            "iss": settings.jwt_issuer, "aud": settings.jwt_audience,
            "sub": principal.subject, "groups": list(principal.groups),
            "scope": "knowledge:read", "iat": now, "nbf": now,
            "exp": now + settings.jwt_max_ttl_seconds,
        }, PRIVATE.read_bytes(), algorithm="RS256", headers={"typ": "at+jwt"}))


if __name__ == "__main__":
    main()
