"""Optional HTTP Basic for the loopback demo. Require HTTPS at a trusted ingress."""

from base64 import b64decode
import secrets
import os


def role(headers):
    operator = os.getenv("CS_OPERATOR_PASSWORD")
    viewer = os.getenv("CS_VIEWER_PASSWORD")
    if not (operator or viewer):
        return "operator"
    try:
        scheme, token = headers.get("authorization", "").split()
        if scheme.lower() != "basic":
            return None
        user, password = b64decode(token, validate=True).split(b":", 1)
        for name, secret in ((b"operator", operator), (b"viewer", viewer)):
            if (
                user == name
                and secret
                and secrets.compare_digest(password, secret.encode())
            ):
                return name.decode()
    except ValueError:
        pass
    return None
