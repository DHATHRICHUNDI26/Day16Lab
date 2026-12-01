
import os
import secrets


def validate_token(token: str) -> bool:
    expected = os.getenv("MCP_AUTH_TOKEN")

    if not expected or not token:
        return False

    return secrets.compare_digest(token, expected)


def require_auth(token: str):
    if not validate_token(token):
        raise PermissionError("Unauthorized MCP request.")
