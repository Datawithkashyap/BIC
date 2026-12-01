import os
from datetime import datetime, timedelta, timezone
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_BEARER = HTTPBearer(auto_error=False)

def _secret() -> str:
    secret = os.getenv("BIC_JWT_SECRET", "bic-dev-secret-change-in-prod-min-32-bytes!!")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("BIC_JWT_SECRET must be at least 32 bytes")
    return secret

def create_access_token(username: str, role: str = "viewer", minutes: int = 60) -> str:
    payload = {
        "sub": username,
        "role": role,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=minutes),
    }
    return jwt.encode(payload, _secret(), algorithm="HS256")

def require_role(*allowed_roles: str):
    def _checker(creds: HTTPAuthorizationCredentials | None = Depends(_BEARER)) -> dict:
        if os.getenv("BIC_REQUIRE_AUTH", "false").lower() != "true":
            return {"sub": "dev", "role": "admin"}
        if creds is None:
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        try:
            payload = jwt.decode(creds.credentials, _secret(), algorithms=["HS256"])
        except jwt.PyJWTError as err:
            raise HTTPException(status_code=401, detail=f"Invalid token: {err}") from err
        if allowed_roles and payload.get("role") not in allowed_roles:
            raise HTTPException(status_code=403, detail="Insufficient role permissions")
        return payload
    return _checker
