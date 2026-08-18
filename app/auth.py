"""JWT auth + multi-user session ownership.

Anonymous chat stays possible (ALLOW_ANONYMOUS_CHAT=true) so the assistant can be
demoed instantly, but every session is still owned by a subject - a user id when
logged in, an anonymous session id otherwise.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import User, get_db

settings = get_settings()
bearer = HTTPBearer(auto_error=False)


def _pw_bytes(password: str) -> bytes:
    # bcrypt hashes at most 72 bytes; truncate explicitly rather than error.
    return password.encode("utf-8")[:72]


def hash_password(password: str) -> str:
    return bcrypt.hashpw(_pw_bytes(password), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(_pw_bytes(password), hashed.encode())
    except (ValueError, TypeError):
        return False


def create_access_token(user: User) -> tuple[str, int]:
    expires_in = settings.jwt_expire_minutes * 60
    payload = {
        "sub": user.id,
        "username": user.username,
        "customer_id": user.customer_id,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, expires_in


def decode_token(token: str) -> dict[str, Any]:
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token expired")
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid token")


def authenticate(db: Session, username_or_email: str, password: str) -> User:
    stmt = select(User).where(
        (User.username == username_or_email) | (User.email == username_or_email)
    )
    user = db.execute(stmt).scalar_one_or_none()
    if not user or not verify_password(password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect username or password")
    if not user.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Account disabled")
    return user


def current_user_optional(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """Resolve the caller if a valid token is present; None for anonymous."""
    if creds is None:
        if not settings.allow_anonymous_chat:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentication required")
        return None
    payload = decode_token(creds.credentials)
    user = db.get(User, payload.get("sub"))
    if user is None:
        # The token is well formed but its subject is gone. Silently downgrading to
        # anonymous would let a deleted account keep chatting.
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token subject no longer exists")
    if not user.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Account disabled")
    return user


def current_user(user: Optional[User] = Depends(current_user_optional)) -> User:
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentication required")
    return user
