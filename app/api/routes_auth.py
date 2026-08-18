"""Registration, login and profile. JWT bearer tokens, multi-user sessions."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import authenticate, create_access_token, current_user, hash_password
from app.db import User, get_db
from app.schemas import LoginRequest, RegisterRequest, TokenResponse, UserOut
from app.services import mock_crm

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    exists = db.execute(
        select(User).where(
            (User.username == payload.username) | (User.email == payload.email)
        )
    ).scalar_one_or_none()
    if exists:
        raise HTTPException(status.HTTP_409_CONFLICT, "Username or email already registered")

    if payload.customer_id:
        try:
            mock_crm.get_customer(payload.customer_id)
        except mock_crm.CustomerNotFound:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Unknown customer_id {payload.customer_id!r}. "
                f"See GET /api/v1/crm/customers for valid ids.",
            )

    user = User(
        username=payload.username,
        email=str(payload.email),
        password_hash=hash_password(payload.password),
        full_name=payload.full_name,
        customer_id=payload.customer_id,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token, expires_in = create_access_token(user)
    return TokenResponse(
        access_token=token, expires_in=expires_in, user=UserOut.model_validate(user)
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = authenticate(db, payload.username, payload.password)
    token, expires_in = create_access_token(user)
    return TokenResponse(
        access_token=token, expires_in=expires_in, user=UserOut.model_validate(user)
    )


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> UserOut:
    return UserOut.model_validate(user)
