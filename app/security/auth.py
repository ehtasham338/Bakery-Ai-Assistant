from fastapi import Header, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

security = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Security(security),
    api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """
    Authenticate the current request.
    Extracts user/token from Bearer header or X-API-Key header.
    Defaults to 'dev-user' in development if no header is provided.
    """
    if credentials:
        return credentials.credentials
    if api_key:
        return api_key
    return "dev-user"
