"""
broker 패키지 — 한국투자증권 Open API (모의투자 전용)

[주의] 교육/연구 목적의 paper trading 연동입니다. 실거래를 지원하지 않습니다.
"""

__all__ = ["KISAuth", "KISClient", "OrderManager", "AccountManager"]

def __getattr__(name: str):
    """지연 import로 순환 참조 방지."""
    if name == "KISAuth":
        from broker.kis_auth import KISAuth
        return KISAuth
    if name == "KISClient":
        from broker.kis_client import KISClient
        return KISClient
    if name == "OrderManager":
        from broker.order_manager import OrderManager
        return OrderManager
    if name == "AccountManager":
        from broker.account_manager import AccountManager
        return AccountManager
    raise AttributeError(name)
