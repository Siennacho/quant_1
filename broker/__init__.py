"""
broker package — KIS Open API (paper trading only) / 한국투자증권 Open API (모의투자 전용)

Educational/research paper trading integration. Live trading not supported.
교육/연구 목적의 paper trading 연동입니다. 실거래를 지원하지 않습니다.
"""

__all__ = ["KISAuth", "KISClient", "OrderManager", "AccountManager"]

def __getattr__(name: str):
    """Lazy import to avoid circular dependencies / 순환 참조 방지용 지연 import."""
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
