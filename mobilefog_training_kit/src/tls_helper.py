"""Sanctioned TLS helper for running Modal clients behind intercepting HTTPS proxies."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def configure_proxy_ca() -> str | None:
    """Combine certifi's root CAs with SSL_CERT_FILE so grpclib/aiohttp trust both.

    Returns the combined CA bundle path if configured, or None when SSL_CERT_FILE
    is unset or missing. Never disables TLS verification or bypasses proxies.
    """
    proxy_ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if not proxy_ca:
        return None
    proxy_ca_path = Path(proxy_ca)
    if not proxy_ca_path.is_file():
        return None

    import certifi

    base_ca_path = Path(certifi.where())
    combined_path = Path(tempfile.gettempdir()) / "modal_combined_ca.pem"

    proxy_pem = proxy_ca_path.read_text(encoding="utf-8", errors="replace").strip()
    if base_ca_path.is_file() and base_ca_path.resolve() != combined_path.resolve():
        base_pem = base_ca_path.read_text(encoding="utf-8", errors="replace").strip()
        if proxy_pem in base_pem:
            combined_pem = base_pem + "\n"
        else:
            combined_pem = base_pem + "\n\n" + proxy_pem + "\n"
    else:
        combined_pem = proxy_pem + "\n"

    combined_path.write_text(combined_pem, encoding="utf-8")
    combined_str = str(combined_path)

    certifi.where = lambda: combined_str  # type: ignore[assignment]
    os.environ["SSL_CERT_FILE"] = combined_str
    os.environ["REQUESTS_CA_BUNDLE"] = combined_str
    os.environ["GRPC_DEFAULT_SSL_ROOTS_FILE_PATH"] = combined_str
    return combined_str
