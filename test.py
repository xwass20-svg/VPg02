from __future__ import annotations

import json
import os
import socket
import ssl
import subprocess
from urllib.parse import urlparse

import httpx2
from dotenv import load_dotenv
from openai import OpenAI

from phrases import ARCHITECTURE_PHRASES

load_dotenv()


def _api_host(base_url: str | None) -> str:
    if base_url:
        host = urlparse(base_url).hostname
        if host:
            return host
    return "api.proxyapi.ru"


def _tls_ok(host: str, bind_ip: str | None = None, timeout: float = 6.0) -> bool:
    sock = socket.socket()
    sock.settimeout(timeout)
    try:
        if bind_ip:
            sock.bind((bind_ip, 0))
        sock.connect((host, 443))
        context = ssl.create_default_context()
        wrapped = context.wrap_socket(sock, server_hostname=host)
        wrapped.close()
        return True
    except Exception:
        try:
            sock.close()
        except Exception:
            pass
        return False


def _candidate_bind_addresses() -> list[str]:
    explicit = os.getenv("OPENAI_BIND_ADDRESS", "").strip()
    if explicit:
        return [explicit]

    addresses: list[str] = []
    try:
        raw = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-NetIPAddress -AddressFamily IPv4 | "
                "Select-Object InterfaceAlias,IPAddress | ConvertTo-Json -Compress",
            ],
            text=True,
            timeout=10,
        )
        data = json.loads(raw)
    except Exception:
        return addresses

    if isinstance(data, dict):
        data = [data]

    skip_alias = ("tun", "vpn", "tap", "loopback", "bluetooth", "vethernet")
    for item in data:
        alias = str(item.get("InterfaceAlias", "")).lower()
        ip = str(item.get("IPAddress", "")).strip()
        if not ip or any(token in alias for token in skip_alias):
            continue
        if ip.startswith(("127.", "169.254.")):
            continue
        addresses.append(ip)
    return addresses


def _choose_bind_address(base_url: str | None) -> str | None:
    host = _api_host(base_url)
    if _tls_ok(host):
        return None
    for ip in _candidate_bind_addresses():
        if _tls_ok(host, bind_ip=ip):
            print(f"TLS до {host} через туннель не проходит, используем адрес {ip}.")
            return ip
    return None


def create_openai_client() -> OpenAI:
    """Создаёт клиент ProxyAPI и при необходимости обходит туннель."""
    base_url = os.getenv("OPENAI_BASE_URL")
    client_kwargs: dict = {
        "base_url": base_url,
        "api_key": os.getenv("PROXY_API_KEY"),
    }

    bind_ip = _choose_bind_address(base_url)
    if bind_ip:
        client_kwargs["http_client"] = httpx2.Client(
            transport=httpx2.HTTPTransport(local_address=bind_ip),
            timeout=60,
        )
    return OpenAI(**client_kwargs)


def embed_texts(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Возвращает эмбеддинги для списка текстов в том же порядке."""
    response = client.embeddings.create(
        input=texts,
        model="openai/text-embedding-3-small",
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]


def main() -> None:
    client = create_openai_client()
    print(f"Подключено фраз: {len(ARCHITECTURE_PHRASES)}")
    print(ARCHITECTURE_PHRASES[0])

    embeddings = embed_texts(client, ARCHITECTURE_PHRASES)
    print(f"Получено эмбеддингов: {len(embeddings)}")
    print(len(embeddings[0]))


if __name__ == "__main__":
    main()
