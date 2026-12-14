# File: server/app/sources/vision_modal.py
"""Optional Modal Free-Tier serverless GPU webhook fallback with SSRF guard (Wave 4)."""
from __future__ import annotations

import asyncio
import io
import ipaddress
import logging
import os
import socket
from urllib.parse import urlparse

import httpx
from PIL import Image

from app import catalog
from app.config import get_settings
from app.imaging import PreparedImage

LOG = logging.getLogger("wasteai.modal")


def _is_global_ip(raw_ip: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw_ip)
        return ip.is_global and not (
            ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
        )
    except ValueError:
        return False


def _safe_https_url(url: str) -> str:
    """Validate strictly public HTTPS URL; blocks localhost, .local, .localhost, and non-global IPs."""
    raw = url.strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if parsed.scheme != "https" or not host:
        return ""
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return ""
    try:
        ipaddress.ip_address(host)
        if not _is_global_ip(host):
            return ""
    except ValueError:
        pass
    return raw


def _dns_all_global(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    return bool(infos) and all(_is_global_ip(info[4][0]) for info in infos)


class VisionModal:
    """Non-blocking conditional serverless GPU fallback (<= 4s timeout, fail-soft)."""

    def __init__(
        self,
        webhook_url: str,
        auth_token: str = "",
        timeout_s: float = 4.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.webhook_url = _safe_https_url(webhook_url)
        self.auth_token = auth_token.strip()
        self.timeout_s = min(4.0, max(0.2, float(timeout_s)))
        self._client = client
        self._valid_cats = frozenset(catalog.by_id("en"))

    @classmethod
    def from_env(cls) -> VisionModal | None:
        st = get_settings()
        if not st.modal_fallback_enabled:
            return None
        url = os.getenv("MODAL_WEBHOOK_URL", "")
        token = os.getenv("MODAL_AUTH_TOKEN", "")
        modal = cls(url, auth_token=token, timeout_s=st.modal_timeout_s)
        if not modal.ready:
            LOG.warning("MODAL_FALLBACK_ENABLED=true but MODAL_WEBHOOK_URL missing or unsafe")
        return modal

    @property
    def ready(self) -> bool:
        return bool(self.webhook_url)

    def health_snapshot(self) -> dict:
        return {
            "status": "up" if self.ready else "down",
            "reason": "configured" if self.ready else "invalid_or_missing_url",
        }

    def _validate_scores(self, payload: dict) -> dict[str, float]:
        raw = payload.get("scores") if isinstance(payload, dict) else None
        if not isinstance(raw, dict):
            return {}
        clean: dict[str, float] = {}
        for k, v in raw.items():
            if k not in self._valid_cats or isinstance(v, bool):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 0.0 and fv < 1e9:
                clean[k] = fv
        total = sum(clean.values())
        return {k: v / total for k, v in clean.items()} if total > 0.0 else {}

    @staticmethod
    def _encode_jpeg(prepared: PreparedImage, max_side: int = 512, quality: int = 85) -> bytes:
        img = prepared.image.copy()
        try:
            if img.mode != "RGB":
                img = img.convert("RGB")
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
        finally:
            img.close()

    async def classify(self, prepared: PreparedImage) -> dict[str, float]:
        """POST resized JPEG in-memory to Modal webhook; returns {} on any failure/timeout."""
        if not self.ready:
            return {}
        try:
            jpg = await asyncio.to_thread(self._encode_jpeg, prepared)
        except Exception as exc:
            LOG.warning("modal encode failed: %s", type(exc).__name__)
            return {}
        headers = {"Authorization": f"Bearer {self.auth_token}"} if self.auth_token else {}
        try:
            if self._client is not None:
                resp = await asyncio.wait_for(
                    self._client.post(
                        self.webhook_url, files={"image": ("item.jpg", jpg, "image/jpeg")}, headers=headers
                    ),
                    timeout=self.timeout_s,
                )
            else:
                host = (urlparse(self.webhook_url).hostname or "").strip().rstrip(".").lower()
                if not await asyncio.to_thread(_dns_all_global, host):
                    LOG.warning("modal blocked non-global dns")
                    return {}
                async with httpx.AsyncClient(timeout=self.timeout_s, follow_redirects=False) as client:
                    resp = await client.post(
                        self.webhook_url, files={"image": ("item.jpg", jpg, "image/jpeg")}, headers=headers
                    )
            if resp.status_code != 200:
                LOG.warning("modal http %s", resp.status_code)
                return {}
            return self._validate_scores(resp.json())
        except Exception as exc:
            LOG.warning("modal skipped: %s", type(exc).__name__)
            return {}
        finally:
            del jpg
