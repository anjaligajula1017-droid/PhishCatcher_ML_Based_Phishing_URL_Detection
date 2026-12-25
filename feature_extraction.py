"""Lexical URL feature extraction. This module never visits or opens the URL."""
import ipaddress
import re
from urllib.parse import urlsplit

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "is.gd", "buff.ly", "cutt.ly", "rebrand.ly"
}

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "query_length",
    "count_dots", "count_hyphens", "count_at", "count_question",
    "count_equal", "count_underscore", "count_percent", "count_digits",
    "count_subdomains", "uses_https", "has_ip_address",
    "has_port", "uses_shortener", "has_punycode"
]

def _normalise_url(url: str) -> str:
    """Add a scheme for parsing when the user supplies a bare domain."""
    value = str(url).strip()
    if not value:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "http://" + value
    return value

def extract_features(url: str) -> dict:
    """Convert a URL string into numeric features used by the model."""
    raw = str(url).strip()
    parsed_url = _normalise_url(raw)
    try:
        parts = urlsplit(parsed_url)
        hostname = (parts.hostname or "").lower()
        path = parts.path or ""
        query = parts.query or ""
        try:
            port = parts.port
        except ValueError:
            port = None
    except Exception:
        hostname, path, query, port = "", "", "", None

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    # Approximate subdomain count; this is a lexical signal, not a public-suffix parser.
    host_parts = [p for p in hostname.split(".") if p]
    subdomains = max(0, len(host_parts) - 2)

    return {
        "url_length": len(raw),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "count_dots": raw.count("."),
        "count_hyphens": raw.count("-"),
        "count_at": raw.count("@"),
        "count_question": raw.count("?"),
        "count_equal": raw.count("="),
        "count_underscore": raw.count("_"),
        "count_percent": raw.count("%"),
        "count_digits": sum(ch.isdigit() for ch in raw),
        "count_subdomains": subdomains,
        "uses_https": int(parts.scheme.lower() == "https"),
        "has_ip_address": has_ip,
        "has_port": int(port is not None),
        "uses_shortener": int(hostname in SHORTENERS),
        "has_punycode": int("xn--" in hostname),
    }

def extract_feature_row(url: str):
    """Return features in the exact order expected by the trained model."""
    values = extract_features(url)
    return [values[name] for name in FEATURE_NAMES]
