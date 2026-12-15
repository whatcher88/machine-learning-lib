"""Treat S3 keys as literal names. Never resolve paths or decode escapes."""

import re


def relative(key: str, *, prefix: bool = False) -> bool:
    if prefix and key == "":
        return True
    name = key.removesuffix("/") if prefix else key
    return not re.search(r"[\\\x00-\x1f\x7f]", name) and all(
        part not in {"", ".", ".."} for part in name.split("/")
    )


def location(s3_prefix: str) -> tuple[str, str]:
    match = re.fullmatch(r"s3://([a-z0-9][a-z0-9.-]*[a-z0-9])(?:/([^?#]*))?", s3_prefix)
    if match is None or ".." in match[1]:
        raise ValueError("Expected an S3 bucket and optional prefix without credentials")
    prefix = match[2] or ""
    if not relative(prefix, prefix=True):
        raise ValueError("Invalid S3 prefix")
    return match[1], prefix + "/" if prefix and not prefix.endswith("/") else prefix
