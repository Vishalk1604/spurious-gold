"""Generate a self-signed TLS cert so the field app can be served over HTTPS.

Live in-browser camera capture (getUserMedia) only works in a *secure context*
(HTTPS or localhost). Over the hotspot the phone hits http://<laptop-ip>:8080,
which is NOT secure, so the camera is blocked. Serving the same app over HTTPS
with this self-signed cert fixes that; the phone shows a one-time
"not secure -- proceed" warning (expected for self-signed), then the camera works.

Writes  certs/dev.crt  and  certs/dev.key  (PEM), with the laptop's LAN IP(s),
127.0.0.1 and localhost in the Subject Alternative Names.

Run:  python scripts/gen_cert.py
(needs the 'cryptography' package: pip install cryptography)
"""
from __future__ import annotations

import datetime
import ipaddress
import os
import socket
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CERT_DIR = os.path.join(ROOT, "certs")


def local_ips() -> list[str]:
    """Best-effort list of this machine's IPv4 addresses (for the cert SAN)."""
    ips: set[str] = set()
    # primary outbound interface (works even with no internet)
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    # anything else the hostname resolves to (covers hotspot adapters)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ips.discard("127.0.0.1")
    return sorted(ips)


def main() -> int:
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        print("[gen_cert] missing dependency. Install it with:\n"
              "    pip install cryptography", file=sys.stderr)
        return 1

    os.makedirs(CERT_DIR, exist_ok=True)
    crt_path = os.path.join(CERT_DIR, "dev.crt")
    key_path = os.path.join(CERT_DIR, "dev.key")

    ips = local_ips()
    san = [x509.DNSName("localhost")]
    san.append(x509.IPAddress(ipaddress.ip_address("127.0.0.1")))
    for ip in ips:
        try:
            san.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except ValueError:
            pass

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Spurious-Gold Dev")])
    # naive UTC (no deprecated utcnow(); compatible with old + new cryptography)
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    with open(key_path, "wb") as fh:
        fh.write(key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption()))
    with open(crt_path, "wb") as fh:
        fh.write(cert.public_bytes(serialization.Encoding.PEM))

    print(f"[gen_cert] wrote {os.path.relpath(crt_path, ROOT)} and "
          f"{os.path.relpath(key_path, ROOT)}")
    print(f"[gen_cert] valid for: localhost, 127.0.0.1" +
          ("".join(f", {ip}" for ip in ips) if ips else ""))
    if not ips:
        print("[gen_cert] NOTE: no LAN IP detected; connect to the hotspot first "
              "for the cert to cover your phone-facing address.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
