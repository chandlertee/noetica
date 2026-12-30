"""The compose file must not publish unauthenticated services to the network."""

import re
from pathlib import Path

COMPOSE = Path(__file__).parent.parent / "docker-compose.yaml"


def test_published_ports_default_to_localhost():
    ports = re.findall(r'^\s+- "([^"]*:\d+:\d+|\d+:\d+)"$', COMPOSE.read_text(), re.MULTILINE)
    assert len(ports) == 3
    assert all(p.startswith("${NOETICA_BIND:-127.0.0.1}:") for p in ports), ports
