"""Pages must never be fetched from this machine or the local network, even through a redirect."""
import asyncio
import socket

import httpx
import pytest
import pytest_asyncio

from app.services import net_guard
from app.services.mention_finder import MentionFinder, PageChecker, TermMatcher
from app.services.net_guard import PrivateAddressError, PublicOnlyProxy, is_public, public_transport
from app.services.scraper import BrowserManager, ScraperService


@pytest.mark.parametrize("address, expected", [
    ("93.184.215.14", True), ("2606:4700::1111", True), ("64:ff9b::808:808", True),
    ("127.0.0.1", False), ("10.0.0.5", False), ("192.168.1.1", False), ("172.16.0.1", False),
    ("169.254.169.254", False), ("100.64.0.1", False), ("0.0.0.0", False), ("224.0.0.1", False),
    ("::1", False), ("fe80::1%3", False), ("fd00::1", False), ("::ffff:127.0.0.1", False),
    ("64:ff9b::7f00:1", False), ("2002:7f00:1::", False),
])
def test_which_addresses_are_public(address, expected):
    assert is_public(address) is expected


async def test_host_with_any_private_address_is_refused(monkeypatch):
    async def lookup(*args, **kwargs):
        return [(socket.AF_INET, 1, 6, "", (a, 0)) for a in ("93.184.215.14", "127.0.0.1")]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
    with pytest.raises(PrivateAddressError):
        await net_guard.public_addresses("mixed.example")


@pytest_asyncio.fixture(loop_scope="function")
async def site(monkeypatch):
    """
    A web server that stands in for a public site as open.test, and is private under its real
    address. /to-private and /frame lead from one to the other.
    """
    hits = []

    async def handle(reader, writer):
        request = (await reader.readuntil(b"\r\n\r\n")).decode()
        path, host = request.split(" ")[1], request.lower().split("host: ")[1].split("\r\n")[0]
        hits.append((host.split(":")[0], path))
        if path.startswith("/to-private"):
            head, body = f"302 Found\r\nLocation: {private}/secret", ""
        else:
            head = "200 OK"
            body = f'<title>T</title><p>hello ResNet</p><iframe src="{private}/frame"></iframe><img src="{private}/img">'
        writer.write(f"HTTP/1.1 {head}\r\nContent-Type: text/html\r\nContent-Length: {len(body)}\r\n"
                     f"Connection: close\r\n\r\n{body}".encode())
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    private = f"http://127.0.0.1:{port}"
    real = net_guard.public_addresses

    async def addresses(host):
        return ["127.0.0.1"] if host == "open.test" else await real(host)

    monkeypatch.setattr(net_guard, "public_addresses", addresses)
    yield f"http://open.test:{port}", private, hits
    server.close()


async def test_httpx_pages_load_but_private_ones_and_redirects_do_not(site):
    public, private, hits = site
    async with httpx.AsyncClient(follow_redirects=True, transport=public_transport()) as client:
        assert "hello" in (await client.get(public + "/a")).text
        for url in (private + "/secret", public + "/to-private", private.replace("127.0.0.1", "localhost") + "/secret"):
            with pytest.raises(httpx.ConnectError):
                await client.get(url)
    assert hits == [("open.test", "/a"), ("open.test", "/to-private")]


async def test_every_page_fetcher_is_guarded(site):
    public, private, hits = site
    for url in (private + "/x.pdf", public + "/to-private.pdf"):
        page = await ScraperService()._fetch_pdf(url)
        assert page.fetch_status != "success"
    finder = MentionFinder("ResNet", [], "quick", "http://localhost:1", None, None)
    checker = PageChecker(TermMatcher(["ResNet"]))
    for client in (finder._source_client, finder._checker._client, checker._client):
        with pytest.raises(httpx.ConnectError):
            await client.get(public + "/to-private")
        await client.aclose()
    await finder._search_client.aclose()
    assert not [h for h in hits if h[0] != "open.test"]


async def test_browser_cannot_reach_private_addresses(site):
    public, private, hits = site
    manager = BrowserManager(timeout_ms=8000)
    try:
        await manager.start()
    except Exception as e:
        pytest.skip(f"Chromium is not installed: {e}")
    try:
        title, html = await manager.fetch(public + "/a")
        assert title == "T" and "hello" in html
        for url in (private + "/secret", private.replace("127.0.0.1", "localhost") + "/secret",
                    public + "/to-private", "file:///C:/Windows/win.ini"):
            with pytest.raises(Exception):
                await manager.fetch(url)
    finally:
        await manager.stop()
    assert {h[0] for h in hits} == {"open.test"}


async def test_proxy_tunnels_are_checked_too(site):
    _, private, hits = site
    proxy = PublicOnlyProxy()
    port = int((await proxy.start()).rsplit(":", 1)[1])
    try:
        async def tunnel(host):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            target = f"{host}:{private.rsplit(':', 1)[1]}"
            writer.write(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
            reply = await asyncio.wait_for(reader.read(100), 5)
            writer.close()
            return reply

        assert await tunnel("open.test") == b"HTTP/1.1 200 Connection established\r\n\r\n"
        assert await tunnel("127.0.0.1") == b""
        assert await tunnel("[::1]") == b""
    finally:
        await proxy.stop()
    assert not hits


async def test_a_dropped_connection_does_not_hold_up_the_page():
    closed, dialled = [], []

    async def dial(address):
        dialled.append(address)
        if len(dialled) == 1:
            await asyncio.sleep(30)
        return f"{address} #{len(dialled)}"

    async def close(connection):
        closed.append(connection)

    connection = await asyncio.wait_for(net_guard._first_connection(["1.1.1.1", "8.8.8.8"], dial, close), 2)
    assert connection == "8.8.8.8 #2" and closed == []


async def test_the_real_error_is_reported_when_every_attempt_fails(monkeypatch):
    monkeypatch.setattr(net_guard, "ATTEMPT_DELAYS_SECONDS", (0.0, 0.01))

    async def dial(address):
        raise ConnectionRefusedError("refused")

    with pytest.raises(ConnectionRefusedError):
        await net_guard._first_connection(["1.1.1.1"], dial, None)
