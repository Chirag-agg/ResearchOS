"""
Keeps page fetching on the public internet.

Page addresses come from search results, links and redirects, so any of them may point at this
machine or the local network. Each host is looked up once, refused if any of its addresses is
not public, and connected to at the address that was checked, so a second lookup cannot give
a different answer.
"""
import asyncio
import ipaddress
import logging
import socket
from typing import Any, Awaitable, Callable, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import httpcore
import httpx

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 10.0
# Busy home networks drop some new connections, so more are tried without waiting for the first
ATTEMPT_DELAYS_SECONDS = (0.0, 0.25, 0.75, 2.0)
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class PrivateAddressError(OSError):
    """The host is on this machine or a private network."""


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        # These forms carry an IPv4 address, which is the one that gets reached
        inner = ip.ipv4_mapped or ip.sixtofour
        if inner is None and ip in _NAT64:
            inner = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            ip = inner
    return ip.is_global and not ip.is_multicast


async def public_addresses(host: str) -> List[str]:
    """The host's addresses, IPv4 first. Raises PrivateAddressError if any is not public."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    infos.sort(key=lambda info: info[0] != socket.AF_INET)
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    if not addresses:
        raise OSError(f"No address found for {host}")
    if not all(is_public(a) for a in addresses):
        raise PrivateAddressError(f"{host} is not a public address")
    return addresses


async def _first_connection(
    addresses: List[str], dial: Callable[[str], Awaitable[Any]], close: Callable[[Any], Awaitable[None]],
) -> Any:
    """Connect with staggered attempts across the addresses. The first to succeed is kept."""
    async def attempt(i: int) -> Any:
        await asyncio.sleep(ATTEMPT_DELAYS_SECONDS[i])
        return await dial(addresses[i % len(addresses)])

    tasks = [asyncio.create_task(attempt(i)) for i in range(len(ATTEMPT_DELAYS_SECONDS))]
    winner = None
    try:
        for next_done in asyncio.as_completed(tasks):
            try:
                winner = await next_done
                return winner
            except Exception as e:
                error = e
        raise error
    finally:
        for task in tasks:
            task.cancel()
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            if result is not winner and not isinstance(result, BaseException):
                await close(result)


class _PublicBackend(httpcore.AsyncNetworkBackend):
    """Opens httpx connections at a checked address. TLS still verifies the original host name."""

    def __init__(self, inner: httpcore.AsyncNetworkBackend):
        self._inner = inner

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            addresses = await public_addresses(host)
        except OSError as e:
            raise httpcore.ConnectError(str(e)) from e
        return await _first_connection(
            addresses,
            lambda address: self._inner.connect_tcp(address, port, timeout, local_address, socket_options),
            lambda stream: stream.aclose(),
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def public_transport() -> httpx.AsyncHTTPTransport:
    """An httpx transport that only connects to public addresses, redirects included."""
    transport = httpx.AsyncHTTPTransport()
    # httpx has no public option for this; test_net_guard fails if an upgrade moves it
    transport._pool._network_backend = _PublicBackend(transport._pool._network_backend)
    return transport


class PublicOnlyProxy:
    """
    A proxy on this machine for the browser, which cannot be told which address to connect to.
    Playwright's request routing would not do: it does not see redirects.
    """

    def __init__(self):
        self._server: Optional[asyncio.AbstractServer] = None
        self._tasks: Set[asyncio.Task] = set()

    async def start(self) -> str:
        """Start listening and return the proxy's address."""
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        return "http://127.0.0.1:%d" % self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            self._server = None
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._tasks.add(task)
        host, upstream = "", None
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            host, port, forward = self._parse(head)
            upstream_reader, upstream = await self._connect(host, port)
            if forward is None:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            else:
                upstream.write(forward)
            await asyncio.gather(self._pipe(reader, upstream), self._pipe(upstream_reader, writer))
        except PrivateAddressError as e:
            # Closing without a reply makes the page fail to load; an error page would be read as content
            logger.warning("Blocked a page from opening a private address: %s", e)
        except (OSError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError) as e:
            logger.debug("Proxy connection to %s failed: %r", host or "(none)", e)
        except asyncio.CancelledError:
            pass  # Only stop() cancels these
        finally:
            for stream in (upstream, writer):
                if stream:
                    stream.close()
            self._tasks.discard(task)

    @staticmethod
    def _parse(head: bytes) -> Tuple[str, int, Optional[bytes]]:
        """Host, port, and the request to pass on (None for a tunnel)."""
        request_line, *headers = head[:-4].split(b"\r\n")
        method, target, version = request_line.split(b" ")
        if method == b"CONNECT":
            url = urlsplit("//" + target.decode("ascii"))
            if not url.hostname or not url.port:
                raise ValueError("Bad tunnel target")
            return url.hostname, url.port, None
        url = urlsplit(target.decode("ascii"))
        if url.scheme != "http" or not url.hostname:
            raise ValueError("Unsupported address")
        path = (url.path or "/") + (f"?{url.query}" if url.query else "")
        # One request per connection, so a later request cannot reuse it for another host
        kept = [h for h in headers if h.split(b":")[0].strip().lower() not in (b"connection", b"proxy-connection")]
        lines = [b" ".join((method, path.encode("ascii"), version)), *kept, b"Connection: close"]
        return url.hostname, url.port or 80, b"\r\n".join(lines) + b"\r\n\r\n"

    @staticmethod
    async def _connect(host: str, port: int) -> Tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        async def close(streams: Tuple[asyncio.StreamReader, asyncio.StreamWriter]) -> None:
            streams[1].close()

        return await asyncio.wait_for(
            _first_connection(await public_addresses(host), lambda a: asyncio.open_connection(a, port), close),
            CONNECT_TIMEOUT_SECONDS,
        )

    @staticmethod
    async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        finally:
            # Ends the other direction too, so neither side is left waiting
            writer.close()
