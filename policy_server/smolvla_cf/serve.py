"""WebSocket policy server speaking the openpi protocol, so libero-cf's eval/main_cf.py runs unmodified.

Protocol (mirrors openpi-cf/src/openpi/serving/websocket_policy_server.py): on connect the server sends
msgpack metadata; then each client message is a msgpack obs dict and the reply is a dict with "actions".

    serve-smolvla --port 8000 --mode cag-action --scale 2.0
"""

import argparse
import asyncio
import http
import logging
import time
import traceback

import websockets.asyncio.server as ws_server
import websockets.frames
from openpi_client import msgpack_numpy

from smolvla_cf.policy import DEFAULT_CHECKPOINT, GuidanceConfig, GuidedSmolVLA

logger = logging.getLogger(__name__)


class PolicyServer:
    def __init__(self, policy: GuidedSmolVLA, host: str, port: int):
        self.policy = policy
        self.host = host
        self.port = port

    def serve_forever(self) -> None:
        asyncio.run(self._run())

    async def _run(self) -> None:
        async with ws_server.serve(
            self._handler, self.host, self.port, compression=None, max_size=None, process_request=_health_check
        ) as server:
            logger.info(f"serving on {self.host}:{self.port} metadata={self.policy.metadata}")
            await server.serve_forever()

    async def _handler(self, websocket: ws_server.ServerConnection) -> None:
        logger.info(f"connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self.policy.metadata))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
                start = time.monotonic()
                result = self.policy.infer(obs)
                result["server_timing"] = {"infer_ms": (time.monotonic() - start) * 1000}
                await websocket.send(packer.pack(result))
            except websockets.ConnectionClosed:
                logger.info(f"connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="see previous frame")
                raise


def _health_check(connection: ws_server.ServerConnection, request: ws_server.Request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the action-noise generator")
    parser.add_argument("--mode", default="none", choices=["none", "cag-action", "cfg-velocity", "compose", "perp-neg"])
    parser.add_argument("--scale", type=float, default=1.0, help="guidance scale w")
    parser.add_argument("--null", default="mask", choices=["mask", "empty", "cf"], help="language-ablated branch")
    parser.add_argument("--scale-neg", type=float, default=0.0)
    parser.add_argument("--t-lo", type=float, default=0.0)
    parser.add_argument("--t-hi", type=float, default=1.0)
    parser.add_argument("--return-branches", action="store_true", help="also return per-branch action chunks")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    policy = GuidedSmolVLA(
        GuidanceConfig(
            mode=args.mode, scale=args.scale, null=args.null, scale_neg=args.scale_neg, t_lo=args.t_lo, t_hi=args.t_hi
        ),
        checkpoint=args.checkpoint,
        device=args.device,
        seed=args.seed,
        return_branches=args.return_branches,
    )
    PolicyServer(policy, args.host, args.port).serve_forever()


if __name__ == "__main__":
    main()
