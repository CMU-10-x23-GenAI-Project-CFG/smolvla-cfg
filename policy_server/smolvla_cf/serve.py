"""Serve SmolVLA with a configurable guided sampler, one guidance spec per port.

    python -m smolvla_cf.serve --checkpoint k1000dai/smolvla_libero_finetune --jobs 8001@method=none 8002@method=cfg,neg=train,w=2
"""

import argparse
import asyncio
import logging

import websockets.asyncio.server as ws_server
from openpi_client import msgpack_numpy

from cfgvla import spec as _spec
from smolvla_cf.policy import DEFAULT_CHECKPOINT, SmolVLA


async def serve(policy, jobs):
    def handler_for(spec):
        async def handler(websocket):
            packer = msgpack_numpy.Packer()
            await websocket.send(packer.pack({"spec": spec.name()}))
            async for message in websocket:
                try:
                    result = policy.infer(msgpack_numpy.unpackb(message), spec)
                except Exception as e:
                    logging.exception("inference failed")
                    result = {"error": repr(e)}
                await websocket.send(packer.pack(result))

        return handler

    servers = []
    for port, spec in jobs:
        servers.append(await ws_server.serve(handler_for(spec), "0.0.0.0", port, compression=None, max_size=None))
        logging.info("port %d -> %s", port, spec.name())
    await asyncio.gather(*(s.serve_forever() for s in servers))


def main():
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True, help="PORT@SPEC")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    jobs = [(int(p), _spec.parse(t)) for p, t in (j.split("@", 1) for j in args.jobs)]
    asyncio.run(serve(SmolVLA(args.checkpoint), jobs))


if __name__ == "__main__":
    main()
