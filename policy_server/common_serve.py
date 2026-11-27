"""Websocket serving loop shared by both policy servers (openpi_client protocol: metadata first, then obs -> result).

Inference runs on one worker thread so the asyncio loop keeps answering websocket keepalive pings during long
computations (JIT compiles, queued requests); before ports open, every spec is run once so all compiles happen up front.
"""

import asyncio
import concurrent.futures
import logging

import numpy as np
import websockets.asyncio.server as ws_server
from openpi_client import msgpack_numpy


def dummy_obs(size):
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8).astype(np.float32),
        "prompt": "pick up the cream cheese and place it in the basket",
        "suite": "libero_cf_object",
        "task_id": 0,
        "noise_seed": 0,
    }


async def serve(policy, jobs, image_size):
    for port, spec in jobs:
        out = policy.infer(dummy_obs(image_size), spec)
        logging.info("warm-up %s: %.0f ms", spec.name(), out["infer_ms"])
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop = asyncio.get_running_loop()

    def handler_for(spec):
        async def handler(websocket):
            packer = msgpack_numpy.Packer()
            await websocket.send(packer.pack({"spec": spec.name()}))
            async for message in websocket:
                try:
                    obs = msgpack_numpy.unpackb(message)
                    result = await loop.run_in_executor(executor, policy.infer, obs, spec)
                except Exception as e:  # report to the client instead of dropping the connection
                    logging.exception("inference failed")
                    result = {"error": repr(e)}
                await websocket.send(packer.pack(result))

        return handler

    servers = []
    for port, spec in jobs:
        servers.append(await ws_server.serve(handler_for(spec), "0.0.0.0", port, compression=None, max_size=None,
                                             ping_interval=None))
        logging.info("port %d -> %s", port, spec.name())
    await asyncio.gather(*(s.serve_forever() for s in servers))
