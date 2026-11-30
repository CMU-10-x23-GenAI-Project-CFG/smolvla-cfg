import argparse
import asyncio
import itertools

import websockets.asyncio.server as ws_server
from openpi_client import msgpack_numpy

from serve_multi import Episodes
from serve_steer import CONTROLS, TASKS, Pi05Steer, parse

PLATE = "and place it on the plate"
PLATE_NEGATIVE = f"pick up the ramekin {PLATE}"


def fallback(prompt, kind):
    if prompt in CONTROLS:
        return CONTROLS[prompt][kind]
    if kind == "negative" and prompt.endswith(PLATE) and prompt != PLATE_NEGATIVE:
        return PLATE_NEGATIVE
    raise KeyError(f"no {kind} prompt for {prompt!r}")


class Pi05Pool(Pi05Steer):
    client = 0

    def track(self, obs, null):
        return self.episodes.setdefault((null, self.client), Episodes()).step(obs)

    def forget(self, client):
        for key in [key for key in self.episodes if isinstance(key, tuple) and key[1] == client]:
            del self.episodes[key]

    def other_prompt(self, obs, kind):
        nulls = TASKS.get(str(obs.get("task_key", "")), {}).get("nulls", {})
        return nulls[kind] if kind in nulls else fallback(str(obs["prompt"]), kind)


async def serve(policy, jobs, host):
    clients = itertools.count(1)

    def handler_for(null, scale):
        async def handler(websocket):
            client = next(clients)
            packer = msgpack_numpy.Packer()
            await websocket.send(packer.pack({}))
            try:
                async for message in websocket:
                    policy.client = client
                    await websocket.send(packer.pack(policy.infer(msgpack_numpy.unpackb(message), null, scale)))
            finally:
                policy.forget(client)

        return handler

    servers = [await ws_server.serve(handler_for(null, scale), host, port, compression=None, max_size=None,
                                     ping_interval=None) for port, null, scale in jobs]
    print(f"serving {len(servers)} ports", flush=True)
    await asyncio.gather(*(server.serve_forever() for server in servers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True, help="port:null:scale, as in serve_steer.py")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        if null.startswith("s."):
            parse(null)
    asyncio.run(serve(Pi05Pool(), jobs, args.host))


if __name__ == "__main__":
    main()
