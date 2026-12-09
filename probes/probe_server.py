import sys
import time

import numpy as np
from openpi_client import websocket_client_policy

data = np.load(sys.argv[1])
for port in map(int, sys.argv[2:]):
    client = websocket_client_policy.WebsocketClientPolicy("127.0.0.1", port)
    times, first = [], None
    for i in range(4):
        element = {"observation/image": data["image"][i], "observation/wrist_image": data["wrist"][i],
                   "observation/state": data["state"][i], "prompt": str(data["prompt"][i])}
        start = time.time()
        actions = client.infer(element)["actions"]
        times.append(time.time() - start)
        first = actions if first is None else first
    print(f"port {port}: actions {np.asarray(first).shape}, first-chunk xyz sum {np.round(np.asarray(first)[:, :3].sum(0), 3)}, "
          f"latency first {times[0]:.1f}s then {np.mean(times[1:]) * 1000:.0f} ms", flush=True)
