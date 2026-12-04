"""Checks the server survives the things a real user does to it.

Start the server first, then:

    ./venv/bin/python test_server.py

Every test here is a bug that actually happened. Test 1 and test 3 both come
from the same race: the "running" flag used to be switched on inside the
training task rather than before it was created, so a command arriving in the
gap would be undone the moment the task finally started - and the server would
then sit in a loop that could never be stopped, ignoring everything after it.
"""

import asyncio, json, os, time, websockets

URL = os.environ.get("RL_SERVER", "ws://localhost:8000/ws")
GRID = {"cmd":"configure","width":10,"height":10,"start":[0,0],"goal":[9,9],
        "walls":[[5,y] for y in range(8)],"seed":0,"epsilonDecaySteps":8000}

async def drain_until(ws, pred, timeout):
    """Read messages until pred(msg) is true. Raises on timeout."""
    end = time.time() + timeout
    seen = []
    while time.time() < end:
        try:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=end-time.time()))
        except asyncio.TimeoutError:
            break
        seen.append(msg)
        if pred(msg):
            return msg, seen
    raise AssertionError("timed out after %.1fs; last types: %s"
                         % (timeout, [m["type"] for m in seen[-8:]]))

async def main():
    # ---- TEST 1: the exact bug - rapid commands, then stop -----------------
    async with websockets.connect(URL) as ws:
        await ws.send(json.dumps(GRID)); await ws.recv()
        # simulate dragging the speed slider under the OLD code: a burst of
        # train commands with no waiting in between
        for sps in range(2, 40, 2):
            await ws.send(json.dumps({"cmd":"train","stepsPerSec":sps}))
        await ws.send(json.dumps({"cmd":"stop"}))
        t0 = time.time()
        await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 5)
        print("TEST 1 rapid-fire then stop: idle in %.2fs" % (time.time()-t0))
        # and the connection must still take commands
        await ws.send(json.dumps({"cmd":"train","steps":300}))
        await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 10)
        print("TEST 1 still responsive afterwards: yes")

    # ---- TEST 2: stop must interrupt a long FAST run -----------------------
    async with websockets.connect(URL) as ws:
        await ws.send(json.dumps(GRID)); await ws.recv()
        await ws.send(json.dumps({"cmd":"train","steps":400000}))
        await drain_until(ws, lambda m: m["type"]=="progress", 5)
        await ws.send(json.dumps({"cmd":"stop"}))
        t0 = time.time()
        msg, seen = await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 5)
        done = max([m["done"] for m in seen if m["type"]=="progress"] or [0])
        print("TEST 2 stop during fast run: idle in %.2fs after %d of 400000 steps"
              % (time.time()-t0, done))
        assert done < 400000, "it ran to completion instead of stopping"

    # ---- TEST 3: speed changes mid-run without restarting ------------------
    async with websockets.connect(URL) as ws:
        await ws.send(json.dumps(GRID)); await ws.recv()
        await ws.send(json.dumps({"cmd":"train","stepsPerSec":4}))
        await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="training", 5)

        async def frame_rate(seconds):
            n, end = 0, time.time()+seconds
            while time.time() < end:
                try:
                    m = json.loads(await asyncio.wait_for(ws.recv(), timeout=end-time.time()))
                except asyncio.TimeoutError:
                    break
                if m["type"]=="frame": n += 1
                if m["type"]=="status": raise AssertionError("loop restarted!")
            return n/seconds

        slow = await frame_rate(1.5)
        await ws.send(json.dumps({"cmd":"speed","stepsPerSec":40}))
        await asyncio.sleep(0.3)
        fast = await frame_rate(1.5)
        print("TEST 3 speed change: %.0f/sec -> %.0f/sec (asked 4 -> 40), loop never restarted"
              % (slow, fast))
        assert slow < 10 and fast > 20, "speed did not actually change"

        # TEST 4: stop must feel instant even at a crawl
        await ws.send(json.dumps({"cmd":"speed","stepsPerSec":1}))
        await asyncio.sleep(0.2)
        await ws.send(json.dumps({"cmd":"stop"}))
        t0 = time.time()
        await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 5)
        dt = time.time()-t0
        print("TEST 4 stop at 1 step/sec: idle in %.2fs" % dt)
        assert dt < 0.5, "stop was sluggish"

    # ---- TEST 5: the grid size slider's whole range ------------------------
    async with websockets.connect(URL) as ws:
        for n, expect in ((4, "ok"), (16, "ok"), (32, "ok"), (33, "error"), (1, "error")):
            cfg = {"cmd":"configure","width":n,"height":n,"start":[0,0],
                   "goal":[n-1,n-1],"walls":[]}
            await ws.send(json.dumps(cfg))
            msg = json.loads(await ws.recv())
            got = "ok" if msg["type"] == "configured" else "error"
            assert got == expect, "%dx%d gave %s, wanted %s" % (n, n, msg, expect)
            detail = ("shortest path %s" % msg["shortestPath"]) if got == "ok" else msg["message"]
            print("TEST 5 %5s grid: %-6s %s" % ("%dx%d" % (n, n), got, detail))

        # a 4x4 really trains, not just configures
        await ws.send(json.dumps({"cmd":"configure","width":4,"height":4,
                                  "start":[0,0],"goal":[3,3],"walls":[],"seed":0,
                                  "epsilonDecaySteps":3000}))
        await ws.recv()
        await ws.send(json.dumps({"cmd":"train","steps":6000}))
        _, seen = await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 30)
        best = [m for m in seen if m["type"]=="stats"][-1]
        print("TEST 5 4x4 trains: success rate %.0f%%, avg %.1f steps (best possible 6)"
              % (best["successRate"]*100, best["avgLength"]))
        assert best["successRate"] > 0.9

    # ---- TEST 6: saving and loading a trained agent ------------------------
    import base64
    WALLS = [[4, y] for y in range(0, 7)]
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"cmd":"configure","width":9,"height":9,
                                  "start":[0,0],"goal":[8,8],"walls":WALLS,
                                  "seed":0,"epsilonDecaySteps":9000}))
        await ws.recv()
        await ws.send(json.dumps({"cmd":"train","steps":18000}))
        await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 60)
        await ws.send(json.dumps({"cmd":"evaluate","stepsPerSec":500}))
        before, _ = await drain_until(ws, lambda m: m["type"]=="evaluation", 30)
        assert before["success"]
        await ws.send(json.dumps({"cmd":"export"}))
        saved, _ = await drain_until(ws, lambda m: m["type"]=="model", 30)
        print("TEST 6 exported %s (%.0f KB)" % (saved["filename"], saved["bytes"]/1024))

    # a fresh connection knows nothing until the file is loaded
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"cmd":"export"}))
        msg, _ = await drain_until(ws, lambda m: m["type"]=="error", 10)
        print("TEST 6 export with no agent: %s" % msg["message"])

        for bad, label in ((base64.b64encode(b"hello").decode(), "random bytes"),
                           ("", "empty file"), ("!!!", "corrupt upload")):
            await ws.send(json.dumps({"cmd":"import","data":bad}))
            msg, _ = await drain_until(ws, lambda m: m["type"]=="error", 10)
            print("TEST 6 reject %-13s %s" % (label + ":", msg["message"]))

        await ws.send(json.dumps({"cmd":"import","data":saved["data"]}))
        got, _ = await drain_until(ws, lambda m: m["type"]=="imported", 20)
        assert got["walls"] == sorted(WALLS), "the maze did not survive the round trip"
        await ws.send(json.dumps({"cmd":"evaluate","stepsPerSec":500}))
        after, _ = await drain_until(ws, lambda m: m["type"]=="evaluation", 30)
        assert after["success"], "the loaded agent cannot solve its own maze"
        assert after["path"] == before["path"], "the loaded agent took a different route"
        print("TEST 6 loaded agent: %d walls restored, solved in %d steps, identical route"
              % (len(got["walls"]), after["steps"]))

    # ---- TEST 7: hunters ---------------------------------------------------
    HUNT = {"cmd":"configure","width":8,"height":8,"start":[0,0],"goal":[7,7],
            "walls":[],"hunters":[[7,0],[0,7]],"seed":0,"epsilonDecaySteps":8000}
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps(HUNT))
        got, _ = await drain_until(ws, lambda m: m["type"]=="configured", 10)
        assert got["hunters"] == [[7,0],[0,7]], got
        print("TEST 7 configured with %d hunters" % len(got["hunters"]))

        # a hunter can't be dropped on top of the agent
        bad = dict(HUNT); bad["hunters"] = [[0,0]]
        await ws.send(json.dumps(bad))
        msg, _ = await drain_until(ws, lambda m: m["type"]=="error", 10)
        print("TEST 7 hunter on the agent: %s" % msg["message"])

        await ws.send(json.dumps(HUNT)); await ws.recv()

        # watch mode must report where the hunters are, or the UI can't draw them
        await ws.send(json.dumps({"cmd":"train","stepsPerSec":200}))
        frame, _ = await drain_until(ws, lambda m: m["type"]=="frame", 10)
        assert "hunters" in frame and len(frame["hunters"]) == 2, frame
        print("TEST 7 frames carry hunter positions: %s" % frame["hunters"])
        await ws.send(json.dumps({"cmd":"stop"}))
        await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 10)

        # train enough that captures are being counted
        await ws.send(json.dumps({"cmd":"train","steps":12000}))
        _, seen = await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 60)
        last = [m for m in seen if m["type"]=="stats"][-1]
        assert "captureRate" in last and last["outcome"] in ("goal","caught","timeout")
        print("TEST 7 after 12k steps: reaches goal %.0f%%, caught %.0f%%"
              % (last["successRate"]*100, last["captureRate"]*100))

        # and hunters survive a save/load round trip
        await ws.send(json.dumps({"cmd":"export"}))
        saved, _ = await drain_until(ws, lambda m: m["type"]=="model", 30)
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps({"cmd":"import","data":saved["data"]}))
        back, _ = await drain_until(ws, lambda m: m["type"]=="imported", 20)
        assert back["hunters"] == [[7,0],[0,7]], back["hunters"]
        print("TEST 7 hunters survived save/load: %s" % back["hunters"])

    # ---- TEST 8: running an agent on a maze it never trained on ------------
    HOME_WALLS = [[4, y] for y in range(0, 7)]
    HOME = {"cmd":"configure","width":9,"height":9,"start":[0,0],"goal":[8,8],
            "walls":HOME_WALLS,"seed":0,"epsilonDecaySteps":9000}
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps(HOME)); await ws.recv()
        await ws.send(json.dumps({"cmd":"train","steps":18000}))
        await drain_until(ws, lambda m: m["type"]=="status" and m["state"]=="idle", 60)
        await ws.send(json.dumps({"cmd":"evaluate","stepsPerSec":500}))
        home_run, _ = await drain_until(ws, lambda m: m["type"]=="evaluation", 30)
        assert home_run["success"]
        await ws.send(json.dumps({"cmd":"export"}))
        saved, _ = await drain_until(ws, lambda m: m["type"]=="model", 30)

    async with websockets.connect(URL, max_size=None) as ws:
        # nothing drawn yet
        await ws.send(json.dumps({"cmd":"import","data":saved["data"],"keepMaze":True}))
        msg, _ = await drain_until(ws, lambda m: m["type"]=="error", 10)
        print("TEST 8 no maze drawn: %s" % msg["message"])

        # wrong size
        await ws.send(json.dumps({"cmd":"configure","width":12,"height":12,
                                  "start":[0,0],"goal":[11,11],"walls":[]}))
        await ws.recv()
        await ws.send(json.dumps({"cmd":"import","data":saved["data"],"keepMaze":True}))
        msg, _ = await drain_until(ws, lambda m: m["type"]=="error", 10)
        print("TEST 8 wrong size: %s" % msg["message"])

        # the identical maze: the borrowed agent must behave exactly as before
        await ws.send(json.dumps(HOME)); await ws.recv()
        await ws.send(json.dumps({"cmd":"import","data":saved["data"],"keepMaze":True}))
        same, _ = await drain_until(ws, lambda m: m["type"]=="transferred", 20)
        assert same["difference"]["wallsAdded"] == 0
        assert same["difference"]["wallsRemoved"] == 0
        await ws.send(json.dumps({"cmd":"evaluate","stepsPerSec":500}))
        again, _ = await drain_until(ws, lambda m: m["type"]=="evaluation", 30)
        assert again["path"] == home_run["path"], "same maze gave a different route"
        print("TEST 8 same maze, weights only: identical route (%d steps)" % again["steps"])

        # one wall moved somewhere it blocks nothing
        moved = [w for w in HOME_WALLS if w != [4, 0]] + [[7, 1]]
        changed = dict(HOME); changed["walls"] = moved
        await ws.send(json.dumps(changed)); await ws.recv()
        await ws.send(json.dumps({"cmd":"import","data":saved["data"],"keepMaze":True}))
        diff, _ = await drain_until(ws, lambda m: m["type"]=="transferred", 20)
        d = diff["difference"]
        assert (d["wallsAdded"], d["wallsRemoved"]) == (1, 1), d
        await ws.send(json.dumps({"cmd":"evaluate","stepsPerSec":500}))
        new_run, _ = await drain_until(ws, lambda m: m["type"]=="evaluation", 30)
        print("TEST 8 one wall moved: %d added / %d removed, agent %s"
              % (d["wallsAdded"], d["wallsRemoved"], new_run["outcome"]))

        # the borrowed agent keeps its training, it isn't reset to random
        assert diff["steps"] == 18000, diff["steps"]
        print("TEST 8 borrowed agent kept its %d steps of training" % diff["steps"])

    print("\nall regression tests passed")

asyncio.run(main())
