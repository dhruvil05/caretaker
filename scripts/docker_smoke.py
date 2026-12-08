"""
scripts/docker_smoke.py
End-to-end check of the Docker image, used by CI:

  1. As an AI app would run it: an MCP session over `docker run -i`, with no
     network at all, saves two facts and recalls one by meaning (so the model
     built into the image works offline).
  2. A second container sees the same memories through the shared volume.
  3. The dashboard container answers on 127.0.0.1 with its token, says it runs
     in a container, and offers `docker run` config for the AI apps.

    uv run --no-project --with mcp python scripts/docker_smoke.py caretaker:ci
"""

import asyncio
import json
import re
import subprocess
import sys
import time
import urllib.request

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

IMAGE = sys.argv[1] if len(sys.argv) > 1 else "caretaker:ci"
VOLUME = "caretaker-smoke"
PORT = 8799


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        sys.exit(1)


def mcp_session(*docker_args: str):
    return stdio_client(StdioServerParameters(
        command="docker", args=["run", "-i", "--rm", *docker_args, "-v", f"{VOLUME}:/data", IMAGE]))


async def recall_offline() -> None:
    async with mcp_session("--network", "none") as (read, write):
        async with ClientSession(read, write) as s:
            await asyncio.wait_for(s.initialize(), 120)
            for text in ("I am allergic to peanuts and tree nuts, so I always check labels.",
                         "Project Zylo007 stores its data in PostgreSQL.",
                         *(f"Unrelated note {i} about the office plants." for i in range(4))):
                await s.call_tool("caretaker_save_message", {"message": text, "agent_id": "smoke"})
            text = ""
            for _ in range(30):          # the background indexer needs a moment
                res = await s.call_tool("caretaker_get_context",
                                        {"message": "Which foods should I stay away from?", "agent_id": "smoke"})
                text = res.content[0].text
                if "peanut" in text.lower().split("=== relevant memory ===")[-1]:
                    break
                await asyncio.sleep(1)
            check("peanut" in text.lower().split("=== relevant memory ===")[-1],
                  "offline recall by meaning finds the peanut allergy")


async def shared_volume() -> None:
    async with mcp_session() as (read, write):
        async with ClientSession(read, write) as s:
            await asyncio.wait_for(s.initialize(), 120)
            res = await s.call_tool("caretaker_search_memories", {"query": "Zylo007"})
            check("PostgreSQL" in res.content[0].text, "a second container sees the same memories")


def dashboard() -> None:
    name = "caretaker-smoke-dashboard"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, "-p", f"127.0.0.1:{PORT}:{PORT}",
                    "-v", f"{VOLUME}:/data", IMAGE, "dashboard", "--port", str(PORT)], check=True)
    try:
        token = None
        for _ in range(60):
            logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True).stdout
            match = re.search(r"#token=([\w-]+)", logs)
            if match:
                token = match.group(1)
                break
            time.sleep(0.5)
        check(token is not None, "dashboard prints its URL with a token")
        check(f"-p 127.0.0.1:{PORT}:{PORT}" in logs, "dashboard says to publish to 127.0.0.1 only")

        def get(path, with_token=True):
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                         headers={"X-Caretaker-Token": token} if with_token else {})
            for _ in range(30):
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    return e.code, None
                except OSError:
                    time.sleep(0.5)
            raise RuntimeError("dashboard did not answer")

        check(get("/api/setup", with_token=False)[0] == 401, "dashboard API needs the token")
        status, setup = get("/api/setup")
        check(status == 200 and setup["in_container"] is True, "dashboard knows it runs in a container")
        cursor = next(a for a in setup["apps"] if a["id"] == "cursor")
        check('"docker"' in cursor["snippet"] and "caretaker-data:/data" in cursor["snippet"],
              "Setup offers docker run config for AI apps")
        ready = next(c for c in setup["checks"] if c["id"] == "semantic")
        check(ready["status"] == "ok", "search model is ready inside the image")
        status, overview = get("/api/overview")
        check(status == 200 and overview["totals"]["active"] >= 6, "dashboard reads the shared volume")
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def main() -> None:
    subprocess.run(["docker", "volume", "rm", "-f", VOLUME], capture_output=True)
    try:
        version = subprocess.run(["docker", "run", "--rm", IMAGE, "--version"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        check("caretaker" in version.lower(), f"image runs: {version}")
        leftovers = subprocess.run(
            ["docker", "run", "--rm", "--entrypoint", "sh", IMAGE, "-c",
             "find /opt/venv -path '*caretaker*' \\( -name '*.db' -o -name chromadb -o -name config.json \\)"],
            capture_output=True, text=True, check=True).stdout.strip()
        check(leftovers == "", "no database, index or config file inside the image")
        user = subprocess.run(["docker", "run", "--rm", "--entrypoint", "id", IMAGE, "-u"],
                              capture_output=True, text=True, check=True).stdout.strip()
        check(user != "0", "runs as a non-root user")
        asyncio.run(recall_offline())
        asyncio.run(shared_volume())
        dashboard()
    finally:
        subprocess.run(["docker", "volume", "rm", "-f", VOLUME], capture_output=True)
    print("Docker image OK")


if __name__ == "__main__":
    main()
