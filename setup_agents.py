"""Download the official agent files that the policies import."""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "third_party"

AGENTS = {
    "qwen35": {
        "folder": "OSWorld",
        "repo": "xlang-ai/OSWorld",
        "commit": "84aee655c2afb6b77ecf39884432615ba345c031",
        "files": {
            "mm_agents/qwen/__init__.py": "8f75b7337a64b6831af5724f70bbcb5f5cff84a8c5668572bde58e9d05d359c5",
            "mm_agents/qwen/actions.py": "5bf7d6919726b11d74433716a2d59b1ae3b80e64a8250867add60231c14bfdbf",
            "mm_agents/qwen/client.py": "f0a81a65666960353ca6376f032e3518494bf8fee36abcd8bf94c53f3a75a9e7",
            "mm_agents/qwen/history.py": "f856c8aa3700d0b23cb2a390694f6b38f54c962e11081d7eff7abc9b78d9a4f1",
            "mm_agents/qwen/images.py": "28f60213e02e0d76dd99b564cd8d3f86ede565959a4ccccd1aa9a10a294db31b",
            "mm_agents/qwen/main.py": "bd0b8b1c088fe809fbcfb87b931c68d8c6140e25ef7b4301bb5110d9d7f10582",
            "mm_agents/qwen/parser.py": "de2b16e9cb08aaebb0734f01285aff74844938bbd3b1a4c891cee2e8746468d6",
            "mm_agents/qwen/prompts.py": "2dfa908f83764d2073fb053631e40b60df9ddb0d3955e3a01bb97b2494ea52fe",
            "mm_agents/utils/qwen_vl_utils.py": "b8bf6e684dd3643743c8ff746ca1b552b6a1e0a66c3fff26e4f520c47ba091a0",
        },
    },
    "venus2": {
        "folder": "UI-Venus",
        "repo": "inclusionAI/UI-Venus",
        "commit": "6d5f8baf3d28868b3e32fefa9da501e99964a8c5",
        "files": {
            "models/computer/computer_example.py": "844cb2efb504c7febca83cede6dd28a55c46c5701cd32c627d01e300df6bf812",
        },
    },
}


def fetch(name):
    """Download the files of one agent at its pinned commit and check their hashes."""
    agent = AGENTS[name]
    for path, sha256 in agent["files"].items():
        url = f"https://raw.githubusercontent.com/{agent['repo']}/{agent['commit']}/{path}"
        content = urllib.request.urlopen(url).read()
        if hashlib.sha256(content).hexdigest() != sha256:
            sys.exit(f"{url}: sha256 mismatch")
        target = ROOT / agent["folder"] / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    print(f"{name}: {len(agent['files'])} files of {agent['repo']}@{agent['commit'][:8]} in {ROOT / agent['folder']}")


if __name__ == "__main__":
    for name in sys.argv[1:] or AGENTS:
        fetch(name)
