"""Sample the responses of a served policy to every benchmark input."""
import argparse
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from gpl import policies
from gpl.images import data_url, shrink


def contexts(root):
    """Yield (id, input, screenshot) for the original screen of every step and for every swapped screen."""
    seen = set()
    for line in open(os.path.join(root, "inputs.jsonl"), encoding="utf-8"):
        row = json.loads(line)
        step = f"{row['trajectory']}:{row['step']}"
        if step not in seen:
            seen.add(step)
            yield step, row, row["image_original"]
        yield row["id"], row, row["image_swapped"]


def build(policy, root, row, screenshot, max_pixels=None):
    """Return the chat messages of a context: the recorded steps as history, then the screenshot."""
    history = [{"reasoning": (step["thought"] or "").strip() if policy.THOUGHTS else "",
                "summary": " ".join((step["low_level_instruction"] or "").split()) or "Perform the next step.",
                "action": step["action"]}
               for step in row["history"]]
    messages = policy.messages(row["instruction"], history)
    slots = [(message, i) for message in messages if isinstance(message["content"], list)
             for i, part in enumerate(message["content"]) if part == {"type": "image"}]
    frames = [step["image"] for step in row["history"]] + [screenshot]
    for (message, i), frame in zip(slots, frames[-len(slots):]):
        path = os.path.join(root, frame)
        url = data_url(shrink(policy.load_image(path), max_pixels)) if max_pixels else policy.image_url(path)
        message["content"][i] = {"type": "image_url", "image_url": {"url": url}}
    return messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True, help="name the endpoint serves the model under")
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://localhost:8000/v1")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--images", type=int, help="screenshots in a prompt, in place of the number of the policy")
    p.add_argument("--max-pixels", type=int, help="most pixels of a screenshot; larger ones are scaled down")
    p.add_argument("--max-tokens", type=int, help="longest response, in place of the length of the policy")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    policy = policies.get(args.policy, args.images)
    request = {**policy.REQUEST, **({"max_tokens": args.max_tokens} if args.max_tokens else {})}
    client = OpenAI(base_url=args.url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), timeout=3600)
    config = {k: getattr(args, k) for k in ("policy", "model", "n", "temperature", "top_p", "seed", "max_pixels")}
    config.update(images=policy.IMAGES, max_tokens=request.get("max_tokens"))
    config_path, path = os.path.join(args.out, "config.json"), os.path.join(args.out, "responses.jsonl")
    done = set()
    if os.path.exists(path):
        if json.load(open(config_path)) != config:
            raise SystemExit(f"{args.out} holds responses sampled with other settings")
        done = {json.loads(line)["id"] for line in open(path, encoding="utf-8")}
    os.makedirs(args.out, exist_ok=True)
    json.dump(config, open(config_path, "w"), indent=1)
    lock = threading.Lock()

    def sample(context):
        key, row, screenshot = context
        seed = int(hashlib.sha256(f"{key}|{args.seed}".encode()).hexdigest()[:8], 16)
        reply = client.chat.completions.create(
            model=args.model, messages=build(policy, args.data, row, screenshot, args.max_pixels), n=args.n,
            temperature=args.temperature, top_p=args.top_p, seed=seed, **request)
        texts = [choice.message.content or "" for choice in reply.choices]
        record = {"id": key, "responses": texts,
                  "actions": [policy.parse(text, row["width"], row["height"]) for text in texts]}
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    todo = [context for context in contexts(args.data) if context[0] not in done]
    with ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(sample, todo), 1):
            print(f"{i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
