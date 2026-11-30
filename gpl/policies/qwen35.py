"""Qwen3.5 in the format of the official OSWorld agent."""
import base64
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

from .. import actions

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "OSWorld"))
from mm_agents.qwen import history as agent_history  # noqa: E402
from mm_agents.qwen import images as agent_images  # noqa: E402
from mm_agents.qwen import parser as agent_parser  # noqa: E402
from mm_agents.qwen import prompts as agent_prompts  # noqa: E402

IMAGES = 3
HISTORY = 100
DATE = "Friday, September 18, 2026"
COLLAPSED = "This screenshot has been collapsed."
THOUGHTS = False
REQUEST = {"max_tokens": 6144, "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}

POINTER = {"click": "left_click", "doubleClick": "double_click", "rightClick": "right_click",
           "tripleClick": "triple_click", "moveTo": "mouse_move", "dragTo": "left_click_drag"}
TYPED_KEYS = {"enter": "\n", "tab": "\t", "space": " "}
TOOL = agent_prompts.build_internal_tools_def(1000, 1000, "relative")
TOOL_ACTIONS = TOOL["function"]["parameters"]["properties"]["action"]["enum"]
ACTION_TYPES = {"left_click": "click", "left_click_drag": "drag", "key_down": "key", "key_up": "key",
                "left_mouse_down": "mouse_down", "left_mouse_up": "mouse_up"}
POINTER_TYPES = {"click", "double_click", "right_click", "middle_click", "triple_click", "mouse_move", "drag",
                 "mouse_down", "mouse_up"}


def system_prompt():
    """Return the system prompt of the agent with a fixed date."""
    text = agent_prompts.build_internal_system_prompt(TOOL, COLLAPSED)
    return re.sub(r"(- The current date is )[^\n]+(\.\n)", rf"\g<1>{DATE}\g<2>", text)


def tool_calls(action):
    """Translate each call of an action into a (name, arguments) call of the computer_use tool."""
    calls = []
    for function, args, kwargs in actions.parse(action):
        if function in POINTER:
            point = [min(999, max(0, round(kwargs[k] * 999))) for k in "xy"]
            calls.append((POINTER[function], {"coordinate": point}))
        elif function == "write":
            calls.append(("type", {"text": kwargs["message"]}))
        elif function == "press":
            calls += [("key", {"keys": [args[0]]})] * kwargs.get("presses", 1)
        elif function == "hotkey":
            calls.append(("key", {"keys": args[0]}))
        elif function in ("scroll", "hscroll"):
            calls.append((function, {"pixels": args[0]}))
        elif function == "wait":
            calls.append(("wait", {"time": 1}))
        elif function == "terminate":
            calls.append(("terminate", {"status": kwargs["status"]}))
        else:
            raise ValueError(f"unsupported call: {function}")
    return calls


def tool_call(action):
    """Write an action as the single tool call a response holds."""
    calls = tool_calls(action)
    names = [name for name, _ in calls]
    scrolls = [call for call in calls if call[0] in ("scroll", "hscroll")]
    if "terminate" in names:
        name, arguments = calls[names.index("terminate")]
    elif "left_click_drag" in names:
        name, arguments = calls[names.index("left_click_drag")]
    elif "type" in names and set(names) <= {"type", "key"}:
        text = ""
        for kind, values in calls:
            if kind == "type":
                text += values["text"]
            elif len(values["keys"]) == 1:
                text += TYPED_KEYS.get(values["keys"][0].lower(), "")
        name, arguments = "type", {"text": text.strip()}
    elif scrolls:
        name = scrolls[0][0]
        arguments = {"pixels": sum(a["pixels"] for n, a in scrolls if n == name)}
    else:
        name, arguments = calls[0]
    (key, value), = arguments.items()
    if isinstance(value, list):
        value = json.dumps(value, ensure_ascii=False)
    return ("<tool_call>\n<function=computer_use>\n"
            f"<parameter=action>\n{name}\n</parameter>\n"
            f"<parameter={key}>\n{value}\n</parameter>\n"
            "</function>\n</tool_call>")


def answer(summary, action):
    """Return the part of a response that follows the thinking block."""
    return f"Action: {summary}\n\n{tool_call(action)}"


def response(reasoning, summary, action):
    """Return the response of a step, starting inside the thinking block."""
    return f"{reasoning}\n</think>\n\n{answer(summary, action)}"


def messages(instruction, history):
    """Return the chat messages of the step that follows the steps in history."""
    steps = len(history) + 1
    start = max(1, steps - HISTORY)
    previous = agent_history.previous_actions_text([step["summary"] for step in history], start)
    out = agent_history.build_messages(
        system_prompt=system_prompt(),
        instruction_prompt=agent_prompts.build_instruction_prompt(instruction, previous),
        screenshots=[""] * steps,
        responses=[response(**step) if step["reasoning"] else answer(step["summary"], step["action"])
                   for step in history],
        start_step=start,
        total_steps=steps,
        folded_prefix_k=agent_history.update_folding_state(steps, 0, IMAGES, 1),
        collapse_text=COLLAPSED,
        response_transform=agent_history.ensure_empty_think_prefix,
    )
    for message in out:
        message["content"] = [{"type": "image"} if part["type"] == "image_url" else part
                              for part in message["content"]]
    return out


def image_url(path):
    """Return a screenshot as the data URL the agent sends."""
    return "data:image/png;base64," + agent_images.process_image(Path(path).read_bytes())


def load_image(path):
    """Load a screenshot at the size the agent sends it."""
    encoded = agent_images.process_image(Path(path).read_bytes())
    return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")


def parse(text, width, height):
    """Return the first tool call of a response as an action with its point in screen pixels."""
    call = next(agent_parser.iter_tool_call_params(text.rsplit("</think>", 1)[-1]), None)
    if not call or not call.get("action"):
        return {"type": "none", "point": None, "value": None}
    name = str(call["action"]).strip()
    kind = ACTION_TYPES.get(name, name) if name in TOOL_ACTIONS or name == "click" else f"other:{name}"
    point, value = None, None
    if kind in POINTER_TYPES:
        try:
            x, y = map(float, agent_parser.parse_coordinate(call.get("coordinate")))
            point = [int(x * width / 999), int(y * height / 999)]
        except (TypeError, ValueError, OverflowError):
            pass
    elif kind == "type":
        value = call.get("text")
    elif kind == "key":
        value = call.get("keys")
    elif kind in ("scroll", "hscroll"):
        value = agent_parser.parse_number(call.get("pixels", 0))
    elif kind == "terminate":
        value = call.get("status")
    return {"type": kind, "point": point, "value": value}
