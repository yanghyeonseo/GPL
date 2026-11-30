"""UI-Venus-2 in the format of its official computer agent."""
import base64
import sys
from pathlib import Path

from PIL import Image

from .. import actions

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "UI-Venus" / "models" / "computer"))
import computer_example as agent  # noqa: E402

IMAGES = 3
THOUGHTS = True
REQUEST = {"max_tokens": 4096}

POINTER = {"click": "Click", "doubleClick": "DoubleClick", "rightClick": "RightClick",
           "tripleClick": "TripleClick", "moveTo": "Hover"}
AXES = {"scroll": "vertical", "hscroll": "horizontal"}
TYPED_KEYS = {"enter": "\n", "space": " "}
CLICKS = {"Click": "click", "DoubleClick": "double_click", "TripleClick": "triple_click",
          "RightClick": "right_click", "MiddleClick": "middle_click"}
KEY_NAMES = {"cmd": "win", "command": "win", "super": "win", "meta": "win", "windows": "win", "control": "ctrl",
             "return": "enter", "escape": "esc", "del": "delete", "arrowup": "up", "arrowdown": "down",
             "arrowleft": "left", "arrowright": "right", "pgup": "pageup", "pgdn": "pagedown", "option": "alt",
             "spacebar": "space", "back": "backspace", "ins": "insert"}


def point(kwargs):
    """Return the position of a call on the 0-999 grid."""
    x, y = (min(999, max(0, round(kwargs[k] * 999))) for k in "xy")
    return f"({x}, {y})"


def after_moves(calls):
    """Return the name of the first call that is not a pointer move."""
    return next((name for name, _, _ in calls if name != "moveTo"), None)


def keyboard(calls):
    """Consume the leading write and press calls; Enter and Space pressed after text join the text."""
    out, text = [], None
    while calls and calls[0][0] in ("write", "press"):
        function, args, kwargs = calls.pop(0)
        if function == "write":
            text = (text or "") + kwargs["message"]
            continue
        key, presses = args[0], kwargs.get("presses", 1)
        if text is not None and key.lower() in TYPED_KEYS:
            text += TYPED_KEYS[key.lower()] * presses
            continue
        if text is not None:
            out.append(f"Type(content={text!r})")
            text = None
        out.append(f"Hotkey(keys=[{key!r}], repeat={presses})" if presses > 1 else f"Hotkey(keys=[{key!r}])")
    if text is not None:
        out.append(f"Type(content={text!r})")
    return out


def convert(action):
    """Write an action in the action space of the agent, as a Sequence if it takes several."""
    calls = actions.parse(action)
    out = []
    while calls:
        if calls[0][0] in ("write", "press"):
            out += keyboard(calls)
            continue
        function, args, kwargs = calls.pop(0)
        following = calls[0][0] if calls else None
        if function == "moveTo" and following == "dragTo":
            out.append(f"Drag(end={point(calls.pop(0)[2])}, start={point(kwargs)})")
        elif function == "moveTo" and following == "moveTo" and after_moves(calls) in AXES:
            continue
        elif function in POINTER:
            out.append(f"{POINTER[function]}(box={point(kwargs)})")
        elif function == "dragTo":
            out.append(f"Drag(end={point(kwargs)})")
        elif function in AXES:
            amount = args[0]
            while calls and calls[0][0] == function:
                amount += calls.pop(0)[1][0]
            out.append(f"Swipe(amount={amount}, axis={AXES[function]!r})")
        elif function == "hotkey":
            out.append(f"Hotkey(keys={args[0]!r})")
        elif function == "wait":
            out.append("Wait()")
        elif function == "terminate":
            out.append("Finished(content='')" if kwargs["status"] == "success" else "CallUser(content='')")
        else:
            raise ValueError(f"unsupported call: {function}")
    return out[0] if len(out) == 1 else f"Sequence(actions=[{', '.join(out)}])"


def turn(step):
    """Return an earlier step as the response the agent keeps in its history."""
    thought = "\n".join(part for part in (step["reasoning"], step["summary"]) if part)
    try:
        action = convert(step["action"])
    except ValueError:
        action = "Wait()"
    return f"<think>{thought}</think>\n<action>{action}</action>"


def messages(instruction, history):
    """Return the chat messages of the step that follows the steps in history."""
    turns = [{"image": b"", "accepted_response": turn(step)} for step in history]
    out = agent.build_messages(instruction, turns, b"", IMAGES - 1)
    for message in out:
        if isinstance(message["content"], list):
            message["content"] = [{"type": "image"} if part["type"] == "image_url" else part
                                  for part in message["content"]]
    return out


def image_url(path):
    """Return a screenshot as the data URL the agent sends."""
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def load_image(path):
    """Load a screenshot at its original size."""
    with Image.open(path) as image:
        return image.convert("RGB")


def steps(action):
    """Split one action of the agent, with points in screen pixels, into (type, point, value) steps."""
    name, arguments = action["name"], action.get("arguments", {})
    box = arguments.get("box")
    if name in CLICKS:
        return [(CLICKS[name], box, None)]
    if name == "Hover":
        return [("mouse_move", box, None)]
    if name == "Drag":
        start = [("mouse_move", arguments["start"], None)] if "start" in arguments else []
        return start + [("drag", arguments["end"], None)]
    if name in ("MouseDown", "MouseUp"):
        move = [("mouse_move", box, None)] if box else []
        return move + [("mouse_down" if name == "MouseDown" else "mouse_up", None, None)]
    if name == "Swipe":
        return [("scroll" if arguments["axis"] == "vertical" else "hscroll", None, arguments["amount"])]
    if name == "Type":
        out = []
        for i, line in enumerate(arguments.get("content", "").split("\n")):
            out += [("key", None, ["enter"])] if i else []
            out += [("type", None, line)] if line else []
        return out
    if name == "Hotkey":
        keys = [key.strip().lower() for key in arguments["keys"]]
        return [("key", None, [KEY_NAMES.get(key, key) for key in keys])]
    if name in ("KeyDown", "KeyUp"):
        return [("key", None, [])] * len(arguments["keys"])
    if name == "Wait":
        return [("wait", None, None)]
    return [("terminate", None, "success" if name == "Finished" else "failure")]


def parse(text, width, height):
    """Return the first step of a response that is not a wait or a pointer move before another step."""
    try:
        action = agent.normalize_action(agent.parse_response(text)[2], width, height)
    except agent.ComputerActionError:
        return {"type": "none", "point": None, "value": None}
    parts = action["actions"] if action["name"] == "Sequence" else [action]
    # Repeated hotkeys are read after the other actions, and an action that ends the task last.
    late = [a for a in parts if a["name"] == "Hotkey" and a["arguments"].get("repeat", 1) > 1]
    last = [a for a in parts if a["name"] in ("Finished", "CallUser")]
    ordered = [a for a in parts if a not in late + last] + late + last
    found = [step for a in ordered for step in steps(a)]
    found = [step for step in found if step[0] != "wait"] or found
    while len(found) > 1 and found[0][0] == "mouse_move":
        found.pop(0)
    kind, point, value = found[0] if found else ("none", None, None)
    return {"type": kind, "point": point, "value": value}
