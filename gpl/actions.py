"""Actions of the datasets: pyautogui code with coordinates relative to the screen size."""
import ast


def parse(action):
    """Split an action into its calls as (function name, positional arguments, keyword arguments)."""
    calls = []
    for statement in ast.parse(action).body:
        call = statement.value
        name = "doubleClick" if call.func.attr == "doubleclick" else call.func.attr
        args = [ast.literal_eval(a) for a in call.args]
        kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        if name == "press" and "keys" in kwargs:
            calls += [("press", [key], {}) for key in kwargs["keys"]]
        elif name == "hotkey" and "keys" in kwargs:
            calls.append(("hotkey", [kwargs["keys"]], {}))
        else:
            calls.append((name, args, kwargs))
    return calls
