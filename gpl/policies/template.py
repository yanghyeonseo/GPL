"""Skeleton of a policy: fill in the format of your model.

The benchmark uses IMAGES, THOUGHTS, REQUEST, messages, image_url and parse, and load_image with --max-pixels.
"""

IMAGES = 3  # number of most recent screenshots in a prompt
THOUGHTS = True  # whether the benchmark history carries the recorded thought of each step as reasoning
REQUEST = {}  # fields of a chat request besides the messages and the sampling settings, such as max_tokens


def messages(instruction, history):
    """Return the chat messages of the step after history.

    history holds the earlier steps as {"reasoning", "summary", "action"}, the action as pyautogui code with
    coordinates in [0, 1]. Each of the IMAGES most recent screenshots, the current one last, is the content part
    {"type": "image"}.
    """
    raise NotImplementedError


def load_image(path):
    """Return a screenshot as the PIL image the model receives."""
    raise NotImplementedError


def image_url(path):
    """Return a screenshot as the URL a chat request carries."""
    raise NotImplementedError


def parse(text, width, height):
    """Return the action of a response as {"type", "point", "value"}.

    type is click, double_click, right_click, middle_click, triple_click, mouse_move, drag, mouse_down or mouse_up
    with point [x, y] in pixels of a screen of width x height; type with the text as value; key with the list of
    keys; scroll or hscroll with the signed amount; wait; terminate with the status; none if the response holds no
    action.
    """
    raise NotImplementedError
