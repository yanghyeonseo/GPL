"""Screenshots under a pixel budget."""
import base64
import io

from PIL import Image


def shrink(image, max_pixels):
    """Scale an image down at its aspect ratio until it has at most max_pixels pixels."""
    pixels = image.width * image.height
    if not max_pixels or pixels <= max_pixels:
        return image
    scale = (max_pixels / pixels) ** 0.5
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.BICUBIC)


def data_url(image):
    """Return an image as a PNG data URL."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
