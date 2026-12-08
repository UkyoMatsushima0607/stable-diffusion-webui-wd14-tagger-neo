"""DanBooru IMage Utility functions"""

from PIL import Image


def fill_transparent(image: Image.Image, color='WHITE'):
    """ the image as RGB, on a white background where it is transparent """
    if image.mode not in ('RGBA', 'LA', 'PA') and \
            'transparency' not in image.info:
        # most images: nothing to fill, which saves two copies of the image
        return image.convert('RGB')
    image = image.convert('RGBA')
    new_image = Image.new('RGBA', image.size, color)
    new_image.paste(image, mask=image)
    image = new_image.convert('RGB')
    return image


def pad_to_square(image: Image.Image, color=(255, 255, 255)) -> Image.Image:
    """ the image in the middle of a square of its longest side """
    width, height = image.size
    side = max(width, height)
    if width == height:
        return image
    square = Image.new('RGB', (side, side), color)
    square.paste(image, ((side - width) // 2, (side - height) // 2))
    return square
