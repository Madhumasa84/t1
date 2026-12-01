import pytest

# A standing body's 17 COCO joints as (x, y) offsets in units of its height from the top centre of its box.
STANDING = [(0, .05), (-.02, .04), (.02, .04), (-.05, .05), (.05, .05), (-.1, .2), (.1, .2), (-.15, .35), (.15, .35),
            (-.15, .5), (.15, .5), (-.07, .5), (.07, .5), (-.07, .75), (.07, .75), (-.07, .97), (.07, .97)]


@pytest.fixture
def skeleton():
    """skeleton(x, top, height) -> (pose box, 17 joints as [x, y, confidence]) of a person standing at centre x."""
    def make(x, top, height):
        joints = [[x + dx * height, top + dy * height, .95] for dx, dy in STANDING]
        return [x - .2 * height, top, x + .2 * height, top + height], joints
    return make
