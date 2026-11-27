"""Enhancement methods.

Each one takes a BGR image (numpy array from cv2.imread) and returns a
BGR image of the same size. Add new ones to METHODS so evaluate.py can
use them with --enhance <name>.
"""


def none(img):
    # baseline, no change
    return img


def clahe(img):
    # common enhancement, same for fog and low light
    from clahe_enhancement import enhance_with_clahe
    return enhance_with_clahe(img)


def dcp(img):
    # fog, dark channel prior
    # imported here so the other methods still work if its deps are missing
    from fog_enhancement import enhance_with_DCP
    return enhance_with_DCP(img)


def lime(img):
    # low light
    from low_light_enhancement import enhance_with_lime
    return enhance_with_lime(img)


METHODS = {
    "none": none,
    "clahe": clahe,
    "dcp": dcp,
    "lime": lime,
}
