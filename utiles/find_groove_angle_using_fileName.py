import re
from math import pi
from pathlib import Path

def find_groove_angle_using_fileName(fileName):
    """
    Determine the groove angle (in radians) from a Jplus-batch image filename
    (batches J7, J10, J14, J18, ...).

    The angle is encoded in the filename as a token ("45", "90" or "180")
    bounded by hyphens or the start/end of the name, e.g.:
        ...actine-45-800nm001.nd2
        ...phallo-90-champs1.nd2
        ...Manip8(J14)-180-#3-800nm.nd2

    If no such token is found, the angle defaults to pi (180°), same
    convention as find_groove_angle_using_fileName used for J0.

    Parameters
    ----------
    fileName : str
        Path or filename of the considered image.

    Returns
    -------
    angle : float
        Angle (in radians) of the groove.
    """
    name = Path(fileName).stem

    match = re.search(r'(?:^|-)(45|90|180)(?:-|$)', name)

    if match is None:
        angle_deg = 180
    else:
        angle_deg = int(match.group(1))

    if angle_deg == 45:
        angle = pi / 4
    elif angle_deg == 90:
        angle = pi / 2
    else:  # 180 or default
        angle = pi

    return angle