"""Functions for actions on the device (tap)."""

import adbutils

from vision.anchors import Match
from vision.buildings import Building
from vision.deploy import DeployPoint


def tap_match(device: adbutils.AdbDevice, match: Match) -> None:
    """Tap the centre of a located UI element."""

    x, y = match.centre
    device.click(x, y)


def tap_point(device: adbutils.AdbDevice, point: DeployPoint) -> None:
    """Drop a troop on a deploy point found on a frame."""

    device.click(point.x, point.y)


def tap_building(device: adbutils.AdbDevice, building: Building) -> None:
    """Cast a selected spell on the centre of a building the detector found."""

    device.click((building.x0 + building.x1) // 2, (building.y0 + building.y1) // 2)
