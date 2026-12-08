##############################################################################
# Copyright (c) 2024-2026, NVIDIA Corporation. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
#
# Portions of this file are adapted from MiniGrid
# (https://github.com/Farama-Foundation/Minigrid), licensed under the Apache
# License, Version 2.0 (see LICENSES/MINIGRID-APACHE2-LICENSE); the upstream
# files carry no separate copyright line. Modifications Copyright (c) 2026,
# NVIDIA Corporation: a subclass of MiniGrid's WorldObj with new object types
#   (Coin, Ice, HeavyObj, DropZone) and an extended object encoding.
# The portions adapted from MiniGrid remain subject to the Apache License 2.0;
# NVIDIA's modifications are made available under the MIT License.
##############################################################################

from __future__ import annotations

from typing import Tuple

from minigrid.core.constants import COLOR_TO_IDX, IDX_TO_COLOR
from minigrid.core.world_object import (Ball, Box, Door, Floor, Goal, Key,
                                        Lava, Wall, WorldObj)
from minigrid.minigrid_env import MiniGridEnv
from minigrid.utils.rendering import (fill_coords, point_in_circle,
                                      point_in_line, point_in_rect)

Point = Tuple[int, int]

OBJECT_TO_IDX = {
    "unseen": 0,
    "empty": 1,
    "wall": 2,
    "floor": 3,
    "door": 4,
    "key": 5,
    "ball": 6,
    "box": 7,
    "goal": 8,
    "lava": 9,
    "agent": 10,
    "ice": 11,
    "heavy_obj": 12,
    "drop_zone": 13,
    "coin": 14,
}
IDX_TO_OBJECT = dict(zip(OBJECT_TO_IDX.values(), OBJECT_TO_IDX.keys()))


class ModObj(WorldObj):

    """
    Base class for grid world objects
    """

    def __init__(self, type: str, color: str):
        assert type in OBJECT_TO_IDX, type
        assert color in COLOR_TO_IDX, color
        self.type = type
        self.color = color
        self.contains = None

        # Initial position of the object
        self.init_pos: Point | None = None

        # Current position of the object
        self.cur_pos: Point | None = None


    def toggle(self, env: MiniGridEnv, pos: tuple[int, int]) -> bool:
        """Method to trigger/toggle an action this object performs"""
        return False

    def encode(self) -> tuple[int, int, int]:
        """Encode the a description of this object as a 3-tuple of integers"""
        return (OBJECT_TO_IDX[self.type], COLOR_TO_IDX[self.color], 0)

    @staticmethod
    def decode(type_idx: int, color_idx: int, state: int) -> WorldObj | None:
        """Create an object from a 3-tuple state description"""

        obj_type = IDX_TO_OBJECT[type_idx]
        color = IDX_TO_COLOR[color_idx]

        if obj_type == "empty" or obj_type == "unseen":
            return None

        # State, 0: open, 1: closed, 2: locked
        is_open = state == 0
        is_locked = state == 2

        if obj_type == "wall":
            v = Wall(color)
        elif obj_type == "floor":
            v = Floor(color)
        elif obj_type == "ball":
            v = Ball(color)
        elif obj_type == "key":
            v = Key(color)
        elif obj_type == "box":
            v = Box(color)
        elif obj_type == "door":
            v = Door(color, is_open, is_locked)
        elif obj_type == "goal":
            v = Goal()
        elif obj_type == "lava":
            v = Lava()
        elif obj_type == 'ice':
            v = Ice()
        elif obj_type == 'heavy_obj':
            v = HeavyObj()
        elif obj_type == 'drop_zone':
            v = DropZone()
        elif obj_type == 'coin':
            v = Coin()
        else:
            assert False, "unknown object type in decode '%s'" % obj_type

        return v

class Coin(ModObj):
    def __init__(self):
        super().__init__("coin", "yellow")

    def can_overlap(self):
        # Not walkable; collected with the pickup action
        return False 
    
    def can_pickup(self):
        return True

    def render(self, img):
        # Gold disc
        gold = (255, 215, 0) 
        fill_coords(img, point_in_circle(0.5, 0.5, 0.31), gold)

        # Highlight
        shine = (255, 255, 224)
        fill_coords(img, point_in_circle(0.4, 0.4, 0.08), shine)
        
        # Darker rim: larger outline disc with the gold disc drawn on top
        outline = (218, 165, 32)
        fill_coords(img, point_in_circle(0.5, 0.5, 0.35), outline)
        fill_coords(img, point_in_circle(0.5, 0.5, 0.31), gold)
        
class Ice(ModObj):
    def __init__(self):
        super().__init__("ice", "blue")

    def can_overlap(self):
        return True
    
    def render(self, img):
        c = (173, 216, 230)

        fill_coords(img, point_in_rect(0, 1, 0, 1), c)

        # Crack pattern
        crack_color = (100, 149, 237) 
        
        for i in range(3):
            ylo = 0.3 + 0.2 * i
            yhi = 0.4 + 0.2 * i
            fill_coords(img, point_in_line(0.1, ylo, 0.3, yhi, r=0.03), crack_color)
            fill_coords(img, point_in_line(0.3, yhi, 0.5, ylo, r=0.03), crack_color)
            fill_coords(img, point_in_line(0.5, ylo, 0.7, yhi, r=0.03), crack_color)
            fill_coords(img, point_in_line(0.7, yhi, 0.9, ylo, r=0.03), crack_color)


class HeavyObj(ModObj):
    def __init__(self):
        super().__init__("heavy_obj", "purple")

    def can_pickup(self):
        return True

    def render(self, img):
        c = (128, 0, 128) # Purple
        # Draw a heavy looking box (filled square with an inner outline)
        fill_coords(img, point_in_rect(0.2, 0.8, 0.2, 0.8), c)
        fill_coords(img, point_in_rect(0.3, 0.7, 0.3, 0.7), (100, 0, 100)) # Darker center

class DropZone(ModObj):
    def __init__(self):
        super().__init__("drop_zone", "red")
        
    def can_overlap(self):
        return True
    
    def render(self, img):
        # Render a big Red X to mark the spot
        c = (255, 0, 0)
        fill_coords(img, point_in_line(0.2, 0.2, 0.8, 0.8, r=0.1), c)
        fill_coords(img, point_in_line(0.2, 0.8, 0.8, 0.2, r=0.1), c)
