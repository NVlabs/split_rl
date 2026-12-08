##############################################################################
# This file is part of d3rlpy v2.8.1 (https://github.com/takuseno/d3rlpy).
# Copyright (c) 2021 Takuma Seno. All rights reserved.
#
# Licensed under the MIT License (see LICENSES/D3RLPY-MIT-LICENSE).
##############################################################################

from typing import Iterable, Iterator, TypeVar

__all__ = ["last_flag", "first_flag"]

T = TypeVar("T")


def last_flag(iterator: Iterable[T]) -> Iterator[tuple[bool, T]]:
    items = list(iterator)
    for i, item in enumerate(items):
        yield i == len(items) - 1, item


def first_flag(iterator: Iterable[T]) -> Iterator[tuple[bool, T]]:
    items = list(iterator)
    for i, item in enumerate(items):
        yield i == 0, item
