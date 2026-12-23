# BSD 2-Clause License
#
# Copyright (c) 2024, Christoph Neuhauser
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# This file stores some default paths to datasets for the run.py script. Adapt this accordingly on your system.

import os
import pathlib
import getpass


def get_preshaded_path():
    preshaded_path = os.path.join(pathlib.Path.home(), 'Programming/C++/Correrender/Data/VolumeDataSets/preshaded')
    return preshaded_path


def get_regular_grids_path():
    regular_grids_path = '/mnt/data/Flow/Scalar'
    if not os.path.isdir(regular_grids_path):
        regular_grids_path = os.path.join(pathlib.Path.home(), 'datasets/Scalar')
    if not os.path.isdir(regular_grids_path):
        regular_grids_path = os.path.join(pathlib.Path.home(), 'datasets/Flow/Scalar')
    if not os.path.isdir(regular_grids_path):
        regular_grids_path = f'/media/{getpass.getuser()}/Elements/Datasets/Scalar'
    if not os.path.isdir(regular_grids_path):
        regular_grids_path = f'/run/media/{getpass.getuser()}/Elements/Datasets/Scalar'
    return regular_grids_path


def get_nerf_datasets_path():
    regular_grids_path = '/mnt/data/3DGS'
    if not os.path.isdir(regular_grids_path):
        regular_grids_path = os.path.join(pathlib.Path.home(), 'datasets/NeRF')
    if not os.path.isdir(regular_grids_path):
        regular_grids_path = f'/media/{getpass.getuser()}/Elements16C/Datasets/NeRF'
    if not os.path.isdir(regular_grids_path):
        regular_grids_path = f'/run/media/{getpass.getuser()}/Elements16C/Datasets/NeRF'
    return regular_grids_path
