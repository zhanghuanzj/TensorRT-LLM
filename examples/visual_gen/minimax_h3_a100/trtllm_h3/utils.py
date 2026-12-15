# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""File, GPU and media checks for the standalone H3 example."""

import json
import subprocess
import threading
import time
from pathlib import Path

import av


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


class GPUMonitor:
    def __init__(self) -> None:
        self.samples = []
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        while not self.stop.is_set():
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                try:
                    mem, util, power = [float(x.strip()) for x in r.stdout.strip().split(",")]
                    self.samples.append(
                        {
                            "t": time.time(),
                            "memory_mib": mem,
                            "utilization_pct": util,
                            "power_w": power,
                        }
                    )
                except ValueError:
                    pass
            self.stop.wait(1)

    def __enter__(self) -> "GPUMonitor":
        self.worker.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.worker.join()


def inspect_video(path: Path) -> dict:
    with av.open(str(path)) as container:
        if not container.streams.video or not container.streams.audio:
            raise ValueError("Expected both video and audio streams")
        video, audio = container.streams.video[0], container.streams.audio[0]
        info = {
            "video_codec": video.codec_context.name,
            "audio_codec": audio.codec_context.name,
            "width": video.width,
            "height": video.height,
            "fps": float(video.average_rate),
            "duration_seconds": container.duration / av.time_base,
        }
        frame_count = sum(1 for _ in container.decode(video=0))
    with av.open(str(path)) as container:
        audio_samples = sum(frame.samples for frame in container.decode(audio=0))
    if not frame_count or not audio_samples:
        raise ValueError("Video or audio could not be decoded")
    if info["video_codec"] != "h264" or info["audio_codec"] != "aac":
        raise ValueError(f"Expected H.264 + AAC: {info}")
    info.update(video_frames=frame_count, audio_samples=audio_samples)
    return info
