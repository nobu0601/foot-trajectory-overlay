"""Decode every frame and preserve presentation timestamps during video export."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av

from .adapters import Frame


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    rate: Fraction
    time_base: Fraction
    declared_frames: int


@dataclass(frozen=True)
class VideoFrame:
    index: int
    pts: int
    duration: int
    image: Frame


@contextmanager
def read_video(path: Path) -> Iterator[tuple[VideoInfo, Iterator[VideoFrame]]]:
    with path.open("rb") as source, av.open(source, options={"err_detect": "explode"}) as container:
        if not container.streams.video:
            raise ValueError(f"ビデオトラックがありません: {path}")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        if not rate or rate <= 0 or not stream.time_base:
            raise ValueError(f"FPS またはタイムベースを読み込めません: {path}")
        width, height = stream.width, stream.height
        if width < 1 or height < 1:
            raise ValueError(f"解像度が無効です: {path}")
        info = VideoInfo(width, height, rate, stream.time_base, stream.frames)
        yield info, _decode(container, stream, info)


def _decode(container: av.container.InputContainer, stream: av.VideoStream, info: VideoInfo) -> Iterator[VideoFrame]:
    origin = None
    prev = -1
    nominal_ticks = 1 / (info.time_base * info.rate)
    seen = 0
    for index, frame in enumerate(container.decode(stream)):
        if (frame.width, frame.height) != (info.width, info.height):
            raise ValueError(f"解像度が途中で変化しました: frame {index}")
        if frame.is_corrupt:
            raise ValueError(f"動画に破損フレームがあります: frame {index}")
        if frame.pts is not None:
            pts = round(frame.pts * (frame.time_base or info.time_base) / info.time_base)
            if origin is None:
                origin = pts - round(index * nominal_ticks)
            pts -= origin
        else:
            pts = round(index * nominal_ticks) if index == 0 else prev + max(1, round(nominal_ticks))
        if pts <= prev:
            raise ValueError(f"動画の表示時刻が単調増加していません: frame {index}")
        prev = pts
        seen += 1
        duration = round(frame.duration * (frame.time_base or info.time_base) / info.time_base)
        yield VideoFrame(index, pts, max(1, duration or round(nominal_ticks)), frame.to_ndarray(format="bgr24"))
    if not seen or (info.declared_frames and seen != info.declared_frames):
        raise ValueError(f"フレーム数が一致しません: decoded={seen}, declared={info.declared_frames}")


@contextmanager
def write_video(path: Path, info: VideoInfo, *, constant_rate: bool = False) -> Iterator[VideoWriter]:
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as container:
        writer = VideoWriter(container, info, constant_rate=constant_rate)
        yield writer
        writer.finish()


class VideoWriter:
    def __init__(self, container: av.container.OutputContainer, info: VideoInfo, *, constant_rate: bool):
        self.container = container
        self.constant_rate = constant_rate
        self.time_base = 1 / info.rate if constant_rate else info.time_base
        self.stream = container.add_stream("libx264", rate=info.rate)
        self.stream.width, self.stream.height = info.width, info.height
        self.stream.pix_fmt = "yuv444p" if (info.width % 2 or info.height % 2) else "yuv420p"
        self.stream.codec_context.time_base = self.time_base
        self.stream.time_base = self.time_base
        self.stream.options = {"bf": "0", "crf": "18"}
        self.durations: dict[int, int] = {}

    def add(self, source: VideoFrame) -> None:
        frame = av.VideoFrame.from_ndarray(source.image, format="bgr24")
        frame.pts = source.index if self.constant_rate else source.pts
        frame.time_base = self.time_base
        self.durations[frame.pts] = 1 if self.constant_rate else source.duration
        for packet in self.stream.encode(frame):
            self._mux(packet)

    def finish(self) -> None:
        for packet in self.stream.encode():
            self._mux(packet)

    def _mux(self, packet: av.Packet) -> None:
        duration = self.durations.pop(packet.pts)
        packet.duration = duration
        self.container.mux(packet)
