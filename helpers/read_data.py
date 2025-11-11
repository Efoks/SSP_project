from typing import BinaryIO
from helpers.schemas import (
    WAVFile,
    RIFFHeader,
    FMTChunk,
    DataChunk,
    LISTChunk,
    CUEChunk,
    SMPLChunk,
    FactChunk,
    JUNKChunk,
)
import struct


class WAVParser:
    def __init__(self):
        pass

    def parse_file(self, filename: str) -> WAVFile:
        with open(filename, "rb") as f:
            return self.parse_stream(f)

    def parse_stream(self, stream: BinaryIO) -> WAVFile:
        riff_header = self._parse_riff_header(stream)

        fmt_chunk = None
        data_chunk = None
        list_chunks = []
        cue_chunk = None
        smpl_chunk = None
        fact_chunk = None
        junk_chunks = []

        bytes_read = 12
        while bytes_read < riff_header.chunk_size + 8:
            try:
                chunk_header = stream.read(8)
                if len(chunk_header) < 8:
                    break

                chunk_id, chunk_size = struct.unpack("<4sI", chunk_header)
                chunk_id = chunk_id.decode("ascii", errors="ignore").rstrip("\x00")

                if chunk_id == "fmt ":
                    fmt_chunk = self._parse_fmt_chunk(stream, chunk_size)
                elif chunk_id == "data":
                    data_chunk = self._parse_data_chunk(stream, chunk_size)
                elif chunk_id == "LIST":
                    list_chunk = self._parse_list_chunk(stream, chunk_size)
                    list_chunks.append(list_chunk)
                elif chunk_id == "cue ":
                    cue_chunk = self._parse_cue_chunk(stream, chunk_size)
                elif chunk_id == "smpl":
                    smpl_chunk = self._parse_smpl_chunk(stream, chunk_size)
                elif chunk_id == "fact":
                    fact_chunk = self._parse_fact_chunk(stream, chunk_size)
                elif chunk_id in ("JUNK", "PAD "):
                    junk_chunk = self._parse_junk_chunk(stream, chunk_id, chunk_size)
                    junk_chunks.append(junk_chunk)
                else:
                    stream.seek(chunk_size, 1)

                if chunk_size % 2 != 0:
                    stream.seek(1, 1)
                    bytes_read += 1

                bytes_read += 8 + chunk_size

            except struct.error as e:
                raise ValueError(
                    f"Error parsing chunk at position {stream.tell()}: {e}"
                )

        if fmt_chunk is None:
            raise ValueError("Missing required 'fmt ' chunk")
        if data_chunk is None:
            raise ValueError("Missing required 'data' chunk")

        return WAVFile(
            riff_header=riff_header,
            fmt_chunk=fmt_chunk,
            data_chunk=data_chunk,
            list_chunks=list_chunks,
            cue_chunk=cue_chunk,
            smpl_chunk=smpl_chunk,
            fact_chunk=fact_chunk,
            junk_chunks=junk_chunks,
        )

    def _parse_riff_header(self, stream: BinaryIO) -> RIFFHeader:
        header_data = stream.read(12)
        if len(header_data) < 12:
            raise ValueError("File too short for RIFF header")

        chunk_id, chunk_size, format_type = struct.unpack("<4sI4s", header_data)
        chunk_id = chunk_id.decode("ascii")
        format_type = format_type.decode("ascii")

        if chunk_id != "RIFF":
            raise ValueError(f"Not a RIFF file: {chunk_id}")
        if format_type != "WAVE":
            raise ValueError(f"Not a WAVE file: {format_type}")

        return RIFFHeader(chunk_size=chunk_size, format_type=format_type)

    def _parse_fmt_chunk(self, stream: BinaryIO, chunk_size: int) -> FMTChunk:
        if chunk_size < 16:
            raise ValueError(f"fmt chunk too small: {chunk_size}")

        fmt_data = stream.read(16)
        if len(fmt_data) < 16:
            raise ValueError("Incomplete fmt chunk")

        (
            audio_format,
            num_channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
        ) = struct.unpack("<HHIIHH", fmt_data)

        extra_param_size = None
        extra_params = None

        if chunk_size > 16:
            remaining_size = chunk_size - 16
            if remaining_size >= 2:
                extra_param_size = struct.unpack("<H", stream.read(2))[0]
                remaining_size -= 2

                if remaining_size > 0 and extra_param_size > 0:
                    extra_params = stream.read(min(remaining_size, extra_param_size))
                    remaining_size -= len(extra_params)

            if remaining_size > 0:
                stream.seek(remaining_size, 1)

        return FMTChunk(
            chunk_size=chunk_size,
            audio_format=audio_format,
            num_channels=num_channels,
            sample_rate=sample_rate,
            byte_rate=byte_rate,
            block_align=block_align,
            bits_per_sample=bits_per_sample,
            extra_param_size=extra_param_size,
            extra_params=extra_params,
        )

    def _parse_data_chunk(self, stream: BinaryIO, chunk_size: int) -> DataChunk:
        audio_data = stream.read(chunk_size)
        if len(audio_data) < chunk_size:
            raise ValueError(
                f"Incomplete data chunk: got {len(audio_data)}, expected {chunk_size}"
            )

        return DataChunk(chunk_size=chunk_size, audio_data=audio_data)

    def _parse_list_chunk(self, stream: BinaryIO, chunk_size: int) -> LISTChunk:
        if chunk_size < 4:
            raise ValueError("LIST chunk too small")

        list_type = stream.read(4).decode("ascii", errors="ignore")
        remaining_size = chunk_size - 4

        metadata = {}

        if list_type == "INFO":
            bytes_read = 0
            while bytes_read < remaining_size - 8:
                try:
                    subchunk_header = stream.read(8)
                    if len(subchunk_header) < 8:
                        break

                    subchunk_id, subchunk_size = struct.unpack("<4sI", subchunk_header)
                    subchunk_id = subchunk_id.decode("ascii", errors="ignore").rstrip(
                        "\x00"
                    )

                    subchunk_data = stream.read(subchunk_size)
                    if len(subchunk_data) < subchunk_size:
                        break

                    metadata[subchunk_id] = subchunk_data.decode(
                        "ascii", errors="ignore"
                    ).rstrip("\x00")

                    if subchunk_size % 2 != 0:
                        stream.seek(1, 1)
                        bytes_read += 1

                    bytes_read += 8 + subchunk_size

                except struct.error:
                    break

            remaining_bytes = remaining_size - bytes_read
            if remaining_bytes > 0:
                stream.seek(remaining_bytes, 1)
        else:
            stream.seek(remaining_size, 1)

        return LISTChunk(chunk_size=chunk_size, list_type=list_type, metadata=metadata)

    def _parse_cue_chunk(self, stream: BinaryIO, chunk_size: int) -> CUEChunk:
        if chunk_size < 4:
            raise ValueError("cue chunk too small")

        num_cue_points = struct.unpack("<I", stream.read(4))[0]
        cue_points = []

        for _ in range(num_cue_points):
            if stream.tell() + 24 > stream.tell() + chunk_size:
                break

            cue_data = stream.read(24)
            if len(cue_data) < 24:
                break

            (
                cue_point_id,
                position,
                data_chunk_id,
                chunk_start,
                block_start,
                sample_offset,
            ) = struct.unpack("<II4sIII", cue_data)
            data_chunk_id = data_chunk_id.decode("ascii", errors="ignore")

            cue_points.append(
                CuePoint(
                    cue_point_id=cue_point_id,
                    position=position,
                    data_chunk_id=data_chunk_id,
                    chunk_start=chunk_start,
                    block_start=block_start,
                    sample_offset=sample_offset,
                )
            )

        return CUEChunk(
            chunk_size=chunk_size, num_cue_points=num_cue_points, cue_points=cue_points
        )

    def _parse_smpl_chunk(self, stream: BinaryIO, chunk_size: int) -> SMPLChunk:
        """Parse smpl chunk."""
        if chunk_size < 36:
            raise ValueError("smpl chunk too small")

        smpl_data = stream.read(36)
        if len(smpl_data) < 36:
            raise ValueError("Incomplete smpl chunk")

        (
            manufacturer,
            product,
            sample_period,
            midi_unity_note,
            midi_pitch_fraction,
            smpte_format,
            smpte_offset,
            num_sample_loops,
            sampler_data_size,
        ) = struct.unpack("<IIIIIIIII", smpl_data)

        sample_loops = []
        for _ in range(num_sample_loops):
            if stream.tell() + 24 > stream.tell() + chunk_size:
                break

            loop_data = stream.read(24)
            if len(loop_data) < 24:
                break

            cue_point_id, loop_type, start, end, fraction, play_count = struct.unpack(
                "<IIIIII", loop_data
            )

            sample_loops.append(
                SampleLoop(
                    cue_point_id=cue_point_id,
                    loop_type=loop_type,
                    start=start,
                    end=end,
                    fraction=fraction,
                    play_count=play_count,
                )
            )

        remaining_bytes = chunk_size - 36 - (num_sample_loops * 24)
        if remaining_bytes > 0:
            stream.seek(remaining_bytes, 1)

        return SMPLChunk(
            chunk_size=chunk_size,
            manufacturer=manufacturer,
            product=product,
            sample_period=sample_period,
            midi_unity_note=midi_unity_note,
            midi_pitch_fraction=midi_pitch_fraction,
            smpte_format=smpte_format,
            smpte_offset=smpte_offset,
            num_sample_loops=num_sample_loops,
            sampler_data_size=sampler_data_size,
            sample_loops=sample_loops,
        )

    def _parse_fact_chunk(self, stream: BinaryIO, chunk_size: int) -> FactChunk:
        if chunk_size < 4:
            raise ValueError("fact chunk too small")

        sample_length = struct.unpack("<I", stream.read(4))[0]

        if chunk_size > 4:
            stream.seek(chunk_size - 4, 1)

        return FactChunk(chunk_size=chunk_size, sample_length=sample_length)

    def _parse_junk_chunk(
        self, stream: BinaryIO, chunk_id: str, chunk_size: int
    ) -> JUNKChunk:
        junk_data = stream.read(chunk_size)

        return JUNKChunk(chunk_id=chunk_id, chunk_size=chunk_size, junk_data=junk_data)
