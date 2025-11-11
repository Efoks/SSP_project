from dataclasses import dataclass, field
from typing import Optional, Dict, List
import numpy as np


@dataclass
class WAVChunk:
    chunk_id: str
    chunk_size: int


@dataclass
class RIFFHeader(WAVChunk):
    format_type: str
    chunk_id: str = field(default="RIFF", init=False)


@dataclass
class FMTChunk(WAVChunk):
    audio_format: int
    num_channels: int
    sample_rate: int
    byte_rate: int
    block_align: int
    bits_per_sample: int
    extra_param_size: Optional[int] = None
    extra_params: Optional[bytes] = None
    chunk_id: str = field(default="fmt ", init=False)

    @property
    def is_pcm(self) -> bool:
        return self.audio_format == 1


@dataclass
class DataChunk(WAVChunk):
    audio_data: bytes
    chunk_id: str = field(default="data", init=False)


@dataclass
class LISTChunk(WAVChunk):
    list_type: str
    metadata: Dict[str, str] = field(default_factory=dict)
    chunk_id: str = field(default="LIST", init=False)


@dataclass
class CuePoint:
    cue_point_id: int
    position: int
    data_chunk_id: str
    chunk_start: int
    block_start: int
    sample_offset: int


@dataclass
class CUEChunk(WAVChunk):
    num_cue_points: int
    cue_points: List[CuePoint]
    chunk_id: str = field(default="cue ", init=False)


@dataclass
class SampleLoop:
    cue_point_id: int
    loop_type: int
    start: int
    end: int
    fraction: int
    play_count: int


@dataclass
class SMPLChunk(WAVChunk):
    manufacturer: int
    product: int
    sample_period: int
    midi_unity_note: int
    midi_pitch_fraction: int
    smpte_format: int
    smpte_offset: int
    num_sample_loops: int
    sampler_data_size: int
    sample_loops: List[SampleLoop]
    chunk_id: str = field(default="smpl", init=False)


@dataclass
class FactChunk(WAVChunk):
    sample_length: int
    chunk_id: str = field(default="fact", init=False)


@dataclass
class JUNKChunk(WAVChunk):
    junk_data: bytes


@dataclass
class WAVFile:
    riff_header: RIFFHeader
    fmt_chunk: FMTChunk
    data_chunk: DataChunk
    list_chunks: List[LISTChunk] = field(default_factory=list)
    cue_chunk: Optional[CUEChunk] = None
    smpl_chunk: Optional[SMPLChunk] = None
    fact_chunk: Optional[FactChunk] = None
    junk_chunks: List[JUNKChunk] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return self.data_chunk.chunk_size / self.fmt_chunk.byte_rate

    @property
    def num_samples(self) -> int:
        return self.data_chunk.chunk_size // self.fmt_chunk.block_align

    def wav_to_numpy(self) -> tuple[int, np.ndarray]:
        fmt = self.fmt_chunk
        data = self.data_chunk.audio_data

        if fmt.bits_per_sample == 8:
            dtype = np.uint8
        elif fmt.bits_per_sample == 16:
            dtype = np.int16
        elif fmt.bits_per_sample == 32:
            dtype = np.int32 if fmt.audio_format == 1 else np.float32
        else:
            raise ValueError(f"Unsupported bit depth: {fmt.bits_per_sample}")

        audio_array = np.frombuffer(data, dtype=dtype)

        if fmt.num_channels > 1:
            audio_array = audio_array.reshape(-1, fmt.num_channels)

        return fmt.sample_rate, audio_array
