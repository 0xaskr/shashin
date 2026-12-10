"""Video handling: MP4/MOV metadata, payload fingerprints, duplicate checks.

Read-only. ``probe`` parses the container without decoding a frame;
``find_duplicates`` compares catalogued videos and classifies pairs as
identical, metadata-only or re-encode. Frames are only decoded for re-encode
candidates, and OpenCV is imported lazily.
"""
from .dedup import (KINDS, VideoDup, find_duplicates, media_bitrate, near_size_pairs,
                    quality_rank, reencode_pairs)
from .frames import (Frame, VideoFrames, compare, compare_point, dhash, features_of,
                     hamming, midpoint, phash, ssim)
from .meta import VideoMeta, mdat_extent, payload_hash, probe

__all__ = [
    "KINDS", "VideoDup", "find_duplicates", "media_bitrate", "near_size_pairs",
    "quality_rank", "reencode_pairs",
    "Frame", "VideoFrames", "compare", "compare_point", "dhash", "features_of",
    "hamming", "midpoint", "phash", "ssim",
    "VideoMeta", "mdat_extent", "payload_hash", "probe",
]
