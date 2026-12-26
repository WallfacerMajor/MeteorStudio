"""The FFmpeg scan pipe retains exact, immutable frames without cloning them."""
import hashlib
import unittest

import numpy as np

from video_decode import _ffmpeg_frames
from video_meteor_core import ffmpeg_executable


class VideoDecodeBufferTests(unittest.TestCase):
    def test_retained_frames_are_distinct_readonly_pipe_bytes(self):
        ffmpeg = ffmpeg_executable()
        if ffmpeg is None:
            self.skipTest("FFmpeg unavailable")
        command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                   "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=8:duration=1",
                   "-frames:v", "8", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        frames = list(_ffmpeg_frames(command, 64, 48, None))
        self.assertEqual(len(frames), 8)
        self.assertTrue(all(not frame.flags.writeable for frame in frames))
        self.assertTrue(all(isinstance(frame.base.base, bytes) for frame in frames))
        self.assertEqual(len({hashlib.sha256(frame).digest() for frame in frames}), 8)
        with self.assertRaises(ValueError):
            frames[0][0, 0] = np.uint8(0)


if __name__ == "__main__":
    unittest.main()
