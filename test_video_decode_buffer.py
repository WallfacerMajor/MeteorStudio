"""The FFmpeg scan pipe retains exact, immutable frames without cloning them."""
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from video_decode import _ffmpeg_frames, can_hybrid_decode, iter_segment_frames
from video_encoding import supports_nvenc
from video_meteor_core import VideoInfo, ffmpeg_executable, ffmpeg_subprocess_options, probe_video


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

    def test_nvidia_resume_reports_cpu_and_retains_delivered_indices(self):
        info = VideoInfo(4, 4, 25, 20, .8)
        images = [np.full((4, 4), index, np.uint8) for index in range(info.frames)]

        def read(command, *_args):
            if '-hwaccel' in command:
                yield images[6]
                yield images[7]
                raise RuntimeError('decoder unavailable')
            self.assertNotIn('-ss', command)
            yield from images[:10]

        with (mock.patch('video_decode.sys.platform', 'win32'),
              mock.patch('video_decode.ffmpeg_executable', return_value='ffmpeg'),
              mock.patch('video_decode._ffmpeg_frames', side_effect=read) as ffmpeg):
            status = []
            output = list(iter_segment_frames(Path('fixture.mp4'), info, 4, 4, 6, 10,
                                              'nvidia', decode_status=status.append))
        self.assertEqual([int(frame[0, 0]) for frame in output], [6, 7, 8, 9])
        self.assertEqual(status, ['nvidia', 'cpu_fallback'])
        self.assertEqual(ffmpeg.call_count, 2)

    def test_cfr_half_frame_seek_preserves_display_order_across_dark_b_frames(self):
        ffmpeg = ffmpeg_executable()
        if ffmpeg is None:
            self.skipTest("FFmpeg unavailable")
        width, height = 96, 64
        frames = np.full((100, height, width), 15, np.uint8)
        for index in range(42, 76):
            left = 8 + 2 * (index - 42)
            frames[index, 34:37, left:left + 3] = 198
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fractional-cfr.mp4"
            subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                            "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", "24000/1001", "-i", "pipe:0",
                            "-c:v", "libx264", "-bf", "3", "-g", "60", "-pix_fmt", "yuv420p", str(path)],
                           input=frames.tobytes(), check=True, **ffmpeg_subprocess_options(ffmpeg))
            info = probe_video(path)
            entire = list(iter_segment_frames(path, info, width, height, mode="cpu"))
            self.assertEqual(len(entire), 100)
            for start in (29, 40, 43, 65):
                with self.subTest(start=start):
                    segment = list(iter_segment_frames(path, info, width, height, start, start + 16,
                                                       "cpu", seek_half_frame=True))
                    np.testing.assert_array_equal(segment, entire[start:start + 16])

    def test_hybrid_nvidia_failure_never_starts_standalone_cpu_restart(self):
        info = VideoInfo(4, 4, 25, 20, .8)
        status = []
        with (mock.patch('video_decode.sys.platform', 'win32'),
              mock.patch('video_decode.ffmpeg_executable', return_value='ffmpeg'),
              mock.patch('video_decode._ffmpeg_frames',
                         side_effect=OSError('NVIDIA unavailable')) as ffmpeg):
            with self.assertRaisesRegex(OSError, 'NVIDIA unavailable'):
                list(iter_segment_frames(Path('fixture.mp4'), info, 4, 4, 0, None,
                                         'nvidia', decode_status=status.append, allow_fallback=False))
        ffmpeg.assert_called_once()
        self.assertEqual(status, [])

    def test_macos_explicit_nvidia_falls_back_to_software_without_probing(self):
        info = VideoInfo(4, 4, 25, 20, .8)
        path, frame = Path('fixture.mp4'), np.zeros((4, 4), np.uint8)
        with (mock.patch('video_decode.sys.platform', 'darwin'),
              mock.patch('video_decode.ffmpeg_executable', return_value='ffmpeg') as binary,
              mock.patch('video_decode._ffmpeg_frames', return_value=iter([frame])) as decode,
              mock.patch('video_encoding.subprocess.run') as probe):
            self.assertFalse(can_hybrid_decode(path, info))
            self.assertFalse(supports_nvenc.__wrapped__('ffmpeg', 4, 4))
            with self.assertRaisesRegex(RuntimeError, 'macOS'):
                list(iter_segment_frames(path, info, 4, 4, mode='nvidia', allow_fallback=False))
            binary.assert_not_called()
            probe.assert_not_called()
            status = []
            self.assertIs(list(iter_segment_frames(path, info, 4, 4, mode='nvidia',
                                                  decode_status=status.append))[0], frame)
        self.assertEqual(status, ['cpu_fallback'])
        decode.assert_called_once()
        self.assertNotIn('-hwaccel', decode.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
