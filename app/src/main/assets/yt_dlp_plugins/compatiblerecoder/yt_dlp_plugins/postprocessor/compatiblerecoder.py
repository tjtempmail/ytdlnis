from pathlib import Path
from uuid import uuid4

from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor


class CompatibleRecoderPP(FFmpegPostProcessor):
    """Create MP4 files using the selected LCD compatibility targets.

    Ordinary video streams are copied only when they are H.264 High Profile,
    Level 3.1 or lower, yuv420p, and within 1280x720 dimensions.

    Other video streams are encoded with libx264 using those settings.
    Resolution is downscaled when necessary while preserving aspect ratio.

    Audio streams are copied only when they are AAC-LC, stereo, and 48 kHz.
    Other audio streams are encoded as AAC-LC stereo at 48 kHz / 128 kbps.

    The video frame rate is not changed.

    Chapters, global metadata, supported text subtitles, and one supported
    attached-picture stream are mapped where possible.
    """

    VIDEO_CODEC_NAMES = {'h264'}
    AUDIO_CODEC_NAMES = {'aac'}

    TEXT_SUBTITLE_CODECS = {
        'mov_text',
        'subrip',
        'srt',
        'webvtt',
        'ass',
        'ssa',
        'ttml',
    }

    ATTACHED_PICTURE_CODECS = {
        'mjpeg',
        'jpeg',
        'png',
    }

    def __init__(self, downloader=None, preset=None):
        super().__init__(downloader)
        self.preset = (
            str(preset).strip()
            if preset and str(preset).strip()
            else None
        )

    def _stream_codec(self, stream):
        """Return the codec name and codec tag as lowercase strings."""
        codec_name = (stream.get('codec_name') or '').strip().lower()
        codec_tag = (stream.get('codec_tag_string') or '').strip().lower()
        return codec_name, codec_tag

    def _is_h264(self, stream):
        """Return True only for the selected H.264 LCD compatibility target."""
        codec_name, _ = self._stream_codec(stream)
        profile = (stream.get('profile') or '').strip().lower()
        pix_fmt = (stream.get('pix_fmt') or '').strip().lower()

        try:
            level = int(stream.get('level'))
            width = int(stream.get('width'))
            height = int(stream.get('height'))
        except (TypeError, ValueError):
            return False

        return (
            codec_name in self.VIDEO_CODEC_NAMES
            and profile == 'high'
            and 0 < level <= 31
            and 0 < width <= 1280
            and 0 < height <= 720
            and pix_fmt == 'yuv420p'
        )

    def _is_aac(self, stream):
        """Return True only for AAC-LC stereo at 48 kHz."""
        codec_name, _ = self._stream_codec(stream)
        profile = (stream.get('profile') or '').strip().lower()

        try:
            channels = int(stream.get('channels'))
            sample_rate = int(stream.get('sample_rate'))
        except (TypeError, ValueError):
            return False

        return (
            codec_name in self.AUDIO_CODEC_NAMES
            and profile == 'lc'
            and channels == 2
            and sample_rate == 48000
        )

    def _is_attached_picture(self, stream):
        """Use FFprobe's attached-picture disposition, not its image codec."""
        disposition = stream.get('disposition') or {}
        attached_pic = disposition.get('attached_pic', 0)

        return str(attached_pic).strip().lower() in {
            '1',
            'true',
            'yes',
        }

    def _subtitle_can_be_embedded(self, stream):
        codec_name, codec_tag = self._stream_codec(stream)

        return (
            codec_name in self.TEXT_SUBTITLE_CODECS
            or codec_tag in self.TEXT_SUBTITLE_CODECS
        )

    def _probe_streams(self, filepath):
        """Probe a file using yt-dlp's configured FFprobe executable."""
        metadata = self.get_metadata_object(str(filepath))
        return metadata.get('streams') or [], metadata

    def _is_mp4_container(self, filepath, metadata):
        """Check both the filename extension and FFprobe's container format."""
        format_info = metadata.get('format') or {}

        format_names = {
            name.strip().lower()
            for name in (format_info.get('format_name') or '').split(',')
        }

        return (
            filepath.suffix.lower() == '.mp4'
            and 'mp4' in format_names
        )

    def _same_file(self, first, second):
        """Safely determine whether two existing paths refer to the same file."""
        try:
            return first.samefile(second)
        except OSError:
            return first.resolve() == second.resolve()

    def _remove_temp_file(self, filepath):
        """Remove a temporary output without masking the original error."""
        try:
            if filepath.exists():
                filepath.unlink()
        except OSError as error:
            self.to_screen(
                f'WARNING: Unable to remove temporary file {filepath}: {error}'
            )

    def _validate_output(
        self,
        filepath,
        require_video=False,
        require_audio=False,
    ):
        """Verify the generated MP4 before replacing or removing the source."""
        if not filepath.is_file():
            return False, 'Output file does not exist'

        try:
            if filepath.stat().st_size <= 0:
                return False, 'Output file is empty'
        except OSError as error:
            return False, f'Unable to inspect output file: {error}'

        streams, metadata = self._probe_streams(filepath)

        format_info = metadata.get('format') or {}

        format_names = {
            name.strip().lower()
            for name in (format_info.get('format_name') or '').split(',')
        }

        if 'mp4' not in format_names:
            return False, 'Output container is not MP4'

        video_streams = [
            stream for stream in streams
            if (stream.get('codec_type') or '').lower() == 'video'
            and not self._is_attached_picture(stream)
        ]

        audio_streams = [
            stream for stream in streams
            if (stream.get('codec_type') or '').lower() == 'audio'
        ]

        if require_video and not video_streams:
            return False, 'Expected video stream is missing from output'

        if require_audio and not audio_streams:
            return False, 'Expected audio stream is missing from output'

        if not video_streams and not audio_streams:
            return False, 'No ordinary video or audio streams found'

        for stream in video_streams:
            if not self._is_h264(stream):
                return False, (
                    f'Video stream {stream.get("index")} does not meet '
                    'H.264 High / Level 3.1 or lower / yuv420p '
                    '/ maximum 1280x720 requirements'
                )

        for stream in audio_streams:
            if not self._is_aac(stream):
                return False, (
                    f'Audio stream {stream.get("index")} does not meet '
                    'AAC-LC stereo / 48 kHz requirements'
                )

        return True, None

    def _build_ffmpeg_options(self, streams):
        """Build explicit mappings while retaining the input's global stream order.

        Returns:
            (options, mapped_stream_count)
        """
        options = []

        video_outputs = []
        audio_outputs = []
        subtitle_outputs = []

        attached_picture_found = False

        streams = sorted(
            streams,
            key=lambda stream: stream.get('index', 0),
        )

        for stream in streams:
            stream_type = (stream.get('codec_type') or '').lower()
            stream_index = stream.get('index')

            if stream_index is None:
                continue

            if stream_type == 'video':

                if self._is_attached_picture(stream):
                    codec_name, _ = self._stream_codec(stream)

                    if codec_name not in self.ATTACHED_PICTURE_CODECS:
                        self.to_screen(
                            f'Skipping unsupported attached-picture stream '
                            f'{stream_index} ({codec_name or "unknown"})'
                        )
                        continue

                    if attached_picture_found:
                        self.to_screen(
                            'Skipping additional embedded thumbnail stream '
                            f'{stream_index}'
                        )
                        continue

                    attached_picture_found = True

                    video_outputs.append({
                        'input_index': stream_index,
                        'codec': 'copy',
                        'attached_pic': True,
                    })

                    continue

                video_outputs.append({
                    'input_index': stream_index,
                    'codec': (
                        'copy'
                        if self._is_h264(stream)
                        else 'libx264'
                    ),
                    'attached_pic': False,
                })

            elif stream_type == 'audio':

                audio_outputs.append({
                    'input_index': stream_index,
                    'codec': (
                        'copy'
                        if self._is_aac(stream)
                        else 'aac'
                    ),
                })

            elif stream_type == 'subtitle':

                if self._subtitle_can_be_embedded(stream):
                    codec_name, _ = self._stream_codec(stream)

                    subtitle_outputs.append({
                        'input_index': stream_index,
                        'codec': (
                            'copy'
                            if codec_name == 'mov_text'
                            else 'mov_text'
                        ),
                    })

                else:
                    codec_name, codec_tag = self._stream_codec(stream)

                    self.to_screen(
                        'Skipping unsupported subtitle stream '
                        f'{stream_index} '
                        f'({codec_name or codec_tag or "unknown"})'
                    )

            elif stream_type == 'attachment':

                filename = (
                    stream.get('tags', {}).get('filename')
                    or stream.get('id')
                    or 'unknown'
                )

                self.to_screen(
                    f'Skipping attachment stream {stream_index} ({filename}); '
                    'MP4 does not support Matroska-style attachments'
                )

            elif stream_type == 'data':

                self.to_screen(
                    f'Skipping data stream {stream_index}; '
                    'it is not part of the MP4 compatibility target'
                )

        # Combine all mapped stream types and sort by original input index.
        output_streams = (
            [('video', item) for item in video_outputs]
            + [('audio', item) for item in audio_outputs]
            + [('subtitle', item) for item in subtitle_outputs]
        )

        output_streams.sort(
            key=lambda entry: entry[1]['input_index']
        )

        # Explicit stream mapping in original global stream order.
        for _, item in output_streams:
            options += [
                '-map',
                f'0:{item["input_index"]}',
            ]

        # FFmpeg's v/a/s specifiers use output indexes within each stream type.
        video_index = 0
        audio_index = 0
        subtitle_index = 0

        for stream_type, item in output_streams:

            if stream_type == 'video':
                codec = item['codec']

                options += [
                    f'-c:v:{video_index}',
                    codec,
                ]

                if codec == 'libx264':
                    options += [
                        f'-profile:v:{video_index}',
                        'high',

                        f'-level:v:{video_index}',
                        '3.1',

                        f'-pix_fmt:v:{video_index}',
                        'yuv420p',

                        f'-tag:v:{video_index}',
                        'avc1',

                        f'-filter:v:{video_index}',
                        "scale=w='min(1280,iw)':h='min(720,ih)':"
                        "force_original_aspect_ratio=decrease:"
                        "force_divisible_by=2,setsar=1",
                    ]

                    if self.preset:
                        options += [
                            f'-preset:v:{video_index}',
                            self.preset,
                        ]

                if item['attached_pic']:
                    options += [
                        f'-disposition:v:{video_index}',
                        'attached_pic',
                    ]

                video_index += 1

            elif stream_type == 'audio':
                codec = item['codec']

                if codec == 'aac':
                    options += [
                        f'-c:a:{audio_index}',
                        'aac',

                        f'-profile:a:{audio_index}',
                        'aac_low',

                        f'-ac:a:{audio_index}',
                        '2',

                        f'-ar:a:{audio_index}',
                        '48000',

                        f'-b:a:{audio_index}',
                        '128k',
                    ]

                else:
                    options += [
                        f'-c:a:{audio_index}',
                        codec,
                    ]

                audio_index += 1

            elif stream_type == 'subtitle':

                options += [
                    f'-c:s:{subtitle_index}',
                    item['codec'],
                ]

                subtitle_index += 1

        # Explicit metadata/chapter mapping and MP4 playback optimization.
        options += [
            '-map_metadata',
            '0',

            '-map_chapters',
            '0',

            '-dn',
            '-ignore_unknown',

            '-movflags',
            '+faststart',

            '-f',
            'mp4',
        ]

        return options, len(output_streams)

    def run(self, info):
        filepath = Path(info['filepath'])

        if not filepath.is_file():
            self.report_error(
                f'{filepath} does not exist or is not a regular file!'
            )
            return [], info

        # Probe the real file rather than relying on yt-dlp's summary codec fields.
        try:
            streams, metadata = self._probe_streams(filepath)

        except Exception as error:
            self.report_error(
                f'Unable to probe {filepath}: {error}'
            )
            return [], info

        video_streams = [
            stream for stream in streams
            if (stream.get('codec_type') or '').lower() == 'video'
            and not self._is_attached_picture(stream)
        ]

        audio_streams = [
            stream for stream in streams
            if (stream.get('codec_type') or '').lower() == 'audio'
        ]

        if not video_streams and not audio_streams:
            self.to_screen(
                f'Not converting {filepath}; '
                'no ordinary media streams found'
            )
            return [], info

        video_reencode = any(
            not self._is_h264(stream)
            for stream in video_streams
        )

        audio_reencode = any(
            not self._is_aac(stream)
            for stream in audio_streams
        )

        container_compatible = self._is_mp4_container(
            filepath,
            metadata,
        )

        if (
            not video_reencode
            and not audio_reencode
            and container_compatible
        ):
            self.to_screen(
                f'Not converting {filepath}; '
                'already meets MP4 compatibility target'
            )

            info['filepath'] = str(filepath)
            info['ext'] = 'mp4'

            return [], info

        final_filepath = filepath.with_suffix('.mp4')

        same_as_source = (
            final_filepath.exists()
            and self._same_file(filepath, final_filepath)
        )

        # Never overwrite a different existing destination file.
        if final_filepath.exists() and not same_as_source:
            self.report_error(
                f'{final_filepath} already exists'
            )
            return [], info

        # Use a unique temporary filename to avoid collisions with other runs.
        new_filepath = filepath.with_name(
            f'{filepath.stem}.{uuid4().hex}.compatible.mp4'
        )

        options, mapped_stream_count = self._build_ffmpeg_options(
            streams
        )

        if not mapped_stream_count:
            self.report_error(
                f'No streams that can be placed into MP4 were found '
                f'in {filepath}'
            )
            return [], info

        video_actions = [
            (
                'copy'
                if self._is_h264(stream)
                else 'H.264 High / Level 3.1'
            )
            for stream in video_streams
        ]

        audio_actions = [
            (
                'copy'
                if self._is_aac(stream)
                else 'AAC-LC stereo'
            )
            for stream in audio_streams
        ]

        self.to_screen(
            f'Processing {filepath} -> {final_filepath} '
            f'(video: {", ".join(video_actions) or "none"}; '
            f'audio: {", ".join(audio_actions) or "none"})'
        )

        try:
            self.run_ffmpeg(
                str(filepath),
                str(new_filepath),
                options,
            )

        except Exception as error:
            self.report_error(
                f'FFmpeg failed: {error}'
            )

            self._remove_temp_file(new_filepath)
            return [], info

        # Verify the completed output before replacing or removing the source.
        try:
            output_valid, validation_error = self._validate_output(
                new_filepath,
                require_video=bool(video_streams),
                require_audio=bool(audio_streams),
            )

        except Exception as error:
            output_valid = False
            validation_error = str(error)

        if not output_valid:
            self.report_error(
                f'Output verification failed: {validation_error}'
            )

            self._remove_temp_file(new_filepath)
            return [], info

        # Re-check the destination in case another process created it meanwhile.
        if final_filepath.exists():
            same_as_source = self._same_file(
                filepath,
                final_filepath,
            )

            if not same_as_source:
                self.report_error(
                    f'{final_filepath} already exists; original was kept'
                )

                self._remove_temp_file(new_filepath)
                return [], info

        try:
            # If source is already the final MP4 path, this atomically replaces it.
            new_filepath.replace(final_filepath)

        except OSError as error:
            self.report_error(
                f'Unable to move {new_filepath} to {final_filepath}: {error}'
            )

            self._remove_temp_file(new_filepath)
            return [], info

        # For MKV/WEBM/etc., remove the source only after final MP4 is in place.
        if not same_as_source:
            try:
                filepath.unlink()

            except OSError as error:
                self.to_screen(
                    f'WARNING: Converted file is saved at {final_filepath}, '
                    f'but original file could not be removed: {error}'
                )

        # Later yt-dlp postprocessors must receive the updated file path/extension.
        info['filepath'] = str(final_filepath)
        info['ext'] = 'mp4'

        return [], info
