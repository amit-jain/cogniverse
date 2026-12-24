# Keyframe Extraction

`KeyframeProcessor` (`libs/runtime/cogniverse_runtime/ingestion/processors/keyframe_processor.py`) saves representative frames of a video as JPEG files, each with a single point-in-time `timestamp`. Audio is transcribed separately.

```mermaid
flowchart LR
    V["<span style='color:#000'><b>Video File</b></span>"] --> KF["<span style='color:#000'><b>KeyframeProcessor</b><br/>fps or histogram mode</span>"]
    V --> AP["<span style='color:#000'><b>AudioProcessor</b><br/>transcription</span>"]
    KF --> KOUT[("<span style='color:#000'><b>Keyframes</b><br/>frame images, timestamps</span>")]
    AP --> AOUT[("<span style='color:#000'><b>Transcript</b><br/>start, end, text</span>")]
    KOUT --> DOC["<span style='color:#000'><b>One document per keyframe</b></span>"]
    AOUT --> DOC

    classDef input fill:#a5d6a7,stroke:#388e3c,color:#000
    classDef process fill:#ce93d8,stroke:#7b1fa2,color:#000
    classDef store fill:#90caf9,stroke:#1565c0,color:#000
    class V input
    class KF,AP,DOC process
    class KOUT,AOUT store
```

## Extraction Modes

The mode follows the `fps` setting.

| Mode | Selected when | Frames kept |
|---|---|---|
| `fps` | `fps` is set | Every `int(video_fps / fps)`-th frame; every frame when the video's rate is not above `fps` |
| `histogram` | `fps` is unset | The first frame, then each frame whose 8x8x8 colour-histogram correlation with the previous frame is below `threshold` |

Both modes stop after `max_frames` keyframes.

## Configuration

`KeyframeProcessor(logger, threshold=0.999, max_frames=3000, fps=None)`. A backend profile sets these through its segmentation strategy:

```json
{
  "strategies": {
    "segmentation": {
      "class": "FrameSegmentationStrategy",
      "params": { "fps": 0.5, "threshold": 0.999, "max_frames": 3000 }
    }
  }
}
```

`FrameSegmentationStrategy` defaults `fps` to `0.5`, so it extracts in `fps` mode. Among the shipped video profiles only `video_colpali_smol500_mv_frame` uses it; the others segment by time range. The profile's `pipeline_config.extract_keyframes` switches extraction off.

## Output

```python
{
    "video_id": "v_-IMXSEIabMM",
    "keyframes": [
        {
            "frame_number": 900,
            "timestamp": 30.0,
            "filename": "v_-IMXSEIabMM_keyframe_0015.jpg",
            "path": ".../keyframes/v_-IMXSEIabMM/v_-IMXSEIabMM_keyframe_0015.jpg",
            "correlation": 0.987,  # histogram mode only
        }
    ],
    "keyframes_dir": ".../keyframes/v_-IMXSEIabMM",
    "metadata": {...},
}
```

`metadata` records the video path, extraction method and settings, frame count, duration and the keyframe list. Ingestion writes under the profile's output directory, `outputs/processing/profile_<schema_name>/`:

| Path | Content |
|---|---|
| `keyframes/<video_id>/` | Frame images |
| `metadata/<video_id>_keyframes.json` | `metadata` |

Extracted keyframes are cached for re-ingests and, when object storage is configured, uploaded to it.

## In the Search Index

Each keyframe becomes one document with `start_time` set to its `timestamp` and `end_time` one second later. Its transcript is the video's whole transcript.
