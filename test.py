# from ultralytics import YOLO

# model = YOLO("yolo11m-pose.pt")

# model.track(
#     source="data/raw/videos/offline/3 person 30sec.mp4",
#     show=True,
#     persist=False
# )
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from scenedetect.video_splitter import split_video_ffmpeg
from pathlib import Path


def split_video_into_scenes(
    video_path: str,
    output_dir: str,
    threshold: float = 27.0
):
    """
    Splits a video into scenes using content-based detection.

    Each scene will be saved as a separate video file.
    """

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_manager = VideoManager([str(video_path)])
    scene_manager = SceneManager()

    # ContentDetector detects hard cuts
    scene_manager.add_detector(ContentDetector(threshold=threshold))

    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)

    scene_list = scene_manager.get_scene_list()

    if not scene_list:
        print("⚠️ No scenes detected.")
        return []

    print(f"🎬 Detected {len(scene_list)} scenes")

    # Split video into scene clips
    split_video_ffmpeg(
        input_video_path=str(video_path),
        scene_list=scene_list,
        output_dir=str(output_dir),
        output_file_template="$VIDEO_NAME_scene_$SCENE_NUMBER"
    )

    return [
        output_dir / f"{video_path.stem}_scene_{i+1}.mp4"
        for i in range(len(scene_list))
    ]


if __name__ == "__main__":
    clips = split_video_into_scenes(
        video_path="data/raw/videos/offline/3 person 30sec.mp4",
        output_dir="data/processed/scenes"
    )

    for c in clips:
        print("✅ Created:", c)
