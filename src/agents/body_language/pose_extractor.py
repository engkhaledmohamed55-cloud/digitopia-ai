from ultralytics import YOLO


class PoseExtractor:
    """
    YOLO Pose + Tracking extractor.
    Track ID = Person ID (single source of truth)
    """

    def __init__(self, model_path: str = "yolo11m-pose.pt"):
        self.model = YOLO(model_path)

    def extract(self, video_path: str, show: bool = False):
        """
        Returns YOLO tracking results (generator).
        """
        return self.model.track(
            source=video_path,
            stream=True,
            persist=False,
            show=show
        )
