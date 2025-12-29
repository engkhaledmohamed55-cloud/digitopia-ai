from src.agents.body_language.pose_extractor import PoseExtractor
from src.agents.body_language.body_metrics import compute_body_language_metrics


class BodyLanguageAgent:
    """
    Body Language Agent
    - Uses YOLO Pose + Tracking
    - Computes per-person body language metrics
    - Person ID = YOLO track ID
    """

    def __init__(self, show: bool = False, model_path: str = "yolo11m-pose.pt"):
        self.pose_extractor = PoseExtractor(model_path=model_path)
        self.show = show

    def evaluate(self, video_path: str) -> dict:
        """
        Input:
            video_path: str

        Output:
            {
                "agent": "body_language",
                "per_person": {track_id: metrics},
                "team_summary": {...}
            }
        """

        yolo_results = self.pose_extractor.extract(
            video_path=video_path,
            show=self.show
        )

        metrics = compute_body_language_metrics(yolo_results)

        return {
            "agent": "body_language",
            "per_person": metrics["per_person"],
            "team_summary": metrics["team_summary"]
        }
