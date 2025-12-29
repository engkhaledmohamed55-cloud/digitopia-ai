from fastapi import APIRouter, Form
from pathlib import Path

from src.pipeline.presentation_pipeline import PresentationPipeline
from src.db.mongo import save_result, collection

router = APIRouter()

BASE_VIDEO_PATH = Path("data/raw/videos")


@router.post("/analyze")
async def analyze_presentations(mode: str = Form(...)):
    """
    Analyze all videos in the selected mode folder.
    """
    pipeline = PresentationPipeline()
    results = []

    modes = ["online", "offline"] if mode == "both" else [mode]

    for m in modes:
        folder = BASE_VIDEO_PATH / m
        if not folder.exists():
            continue

        for video_path in folder.glob("*.mp4"):
            print(f"▶ Processing {video_path}")

            result = pipeline.run(
                video_path=str(video_path),
                presentation_mode=m
            )

            save_result(result)
            results.append(result)

    return {
        "analyzed_mode": mode,
        "videos_analyzed": len(results),
        "results": results
    }


@router.get("/results")
async def get_results():
    docs = list(collection.find().sort("created_at", -1))

    for d in docs:
        d["_id"] = str(d["_id"])

    return {
        "count": len(docs),
        "results": docs
    }
