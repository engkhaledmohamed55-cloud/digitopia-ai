from src.agents.body_language.body_language_agent import BodyLanguageAgent
from src.agents.llm.body_llm_agent import BodyLanguageLLMAgent


class PresentationPipeline:
    """
    Orchestrates all agents for a presentation evaluation.
    """

    def __init__(self):
        # Vision / Metrics agents
        self.body_language_agent = BodyLanguageAgent(show=False)

        # LLM agents
        self.body_llm_agent = BodyLanguageLLMAgent()

    def run(
        self,
        video_path: str,
        presentation_mode: str
    ) -> dict:
        """
        Input:
            video_path: str
            presentation_mode: "online" | "offline"

        Output:
            Dict ready for DB + frontend
        """

        # -----------------------------
        # 1️⃣ Body Language Metrics
        # -----------------------------
        body_metrics = self.body_language_agent.evaluate(video_path)

        # -----------------------------
        # 2️⃣ Remap YOLO IDs → local segment IDs
        # -----------------------------
        raw_metrics = body_metrics["per_person"]

        per_segment_metrics = {
            str(i): metrics
            for i, metrics in enumerate(raw_metrics.values(), start=1)
        }

        body_llm_result = self.body_llm_agent.evaluate(
            presentation_mode=presentation_mode,
            per_person_metrics=per_segment_metrics
        )


        # -----------------------------
        # 3️⃣ Final structured output
        # -----------------------------
        return {
            "video_path": video_path,
            "presentation_mode": presentation_mode,
            "agents": {
                "body_language": body_metrics
            },
            "llm_results": {
                "body_language": body_llm_result
            }
        }
