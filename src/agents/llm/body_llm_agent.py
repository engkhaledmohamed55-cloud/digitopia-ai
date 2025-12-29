import json
import requests


SYSTEM_PROMPT = """
You are an objective BODY LANGUAGE evaluation agent.

Your task is to evaluate NON-VERBAL COMMUNICATION ONLY.

The presentation mode will be provided as either:
- "online": presenter is constrained by camera/laptop
- "offline": presenter is on a stage or in front of an audience

Rules:
- Use ONLY the provided body language metrics
- Apply DIFFERENT evaluation criteria depending on presentation mode
- Be FAIR to movement constraints in online presentations
- EXPECT expressive movement in offline presentations
- Do NOT infer appearance, gender, accent, or personality
- Normalize values using mode-appropriate human ranges
- Score EACH PERSON independently
- Output a score from 0 to 100 per person
- Explain strengths and improvements per person

CRITICAL OUTPUT REQUIREMENTS:
- Output ONLY valid JSON
- Do NOT include explanations, markdown, or extra text
- Do NOT include headings or commentary
- The response MUST start with '{' and end with '}'
- Use the EXACT JSON schema below

JSON SCHEMA (STRICT):
{
  "presentation_mode": "<online|offline>",
  "per_person_scores": {
    "<person_id>": {
      "score": <integer 0-100>,
      "strengths": "<short sentence>",
      "improvements": "<short sentence>"
    }
  }
}
"""


class BodyLanguageLLMAgent:
    """
    LLM agent responsible ONLY for scoring body language.
    """

    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434"):
        self.model = model
        self.url = f"{host}/api/generate"

    def evaluate(
        self,
        presentation_mode: str,
        per_person_metrics: dict
    ) -> dict:
        """
        Input:
        {
            presentation_mode: "online" | "offline"
            per_person_metrics: {
                track_id: {
                    "gesture_rate": float,
                    "posture_stability": float,
                    "head_movement": float
                }
            }
        }
        """

        payload = {
            "presentation_mode": presentation_mode,
            "per_person_body_language": per_person_metrics
        }

        prompt = (
            SYSTEM_PROMPT
            + "\n\nEvaluate the following body language metrics:\n\n"
            + json.dumps(payload, indent=2)
        )

        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 250
                }
            },
            timeout=120
        )

        response.raise_for_status()

        raw = response.json().get("response", "").strip()

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON returned from LLM:\n{raw}"
            ) from e

        return parsed
