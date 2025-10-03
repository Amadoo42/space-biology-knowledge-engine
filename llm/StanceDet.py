import cohere
import os
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()

api_key = os.getenv("CO_API_KEY")

co = cohere.Client(api_key)

def stance_detection(paragraph1: str, paragraph2: str) -> dict:
    """
    Detects stance of paragraph2 with respect to paragraph1.
    Returns a dictionary with stance label and explanation.
    """
    prompt = f"""
    You are a research assistant.
    Determine the stance of Paragraph 2 with respect to Paragraph 1.
    Only classify as one of: "agree", "disagree", or "neutral".
    Then explain briefly why.

    Paragraph 1: {paragraph1}

    Paragraph 2: {paragraph2}
    """

    resp = co.chat(
        model="command-r-08-2024",
        message=prompt,
        temperature=0.2,
    )

    return {
        "stance": resp.text.split("\n")[0].strip(),   # first line as stance
        "explanation": resp.text.strip()
    }

# Example usage
p1 = "NASA’s research shows microgravity causes muscle and bone loss in astronauts."
p2 = "Some scientists believe exercise prevents significant bone loss in long missions."

result = stance_detection(p1, p2)
print(result)
