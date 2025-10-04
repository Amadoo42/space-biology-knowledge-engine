import cohere
import os
import json
import re

co = cohere.Client("ZR0dkSOlhzd3HrfK9Av9sMSZL5HvaYPnsc6GRqRC")

def extract_from_paper(paper_json):
    prompt = f"""
You are an expert research analyst. Given the paper JSON below, extract a strict JSON object that follows this schema:
{{"paper_id","key_findings","impacts","limitations_or_unknowns","knowledge_gaps",
 "research_questions","suggested_experiments_or_methods","data_needed","priority_score"}}
Return ONLY the JSON. Use short bullet items for arrays. Do NOT include ```json or any code fences.

Paper JSON:
{paper_json}
"""
    resp = co.chat(
        model="command-r-08-2024",
        message=prompt,
        temperature=0.2,
        preamble="You are a NASA biosciences research assistant. Always provide concise, factual summaries of publications.",
    )

    text = resp.text.strip()

    # Remove ```json``` code fences if present
    text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

input_dir = "outputs/papers_debug"
output_dir = "outputs/papers_extracted"
os.makedirs(output_dir, exist_ok=True)

# Get JSON files and sort numerically
def numeric_sort(filename):
    # Extract numeric part of filename
    name = os.path.splitext(filename)[0]
    return int(re.findall(r'\d+', name)[0])

json_files = [f for f in os.listdir(input_dir) if f.endswith(".json")]
json_files.sort(key=numeric_sort)  # Sort files like 001, 002, 003

# Process sequentially starting from paper 352
for filename in json_files[351:]:
    input_path = os.path.join(input_dir, filename)
    with open(input_path, "r") as f:
        paper_json = json.load(f)

    extracted_json = extract_from_paper(paper_json)

    merged = paper_json.copy()
    if extracted_json:
        merged.update(extracted_json)
    else:
        # Initialize empty keys if extraction failed
        for key in [
            "key_findings",
            "impacts",
            "limitations_or_unknowns",
            "knowledge_gaps",
            "suggested_experiments_or_methods",
            "research_questions",
            "data_needed",
            "priority_score"
        ]:
            merged[key] = None

    output_path = os.path.join(output_dir, filename)
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"Processed {filename}")
