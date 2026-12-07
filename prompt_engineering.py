
import os
import json
from google import genai

# Connect to Gemini
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

MODEL = "gemini-2.5-flash"


def ask_ai(prompt):
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )
    return response.text


# ---------------------------------
# 1. ZERO-SHOT PROMPTING
# ---------------------------------

print("\n1. ZERO-SHOT PROMPTING")

zero_prompt = """
Classify this review as Positive, Negative or Neutral.

Review: The mobile has excellent battery life,
but the camera quality is poor.

Return only the sentiment.
"""

zero_output = ask_ai(zero_prompt)

print("Prompt:", zero_prompt)
print("Output:", zero_output)


# ---------------------------------
# 2. FEW-SHOT PROMPTING
# ---------------------------------

print("\n2. FEW-SHOT PROMPTING")

few_prompt = """
Classify customer reviews as Positive, Negative or Neutral.

Example 1:
Review: I love this product.
Sentiment: Positive

Example 2:
Review: The service was terrible.
Sentiment: Negative

Example 3:
Review: The package arrived yesterday.
Sentiment: Neutral

Example 4:
Review: Excellent quality.
Sentiment: Positive

Now classify:

Review: The mobile has excellent battery life,
but the camera quality is poor.

Return only the sentiment.
"""

few_output = ask_ai(few_prompt)

print("Prompt:", few_prompt)
print("Output:", few_output)


# ---------------------------------
# 3. CHAIN-OF-THOUGHT PROMPTING
# ---------------------------------

print("\n3. CHAIN-OF-THOUGHT PROMPTING")

math_problem = """
A shopkeeper buys 5 notebooks for Rs.40 each.
He sells each notebook for Rs.55.

Calculate the total profit.
Give only the final answer.
"""

direct_output = ask_ai(math_problem)

print("\nDirect Prompt Output:")
print(direct_output)


step_prompt = """
A shopkeeper buys 5 notebooks for Rs.40 each.
He sells each notebook for Rs.55.

Show the calculation steps:
1. Calculate total cost.
2. Calculate total selling price.
3. Calculate profit.

Give a brief explanation.
"""

step_output = ask_ai(step_prompt)

print("\nStep-by-Step Prompt Output:")
print(step_output)


# ---------------------------------
# 4. STRUCTURED JSON OUTPUT
# ---------------------------------

print("\n4. STRUCTURED JSON OUTPUT")

test_inputs = [
    "Priya ordered a laptop on 10 December 2026 for Rs.45000.",
    "Rahul purchased books on 11 December 2026 for Rs.1200.",
    "Anitha ordered a mobile phone on 12 December 2026 for Rs.18000.",
    "Karthik purchased a keyboard on 13 December 2026 for Rs.2500.",
    "Meena ordered a tablet on 14 December 2026 for Rs.22000."
]

schema = {
    "type": "OBJECT",
    "properties": {
        "name": {"type": "STRING", "nullable": True},
        "date": {"type": "STRING", "nullable": True},
        "amount": {"type": "NUMBER", "nullable": True}
    },
    "required": ["name", "date", "amount"],
    "propertyOrdering": ["name", "date", "amount"]
}

success = 0

for i, text in enumerate(test_inputs, 1):

    print("\nTest", i)
    print("Input:", text)

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=(
                "Extract name, date and amount from this text: "
                + text
            ),
            config={
                "response_mime_type": "application/json",
                "response_schema": schema
            }
        )

        output = response.text
        data = json.loads(output)

        # Check JSON fields
        if (
            set(data.keys()) == {"name", "date", "amount"}
            and isinstance(data["name"], str)
            and isinstance(data["date"], str)
            and isinstance(data["amount"], (int, float))
        ):
            success += 1
            print("Output:", json.dumps(data, indent=4))
            print("Status: SUCCESS")
        else:
            print("Output:", output)
            print("Status: INVALID SCHEMA")

    except Exception as e:
        print("Status: FAILED")
        print("Error:", e)


# ---------------------------------
# 5. FINAL RESULT
# ---------------------------------

print("\nFINAL RESULTS")

print("Structured JSON Tests:", 5)
print("Successful Tests:", success)
print("Failed Tests:", 5 - success)

print("Success Rate:", (success / 5) * 100, "%")
