import os
import sys

from dotenv import load_dotenv
from sarvamai import SarvamAI


def main() -> None:
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        print("Error: SARVAM_API_KEY is missing or empty in .env.", file=sys.stderr)
        sys.exit(1)

    client = SarvamAI(api_subscription_key=api_key)

    response = client.chat.completions(
        model="sarvam-105b-conversations",
        messages=[
            {
                "role": "system",
                "content": "You are a concise, helpful reading companion for grantha-ai.",
            },
            {
                "role": "user",
                "content": "Give one short sentence on why active recall helps people remember books better.",
            },
        ],
        max_tokens=120,
    )

    reply = response.choices[0].message.content
    print("Sarvam API reply:")
    print(reply)


if __name__ == "__main__":
    main()
