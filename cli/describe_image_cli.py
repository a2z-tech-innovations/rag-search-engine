import argparse
import base64
import mimetypes

from lib.llm import get_client

VISION_MODEL = "google/gemma-3-27b-it:free"


def main():
    parser = argparse.ArgumentParser(description="Multimodal query rewriting CLI")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--query", required=True, help="Text query to rewrite based on the image")
    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"

    with open(args.image, "rb") as f:
        img = f.read()

    img_b64 = base64.b64encode(img).decode("utf-8")
    data_url = f"data:{mime};base64,{img_b64}"

    system_prompt = """Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary"""

    client = get_client()
    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": system_prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": args.query.strip()},
                ],
            }
        ],
    )

    print(f"Rewritten query: {response.choices[0].message.content.strip()}")
    if response.usage is not None:
        print(f"Total tokens:    {response.usage.total_tokens}")


if __name__ == "__main__":
    main()
