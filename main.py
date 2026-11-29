
from groq import Groq

from tone_engine.config import Config


def main():
    Config.validate()

    # Get the song name from the user
    song = input("Enter the song name: ").strip()

    # Get the artist name from the user
    artist = input("Enter the artist name: ").strip()

    if not song or not artist:
        print("Song and artist names are required.")
        return

    # Construct the prompt for the Groq API
    prompt = (
        f"Describe the guitar tone of '{song}' by '{artist}'. "
        "Explain its gain, tonal characteristics, "
        "and notable guitar effects. "
        "Do not invent original equipment or settings."
    )

    client = Groq(
        api_key=Config.GROQ_API_KEY
    )

    response = client.chat.completions.create(
        model=Config.GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are AmpCraft, a guitar "
                    "tone intelligence assistant."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
