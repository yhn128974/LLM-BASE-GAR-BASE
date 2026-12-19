import os
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).with_name(".env"))
#
client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
model_name = os.getenv("MODEL_NAME")

if not model_name:
    raise ValueError("Environment variable MODEL_NAME is not set")

completion = client.chat.completions.create(
    model=os.getenv("MODEL_NAME", "qwen3.8-flash"),
    messages=[{"role": "user", "content": "你是谁"}],
)

print(completion.choices[0].message.content)
