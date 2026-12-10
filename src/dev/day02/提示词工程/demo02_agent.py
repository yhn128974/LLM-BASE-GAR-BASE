import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

load_dotenv()


model = ChatGoogleGenerativeAI(
    model=os.getenv("MODEL_NAME_GEMINI"),
    api_key=os.getenv("API_KEY_GEMINI"),
)


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in shang hai?"}]}
)
print(result["messages"][-1].content_blocks)
