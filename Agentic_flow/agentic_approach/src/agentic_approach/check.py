from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

llm = AzureChatOpenAI(
    openai_api_version="2024-03-01-preview",
    azure_deployment=os.getenv("LLM_MODEL_NAME"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_API_ENDPOINT"),
    temperature=0
)

try:
    result = llm.invoke("Say hello from Azure OpenAI!")
    print("✅ LLM Response:", result)
except Exception as e:
    print("❌ LLM Test Failed:", e)
