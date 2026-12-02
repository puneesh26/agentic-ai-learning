from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

llm = ChatNVIDIA(
model="nvidia/nemotron-3.5-lightning-30b-a3b"
)

response = llm.invoke(
"Explain Agentic AI in one simple line"
)

print(response.content)