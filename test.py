from llama_index.llms.deepseek import DeepSeek
from llama_index.core.llms import ChatMessage
import os

llm = DeepSeek(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

resp = llm.chat([
    ChatMessage(role="user", content="你好")
])

print(resp.message.content)