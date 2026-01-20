import os
import chainlit as cl
from llama_index.core import Settings
from llama_index.llms.deepseek import DeepSeek
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.query_engine.retriever_query_engine import RetrieverQueryEngine
from llama_index.core.callbacks import CallbackManager
from llama_index.llms.openai import OpenAI
from core.llm import get_route_from_llm, load_or_create_index
from llama_index.core.tools import QueryEngineTool, FunctionTool
from llama_index.core.agent.workflow import FunctionAgent,AgentWorkflow
from llama_index.core.agent.workflow import (
    AgentStream, 
    AgentOutput, 
    ToolCall, 
    ToolCallResult
)
from llama_index.core.llms import ChatMessage, MessageRole

## 导入提示词
with open('core/knowledge/prompts/router.txt', 'r') as file:
    router_prompt = file.read()
with open('core/knowledge/prompts/Design_agent.txt', 'r') as file:
    design_prompt = file.read()
## 设置router
api_key = "sk-8vNolXB1VbWvWKCp6aB1026791D344Aa8a377b31A77d7e1b"
api_url = "https://aihubmix.com/v1"
router = OpenAI(model="qwen3-1.7b", api_key=api_key, api_base=api_url, system_prompt=router_prompt)
# QA_model = OpenAI(model="qwen3-1.7b", api_key=api_key, api_base=api_url)
## 设置Design LLM
DeepSeek = DeepSeek(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)
## 设置embedding model
bge_small_zh = HuggingFaceEmbedding(
    model_name="/home/wudiudiu/project/my-pe-gpt/models/bge-small-zh-1.5",
)
## 设置全局参数，RAG_tool和funcagent both use
Settings.llm = DeepSeek
Settings.embed_model = bge_small_zh

# 设定工具列表
index = load_or_create_index()
query_engine = index.as_query_engine(streaming=True, similarity_top_k=3)
RAG_tool = QueryEngineTool.from_defaults(
    query_engine, name="knowledge_base", description="包含电力电子教科书和元件手册。当用户询问计算公式、参数选取原则或理论依据时，**必须**优先调用此工具查询，严禁凭空编造公式"
)
def simulation_fun(paramter):
    """
    Run PLECS simulation with given parameters
    """
simulation_tool = FunctionTool.from_defaults(simulation_fun, name='run_plecs_simulation', description="用于执行Buck电路的仿真。只有在收集完所有必要参数(Vin, Vout, Pout)后才能调用。")  

@cl.on_chat_start
async def start():
    Settings.callback_manager=CallbackManager([cl.LlamaIndexCallbackHandler()])
    agent = FunctionAgent(
            name="PE_Agent",
            description="电力电子仿真助手",
            system_prompt=design_prompt, # 你的提示词
            tools=[RAG_tool, simulation_tool],
        )
    # workflow = AgentWorkflow(agents=[agent])
    cl.user_session.set("agent", agent)
    # 初始化一个空的session变量用于存储聊天历史
    cl.user_session.set("chat_history", [])

    await cl.Message(
        author="Assistant", 
        content="你好！我是电力电子仿真专家。请告诉我你想设计什么电路？"
    ).send()


@cl.on_message
async def main(message: cl.Message):
    agent = cl.user_session.get("agent") # type: RetrieverQueryEngine
    history = cl.user_session.get("chat_history")

    msg = cl.Message(content="", author="Assistant")

    # res = await cl.make_async(agent.run)(message.content)
    handler = agent.run(user_msg=message.content, chat_history=history)

    final_response_text = ""

    async for event in handler.stream_events():
        
        # --- 情况 A: LLM 正在吐字 (流式输出) ---
        if isinstance(event, AgentStream):
            # event.delta 包含了最新生成的字符
            await msg.stream_token(event.delta)

        # --- 情况 B: 工具调用 (显示"正在思考/调用工具") ---
        elif isinstance(event, ToolCall):
            # 可选：在界面上显示 Agent 正在调用什么工具
            # 这里的 tool_kwargs 通常是 JSON 字符串，可以解析一下显示
            step = cl.Step(name=event.tool_name, type="tool")
            step.input = event.tool_kwargs
            await step.send()
            # 将 step 存入 session 或 dict 方便闭合，这里为了简化省略闭合逻辑

        # --- 情况 C: 工具返回结果 ---
        elif isinstance(event, ToolCallResult):
            # 可选：显示工具返回了什么
            # step.output = event.tool_output
            # await step.update()
            pass

        # --- 情况 D: 最终完成 ---
        elif isinstance(event, AgentOutput):
            # 工作流结束，response 包含完整回复
            if event.response and hasattr(event.response, "content"):
                final_response_text = event.response.content
            else:
                print("Warning: No response found in AgentOutput event.")

    await msg.send()

    history.append(ChatMessage(role=MessageRole.USER, content=message.content))
    if final_response_text:
        history.append(ChatMessage(role=MessageRole.ASSISTANT, content=final_response_text))
    
    for mes in history:
        print(f"{mes.role}: {mes.content}\n")
    
    cl.user_session.set("chat_history", history)