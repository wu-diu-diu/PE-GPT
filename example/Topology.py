
from tavily import AsyncTavilyClient
from llama_index.llms.deepseek import DeepSeek
import os
from llama_index.core.agent.workflow import FunctionAgent
import streamlit as st
import asyncio
from llama_index.core.llms import ChatMessage, MessageRole
import datetime

def get_msg_history():
    """
        get the message history 
    """
    messages_history = [ChatMessage(role=MessageRole.USER 
                                    if msg["role"] == "user" 
                                    else MessageRole.ASSISTANT, 
                                    content=msg["content"])
                        for msg in st.session_state.messages]
    return messages_history

def printed_msg_history(messages_history):
    """
        打印消息历史记录，调试用
    """
    for msg in messages_history:
        role = "User" if msg.role == MessageRole.USER else "Assistant"
        print(f"{role}: {msg.content}\n")

def build_func_gui():
    """
        创建一个可以调用tavily作为搜索工具的llm gui界面
    """
    # Graphical User Interface
    st.set_page_config(page_title="websearch", page_icon="💎", layout="centered",
                       initial_sidebar_state="auto", menu_items=None)
    st.title("Chat for information")
    st.info( "Hello, I am your smart assistant", icon="🤟")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

def conversation_agent(model):

    # 定义系统提示
    with open("/home/wudiudiu/project/my-pe-gpt/core/knowledge/prompts/Topology.txt", "r") as f:
        system_prompt = f.read()

    if user_prompt := st.chat_input("Your request:"): 
        messages_history = get_msg_history()
        printed_msg_history(messages_history)
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)
        

        with st.chat_message("assistant"):
            placeholder = st.empty()
        
            try:
                result = asyncio.run(run_agent(model, user_prompt, system_prompt, messages_history))
                messages = [{"role": "assistant", "content": result},]
            except RuntimeError:
                # 兼容已有 event loop 的情况
                loop = asyncio.get_event_loop()
                result = loop.run_until_complete(run_agent(user_prompt))

            placeholder.markdown(result)
        
        for msg in messages:
            st.session_state.messages.append(msg) 

async def search_web(query: str) -> str:
    """Useful for using the web to answer questions."""
    client = AsyncTavilyClient(api_key=os.getenv('TAVILY_API_KEY'))
    return str(await client.search(query))

def get_time():
    """获取当前时间，用于生成时间戳等"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


async def run_agent(model, usr_msg: str, system_prompt: str, messages_history:list[ChatMessage]) -> str:

    agent = FunctionAgent(
        tools=[search_web, get_time],
        llm=model,
        system_prompt=system_prompt,
    )

    
    response = await agent.run(user_msg=usr_msg, chat_history=messages_history)
    return str(response)

def main():

    build_func_gui()

    # Initialize the LLM model
    llm = DeepSeek(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )

    # Start the conversation interface
    conversation_agent(llm)

if __name__ == "__main__":
    main()