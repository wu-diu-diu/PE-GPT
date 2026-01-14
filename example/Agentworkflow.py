
from tavily import AsyncTavilyClient
from llama_index.llms.deepseek import DeepSeek
import os
from llama_index.core.agent.workflow import FunctionAgent
import streamlit as st
import asyncio
from llama_index.core.llms import ChatMessage, MessageRole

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
    if prompt := st.chat_input("Your request:"): 
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            placeholder = st.empty()
        
            try:
                result = asyncio.run(run_agent(model, prompt))
            except RuntimeError:
                # 兼容已有 event loop 的情况
                loop = asyncio.get_event_loop()
                result = loop.run_until_complete(run_agent(prompt))

            placeholder.markdown(result)

async def search_web(query: str) -> str:
    """Useful for using the web to answer questions."""
    client = AsyncTavilyClient(api_key=os.getenv('TAVILY_API_KEY'))
    return str(await client.search(query))

async def run_agent(model, usr_msg: str) -> str:


    agent = FunctionAgent(
        tools=[search_web],
        llm=model,
        system_prompt="You are a helpful assistant that can search the web for information.",
    )

    
    response = await agent.run(user_msg=usr_msg)
    return str(response)

def main():

    build_func_gui()

    # Initialize the LLM model
    llm_model = DeepSeek(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )

    # Start the conversation interface
    conversation_agent(llm_model)

if __name__ == "__main__":
    main()