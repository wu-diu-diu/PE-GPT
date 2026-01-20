from core.gui.gui import build_gui, init_states,display_history
from llama_index.llms.deepseek import DeepSeek
from core.gui import conversation
from core.llm.llm import openai_init, rag_load
import os
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def main():
    ## 设置模型
    DeepSeek = DeepSeek(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )

    bge_small_zh = HuggingFaceEmbedding(
        model_name="/home/wudiudiu/project/my-pe-gpt/models/bge-small-zh-1.5",
    )
    ## 设置全局参数
    Settings.llm = DeepSeek
    Settings.embed_model = bge_small_zh
    build_gui()

    temperature, chunk_size, top_k = 0.1, 1024, 3
    with open('core/knowledge/prompts/prompt.txt', 'r') as file:
        system_prompt = file.read()

    docs_path = "/home/wudiudiu/project/my-pe-gpt/core/knowledge/kb"
    index0 = rag_load(docs_path, bge_small_zh, temperature=temperature, 
                       chunk_size=chunk_size)
    chat_engine = index0.as_chat_engine(
        chat_mode="context",
        similarity_top_k=top_k,
        llm=DeepSeek
    )
    # define electrical variables that might be used 
    
    # initialize st.session_state
    initial_values = {key:None for key in ['M', 'Uin', 'Uo', 'P', 
                                           'fs', 'vp', 'vs', 'iL']}
    init_states(initial_values)
    display_history()


if __name__ == "__main__":
    main()
