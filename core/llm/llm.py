import streamlit as st
import openai
from llama_index.core import VectorStoreIndex, ServiceContext, SimpleDirectoryReader, \
    StorageContext, load_index_from_storage
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.openai import OpenAI
from llama_index.core.node_parser import SentenceSplitter
import os




def openai_init(openai_model=None, api_key=None, api_url=None):
    """
        initialize OpenAI, including api_key and api_base
    """    
    
    # please use your OpenAI's api key
    openai.api_key = "YOUR_API_KEY" if api_key is None else api_key
    api_base = "https://api.openai.com/v1/" if api_url is None else api_url
    openai.base_url = api_base
    
    # Provide the api key through the provided protal
    client = openai.OpenAI(api_key=openai.api_key, base_url=api_base)
    
    # model selection
    if "openai_model" not in st.session_state:
        st.session_state["openai_model"] = "gpt-4-0125-preview" if openai_model is None else openai_model
    
    return client

def qwen_init(qwen_model= None, api_key=None, api_url=None):
    # please use your OpenAI's api key
    api_key = os.getenv("DASHSCOPE_API_KEY") if api_key is None else api_key
    api_base = "https://dashscope.aliyuncs.com/compatible-mode/v1" if api_url is None else api_url
    
    # Provide the api key through the provided protal
    client = openai.OpenAI(api_key=api_key, base_url=api_base)
    
    # model selection
    if "qwen_model" not in st.session_state:
        st.session_state["qwen_model"] = "qwen-plus" if qwen_model is None else qwen_model
    
    return client


# Specialized multi-agents to handle different tasks with Retrieval Augmented Generation (RAG)
@st.cache_resource(show_spinner=False)
def rag_load(database_folder, embed_model, 
              temperature=None, chunk_size=None):
    """
        This function is the retrieval-augmented generation (RAG) for LLM
    """
    
    if chunk_size is None: chunk_size = 1024
    if temperature is None: temperature = 0.0
    
    with st.spinner(text="Loading and indexing  docs – hang tight! This should take 1-2 minutes."):
        
        docs = SimpleDirectoryReader(database_folder).load_data()
        node_parser = SentenceSplitter(chunk_size=chunk_size)
        nodes = node_parser.get_nodes_from_documents(docs)
        
        index = VectorStoreIndex(nodes=nodes, embed_model=embed_model, show_progress=True)
        return index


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

def get_route_from_llm(router, system_prompt, user_query, max_retries=3):
    """
    使用LLM路由器获取路由结果（只返回1或2）
    
    Args:
        router: OpenAI客户端实例
        user_query: 用户查询字符串
        max_retries: 最大重试次数
    
    Returns:
        int: 1 或 2
    """
    
    for attempt in range(max_retries):
        try:
            # 使用配置好的system prompt（已从文件读取）
            response = router.chat.completions.create(
                model="qwen3-1.7b",  # 你的模型名称
                messages=[
                    {"role": "system", "content": system_prompt},  # 从文件读取的prompt
                    {"role": "user", "content": user_query}
                ],
                temperature=0.1,  # 低温度确保稳定输出
                max_tokens=10,
                stop=["\n"]  # 遇到换行停止，避免多余输出
            )
            
            result = response.choices[0].message.content.strip()
            
            # 严格的数字提取
            import re
            # 匹配数字1或2
            match = re.search(r'[12]', result)
            
            if match:
                route = int(match.group())
                if route in [1, 2]:
                    return route
                else:
                    continue  # 继续重试
            
            # 如果直接解析失败，使用回退策略
            if attempt < max_retries - 1:
                print(f"重试 {attempt + 1}/{max_retries}: 无法从 '{result}' 解析路由")
                continue
                
        except Exception as e:
            print(f"路由调用失败 (尝试 {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                break
    
    # 所有重试都失败，使用默认或启发式路由
    return _fallback_route(user_query)


def _fallback_route(query):
    """
    备用路由逻辑（当LLM无法返回有效结果时）
    
    Returns:
        int: 1 或 2
    """
    # 基于关键词的简单路由
    query_lower = query.lower()
    
    # 定义路由1的关键词（根据你的业务调整）
    route1_keywords = [
        '代码', '编程', 'python', 'java', 'c++', '算法', 
        '数据结构', 'debug', 'bug', 'error', '技术',
        '实现', '开发', '部署', 'docker', 'kubernetes',
        '数据库', 'sql', 'api', '接口', '系统设计'
    ]
    
    # 定义路由2的关键词
    route2_keywords = [
        '翻译', '写作', '创意', '故事', '诗歌', '文案',
        '解释', '意思', '什么是', '如何理解', '含义',
        '总结', '概述', '描述', '说明', '自然语言',
        '对话', '聊天', '问答', '分析', '解析'
    ]
    
    # 计算关键词匹配
    count1 = sum(1 for kw in route1_keywords if kw in query_lower)
    count2 = sum(1 for kw in route2_keywords if kw in query_lower)
    
    if count1 > count2:
        return 1
    elif count2 > count1:
        return 2
    else:
        return 1  # 默认路由到1


def load_or_create_index(
    persist_dir: str = "/home/wudiudiu/project/my-pe-gpt/storage",
    docs_dir: str = "/home/wudiudiu/project/my-pe-gpt/core/knowledge/kb",
    force_rebuild: bool = False,
    show_progress: bool = True
) -> VectorStoreIndex:
    """
    加载或创建索引
    
    Args:
        persist_dir: 索引保存目录
        docs_dir: 文档目录
        force_rebuild: 是否强制重新构建索引
        show_progress: 是否显示加载进度
    
    Returns:
        VectorStoreIndex: 加载或创建的索引
    """
    # 确保目录存在
    os.makedirs(persist_dir, exist_ok=True)
    os.makedirs(docs_dir, exist_ok=True)
    
    # 检查是否需要强制重建
    if force_rebuild:
        print("强制重建索引...")
        return _create_new_index(docs_dir, persist_dir, show_progress)
    
    # 尝试加载现有索引
    try:
        print(f"尝试从 {persist_dir} 加载索引...")
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        index = load_index_from_storage(storage_context)
        print("索引加载成功!")
        return index
        
    except Exception as e:
        print(f"索引加载失败: {e}")
        print(f"开始从 {docs_dir} 创建新索引...")
        return _create_new_index(docs_dir, persist_dir, show_progress)


def _create_new_index(docs_dir: str, persist_dir: str, show_progress: bool) -> VectorStoreIndex:
    """
    创建新索引的辅助函数
    
    Args:
        docs_dir: 文档目录
        persist_dir: 保存目录
        show_progress: 是否显示进度
    
    Returns:
        VectorStoreIndex: 新创建的索引
    """
    # 加载文档
    documents = SimpleDirectoryReader(
        docs_dir, 
        show_progress=show_progress
    ).load_data()
    
    if not documents:
        raise ValueError(f"文档目录 {docs_dir} 中没有找到文档文件")
    
    print(f"成功加载 {len(documents)} 个文档")
    
    # 创建索引
    index = VectorStoreIndex.from_documents(documents)
    
    # 保存索引
    index.storage_context.persist(persist_dir=persist_dir)
    print(f"索引已保存到 {persist_dir}")
    
    return index




