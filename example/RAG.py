from llama_index.core import VectorStoreIndex, Settings, SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.deepseek import DeepSeek
import os
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore


## 参数
doc_path = "/home/wudiudiu/project/my-pe-gpt/core/knowledge/kb"
index_path = "/home/wudiudiu/project/my-pe-gpt/vecotor_data"

## 加载文档

documents = SimpleDirectoryReader(doc_path).load_data()
parser = SentenceSplitter()  ## SimpleNodeParser是旧版
nodes = parser.get_nodes_from_documents(documents)

## 模型

embed_model = HuggingFaceEmbedding(
        model_name="/home/wudiudiu/project/my-pe-gpt/models/bge-small-zh-1.5",
    )
llm = DeepSeek(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)
Settings.llm = llm
Settings.embed_model = embed_model

## 创建索引并存储

db = chromadb.PersistentClient(path="/home/wudiudiu/project/my-pe-gpt/vecotor_data")
chroma_collection = db.get_or_create_collection("quickstart")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex(nodes, storage_context=storage_context)

# chat_engine = index.as_chat_engine(
#         chat_mode="context",
#         similarity_top_k=3,
#     )
# response = chat_engine.chat("取能CT的磁芯采用的是什么材料？")
# print(response.response)
query_engine = index.as_query_engine(streaming=True, similarity_top_k=3)
response = query_engine.query("取能CT的磁芯采用的是什么材料？")
print(response)