import os
import app as cl
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.llms.deepseek import DeepSeek
from llama_index.core.tools import FunctionTool
from pydantic import BaseModel, Field
from llama_index.core.query_engine.retriever_query_engine import RetrieverQueryEngine
from llama_index.core.callbacks import CallbackManager
from llama_index.core.service_context import ServiceContext

# ==========================================
# 1. 定义数据结构 (Pydantic)
# 这是让AI“懂”电路参数的关键
# ==========================================
class BuckConverterParams(BaseModel):
    vin: float = Field(..., description="输入电压 (Input Voltage) in Volts")
    vout: float = Field(..., description="目标输出电压 (Target Output Voltage) in Volts")
    pout: float = Field(..., description="额定功率 (Rated Power) in Watts")
    fsw: float = Field(default=100000, description="开关频率 (Switching Frequency) in Hz, 默认为 100k")

# ==========================================
# 2. 定义仿真工具 (Tool) & 人在回路 (HITL)
# ==========================================
async def run_plecs_simulation(
    vin: float, vout: float, pout: float, fsw: float
) -> str:
    """
    当用户确认参数无误后，调用此函数进行PLECS仿真。
    注意：这个函数包含'人在回路'逻辑，会暂停并等待用户点击按钮。
    """
    
    # --- 步骤 A: 向用户展示参数并请求确认 (HITL) ---
    # 我们在这里拦截 AI 的调用，先问人类
    res = await cl.AskActionMessage(
        content=f"⚠️ **仿真请求确认** ⚠️\n\nAI 已准备好参数，请检查：\n"
                f"- **Vin**: {vin} V\n"
                f"- **Vout**: {vout} V\n"
                f"- **Pout**: {pout} W\n"
                f"- **Fsw**: {fsw/1000} kHz\n\n"
                f"是否调用 PLECS 进行仿真？",
        actions=[
            cl.Action(name="confirm", value="ok", label="✅ 确认并仿真"),
            cl.Action(name="cancel", value="fail", label="❌ 修改参数"),
        ],
    ).send()

    # --- 步骤 B: 根据人类反馈执行 ---
    if res and res.get("value") == "ok":
        # TODO: 这里是未来你填入 PLECS XML-RPC 代码的地方
        # ------------------------------------------------
        # import xmlrpc.client
        # server = xmlrpc.client.ServerProxy("http://localhost:1080/RPC2")
        # server.plecs.load("buck_template.plecs")
        # server.plecs.set_params(...)
        # ------------------------------------------------
        
        # 模拟仿真过程
        await cl.Message(content="🔄 正在调用 PLECS 仿真内核...").send()
        import asyncio
        await asyncio.sleep(2) # 假装在跑仿真
        
        # 返回结果给 AI，让 AI 总结给用户
        return (
            "仿真成功完成！\n"
            "结果数据: \n"
            "- 纹波电压: 0.05V\n"
            "- 效率: 94.5%\n"
            "请告诉用户仿真已通过，且波形正常。"
        )
    else:
        return "用户取消了仿真。请询问用户需要修改哪个参数。"

# 将函数转换为 LlamaIndex 工具
simulation_tool = FunctionTool.from_defaults(
    fn=run_plecs_simulation,
    name="run_buck_simulation",
    description="用于执行Buck电路的仿真。只有在收集完所有必要参数(Vin, Vout, Pout)后才能调用。",
)

# ==========================================
# 3. Chainlit 生命周期管理
# ==========================================
@cl.on_chat_start
async def start():
    # llm = OpenAI(model="gpt-4o", temperature=0)
    llm = DeepSeek(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )

    # 2. 初始化 Agent
    # 使用 FunctionCallingAgent 是因为它在参数提取上最精准
    agent = FunctionAgent(
        tools=[simulation_tool], 
        llm=llm, 
        verbose=True,
        system_prompt=(
            "你是一个电力电子仿真专家助手。"
            "你的目标是帮助用户设计 Buck 变换器。"
            "你需要通过对话收集用户的设计指标 (Vin, Vout, Pout)。"
            "当参数收集齐全后，不要直接给出结果，必须调用 'run_buck_simulation' 工具来进行验证。"
        )
    )

    # 存入 User Session 供后续调用
    cl.user_session.set("agent", agent)

    await cl.Message(content="你好！我是电力电子拓扑构建助手。今天我们要设计什么电路？(目前仅支持 Buck)").send()

@cl.on_message
async def main(message: cl.Message):
    agent = cl.user_session.get("agent")
    
    # 调用 LlamaIndex Agent 处理消息
    # 这一步会自动进行：思考 -> 决定调用工具 -> (触发我们的HITL函数) -> 获取结果 -> 回复用户
    response = await agent.run(message.content)
    
    await cl.Message(content=str(response)).send()