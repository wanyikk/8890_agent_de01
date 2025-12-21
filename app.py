"""
Flask后端 - 天津师范大学事事通智能助手
Author: wanyii
username: sunsun766ce039
password: sunsun607a65c63848
外网面板地址:
"""
import asyncio
import os
from pathlib import Path
from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import uuid

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings

app = Flask(__name__)
app.secret_key = os.urandom(24)
CORS(app)



# 配置
AMAP_MAPS_KEY = os.getenv("AMAP_MAPS_KEY")

# 初始化大模型
llm = init_chat_model(
    model="deepseek-chat",
    model_provider="deepseek",
    temperature=0
)

# 初始化向量嵌入模型,HuggingFace 的 embedding 模型
embedding_model = HuggingFaceEmbeddings(
    model_name=r"Y:\pythonProject\8890_agent_de01\model\BAAI\bge-large-zh-v1___5"
)


# 2. 设置数据处理（加载、分块、存储、检索）
file_dir = Path('knowledge')
# 滑动窗口分块器，能够适当的切分，保证一个完整句子不被切断
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
# 创建 Chroma向量数据库
vector_store = Chroma(
    embedding_function=embedding_model,
    persist_directory="./chroma_v5"
)
# 把向量库包装成检索器，每次返回最相关的 5 个片段
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# 存储多轮对话的checkpointer容器,用字典按 session_id 存每个会话的记忆存储（LangGraph 的 InMemorySaver）
multi_turn_checkpointers = {}

# 检索增强上下文
@tool
def search_knowledge_base(query: str) -> str:
    """
    在天津师范大学知识库中检索相关信息。
    当用户询问学校相关的规章制度、服务流程、办事指南等问题时使用此工具。
    """
    docs = retriever.invoke(query)
    if not docs:
        return "知识库中未找到相关信息。"
    result = "以下是从知识库中检索到的相关信息：\n\n"
    for i, doc in enumerate(docs, 1):
        result += f"【文档{i}】\n{doc.page_content}\n\n"
    return result

# 系统提示词,决定了 Agent 的行为策略
system_prompt = """你是天津师范大学的智能助手"事事通"，能够帮助师生解答各类问题。
你有以下能力：
1. 查询学校知识库：回答学校规章制度、服务流程、办事指南等问题
2. 地图服务：查询地点位置、经纬度坐标、路线规划等
3. 图表绘制服务：根据给出的信息绘制相应的直观的图表

工作原则：
- 当用户询问学校相关问题时，优先使用 search_knowledge_base 工具查询知识库
- 当用户询问地点位置、导航、经纬度等问题时，使用高德地图相关工具
- 当用户询问学校信息并需要绘制图表时，使用mcp-server-chart相关工具
- 如果知识库中没有找到答案，请如实告知用户"当前问题回答不了，已反馈至服务中心相关人员"
- 回答时要准确、简洁、有条理
- 如果使用了知识库内容，请说明参考了哪些信息
- 调用图表工具时：给出画好图的url字符串即可，不需要渲染出图。
"""

# 创建 MCP 工具 + ReAct Agent; 异步函数，创建 agent 实例。
async def get_agent(checkpointer=None):
    """创建Agent实例"""
    client = MultiServerMCPClient({
        "amap-amap-sse": {
            "url": "https://mcp.amap.com/sse?key=" + AMAP_MAPS_KEY,
            "transport": "sse",
        },
        "mcp-server-chart": {
            "transport": "sse",
            "url": "http://localhost:1122/sse"
        }
    })
    mcp_tools = await client.get_tools()
    # print(mcp_tools)

    # 打印图表工具的详细信息
    # for tool in mcp_tools:
    #     print(f"Tool name: {tool.name}")
    #     print(f"Tool description: {tool.description}")
    #     print(f"Tool schema: {tool.args_schema}")
    #     print("---")

    all_tools = [search_knowledge_base] + mcp_tools

    if checkpointer is None:
        checkpointer = InMemorySaver()

    agent = create_react_agent(
        model=llm,
        tools=all_tools,
        prompt=system_prompt,
        checkpointer=checkpointer
    )
    return agent, checkpointer


async def single_chat(question: str):
    """单次对话"""
    agent, _ = await get_agent()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question}]},
        config=config
    )
    return response["messages"][-1].content


async def multi_chat(question: str, session_id: str):
    """多轮对话"""
    global multi_turn_checkpointers

    if session_id not in multi_turn_checkpointers:
        multi_turn_checkpointers[session_id] = InMemorySaver()

    checkpointer = multi_turn_checkpointers[session_id]
    agent, _ = await get_agent(checkpointer)

    config = {"configurable": {"thread_id": session_id}}
    response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": question}]},
        config=config
    )
    return response["messages"][-1].content

# 初始化向量数据库
def init_knowledge_base():
    pdf_knowledge = DirectoryLoader(
        str(file_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        loader_kwargs={"encoding": "utf-8"}
    ).load()  # 加载文档

    # 新增TXT文件加载逻辑
    txt_knowledge = DirectoryLoader(
        str(file_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,  # 使用TextLoader处理文本文件
        loader_kwargs={"encoding": "utf-8"}
    ).load()

    pdf_knowledge = text_splitter.split_documents(pdf_knowledge)  # 切分文档
    txt_knowledge = text_splitter.split_documents(txt_knowledge)
    all_documents = pdf_knowledge + txt_knowledge

    vector_store.add_documents(all_documents)  # 存储
    print(f"知识库初始化完成，共加载 {len(pdf_knowledge)} 个文档块")

@app.route("/8890")
def index():
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    question = data.get('question', '')
    mode = data.get('mode', 'single')  # single 或 multi
    session_id = data.get('session_id', str(uuid.uuid4()))

    if not question:
        return jsonify({'error': '请输入问题', 'success': False})

    try:
        if mode == 'single':
            answer = asyncio.run(single_chat(question))
        else:
            answer = asyncio.run(multi_chat(question, session_id))

        return jsonify({
            'success': True,
            'answer': answer,
            'session_id': session_id
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })


@app.route('/api/clear_session', methods=['POST'])
def clear_session():
    """清除多轮对话会话"""
    data = request.json
    session_id = data.get('session_id')

    if session_id and session_id in multi_turn_checkpointers:
        del multi_turn_checkpointers[session_id]

    return jsonify({'success': True, 'message': '会话已清除'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)