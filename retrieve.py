import os
from typing import Dict
# 什么意思
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.llms.tongyi import Tongyi
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

# 学习
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

def format_history(history,max_epoch = 3):
    if(len(history) > 2 * max_epoch):
        history = history[-2 * max_epoch:]

    # doc.page_content for doc in docs 会生成：
    #["这是第一个文档的内容", "这是第二个文档", "第三个文档内容"]
    # "\n\n".join() 会将这些字符串用两个换行符连接：
    #"这是第一个文档的内容\n\n这是第二个文档\n\n第三个文档内容"
    return "\n".join(f"{i['role']})+{i['content']}"for i in history)

def format_docs(docs:list[Document]):
    return "\n\n".join(doc.page_content for doc in docs)

def get_retriever(k=20,embedding_model=None):
    vectorstore = Chroma(
        persist_directory="vectorstore",
        embedding_function=embedding_model,
    )
    retriever = vectorstore.as_retriever(
        seach_type = "similarity",
        search_kwargs={"k":k}
    )
    return retriever


def get_llm():
    load_dotenv()
    TONGYI_API_KEY = os.getenv("TONGYI_API_KEY")
    llm = Tongyi(model="qwen-turbo", api_key=TONGYI_API_KEY)

    # llm = ChatOpenAI(
    #     model="qwen-turbo",
    #     api_key=TONGYI_API_KEY,
    #     base_url = "https://dashscope.aliyuncs.com/api/v1"
    #
    # )
    return llm

def rephrase_retrieve(input:Dict[str,str],llm,retriever):
    rephrase_prompt = PromptTemplate.from_template(
        """
        根据对话历史简要完善最新的用户消息，使其更加具体。只输出完善后的问题。如果问题不需要完善，请直接输出原始问题。
    
        {history}
        用户：{query}
        """
    )
    rephrase_chain = (
        {
            "history": lambda x:format_history(x.get("history")),
            "query": lambda x:x.get("query"),
        }
        | rephrase_prompt
        | llm
        | StrOutputParser()
        | (lambda x:print(f"--重述后的查询：{x}=====")or x)
    )
    rephrase_query = rephrase_chain.invoke({"history":input.get("history"),"query":input.get("query")})
    retriever_result = retriever.invoke(rephrase_query,k=3)
    return retriever_result

def get_rag_chain(retriever_result,llm):
    prompt = PromptTemplate(
        input_variables=["context","history","query"],
        template="""
        你是一个专业的中文问答助手，擅长基于提供的资料回答问题。
        请仅根据以下背景资料以及历史消息回答问题，如无法找到答案，请直接回答“我不知道”。
    
        背景资料：{context}
    
        历史消息：[{history}]
    
        问题：{query}
    
        回答："""
    )
    rag_chain = (
        {
            "context": lambda x:format_docs(retriever_result),
            "history": lambda x:format_history(x.get("history")),
            "query": lambda x:x.get("query"),
        }
        | prompt
        | (lambda x: print(x.text,end="") or x)
        | llm
        | StrOutputParser()
    )
    return rag_chain