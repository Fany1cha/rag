import asyncio
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from tornado.gen import sleep

from retrieve import rephrase_retrieve,get_retriever,get_llm,get_rag_chain

chat_history=[]

embedding_model=HuggingFaceEmbeddings(
    model_name="./bge-base-zh-v1.5",
    model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    encode_kwargs={
        "normalize_embeddings": True
    },
)

llm = get_llm()

async def invoke_rag(query,conversation_id,chat_history):
    answer = ""
    input = {"query": query, "history": chat_history}
    retriever = get_retriever(k=20,embedding_model=embedding_model)
    rephrase_result = rephrase_retrieve(input, llm,retriever)
    # print("重述查询结果"+rephrase_result)
    rag_chain = get_rag_chain(rephrase_result,llm)
    async for chunk in rag_chain.astream(input):
        answer += chunk
        yield chunk

    chat_history.append({"role":"user","content":query,"conversation_id":conversation_id})
    chat_history.append({"role":"ai","content":answer,"conversation_id":conversation_id})

if __name__ == "__main__":
    async def main():
        query_list = ["不动产或者动产被人占有怎么办", "那要是被损毁了呢"]
        for query in query_list:
            print(f"===Query: {query}===")
            async for chunk in invoke_rag(query,1,chat_history):
                print(chunk,end="",flush=True)
    asyncio.run(main())