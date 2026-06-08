from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def create_ragchain(vector_db,llm):
    "Create main Chain that connect llm to db"
    #modify k to retrive more chunks similar to question
    retriever = vector_db.as_retriever(search_kwargs={"k": 2})

    #Prompt Temaplate:
    template = """
    Você é um assistente técnico especialista em suporte de TI.
    Use estritamente os fragmentos de contexto abaixo para responder à pergunta do usuário.
    Se você não souber a resposta ou se ela não estiver no contexto, diga claramente que não possui essa informação no conhecimento atual. Não tente inventar.

    Contexto:
    {context}

    Pergunta:
    {question}

    Resposta Técnica:
    """

    prompt = ChatPromptTemplate.from_template(template)
    
    #chain using LCEL (LangChain Expression Language
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain