from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from src.memory import get_session_history
from operator import itemgetter

def create_ragchain(vector_db,llm):
    "Create main Chain that connect llm to db"
    #modify k to retrive more chunks similar to question
    retriever = vector_db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 4,                           #4 chunks
        "score_threshold": 0.6            
    }
)

    #Prompt Temaplate:
    template = """
    Você é um assistente técnico especialista em suporte de TI.
    Use estritamente os fragmentos de contexto abaixo para responder à pergunta do usuário.
    Se você não souber a resposta ou se ela não estiver no contexto, diga claramente que não possui essa informação no conhecimento atual. Não tente inventar.

    Contexto:
    {context}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", template),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    
    #chain using LCEL (LangChain Expression Language
    rag_chain = (
        RunnablePassthrough.assign(context=itemgetter("question") | retriever)
        | prompt
        | llm
        | StrOutputParser()
    )

    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history"
    )

    return conversational_rag_chain