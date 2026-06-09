from src.database import initialize_vectorial_db
from src.llm import get_local_llm
from src.engine import create_ragchain

def main():
    print("[ System starting... ]")

    try:
        vector_db = initialize_vectorial_db()
        llm=get_local_llm()
        rag_system = create_ragchain(vector_db,llm)

        print("[ System ready! ]\n")

        session_id = input("Digite o ID da sessão (ex: sessao_1): ")
        if not session_id.strip():
            session_id = "default_session"

        while True:
            question = input("User: ")
            
            if not question.strip():
                continue

            print("\nAI: ",end="",flush=True)

            #Execute RAG with memory
            answer = rag_system.invoke(
                {"question": question},
                config={"configurable": {"session_id": session_id}}
            )
            print(answer)
            print("-" * 50)
    except Exception as e:
        print(f"\n[!] Error while running: {e}")

if __name__ == "__main__":
    main()