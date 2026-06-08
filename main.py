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

        while True:
            question = input("User: ")
            
            if not question.strip():
                continue

            print("\nAI: ",end="",flush=True)

            #Execute RAG
            answer = rag_system.invoke(question)
            print(answer)
            print("-" * 50)
    except Exception as e:
        print(f"\n[!] Error while running: {e}")

if __name__ == "__main__":
    main()