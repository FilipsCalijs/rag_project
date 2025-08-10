import argparse
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain.schema import SystemMessage, HumanMessage

CHROMA_PATH = "chroma"
RELEVANCE_THRESHOLD = 0.7
from dotenv import load_dotenv
load_dotenv()  # <- ЗАГРУЖАЕМ .env, чтобы переменные окружения были доступны

# теперь можно импортировать и использовать OpenAIEmbeddings
from langchain_openai import OpenAIEmbeddings

TOP_K = 5  # Можно увеличить число кандидатов для фильтрации

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    # Парсим аргумент командной строки — вопрос
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    # Инициализируем эмбеддинги и подключаемся к базе Chroma
        
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Поиск по базе с релевантностью
    results = db.similarity_search_with_relevance_scores(query_text, k=TOP_K)

    # Фильтрация по порогу релевантности
    filtered_results = [(doc, score) for doc, score in results if score >= RELEVANCE_THRESHOLD]

    if not filtered_results:
        print("No relevant results above threshold.")
        return

    # Формируем контекст из отфильтрованных документов
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in filtered_results])

    # Формируем текст подсказки для модели
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt_text = prompt_template.format(context=context_text, question=query_text)
    print(f"\n📤 Prompt sent to chat model:\n{prompt_text}\n")

    # Модель ответа
    model = ChatOpenAI(temperature=0, max_tokens=300)

    system_message = SystemMessage(
        content="You are a helpful assistant. Please answer the question in maximum 200 words."
    )
    human_message = HumanMessage(content=prompt_text)

    # Получаем ответ
    response = model([system_message, human_message])
    response_text = response.content

    # Отображение источников с оценко
    sources = [
        f"{doc.metadata.get('source', 'unknown')} (score: {score:.2f})"
        for doc, score in filtered_results
    ]
    formatted_response = f"✅ Response:\n{response_text}\n\n📚 Sources:\n" + "\n".join(sources)
    print(formatted_response)


if __name__ == "__main__":
    main()
