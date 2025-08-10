from pathlib import Path
from langchain.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import SystemMessage, HumanMessage

CHROMA_PATH = "chroma"
RELEVANCE_THRESHOLD = 0.7
TOP_K = 5

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def ask_question(question: str):
    """
    Принимает вопрос (строку),
    возвращает ответ и список источников.
    """

    if not Path(CHROMA_PATH).exists():
        raise ValueError("No index found. Please ingest documents first.")

    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    results = db.similarity_search_with_relevance_scores(question, k=TOP_K)
    filtered_results = [(doc, score) for doc, score in results if score >= RELEVANCE_THRESHOLD]

    if not filtered_results:
        return None, None

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in filtered_results])

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt_text = prompt_template.format(context=context_text, question=question)

    model = ChatOpenAI(temperature=0, max_tokens=300)

    system_message = SystemMessage(content="You are a helpful assistant. Please answer the question in maximum 200 words.")
    human_message = HumanMessage(content=prompt_text)

    response = model([system_message, human_message])
    response_text = response.content

    sources = [
        f"{doc.metadata.get('source', 'unknown')} (score: {score:.2f})"
        for doc, score in filtered_results
    ]

    return response_text, sources
