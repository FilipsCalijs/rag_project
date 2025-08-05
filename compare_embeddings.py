from langchain_openai import OpenAIEmbeddings
from langchain.evaluation import load_evaluator
from dotenv import load_dotenv
import openai
import os

load_dotenv()
openai.api_key = os.environ['OPENAI_API_KEY']

def main():
    embedding_function = OpenAIEmbeddings()
    vector = embedding_function.embed_query("apple")
    print(f"Vector for 'apple': {vector[:5]}...")  # Вывод первых 5 элементов для краткости
    print(f"Vector length: {len(vector)}")

    # Загрузка оценщика для сравнения пар эмбеддингов
    evaluator = load_evaluator("pairwise_embedding_distance")

    # Сравниваем два слова
    word1 = "apple"
    word2 = "iphone"

    # Метод evaluate_string_pairs в langchain принимает 2 строки для сравнения
    similarity_score = evaluator.evaluate_string_pairs(prediction=word1, prediction_b=word2)
    print(f"Similarity score between '{word1}' and '{word2}': {similarity_score}")

if __name__ == "__main__":
    main()
