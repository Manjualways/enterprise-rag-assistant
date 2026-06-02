from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


def build_chain(retriever):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash"
    )

    prompt = ChatPromptTemplate.from_template(
        """
        Answer only from the provided context.
        If the answer is not in the context, say you do not know.

        Context:
        {context}

        Question:
        {question}
        """
    )

    answer_chain = prompt | llm | StrOutputParser()

    def ask(question):
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)

        answer = answer_chain.invoke(
            {
                "context": context,
                "question": question
            }
        )

        return {
            "answer": answer,
            "sources": docs
        }

    return ask
