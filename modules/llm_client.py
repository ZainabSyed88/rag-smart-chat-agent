from dotenv import load_dotenv
load_dotenv()

import os
from groq import Groq

class LLMClient:
    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = "llama-3.1-8b-instant"

    def generate_answer(self, chunks, question):
        context = "\n".join(chunks)
        prompt = f"""
        Context:
        {context}

        Question:
        {question}
        """

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )

        return resp.choices[0].message.content.strip()
