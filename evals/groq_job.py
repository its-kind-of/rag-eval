import asyncio
import os
import json
import re
from openai import OpenAI, AsyncOpenAI, RateLimitError
from openai.types.chat import ChatCompletion
from pydantic import BaseModel
from deepeval.models.base_model import DeepEvalBaseLLM
from dotenv import load_dotenv

import time
import random

load_dotenv(override=True)

class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model_name=None):
        self.model_name = model_name or os.getenv("GROQ_MODEL_ID")

        self.max_attempts=5

        self.client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            max_retries=0, 
            timeout=60.0
        )

        self.async_client = AsyncOpenAI(
            api_key=os.getenv("GROQ_API_KEY"), 
            base_url="https://api.groq.com/openai/v1", 
            timeout=60.0, 
            max_retries=0
        )

        self.semaphore = asyncio.Semaphore(1)  # Limit to 1 concurrent request

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model_name
    
    def _prepare_prompt(self, prompt: str, schema=None):
        if schema is not None :
            prompt += (
                "\n\nReturn ONLY valid JSON matching this schema:\n"
                + json.dumps(schema.model_json_schema())
                + "\nNo markdown, no explanations, no code fences."
            )
        return prompt

    def _parse_response(self, response: ChatCompletion, schema=None):
        content = response.choices[0].message.content

        if response.usage:
            print(
                f"[Groq Usage]"
                f"Input={response.usage.prompt_tokens}"
                f"Output={response.usage.completion_tokens}"
                f"Total={response.usage.total_tokens}"

            )

        if schema is not None:
            return schema.model_validate_json(content)

        return content

    def _get_retry_delay(self, error, attempt):
        headers = error.response.headers

        retry_after = headers.get("retry-after")

        if retry_after:
            try:
                return float(retry_after) + 1
            except ValueError:
                pass

        match = re.search(
            r"try again in\s+([\d.]+)\s", 
            str(error), 
            re.IGNORECASE
        )

        if match: 
            return float(match.group(1)) + 1

        return min(60, 2**(attempt + 1)) + random.random()


    def generate(self, prompt: str, schema = None):
        prompt = self._prepare_prompt(prompt, schema)

        for attempt in range(self.max_attempts):

            try:
                response = self.client.chat.completions.create(
                    model=self.model_name, 
                    messages=[
                        {'role': 'user', 'content': prompt}
                    ], 
                    temperature=0
                )

                return self._parse_response(response, schema)

            except RateLimitError as error :
                 if attempt == self.max_attempts - 1:
                     raise error

                 delay = self._get_retry_delay(error, attempt)

                 print(
                     f"[Groq Rate Limit]"
                     f"Attempt {attempt + 1}/{self.max_attempts}"
                     f"Retrying after {delay:.2f} seconds..."
                 )

                 time.sleep(delay)


    async def a_generate(
        self, 
        prompt: str, 
        schema: type[BaseModel] | None = None
    ):

        prompt = self._prepare_prompt(prompt, schema)

        async with self.semaphore:

            for attempt in range(self.max_attempts):
                try: 
                    response = await (
                        self.async_client.chat.completions.create(
                            model=self.model_name, 
                            messages=[
                                {'role': 'user', 'content': prompt}
                            ], 
                            temperature=0
                        )
                    )

                    return self._parse_response(response, schema)
                except RateLimitError as error:
                    if attempt == self.max_attempts - 1:
                        raise error

                    delay = self._get_retry_delay(error, attempt)

                    print(
                        f"[Groq Rate Limit]"
                        f"Attempt {attempt + 1}/{self.max_attempts}"
                        f"Retrying after {delay:.2f} seconds..."
                    )

                    await asyncio.sleep(delay)