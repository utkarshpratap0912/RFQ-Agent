# src\services\llm.py.
from __future__ import annotations

from datetime import datetime

import structlog
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT_NAME,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_GLOBAL_TEMPERATURE,
    AZURE_OPENAI_VERSION,
)

logger = structlog.get_logger(module=__name__)


callbacks = []


class LLMClient:
    """Client for interacting with Language Learning Models."""

    llm = AzureChatOpenAI

    def __init__(self, provider_name="azure", model_name="gpt-4o-mini", embedding=False):
        """Initialize the LLM client.

        Args:
            provider_name (str): Name of the LLM provider
            model_name (str): Name of the model to use
        """
        assert isinstance(provider_name, str)
        assert isinstance(model_name, str)
        provider_name = provider_name.lower()

        if provider_name == "azure":
            if embedding:
                self.llm = AzureOpenAIEmbeddings(
                    model=model_name,
                    azure_endpoint=AZURE_OPENAI_ENDPOINT,
                    openai_api_key=AZURE_OPENAI_API_KEY,
                    openai_api_version=AZURE_OPENAI_VERSION,
                    deployment_name=AZURE_OPENAI_DEPLOYMENT_NAME,
                )
            else:
                self.llm = AzureChatOpenAI(
                    model=model_name,
                    temperature=AZURE_OPENAI_GLOBAL_TEMPERATURE,
                    include_response_headers=True,
                    azure_endpoint=AZURE_OPENAI_ENDPOINT,
                    openai_api_key=AZURE_OPENAI_API_KEY,
                    openai_api_version=AZURE_OPENAI_VERSION,
                    deployment_name=AZURE_OPENAI_DEPLOYMENT_NAME,
                )
        else:
            raise NotImplementedError(f"Provider '{provider_name}' is not supported")

    def log_metadata(self, output):
        """Log metadata from the LLM response.

        Args:
            output: The output from the LLM

        Returns:
            str: The content of the output or empty string on error
        """
        try:
            metadata = output.response_metadata
            headers = metadata.get("headers", {})
            logger.info(
                "AI Call Metadata:",
                token_usage=metadata.get("token_usage", None),
                model_name=metadata.get("model_name", None),
                limits={
                    "x-ratelimit-remaining-requests": headers.get(
                        "x-ratelimit-remaining-requests", None
                    ),
                    "x-ratelimit-limit-requests": headers.get("x-ratelimit-limit-requests", None),
                    "x-ratelimit-remaining-tokens": headers.get(
                        "x-ratelimit-remaining-tokens", None
                    ),
                    "x-ratelimit-limit-tokens": headers.get(
                        "x-ratelimit-limit-tokens",
                        None,
                    ),
                },
            )
            output.test = "YYYYY"
            return output
        except Exception:
            return ""

    def callback_manager(self):
        return self.callback_manager

    async def fake_runnable(self, content: str):
        def fake_llm(content: str) -> str:  # Fake LLM for the example
            return content

        chain = RunnableLambda(fake_llm)
        return chain.invoke(content)

    async def run_prompt(
        self,
        prompt,
        context=None,
        history=None,
        repair=False,
        hidden_prompt=False,
        message_group_id=None,
    ):
        """Run a prompt through the LLM.

        Args:
            prompt (str): The prompt to send to the LLM
            context (dict): Context for the prompt
            repair (bool): Whether to attempt JSON repair

        Returns:
            str: The LLM response or empty string on error
        """
        if context is None:
            context = {}
        if history is None:
            history = []
        date = datetime.now().strftime("%m/%d/%Y, %H:%M:%S")
        prompt += f"\n\n\n\n System Time: {date}"
        prompt = ChatPromptTemplate([("human", prompt), *history])

        map_chain = prompt | self.llm | self.log_metadata
        try:
            if hidden_prompt:
                output = await map_chain.ainvoke({**context}, config={"callbacks": callbacks})
            else:
                output = await map_chain.ainvoke({**context})
            if message_group_id:
                output.message_group_id = message_group_id
            return output
        except Exception as e:
            logger.error(f"Error: {e}")
            return ""

    def bind_tools(self, tools, parallel_tool_calls=False):
        self.llm = self.llm.bind_tools(tools, parallel_tool_calls=parallel_tool_calls)
