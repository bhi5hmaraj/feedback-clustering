"""Claude as the LLM, through the Messages API with the official SDK. Needs the `anthropic` extra."""

from __future__ import annotations

from dataclasses import dataclass

import anthropic
from pydantic import BaseModel

from feedback_clustering.llm import SYSTEM_PROMPT, LlmProvider, LlmRefused, api_error

MAX_TOKENS = 16_000


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    refused: bool = False


class AnthropicLlm(LlmProvider):
    """One Messages API request for each call, with no tools. The API holds the reply to the schema.

    The prices are dollars for a million tokens. `calls` and `cost_usd` add up over the life of the object.
    Only the base class retries, so that each request is counted.
    """

    def __init__(
        self,
        model: str,
        *,
        input_price: float,
        output_price: float,
        api_key: str | None = None,  # None = ANTHROPIC_API_KEY
        max_concurrency: int = 24,
        attempts: int = 4,
        retry_delay: float = 2.0,
        client: anthropic.AsyncAnthropic | None = None,
    ):
        super().__init__(model, max_concurrency=max_concurrency, attempts=attempts, retry_delay=retry_delay)
        self.client = client or anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)
        self.input_price = input_price
        self.output_price = output_price
        self.calls = 0
        self.cost_usd = 0.0

    async def complete(self, prompt: str, schema: type[BaseModel] | None) -> str:
        reply = await self.call(prompt, schema)
        if reply.refused:
            raise LlmRefused()
        return reply.text

    async def call(self, prompt: str, schema: type[BaseModel] | None) -> Reply:
        """One request, with what it cost. A refusal is a reply here, because it costs money too."""
        output: anthropic.types.OutputConfigParam = {"effort": "low"}
        if schema is not None:
            output["format"] = {"type": "json_schema", "schema": anthropic.transform_schema(schema)}
        try:
            message = await self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                output_config=output,
            )
        except anthropic.APIError as e:
            # Not the message of the API: it could quote the prompt.
            status = getattr(e, "status_code", None)
            why = f"answered {status} ({getattr(e, 'type', None)})" if status else "did not answer"
            raise api_error(f"the Anthropic API {why}", status) from None
        used = message.usage
        cost = (used.input_tokens * self.input_price + used.output_tokens * self.output_price) / 1_000_000
        self.calls += 1
        self.cost_usd += cost
        text = "".join(block.text for block in message.content if block.type == "text")
        return Reply(text, used.input_tokens, used.output_tokens, cost, refused=message.stop_reason == "refusal")
