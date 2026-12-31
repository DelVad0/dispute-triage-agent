"""Decoupled AIClient wrapper: YAML prompts + Vertex AI structured output + Langfuse v5 tracing.

Architectural rationale (Hexagonal / SOLID):
- Business logic and LangGraph nodes never import Google GenAI, PyYAML, or Langfuse directly.
- Prompts live as versioned `.yaml` files validated with Pydantic at load time.
- Every LLM call is automatically traced to Langfuse with prompt_id, prompt_version,
  model parameters, and exact token usage from Vertex AI.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx
import yaml
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langfuse import Langfuse, propagate_attributes
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.pii import redact_pii, redact_value

T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path("prompts")
PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")
RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})

logger = logging.getLogger("novapay.ai_client")


class AIClientUnavailableError(RuntimeError):
    """Raised when Vertex AI remains unavailable after transient retries."""


def _is_transient_error(exc: Exception) -> bool:
    """Return True only for retryable transient/network/rate-limit errors (never 400/403)."""
    if isinstance(exc, (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code in RETRYABLE_HTTP_STATUSES
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return status_code in RETRYABLE_HTTP_STATUSES


class _IgnoreNonTextPartsWarning(logging.Filter):
    """Silence google-genai's harmless one-time warning when combining tools + response_schema."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "there are non-text parts in the response:" not in record.getMessage()


logging.getLogger("google_genai.types").addFilter(_IgnoreNonTextPartsWarning())


def _extract_response_text(response: Any) -> str:
    """Extract concatenated non-thought text parts without triggering google-genai warnings."""
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        text_parts = [
            p.text
            for p in parts
            if getattr(p, "text", None) and not getattr(p, "thought", False)
        ]
        if text_parts:
            return "".join(text_parts)
    text = getattr(response, "text", None)
    if text is None:
        raise ValueError("Model response contained no text output")
    return text


class PromptTemplate(BaseModel):
    """Schema validating every `.yaml` prompt file before it can be used."""

    id: str
    version: str
    model: str
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    thinking_level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"] | None = None
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    system: str
    user: str

    def render_user(self, variables: dict[str, Any]) -> str:
        """Substitute `{{ var }}` placeholders, failing fast if any variable is missing."""
        required = set(PLACEHOLDER_RE.findall(self.user))
        missing = required - set(variables.keys())
        if missing:
            raise ValueError(
                f"Prompt '{self.id}' v{self.version} missing required variables: {sorted(missing)}"
            )

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            return str(variables[key])

        return PLACEHOLDER_RE.sub(_replace, self.user)


class AIClient:
    """Centralized AI gateway for structured LLM calls and Langfuse observability."""

    def __init__(
        self,
        settings: Settings | None = None,
        prompts_dir: Path = PROMPTS_DIR,
        max_retries: int = 2,
        retry_base_delay: float = 0.6,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self.prompts_dir = prompts_dir
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = retry_base_delay
        self._sleep = sleep_fn
        self._prompt_cache: dict[str, PromptTemplate] = {}

        self._genai = genai.Client(
            vertexai=True,
            project=self.settings.gcp_project_id,
            location=self.settings.gcp_location,
        )

        self._langfuse: Langfuse | None = None
        if self.settings.langfuse_enabled:
            self._langfuse = Langfuse(
                public_key=self.settings.langfuse_public_key,
                secret_key=self.settings.langfuse_secret_key,
                base_url=self.settings.langfuse_base_url,
            )

    def _call_with_retry(self, fn: Callable[[], Any], operation: str) -> Any:
        """Execute a Vertex AI call with exponential backoff + jitter on transient errors."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if not _is_transient_error(exc):
                    raise
                if attempt >= self.max_retries:
                    break
                delay = self.retry_base_delay * (2**attempt) + random.uniform(0.0, 0.25)
                logger.warning(
                    "Transient Vertex AI error on %s (attempt %d/%d): %s. Retrying in %.2fs.",
                    operation,
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                    delay,
                )
                self._sleep(delay)

        raise AIClientUnavailableError(
            f"Vertex AI unavailable during {operation} after {self.max_retries + 1} attempts: {last_exc}"
        ) from last_exc

    def load_prompt(self, prompt_name: str) -> PromptTemplate:
        """Load and Pydantic-validate `prompts/<prompt_name>.yaml` (cached in memory)."""
        if prompt_name not in self._prompt_cache:
            path = self.prompts_dir / f"{prompt_name}.yaml"
            if not path.exists():
                raise FileNotFoundError(f"Prompt file not found: {path.resolve()}")
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            self._prompt_cache[prompt_name] = PromptTemplate.model_validate(raw)
        return self._prompt_cache[prompt_name]

    def run_structured(
        self,
        prompt_name: str,
        variables: dict[str, Any],
        response_schema: type[T],
        trace_metadata: dict[str, Any] | None = None,
    ) -> T:
        """Execute a versioned prompt against Vertex AI and return a validated Pydantic object."""
        prompt = self.load_prompt(prompt_name)
        redaction = redact_pii(prompt.render_user(variables))
        user_message = redaction.redacted_text
        model_name = prompt.model or self.settings.llm_model

        obs_metadata = {
            "prompt_id": prompt.id,
            "prompt_version": prompt.version,
            "prompt_file": f"{prompt_name}.yaml",
            **(trace_metadata or {}),
        }
        if redaction.had_pii:
            obs_metadata["pii_redacted"] = redaction.findings

        model_params: dict[str, Any] = {"temperature": prompt.temperature}
        if prompt.thinking_level is not None:
            model_params["thinking_level"] = prompt.thinking_level

        obs_ctx = (
            self._langfuse.start_as_current_observation(
                name=f"{prompt.id}_v{prompt.version}",
                as_type="generation",
                model=model_name,
                model_parameters=model_params,
                input={"system": prompt.system, "user": user_message},
                metadata=obs_metadata,
                version=prompt.version,
            )
            if self._langfuse is not None
            else nullcontext(None)
        )

        thinking_config = (
            types.ThinkingConfig(thinking_level=prompt.thinking_level)
            if prompt.thinking_level is not None
            else None
        )

        with obs_ctx as generation:
            response = self._call_with_retry(
                lambda: self._genai.models.generate_content(
                    model=model_name,
                    contents=user_message,
                    config=types.GenerateContentConfig(
                        system_instruction=prompt.system,
                        temperature=prompt.temperature,
                        thinking_config=thinking_config,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        http_options=types.HttpOptions(timeout=int(prompt.timeout_seconds * 1000)),
                    ),
                ),
                operation=f"run_structured:{prompt_name}",
            )
            parsed = response_schema.model_validate_json(_extract_response_text(response))

            if generation is not None:
                usage = getattr(response, "usage_metadata", None)
                usage_details = None
                if usage is not None:
                    usage_details = {
                        "input": getattr(usage, "prompt_token_count", 0) or 0,
                        "output": getattr(usage, "candidates_token_count", 0) or 0,
                    }
                    thoughts = getattr(usage, "thoughts_token_count", None)
                    if thoughts:
                        usage_details["reasoning"] = thoughts
                generation.update(
                    output=parsed.model_dump(mode="json"),
                    usage_details=usage_details,
                )

            return parsed

    def run_multimodal_structured(
        self,
        prompt_name: str,
        variables: dict[str, Any],
        file_bytes: bytes,
        mime_type: str,
        response_schema: type[T],
        trace_metadata: dict[str, Any] | None = None,
    ) -> T:
        """Analyze an image/PDF attachment alongside text using Vertex AI multimodal input."""
        prompt = self.load_prompt(prompt_name)
        redaction = redact_pii(prompt.render_user(variables))
        user_message = redaction.redacted_text
        model_name = prompt.model or self.settings.llm_model

        obs_metadata = {
            "prompt_id": prompt.id,
            "prompt_version": prompt.version,
            "prompt_file": f"{prompt_name}.yaml",
            "attachment_mime_type": mime_type,
            "attachment_bytes": len(file_bytes),
            **(trace_metadata or {}),
        }
        if redaction.had_pii:
            obs_metadata["pii_redacted"] = redaction.findings
        model_params: dict[str, Any] = {"temperature": prompt.temperature}
        if prompt.thinking_level is not None:
            model_params["thinking_level"] = prompt.thinking_level

        obs_ctx = (
            self._langfuse.start_as_current_observation(
                name=f"{prompt.id}_v{prompt.version}",
                as_type="generation",
                model=model_name,
                model_parameters=model_params,
                input={"system": prompt.system, "user": user_message, "mime_type": mime_type},
                metadata=obs_metadata,
                version=prompt.version,
            )
            if self._langfuse is not None
            else nullcontext(None)
        )

        thinking_config = (
            types.ThinkingConfig(thinking_level=prompt.thinking_level)
            if prompt.thinking_level is not None
            else None
        )

        multimodal_content = types.Content(
            role="user",
            parts=[
                types.Part(text=user_message),
                types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            ],
        )

        with obs_ctx as generation:
            response = self._call_with_retry(
                lambda: self._genai.models.generate_content(
                    model=model_name,
                    contents=[multimodal_content],
                    config=types.GenerateContentConfig(
                        system_instruction=prompt.system,
                        temperature=prompt.temperature,
                        thinking_config=thinking_config,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        http_options=types.HttpOptions(timeout=int(prompt.timeout_seconds * 1000)),
                    ),
                ),
                operation=f"run_multimodal_structured:{prompt_name}",
            )
            parsed = response_schema.model_validate_json(_extract_response_text(response))

            if generation is not None:
                usage = getattr(response, "usage_metadata", None)
                usage_details = None
                if usage is not None:
                    usage_details = {
                        "input": getattr(usage, "prompt_token_count", 0) or 0,
                        "output": getattr(usage, "candidates_token_count", 0) or 0,
                    }
                    thoughts = getattr(usage, "thoughts_token_count", None)
                    if thoughts:
                        usage_details["reasoning"] = thoughts
                generation.update(
                    output=parsed.model_dump(mode="json"),
                    usage_details=usage_details,
                )

            return parsed

    def run_with_tools(
        self,
        prompt_name: str,
        variables: dict[str, Any],
        response_schema: type[T],
        tool_declarations: list[types.FunctionDeclaration],
        tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        max_tool_steps: int = 3,
        trace_metadata: dict[str, Any] | None = None,
    ) -> tuple[T, list[dict[str, Any]]]:
        """Run a bounded Vertex AI function-calling loop (max_tool_steps) and finish with structured Pydantic output.

        Why two clean phases?
        - Phase 1 (0..max_tool_steps): model may invoke declared tools (traced in Langfuse as `as_type="tool"`).
        - Phase 2: once the model stops calling tools (or hits `max_tool_steps`), force strict JSON
          matching `response_schema` so downstream code always receives a validated Pydantic object.
        """
        prompt = self.load_prompt(prompt_name)
        redaction = redact_pii(prompt.render_user(variables))
        user_message = redaction.redacted_text
        model_name = prompt.model or self.settings.llm_model

        thinking_config = (
            types.ThinkingConfig(thinking_level=prompt.thinking_level)
            if prompt.thinking_level is not None
            else None
        )
        tool_config = types.Tool(function_declarations=tool_declarations)

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part(text=user_message)])
        ]
        tools_called: list[dict[str, Any]] = []
        final_response = None

        # Combined tool-calling + structured-JSON loop: when the model finishes
        # calling tools, its final turn is ALREADY valid JSON matching response_schema,
        # eliminating an extra LLM round-trip.
        obs_metadata = {
            "prompt_id": prompt.id,
            "prompt_version": prompt.version,
            "prompt_file": f"{prompt_name}.yaml",
            **(trace_metadata or {}),
        }
        if redaction.had_pii:
            obs_metadata["pii_redacted"] = redaction.findings
        model_params: dict[str, Any] = {"temperature": prompt.temperature}
        if prompt.thinking_level is not None:
            model_params["thinking_level"] = prompt.thinking_level

        obs_ctx = (
            self._langfuse.start_as_current_observation(
                name=f"{prompt.id}_v{prompt.version}",
                as_type="generation",
                model=model_name,
                model_parameters=model_params,
                input={"system": prompt.system, "user": user_message},
                metadata=obs_metadata,
                version=prompt.version,
            )
            if self._langfuse is not None
            else nullcontext(None)
        )

        total_input_tokens = 0
        total_output_tokens = 0
        total_reasoning_tokens = 0

        with obs_ctx as generation:
            for step in range(max_tool_steps + 1):
                allow_tools = step < max_tool_steps
                response = self._call_with_retry(
                    lambda _allow=allow_tools: self._genai.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=prompt.system,
                            temperature=prompt.temperature,
                            thinking_config=thinking_config,
                            tools=[tool_config] if _allow else None,
                            response_mime_type="application/json",
                            response_schema=response_schema,
                            http_options=types.HttpOptions(timeout=int(prompt.timeout_seconds * 1000)),
                        ),
                    ),
                    operation=f"run_with_tools:{prompt_name}:step_{step + 1}",
                )
                usage = getattr(response, "usage_metadata", None)
                if usage is not None:
                    total_input_tokens += getattr(usage, "prompt_token_count", 0) or 0
                    total_output_tokens += getattr(usage, "candidates_token_count", 0) or 0
                    total_reasoning_tokens += getattr(usage, "thoughts_token_count", 0) or 0

                fn_calls = (getattr(response, "function_calls", None) or []) if allow_tools else []
                if not fn_calls:
                    final_response = response
                    break

                if response.candidates and response.candidates[0].content:
                    contents.append(response.candidates[0].content)

                fn_response_parts: list[types.Part] = []
                for fc in fn_calls:
                    fn_name = fc.name
                    fn_args = dict(fc.args or {})
                    handler = tool_handlers.get(fn_name)

                    tool_obs_ctx = (
                        self._langfuse.start_as_current_observation(
                            name=f"tool:{fn_name}",
                            as_type="tool",
                            input=fn_args,
                            metadata={"step": step + 1, **(trace_metadata or {})},
                        )
                        if self._langfuse is not None
                        else nullcontext(None)
                    )
                    with tool_obs_ctx as tool_span:
                        result = (
                            {"error": f"Unknown tool: {fn_name}"}
                            if handler is None
                            else handler(fn_args)
                        )
                        if tool_span is not None:
                            tool_span.update(output=result)

                    tools_called.append(
                        {"name": fn_name, "args": fn_args, "result": result}
                    )
                    fn_response_parts.append(
                        types.Part.from_function_response(name=fn_name, response=result)
                    )

                contents.append(types.Content(role="user", parts=fn_response_parts))

            assert final_response is not None
            parsed = response_schema.model_validate_json(_extract_response_text(final_response))

            if generation is not None:
                usage_details: dict[str, int] = {
                    "input": total_input_tokens,
                    "output": total_output_tokens,
                }
                if total_reasoning_tokens:
                    usage_details["reasoning"] = total_reasoning_tokens
                generation.update(
                    output=parsed.model_dump(mode="json"),
                    usage_details=usage_details,
                    metadata={**obs_metadata, "tools_called_count": len(tools_called)},
                )

        return parsed, tools_called

    @contextmanager
    def start_trace(
        self,
        name: str,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
    ):
        """Open a parent Langfuse span with propagated trace_name, session_id, and user_id."""
        if self._langfuse is None:
            yield None
            return
        meta = metadata or {}
        session_id = meta.get("thread_id") or (
            input_data.get("thread_id") if isinstance(input_data, dict) else None
        )
        user_id = meta.get("account_id") or (
            input_data.get("account_id") if isinstance(input_data, dict) else None
        )
        with propagate_attributes(
            trace_name=name,
            session_id=str(session_id) if session_id else None,
            user_id=str(user_id) if user_id else None,
        ):
            with self._langfuse.start_as_current_observation(
                name=name,
                as_type="agent",
                input=redact_value(input_data),
                metadata=metadata,
            ) as span:
                yield span

    def flush(self) -> None:
        """Flush buffered Langfuse telemetry (useful in CLI scripts and eval runs)."""
        if self._langfuse is not None:
            self._langfuse.flush()


if __name__ == "__main__":
    from typing import Literal

    class TicketExtraction(BaseModel):
        transaction_id: str | None = None
        dispute_category: Literal["fraud", "duplicate", "merchandise", "risk", "other"]
        search_query: str
        prompt_injection_detected: bool
        injection_reason: str | None = None

    client = AIClient()
    print("Langfuse enabled:", client.settings.langfuse_enabled)
    result = client.run_structured(
        prompt_name="extract_v1",
        variables={
            "ticket_text": "Hola, me han cobrado dos veces 64,90€ en Zara Online (TXN-9002) el mismo día, quiero que me devuelvan el duplicado."
        },
        response_schema=TicketExtraction,
        trace_metadata={"env": "local_smoke_test"},
    )
    print("Structured output:", result.model_dump_json(indent=2))
    client.flush()
    print("Done! Check Langfuse UI if keys are configured.")
