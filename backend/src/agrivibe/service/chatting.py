from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage

from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.core.guardrails import start_recording
from agrivibe.core.language import (
    LanguagePreference,
    detect_language,
    localize_guardrail_message,
    preserve_citations_and_numbers,
    resolve_response_language,
    set_turn_language,
)
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse
from agrivibe.service.answering import current_turn


def tools_called(messages: list[BaseMessage]) -> list[str]:
    """Lists the tools the orchestrator called, in order.

    Args:
        messages: The orchestrator's messages for one turn.

    Returns:
        The tool names. A specialist's own tool calls are not here: they stay inside
        the specialist's run.
    """
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


class ChatService:
    """Runs the farmer's messages through the orchestrator."""

    def __init__(
        self,
        orchestrator,
        tracer: BaseCallbackHandler | None = None,
        observability: Observability | None = None,
        tags: list[str] | None = None,
    ):
        """Initializes the service.

        Args:
            orchestrator: The agent built by `build_orchestrator`.
            tracer: A callback handler to trace with, or None. Tests pass a recording one.
            observability: Langfuse, one trace per turn with a known id (Lesson 3). Takes precedence over `tracer`.
            tags: Tags for every trace, for example ["guardrails:on"].
        """
        self.orchestrator = orchestrator
        self.tracer = tracer
        self.observability = observability
        self.tags = tags or []

    async def chat(
        self,
        message: str,
        user_id: str,
        thread_id: str | None = None,
        language: LanguagePreference = "auto",
    ) -> ChatResponse:
        """Sends one message to the orchestrator and returns its reply.

        Args:
            message: What the farmer wrote.
            user_id: Who wrote it. Keys the farmer's long-term memory.
            thread_id: The conversation to continue. A new one is started when empty.
            language: Preferred response language ('auto', 'en', or 'si').

        Returns:
            The reply, the tools the orchestrator called for it, and the saved requirements
            and findings.
        """
        thread_id = thread_id or str(uuid4())
        detected_lang = detect_language(message)
        response_lang = resolve_response_language(detected_lang, language)
        trace_id, tracer = None, self.tracer
        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace()
        turn_tags = list(self.tags)
        if turn_tags and f"lang:{detected_lang}" not in turn_tags:
            turn_tags.append(f"lang:{detected_lang}")
        events = start_recording(turn_tags)  # guardrails and tool errors append here (and tag turn_tags) during run
        set_turn_language(detected_lang, response_lang)
        try:
            result = await self.orchestrator.ainvoke(
                # The empty findings clear the last question's evidence (see merge_findings).
                {"messages": [{"role": "user", "content": message}], "findings": {}},
                run_config("chat", thread_id, tracer, user_id, turn_tags),
                context=FarmerContext(user_id=user_id),
            )
        finally:
            set_turn_language("en", "en")
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events, tags=turn_tags)
        findings = result.get("findings") or {}
        raw_answer = result["messages"][-1].text
        localized_answer = localize_guardrail_message(raw_answer, response_lang)
        final_answer = preserve_citations_and_numbers(localized_answer, findings)
        return ChatResponse(
            message=message,
            user_id=user_id,
            thread_id=thread_id,
            answer=final_answer,
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=result.get("requirements"),
            findings=findings,
            trace_id=trace_id,
            guardrails=sorted({name for name, _ in events}),
            detected_language=detected_lang,
            response_language=response_lang,
        )
